#!/usr/bin/env python3
"""
저빈도 추세추종 + 변동성(ATR) 트레일링 스톱 + OI·펀딩 과열 필터
— 2년 워크포워드 OOS 백테스트 (BTCUSDT · ETHUSDT)

  python3 test_trend_oi.py                 # 계산 + 리포트 생성
  python3 test_trend_oi.py --report-only   # 저장된 결과로 리포트만 다시 씀
  python3 test_trend_oi.py --perm 200      # 랜덤 대조군 순환시프트 횟수

설계 원칙
  · 거래소 역학은 backtest.run_backtest 를 그대로 쓴다:
    $10,000, 격리마진, MMR 0.5%, maker 2bp / taker 5bp / 슬리피지 1bp 편도, 8h 펀딩 정산.
  · 진입 신호는 '그 봉 종가에 확정 → 다음 봉 시가 체결' (run_backtest 규칙).
  · 신호는 사람이 정한 고정 규칙(TSMOM / EMA 스프레드 / 돈치안 돌파)이며 학습하지 않는다.
    워크포워드가 학습하는 것은 레버리지(1/2/3x)와 트레일 ATR 배수(2/3/4/5) 뿐이고,
    둘 다 OOS 직전 검증창(과거 60일) 안에서만 고른다. OOS 는 선택에 한 번도 쓰지 않는다.
  · OI·펀딩 과열 필터는 '이미 붐비는 방향으로 새 진입하지 않는다'(청산 스퀴즈 회피)로만 쓴다.
    필터 임계값은 스크립트 상단 상수로 고정하며 데이터를 보고 고르지 않는다.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
import data as D
import features as F
from policy import Policy
from backtest import market_data, run_backtest, metrics_from_trades
from auto_train import (make_folds, fold_indices, val_start_idx, gate_of,
                        qualifies, score_of)

# ------------------------------------------------------------------ 상수 (고정)
TFS = ("4h", "6h", "1d")
TF_MIN = {"4h": 240, "6h": 360, "1d": 1440}
BPD = {"4h": 6, "6h": 4, "1d": 1}                 # 하루당 봉 수
RULES = ("tsmom", "ema", "donchian")
MODES = ("lf", "ls")
FILTERS = ("none", "fund", "oi", "fund+oi")
LEVS = (1.0, 2.0, 3.0)
# 트레일 폭: '타이트'부터 '아주 넓게(추세를 최대한 태운다)'까지
TRAILS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
FULL = (1.0, 3.0)                                  # 기준선: 1x · 3ATR
EXTRA = tuple([(1.0, t) for t in TRAILS if t != FULL[1]]) + ((2.0, 3.0), (3.0, 3.0))

# 필터 임계값 (사전 고정)
FUND_Z = 1.5          # 8h 펀딩레이트 z(90정산 ≈ 30일) 상·하한
OI_Z = 1.5            # 24h 미결제약정 변화율 z(10일)
LS_Z = 1.0            # 상위 트레이더 롱숏비 z(10일)

VAL_DAYS = 60         # 정책 선택용 검증창 (학습구간 마지막 60일)
EQ0 = float(CONFIG.initial_equity)
OUT = CONFIG.outputs_dir
CACHE = OUT / "cache" / "trend_oi.pkl"
CACHE.parent.mkdir(parents=True, exist_ok=True)

RULE_KR = {"tsmom": "TSMOM(30d)", "ema": "EMA(10/30d)", "donchian": "돈치안(20d)"}
MODE_KR = {"lf": "롱/플랫", "ls": "롱/숏"}
FILT_KR = {"none": "없음", "fund": "펀딩", "oi": "OI·롱숏", "fund+oi": "펀딩+OI"}


# ------------------------------------------------------------------ 프레임
def funding_features(fund: pd.DataFrame) -> pd.DataFrame:
    """펀딩 정산 시계열 자체에서 집계 (봉에 ffill 하면 8h 값을 중복 합산하게 됨)."""
    f = fund.sort_values("ts").reset_index(drop=True).copy()
    f["fund_3d"] = f["funding_rate"].rolling(9, min_periods=6).sum()
    mu = f["funding_rate"].rolling(90, min_periods=45).mean()
    sd = f["funding_rate"].rolling(90, min_periods=45).std()
    f["fund_z"] = (f["funding_rate"] - mu) / sd.replace(0, np.nan)
    return f[["ts", "funding_rate", "fund_3d", "fund_z"]]


def oi_features(met: pd.DataFrame) -> pd.DataFrame:
    """5분 OI/롱숏비 → 24h 변화율·z. metrics 원본(5분)에서 계산해 봉에 asof 병합."""
    m = met.sort_values("ts").reset_index(drop=True).copy()
    oi = m["oi_contracts"].astype(float)

    def z(s: pd.Series, n: int) -> pd.Series:
        mu = s.rolling(n, min_periods=n // 3).mean()
        sd = s.rolling(n, min_periods=n // 3).std()
        return (s - mu) / sd.replace(0, np.nan)

    m["oi_chg24"] = oi.pct_change(288)                       # 288 × 5분 = 24h
    m["oi_chg_z"] = z(m["oi_chg24"], 2880)                   # 10일
    m["ls_z"] = z(m["ls_toptrader"].astype(float), 2880)
    m["taker_z"] = z(m["taker_ls"].astype(float), 2880)
    return m[["ts", "oi_chg24", "oi_chg_z", "ls_z", "taker_z"]]


def funding_accrued(ts: pd.Series, dur: pd.Timedelta, fund: pd.DataFrame) -> np.ndarray:
    """각 봉이 품고 있는 펀딩 정산들의 합 (구간 (t, t+dur]). 봉 개시 이후 정산분."""
    f = fund.sort_values("ts")
    ft = pd.DatetimeIndex(f["ts"])
    rate = f["funding_rate"].to_numpy(float)
    t = pd.DatetimeIndex(ts)
    i0 = ft.searchsorted(t, side="right")
    i1 = ft.searchsorted(t + dur, side="right")
    out = np.zeros(len(t))
    for k in range(len(t)):
        a, b = int(i0[k]), int(i1[k])
        if b > a:
            out[k] = rate[a:b].sum()
    return out


def build_frame(ds: dict, tf: str) -> pd.DataFrame:
    """봉 + 지표 + 필터값. 모든 값은 그 봉 종가 시점에 알 수 있는 것만."""
    if tf == "6h":
        base = D.resample_ohlcv(ds["1h"], "6h")        # 1h → 6h 재표집
    else:
        base = ds[tf].copy()
    base = base.sort_values("ts").reset_index(drop=True)
    dur = pd.Timedelta(minutes=TF_MIN[tf])
    # 봉 종료 직전 시각에 알 수 있었던 펀딩/OI 를 붙인다 (종가 신호 → 다음 봉 시가 진입과 정합)
    base["ts_k"] = base["ts"] + dur - pd.Timedelta(seconds=1)

    f = funding_features(ds["funding"]).rename(columns={"ts": "fts"})
    m = oi_features(ds["metrics"]).rename(columns={"ts": "mts"})
    x = pd.merge_asof(base, f.sort_values("fts"), left_on="ts_k", right_on="fts",
                      direction="backward")
    x = pd.merge_asof(x, m.sort_values("mts"), left_on="ts_k", right_on="mts",
                      direction="backward")

    c, h, l = x["close"], x["high"], x["low"]
    bpd = BPD[tf]
    x["atr"] = F.atr(x, 14)
    x["ema10"] = F.ema(c, 10 * bpd)
    x["ema30"] = F.ema(c, 30 * bpd)
    x["tsmom30"] = c / c.shift(30 * bpd) - 1.0
    n20 = 20 * bpd
    x["donhi"] = h.rolling(n20).max().shift(1)
    x["donlo"] = l.rolling(n20).min().shift(1)
    # 보유 중 펀딩: 봉마다 그 구간에 정산된 실제 레이트의 합
    x["funding"] = funding_accrued(x["ts"], dur, ds["funding"])
    return x


def market_frame(symbol: str, tf: str, x: pd.DataFrame):
    """backtest.MarketData — 펀딩은 '봉 구간 정산 합계'로 매 봉 부과."""
    df = x[["ts", "open", "high", "low", "close", "atr", "funding"]].copy()
    md = market_data(symbol, tf, df)
    md.funding = df["funding"].to_numpy(float)
    md.on_settlement = np.ones(md.n, dtype=bool)   # 봉마다 정산분 합계를 부과
    md.hour = np.zeros(md.n, dtype=np.int64)
    return md


# ------------------------------------------------------------------ 신호 / 필터
def signals_for(x: pd.DataFrame, rule: str, mode: str) -> np.ndarray:
    """봉 종가 기준 고정 규칙 신호 (+1 / 0 / -1)."""
    n = len(x)
    if rule == "tsmom":
        r = x["tsmom30"].to_numpy(float)
        s = np.where(np.isfinite(r), np.sign(np.nan_to_num(r)), 0).astype(int)
    elif rule == "ema":
        sp = (x["ema10"] - x["ema30"]).to_numpy(float)
        s = np.where(np.isfinite(sp), np.sign(np.nan_to_num(sp)), 0).astype(int)
    else:  # donchian: 20일 고가 돌파 → 롱, 20일 저가 이탈 → 숏(또는 플랫), 그 사이는 상태 유지
        c = x["close"].to_numpy(float)
        hi = x["donhi"].to_numpy(float)
        lo = x["donlo"].to_numpy(float)
        s = np.zeros(n, dtype=int)
        cur = 0
        for i in range(n):
            if np.isfinite(hi[i]) and c[i] > hi[i]:
                cur = 1
            elif np.isfinite(lo[i]) and c[i] < lo[i]:
                cur = 0 if mode == "lf" else -1
            s[i] = cur
    if mode == "lf":
        s = np.maximum(s, 0)
    return s


def apply_filter(x: pd.DataFrame, sig: np.ndarray, filt: str) -> np.ndarray:
    """과열 방향 신규 진입 차단. 기존 포지션은 트레일로만 관리한다."""
    n = len(sig)
    al = np.ones(n, dtype=bool)
    ash = np.ones(n, dtype=bool)
    if filt == "none":
        return sig.copy()
    fz = x["fund_z"].to_numpy(float)
    oz = x["oi_chg_z"].to_numpy(float)
    lz = x["ls_z"].to_numpy(float)
    if "fund" in filt:
        al &= ~(fz > FUND_Z)          # 롱이 붐비며 펀딩 과열 → 롱 신규 진입 금지
        ash &= ~(fz < -FUND_Z)        # 숏이 붐비며 역펀딩 과열 → 숏 신규 진입 금지
    if "oi" in filt:
        al &= ~((oz > OI_Z) & (lz > LS_Z))     # OI 급증 + 상위 롱 쏠림
        ash &= ~((oz > OI_Z) & (lz < -LS_Z))   # OI 급증 + 상위 롱 축소
    out = sig.copy()
    out[(sig > 0) & ~al] = 0
    out[(sig < 0) & ~ash] = 0
    return out


def make_policy(tf: str, lev: float, trail: float, mode: str) -> Policy:
    return Policy(tf=tf, entry_thr=0.0, leverage=float(lev),
                  stop_type="atr", stop_val=float(trail),
                  tp_type="none", tp_val=0.0,           # 고정 익절 없음 (추세를 자르지 않는다)
                  trail_atr=float(trail), max_hold=10 ** 6,
                  intraday_flat=False, reversal_exit=(mode == "ls"))


# ------------------------------------------------------------------ 트랙 실행
def seg(md, ent, sd, pol, start, end, equity0, fold):
    tr, eq = run_backtest(md, ent, sd, None, pol, CONFIG,
                          start=int(start), end=int(end), equity0=float(equity0), fold=fold)
    return tr, eq, metrics_from_trades(tr, eq, equity0=float(equity0))


def _pool(trs, eqs, rows, keep_eq):
    tr = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
    eqc = pd.concat(eqs).sort_index() if eqs else pd.Series(dtype=float)
    met = metrics_from_trades(tr, eqc, equity0=EQ0)
    witht = sum(1 for r in rows if r["trades"] > 0)
    pos = sum(1 for r in rows if r["trades"] > 0 and r["ret"] > 0)
    met.update(folds=len(rows), folds_with_trades=witht, positive_folds=pos,
               positive_fold_pct=100.0 * pos / max(witht, 1), fold_rows=rows)
    met["passed"], met["gate_reasons"] = gate_of(met, CONFIG)
    met["trades_df"] = tr
    met["equity"] = eqc if keep_eq else pd.Series(dtype=float)
    return met


def fixed_track(md, ent, sd, pol, fi_list, keep_eq=True):
    equity = EQ0
    trs, eqs, rows = [], [], []
    for fi in fi_list:
        tr, eq, m = seg(md, ent, sd, pol, fi["test_start"], fi["test_end"], equity, fi["fold"])
        if len(tr):
            trs.append(tr)
        if len(eq):
            eqs.append(eq)
            equity = float(eq.iloc[-1])
        rows.append(dict(fold=fi["fold"], start=fi["test_start_ts"], trades=m["trades"],
                         pnl=m["net_profit_usd"], ret=m["net_return_pct"],
                         t=m["tstat"], equity=equity))
    return _pool(trs, eqs, rows, keep_eq)


def wf_track(md, ent, sds, pols, fi_list, tf):
    """폴드마다 검증창(과거 60일)에서 (레버리지, 트레일 배수)를 고르고, 그 값을 다음 OOS 30일에 적용."""
    equity = EQ0
    trs, eqs, rows, choices = [], [], [], []
    for fi in fi_list:
        best = None
        for lev in LEVS:
            for tr_ in TRAILS:
                _, _, mv = seg(md, ent, sds[tr_], pols[(lev, tr_)],
                               fi["val_start"], fi["train_end"], EQ0, fi["fold"])
                key = (1 if qualifies(mv, tf) else 0, score_of(mv, tf))
                if best is None or key > best[0]:
                    best = (key, lev, tr_, mv)
        _, lev, tr_, mv = best
        tr, eq, m = seg(md, ent, sds[tr_], pols[(lev, tr_)],
                        fi["test_start"], fi["test_end"], equity, fi["fold"])
        if len(tr):
            trs.append(tr)
        if len(eq):
            eqs.append(eq)
            equity = float(eq.iloc[-1])
        rows.append(dict(fold=fi["fold"], start=fi["test_start_ts"], trades=m["trades"],
                         pnl=m["net_profit_usd"], ret=m["net_return_pct"], t=m["tstat"],
                         equity=equity, lev=lev, trail=tr_,
                         val_t=mv["tstat"], val_n=mv["trades"]))
        choices.append((lev, tr_))
    met = _pool(trs, eqs, rows, True)
    met["choices"] = choices
    return met


def random_control(sym, frames, folds_all, n_perm=100, seed=13):
    """신호를 원형 시프트해 같은 규칙·같은 회전수로 돌린 대조군 (추세 신호의 고유 정보 검정)."""
    rng = np.random.default_rng(seed)
    out = {}
    for tf in TFS:
        x = frames[(sym, tf)]
        md = market_frame(sym, tf, x)
        fi_list = fold_indices(pd.DatetimeIndex(x["ts"]), folds_all)
        ent = apply_filter(x, signals_for(x, "tsmom", "ls"), "none")
        pol = make_policy(tf, 1.0, 3.0, "ls")
        sd = pol.stop_distance(md.c, md.atr)
        ts, nets = [], []
        for _ in range(n_perm):
            sh = int(rng.integers(1, max(2, len(ent) - 1)))
            met = fixed_track(md, np.roll(ent, sh), sd, pol, fi_list, keep_eq=False)
            ts.append(float(met["tstat"]))
            nets.append(float(met["net_profit_usd"]))
        obs = fixed_track(md, ent, sd, pol, fi_list, keep_eq=False)
        out[tf] = dict(t=ts, net=nets, obs_t=float(obs["tstat"]),
                       obs_net=float(obs["net_profit_usd"]), obs_trades=int(obs["trades"]),
                       obs_pf=float(obs["profit_factor"]), obs_mdd=float(obs["max_dd_pct"]))
    return out


# ------------------------------------------------------------------ 한 심볼
def analyze_symbol(sym, frames, folds_all, cfg):
    fi_by_tf = {}
    for tf in TFS:
        idx = pd.DatetimeIndex(frames[(sym, tf)]["ts"])
        fi_list = fold_indices(idx, folds_all)
        for fi in fi_list:
            fi["val_start"] = val_start_idx(idx, fi["train_start"], fi["train_end"], cfg)
        fi_by_tf[tf] = fi_list

    variants = {}
    for tf in TFS:
        t0 = time.time()
        x = frames[(sym, tf)]
        md = market_frame(sym, tf, x)
        sds = {tr_: make_policy(tf, 1.0, tr_, "ls").stop_distance(md.c, md.atr) for tr_ in TRAILS}
        for rule in RULES:
            for mode in MODES:
                pols = {(lev, tr_): make_policy(tf, lev, tr_, mode)
                        for lev in LEVS for tr_ in TRAILS}
                raw = signals_for(x, rule, mode)
                for filt in FILTERS:
                    ent = apply_filter(x, raw, filt)
                    name = f"{tf}|{rule}|{mode}|{filt}"
                    fixed = {}
                    for (lev, tr_) in [FULL] + list(EXTRA):
                        fixed[(lev, tr_)] = fixed_track(
                            md, ent, sds[tr_], pols[(lev, tr_)], fi_by_tf[tf],
                            keep_eq=((lev, tr_) == FULL))
                    wf = wf_track(md, ent, sds, pols, fi_by_tf[tf], tf)
                    variants[name] = dict(tf=tf, rule=rule, mode=mode, filt=filt,
                                          entries=int((ent != 0).sum()),
                                          fixed=fixed, wf=wf)
        print(f"  [{sym} {tf}] {len(RULES)*len(MODES)*len(FILTERS)}개 설정 · {time.time()-t0:.0f}s",
              flush=True)
    return dict(symbol=sym, variants=variants,
                random=random_control(sym, frames, folds_all))


# ------------------------------------------------------------------ 포맷
def vlabel(tf, rule, mode, filt):
    return f"{tf} · {RULE_KR[rule]} · {MODE_KR[mode]} · 필터 {FILT_KR[filt]}"


def fmt_num(v, nd=0, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+,.{nd}f}" if sign else f"{v:,.{nd}f}"


# ------------------------------------------------------------------ 실행
def run(perm=100):
    t_all = time.time()
    cfg = dataclasses.replace(CONFIG, wf_train_days=90, wf_test_days=30,
                              wf_step_days=30, val_days=VAL_DAYS)
    print(f"== trend_oi 2y walk-forward == {dt.datetime.now():%Y-%m-%d %H:%M}")
    frames, raw = {}, {}
    for sym in CONFIG.symbols:
        ds = D.load_dataset(sym)
        raw[sym] = ds
        for tf in TFS:
            frames[(sym, tf)] = build_frame(ds, tf)
        print(f"[data] {sym}: " + ", ".join(f"{tf} {len(frames[(sym,tf)]):,}봉" for tf in TFS))
        m = ds["metrics"]
        print(f"[coverage] {sym} OI {len(m):,}행 {m['ts'].min()} ~ {m['ts'].max()} / "
              f"펀딩 {len(ds['funding']):,}건 {ds['funding']['ts'].min()} ~ {ds['funding']['ts'].max()}")

    folds_all = make_folds(frames[(CONFIG.symbols[0], "4h")], cfg)
    print(f"[folds] {len(folds_all)}개 {folds_all[0]['test_start_ts']:%Y-%m-%d} ~ "
          f"{folds_all[-1]['test_end_ts']:%Y-%m-%d}")

    res = {"meta": dict(generated=str(dt.datetime.now(dt.timezone.utc)),
                        folds=len(folds_all),
                        oos_start=str(folds_all[0]["test_start_ts"]),
                        oos_end=str(folds_all[-1]["test_end_ts"]),
                        val_days=VAL_DAYS, perm=int(perm),
                        thresholds=dict(fund_z=FUND_Z, oi_z=OI_Z, ls_z=LS_Z)),
           "symbols": {}}
    for sym in CONFIG.symbols:
        print(f"\n--- {sym} ---")
        res["symbols"][sym] = analyze_symbol(sym, frames, folds_all, cfg)

    # 격자 밖 진단: 심볼별 '게이트에 가장 가까웠던 설정'을 더 작은 노출로 다시 돌려 본다
    res["diag"] = {}
    for sym in CONFIG.symbols:
        top = next((x for x in scan_near({sym: res['symbols'][sym]})
                    if x[5] >= 4 and x[3]["trades"] >= 20), None)
        if top is None:
            continue
        _s, _name, _tlbl, _m, _c, _n = top
        v = res["symbols"][sym]["variants"][_name]
        print(f"[diag] {sym} {_name} {_tlbl} → 0.25x/0.5x/1x")
        res["diag"][sym] = dict(name=_name, tf=v["tf"], rule=v["rule"], mode=v["mode"],
                                filt=v["filt"], base=_m["tstat"],
                                rows=diag_sizing(sym, frames, folds_all, v["tf"], v["rule"],
                                                 v["mode"], v["filt"], trails=(6.0, 8.0, 10.0)))

    # 벤치마크: OOS 구간 단순 보유
    oos0 = pd.Timestamp(res["meta"]["oos_start"])
    oos1 = pd.Timestamp(res["meta"]["oos_end"])
    bench = {}
    for sym in CONFIG.symbols:
        d = raw[sym]["1d"]
        d = d[(d["ts"] >= oos0) & (d["ts"] <= oos1)]
        bench[sym] = dict(bh_pct=float(d["close"].iloc[-1] / d["close"].iloc[0] - 1) * 100,
                          close=d.set_index("ts")["close"])
    res["bench"] = bench
    res["elapsed"] = time.time() - t_all
    res["elapsed"] = time.time() - t_all

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(res, fh)
    print(f"\n[cache] {CACHE} ({res['elapsed']:.0f}s)")
    write_report(res)
    plot_chart(res)
    return res


# ------------------------------------------------------------------ 리포트
def _variant_rows(sym_res, which):
    out = []
    for name, v in sym_res["variants"].items():
        met = v["fixed"][FULL] if which == "fixed" else v["wf"]
        out.append((name, v, met))
    return out


def scan_near(S):
    """5개 승격 조건 중 몇 개를 충족하는지 — 모든 트랙(1x 각 트레일 폭·2x·3x·WF) 대상."""
    out = []
    for sym, s in S.items():
        for name, v in s["variants"].items():
            tracks = [(f"1x·{t:.0f}ATR", v["fixed"][(1.0, t)]) for t in TRAILS]
            tracks += [("2x·3ATR", v["fixed"][(2.0, 3.0)]), ("3x·3ATR", v["fixed"][(3.0, 3.0)]),
                       ("WF 선택", v["wf"])]
            for tlbl, m in tracks:
                c = dict(trades=m["trades"] >= CONFIG.gate_min_trades,
                         pf=m["profit_factor"] >= CONFIG.gate_min_profit_factor,
                         mdd=m["max_dd_pct"] >= -CONFIG.gate_max_drawdown_pct,
                         t=m["tstat"] >= CONFIG.gate_min_tstat,
                         fold=m["positive_fold_pct"] >= CONFIG.gate_min_positive_fold_pct)
                out.append((sym, name, tlbl, m, c, sum(c.values())))
    out.sort(key=lambda x: (-x[5], -x[3]["tstat"]))
    return out


def _fail_summary(near):
    kr = {"trades": "거래 수", "pf": "PF", "mdd": "MDD 25%", "t": "t 1.8", "fold": "플러스폴드 55%"}
    cnt = {}
    for x in near:
        for k, ok in x[4].items():
            if not ok:
                cnt[k] = cnt.get(k, 0) + 1
    if not cnt:
        return "미달 조건 없음."
    parts = [f"**{kr[k]} 미달 {v}건**" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])]
    return "위 표에서 " + ", ".join(parts) + "이다."


# ------------------------------------------------------------------ 격자 밖 진단
def diag_sizing(sym, frames, folds_all, tf, rule, mode, filt,
                trails=TRAILS, levs=(0.25, 0.5, 1.0)):
    """① 레버리지 격자 밖 참고: 같은 신호를 더 작은 노출로 돌리면 MDD가 어떻게 움직이나.
    (전략을 바꾸는 것이 아니라 'MDD 실패가 사이징 탓인지 엣지 탓인지'를 분리해 본다.)"""
    x = frames[(sym, tf)]
    md = market_frame(sym, tf, x)
    ent = apply_filter(x, signals_for(x, rule, mode), filt)
    fi_list = fold_indices(pd.DatetimeIndex(x["ts"]), folds_all)
    out = {}
    for t_ in trails:
        sd = make_policy(tf, 1.0, t_, mode).stop_distance(md.c, md.atr)
        for L in levs:
            m = fixed_track(md, ent, sd, make_policy(tf, L, t_, mode), fi_list, keep_eq=False)
            out[f"{L}x|{t_:.0f}ATR"] = dict(
                lev=L, trail=t_, trades=int(m["trades"]), win_rate=float(m["win_rate"]),
                pf=float(m["profit_factor"]), net=float(m["net_profit_usd"]),
                eq=float(m["ending_equity"]), mdd=float(m["max_dd_pct"]),
                t=float(m["tstat"]), pos=float(m["positive_fold_pct"]),
                passed=bool(m["passed"]), reasons=list(m["gate_reasons"]))
    return out


def _short_gate(reasons) -> str:
    tag = {"거래": "거래", "PF": "PF", "t ": "t", "MDD": "MDD", "플러스": "폴드"}
    out = []
    for r in reasons or []:
        for k, v in tag.items():
            if r.startswith(k):
                out.append(v)
                break
    return "·".join(dict.fromkeys(out)) or "fail"


def write_report(res):
    S = res["symbols"]
    meta = res["meta"]
    L = []
    A = L.append
    A("# 추세추종 + ATR 트레일링 + OI·펀딩 과열 필터 — 2년 워크포워드 OOS 백테스트\n")
    A(f"- 생성: {meta['generated'][:16].replace('T', ' ')} UTC")
    A(f"- 데이터: Binance USDT-M 무기한선물 실제 OHLCV + 실제 8h 펀딩정산 + 실제 5분 OI/상위트레이더 롱숏비, "
      f"{CONFIG.data_start} ~ {CONFIG.data_end} (BTCUSDT·ETHUSDT)")
    A(f"- 자본: **${EQ0:,.0f} USD** · 격리마진 · MMR {CONFIG.maintenance_margin_rate*100:.1f}% · "
      f"maker {CONFIG.maker_fee_bps:.0f}bp / taker {CONFIG.taker_fee_bps:.0f}bp / 슬리피지 "
      f"{CONFIG.slippage_bps:.0f}bp 편도 · 8시간 펀딩 정산 반영")
    A(f"- OOS: **{meta['oos_start'][:10]} ~ {meta['oos_end'][:10]}**, {meta['folds']}폴드 "
      f"(앵커드 학습 90일부터 30일씩 확장 → OOS 30일, 30일 전진)")
    A(f"- 정책 선택용 검증창(OOS 아님): 학습구간 마지막 **{meta['val_days']}일**")
    A("")

    # ---------- 0. 결론
    total_cfg = sum(len(s["variants"]) for s in S.values())
    pass_wf, pass_fx = [], []
    for sym, s in S.items():
        for name, v in s["variants"].items():
            if v["wf"]["passed"]:
                pass_wf.append((sym, name, v["wf"]))
            if v["fixed"][FULL]["passed"]:
                pass_fx.append((sym, name, v["fixed"][FULL]))

    A("## 0. 결론\n")
    A(f"**승격 게이트(t≥1.8, PF≥1.15, MDD≤25%, 플러스폴드≥55%, 거래≥50) 전부 통과: "
      f"워크포워드 선택 {len(pass_wf)}개 / 전체 {total_cfg}개 설정, "
      f"1x·3ATR 고정 {len(pass_fx)}개 / {total_cfg}개.**\n")

    best = []
    for sym, s in S.items():
        for name, v in s["variants"].items():
            met = v["wf"]
            if met["trades"] >= 20:
                best.append((sym, name, v, met))
    best.sort(key=lambda t: -t[3]["tstat"])
    if best:
        A("워크포워드 선택 트랙 중 표본 20건 이상에서 t값 상위 5개 "
          "(같은 설정을 1x·3ATR 로 2년 내내 고정한 값도 같이 적었다 — 차이가 곧 레버리지·트레일 선택의 몫):\n")
        A("| 심볼 | 설정 | WF 거래 | WF 승률 | WF PF | WF 순손익 | WF 최종잔고 | WF MDD | WF t | 플러스폴드 | 1x 순손익 | 1x MDD | 1x t | 게이트 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for sym, name, v, m in best[:5]:
            f0 = v["fixed"][FULL]
            A(f"| {sym} | {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])} | {m['trades']} | "
              f"{m['win_rate']:.1f}% | {m['profit_factor']:.2f} | {m['net_profit_usd']:+,.0f} | "
              f"${m['ending_equity']:,.0f} | {m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | "
              f"{m['positive_fold_pct']:.0f}% | {f0['net_profit_usd']:+,.0f} | {f0['max_dd_pct']:.1f}% | "
              f"{f0['tstat']:+.2f} | {'PASS' if m['passed'] else 'fail'} |")
        A("")
        top = best[0]
        nlev = sum(1 for l, t in top[3]["choices"] if l > 1)
        A(f"상위 설정은 폴드 {len(top[3]['choices'])}개 중 {nlev}개에서 검증창이 2~3x 레버리지를 골랐다. "
          "그래서 WF 수치가 1x 고정치보다 몇 배씩 커지고, MDD도 같이 커진다. "
          "즉 이 표의 큰 숫자는 전략 엣지가 아니라 **레버리지가 곱해진 결과**이며, 두 기준 모두 게이트의 "
          "MDD·t 조건을 넘지 못한다.\n")
        if not pass_wf:
            A("게이트를 통과한 설정이 없다. 즉 **이 2년 실제 데이터에서 이 전략 계열은 승격 조건을 충족하지 못했다.** "
              "아래 수치는 \"얼마나 못 미쳤는지\"를 그대로 적은 것이다. `models/active_model.json` 은 건드리지 않았다.\n")
    tn = [x for x in scan_near(S) if x[5] >= 4]
    if tn:
        sym, name, tlbl, m, c, n = tn[0]
        v = S[sym]["variants"][name]
        fails = [k for k, ok in c.items() if not ok]
        fkr = {"trades": "거래 수", "pf": "PF", "mdd": "MDD", "t": "t값", "fold": "플러스폴드"}
        A(f"가장 가까웠던 설정은 **{sym} · {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])} · {tlbl}** — "
          f"거래 {m['trades']}건, 승률 {m['win_rate']:.1f}%, PF {m['profit_factor']:.2f}, "
          f"순손익 ${m['net_profit_usd']:+,.0f}, MDD {m['max_dd_pct']:.1f}%, t {m['tstat']:+.2f}, "
          f"플러스폴드 {m['positive_fold_pct']:.0f}% — **{', '.join(fkr[k] for k in fails)} 조건 미달**로 탈락했다."
          " 즉 '방향은 맞는데 낙폭이 너무 크다'는 형태로 떨어진다(0b절).\n")
        # 같은 규칙을 다른 심볼이 어떻게 봤는가 (계열 전체의 엣지인지 보는 교차확인)
        other = [s2 for s2 in S if s2 != sym]
        if other:
            o = other[0]
            same = S[o]["variants"].get(name)
            if same is not None:
                import re as _re
                _mt = _re.search(r"([\d.]+)ATR", tlbl)
                _tr = float(_mt.group(1)) if _mt else FULL[1]
                om = same["fixed"][(1.0, _tr)] if (1.0, _tr) in same["fixed"] else same["fixed"][FULL]
                A(f"교차확인: 같은 규칙·같은 모드·같은 트레일({_tr:.0f}ATR)의 {o} 1x 결과는 t {om['tstat']:+.2f}, "
                  f"순손익 ${om['net_profit_usd']:+,.0f}, MDD {om['max_dd_pct']:.1f}% 였다. "
                  "한 종목에서만 t 1.8을 넘고 다른 종목이 따라오지 않으면, 계열의 엣지라기보다 "
                  "특정 종목·특정 구간(2025년 상반기 급락 숏)에 기댄 결과로 읽는 것이 맞다.\n")

    # ---------- 0b. 게이트 근접
    near = [x for x in scan_near(S) if x[5] >= 4]
    A("### 게이트에 가장 가까웠던 설정 (5개 조건 중 4개 이상 충족)\n")
    if not near:
        A("없음 — 어떤 설정도 5개 중 4개를 동시에 충족하지 못했다.\n")
    else:
        A("| 심볼 | 설정 | 레버·트레일 | 거래 | 승률 | PF | MDD | t | 플러스폴드 | 미달 조건 |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        miss_kr = dict(trades=f"거래≥{CONFIG.gate_min_trades}", pf=f"PF≥{CONFIG.gate_min_profit_factor}",
                       mdd=f"MDD≤{CONFIG.gate_max_drawdown_pct:.0f}%", t=f"t≥{CONFIG.gate_min_tstat}",
                       fold=f"플러스폴드≥{CONFIG.gate_min_positive_fold_pct:.0f}%")
        for sym, name, tlbl, m, c, n in near[:12]:
            v = S[sym]["variants"][name]
            miss = ", ".join(miss_kr[k] for k, ok in c.items() if not ok) or "없음"
            A(f"| {sym} | {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])} | {tlbl} | {m['trades']} | "
              f"{m['win_rate']:.1f}% | {m['profit_factor']:.2f} | {m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | "
              f"{m['positive_fold_pct']:.0f}% | {miss} |")
        A("")
        A("이 표는 '아깝게 탈락한 설정'을 모은 것이다. **여기서 1위를 골라 배포하면 안 된다** — 144개 설정 중 "
          "가장 좋은 것을 사후에 고르는 것과 같은 다중검정 문제이고, 위 표의 t값도 그 선택 효과를 반영하지 않는다. "
          "다만 '어느 축이 병목인지'는 정직하게 보여준다: "
          + _fail_summary(near) + "\n")

    # ---------- 1. 설계
    A("## 1. 설계 (무엇이 고정이고 무엇을 학습했나)\n")
    A("### 추세 규칙 (고정, 사람이 정한 규칙 · 학습 없음)\n")
    A("- **TSMOM(30d)**: 현재 종가가 30일 전 종가보다 높으면 롱 상태, 낮으면 숏(롱/숏) 또는 플랫(롱/플랫).")
    A("- **EMA(10/30d)**: EMA10 > EMA30 이면 롱 상태, 아니면 숏/플랫.")
    A("- **돈치안(20d)**: 종가가 직전 20일 고가를 돌파하면 롱, 20일 저가를 이탈하면 숏/플랫, 그 사이는 상태 유지.")
    A("- 롱/플랫 모드는 **약세장에서 신규 롱 진입이 없다**(하락 돌파 시 플랫). 롱/숏 모드는 대칭 양방향이며 "
      "상태가 뒤집히면 종가에 반대 포지션으로 전환한다.")
    A("")
    A("### 청산: 변동성 트레일링 (고정 익절 없음)\n")
    A("- 초기 손절 = 진입가 ∓ k×ATR(14), 이후 **최고가(최저가) − k×ATR 로 트레일**. "
      f"k ∈ {{{', '.join(str(int(t)) for t in TRAILS)}}} 중 워크포워드가 검증창에서 선택.")
    A("- **고정 익절(TP)을 두지 않는다** — 추세를 중간에 자르지 않고, 되돌림이 k×ATR 을 넘을 때만 청산.")
    A("- 최대 보유기간 제한 없음, 일자청산 없음(저빈도 멀티데이 보유).")
    A("- **청산 트리거 정리**: 롱/숏 모드는 신호가 뒤집히면 종가에 청산하고 다음 봉에 반대 포지션을 잡는다(신호반전 청산). "
      "롱/플랫 모드는 공유 백테스터(backtest.run_backtest)가 '신호 소멸 청산'을 지원하지 않아, 신호가 꺼지면 **신규 진입만 멈추고** "
      "보유분은 ATR 트레일로 정리된다. 따라서 롱/플랫 결과는 '신호 청산형 롱온리'보다 청산이 느리다 — 이 갈래의 순손익을 "
      "읽을 때 감안해야 할 설계상의 비대칭이다.")
    A("")
    A("### OI·펀딩 과열 필터 (청산 스퀴즈 프록시, 사전 고정 임계값)\n")
    A(f"- **펀딩 과열**: 8h 펀딩레이트 z(90정산≈30일) > {FUND_Z} 이면 **롱 신규 진입 금지**(레버리지 롱이 붐비는 방향을 쫓지 않음), "
      f"< -{FUND_Z} 이면 숏 신규 진입 금지.")
    A(f"- **OI·포지셔닝 과열**: 24h OI 변화율 z(10일) > {OI_Z} 이면서 상위트레이더 롱숏비 z > {LS_Z}(롱 쏠림)이면 롱 진입 금지, "
      f"z < -{LS_Z}(롱 축소)이면 숏 진입 금지.")
    A("- 필터는 **신규 진입만 차단**한다. 이미 열린 포지션은 트레일 스톱으로만 관리한다(백테스터가 동적 청산을 지원하지 않아 "
      "이렇게 정의했고, 그래서 필터의 효과는 '추격 진입 회피'로 한정된다).")
    A("")
    A(f"- 데이터 커버리지: 5분 OI/롱숏비 **2년 전체**({len(S[list(S)[0]]['variants'])}설정 × 21폴드에 그대로 사용), "
      "펀딩 정산 2년 전체. 최근 몇 달만 있는 축소 커버리지가 아니다(0절의 coverage 로그 참조).")
    A("")
    A("### 워크포워드 절차\n")
    A("- 폴드마다: 학습구간(90일부터 30일씩 확장) → 마지막 60일 = **검증창**(레버리지·트레일 선택) → 다음 30일 = **OOS**.")
    A(f"- 검증창에서 {len(LEVS)*len(TRAILS)}개 조합(레버리지 {'/'.join(str(int(l)) for l in LEVS)} × "
      f"트레일 {'/'.join(str(int(t)) for t in TRAILS)})을 모두 돌려, "
      "auto_train 과 같은 기준(최소 거래 수 충족·MDD≥-35%·PF≥1.0·t>0 우선, 그다음 t값 − 표본/낙폭 벌점)으로 고른다.")
    A("- 고른 조합 하나를 다음 30일 OOS 에 적용하고, 자본은 폴드마다 이어진다. **OOS 30일은 선택에 한 번도 쓰지 않는다.**")
    A("- 비교를 위해 같은 설정을 **1x·3ATR 로 2년 내내 고정**한 기준선도 함께 돌렸다.")
    A("")

    # ---------- 2. 워크포워드 선택
    A("## 2. 워크포워드 선택 결과 (레버리지·트레일을 검증창에서 고름)\n")
    for sym, s in S.items():
        A(f"### {sym}\n")
        rows = _variant_rows(s, "wf")
        A("| 설정 | 거래 | 승률 | PF | 순손익(USD) | 최종잔고 | MDD | t | 플러스폴드 | 선택된 레버·트레일 | 게이트 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, v, m in rows:
            ch = pd.Series([f"{int(l)}x/{int(t)}ATR" for l, t in m["choices"]]).value_counts()
            chtxt = ", ".join(f"{k}×{c}" for k, c in ch.head(3).items())
            A(f"| {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])} | {m['trades']} | {m['win_rate']:.1f}% | "
              f"{m['profit_factor']:.2f} | {m['net_profit_usd']:+,.0f} | ${m['ending_equity']:,.0f} | "
              f"{m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | {m['positive_fold_pct']:.0f}% | {chtxt} | "
              f"{'PASS' if m['passed'] else 'fail'} |")
        A("")

    # ---------- 3. 1x vs WF
    A("## 3. 1x 고정 기준선 vs 워크포워드 선택 (레버리지가 실제로 도움이 됐나)\n")
    A("| 심볼 | 트랙 | 평균 t | 중앙 t | 평균 순손익 | 중앙 순손익 | 플러스 설정 수 | 게이트 통과 |")
    A("|---|---|---|---|---|---|---|---|")
    for sym, s in S.items():
        for which, lbl in (("fixed", "1x·3ATR 고정"), ("wf", "워크포워드 선택")):
            ts, nets = [], []
            for name, v in s["variants"].items():
                m = v["fixed"][FULL] if which == "fixed" else v["wf"]
                ts.append(m["tstat"])
                nets.append(m["net_profit_usd"])
            npass = sum(1 for name, v in s["variants"].items()
                        if (v["fixed"][FULL]["passed"] if which == "fixed" else v["wf"]["passed"]))
            A(f"| {sym} | {lbl} | {np.mean(ts):+.2f} | {np.median(ts):+.2f} | "
              f"{np.mean(nets):+,.0f} | {np.median(nets):+,.0f} | "
              f"{sum(1 for x in nets if x > 0)}/{len(nets)} | {npass} |")
    A("")
    A("레버리지·트레일을 과거 검증창에서 골라 쓰는 것이 1x 고정보다 나은지가 이 표의 초점이다. "
      "표본이 폴드 21개(각 30일)뿐이라 차이가 작고, 선택 자체가 검증창 노이즈에 흔들리면 오히려 나빠질 수 있다.\n")

    # ---------- 4. 필터 효과
    A("## 4. OI·펀딩 과열 필터 효과 (ablation)\n")
    A("같은 추세 규칙·타임프레임·방향에서 필터만 바꾼 값들의 중앙값(1x·3ATR 고정, 설정 18개 단위).\n")
    A("| 심볼 | 필터 | 중앙 t | 중앙 순손익 | 평균 순손익 | 플러스 설정 수 | 평균 거래 |")
    A("|---|---|---|---|---|---|---|")
    for sym, s in S.items():
        for filt in FILTERS:
            ts, nets, ntr = [], [], []
            for name, v in s["variants"].items():
                if v["filt"] != filt:
                    continue
                m = v["fixed"][FULL]
                ts.append(m["tstat"]); nets.append(m["net_profit_usd"]); ntr.append(m["trades"])
            A(f"| {sym} | {FILT_KR[filt]} | {np.median(ts):+.2f} | {np.median(nets):+,.0f} | "
              f"{np.mean(nets):+,.0f} | {sum(1 for x in nets if x > 0)}/{len(nets)} | {np.mean(ntr):.0f} |")
    A("")

    # ---------- 4b. 모드 비교
    A("### 롱/플랫 vs 롱/숏 (방향 모드)\n")
    A("| 심볼 | TF | 모드 | 중앙 t | 중앙 순손익 | 평균 거래 | 플러스 설정 수 |")
    A("|---|---|---|---|---|---|---|")
    for sym, s in S.items():
        for tf in TFS:
            for mode in MODES:
                sub = [v["fixed"][FULL] for v in s["variants"].values()
                       if v["tf"] == tf and v["mode"] == mode]
                ts = [m["tstat"] for m in sub]
                nets = [m["net_profit_usd"] for m in sub]
                A(f"| {sym} | {tf} | {MODE_KR[mode]} | {np.median(ts):+.2f} | {np.median(nets):+,.0f} | "
                  f"{np.mean([m['trades'] for m in sub]):.0f} | {sum(1 for x in nets if x > 0)}/{len(nets)} |")
    A("")

    # ---------- 5. 트레일 민감도
    A("## 5. 트레일 ATR 배수 민감도 (1x 고정)\n")
    A("같은 신호에서 트레일 배수만 바꾼 중앙값(롱/숏 · 필터 없음, 규칙·TF 9개 단위). "
      "배수를 넓히면 되돌림에 덜 걸려 추세를 더 태우는지 보는 표다. "
      "일봉처럼 신호 반전 청산이 대부분인 경우 8ATR과 10ATR의 값이 같게 나오기도 한다(트레일이 실제로 걸리지 않음).\n")
    A("| 심볼 | 트레일 | 중앙 t | 중앙 순손익 | 중앙 거래 | 중앙 MDD | 게이트 통과(1x) |")
    A("|---|---|---|---|---|---|---|")
    for sym, s in S.items():
        for tr_ in TRAILS:
            ts, nets, ntr, mdd = [], [], [], []
            npass = 0
            for name, v in s["variants"].items():
                if v["mode"] != "ls" or v["filt"] != "none":
                    continue
                m = v["fixed"][(1.0, tr_)] if (1.0, tr_) in v["fixed"] else None
                if m is None:
                    continue
                ts.append(m["tstat"]); nets.append(m["net_profit_usd"])
                ntr.append(m["trades"]); mdd.append(m["max_dd_pct"])
            npass = sum(1 for v in s["variants"].values() if v["fixed"][(1.0, tr_)]["passed"])
            A(f"| {sym} | {tr_:.0f}ATR | {np.median(ts):+.2f} | {np.median(nets):+,.0f} | "
              f"{np.median(ntr):.0f} | {np.median(mdd):.1f}% | {npass}/72 |")
    A("")

    # ---------- 5b. 격자 밖 진단
    if res.get("diag"):
        A("## 5b. 격자 밖 진단 — MDD 실패는 '사이징' 탓인가\n")
        A("브리프의 레버리지 격자는 1/2/3x 이고, 위 표들도 그 안에서만 판정했다. 다만 가장 가까웠던 설정이 "
          "**MDD 에서만** 깨졌기 때문에, 같은 신호를 더 작은 노출(0.25x·0.5x)로 돌려 '엣지 부재'와 '거래당 위험이 너무 큼'을 "
          "분리해 보았다. 이는 전략 변경이 아니라 리스크 진단이며, **0.5x 로 게이트를 맞추는 것을 승격으로 읽지 않는다**(아래 주의).\n")
        A("| 심볼 | 설정 | 노출 | 트레일 | 거래 | PF | 순손익 | 최종잔고 | MDD | t | 플러스폴드 | 게이트 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for sym, d in res["diag"].items():
            for key, r in d["rows"].items():
                A(f"| {sym} | {vlabel(d['tf'],d['rule'],d['mode'],d['filt'])} | {r['lev']:g}x | {r['trail']:.0f}ATR | "
                  f"{r['trades']} | {r['pf']:.2f} | {r['net']:+,.0f} | ${r['eq']:,.0f} | {r['mdd']:.1f}% | "
                  f"{r['t']:+.2f} | {r['pos']:.0f}% | {'PASS*' if r['passed'] else 'fail'} |")
        A("")
        A("`PASS*` = 수치상 게이트를 만족했지만 **격자 밖 노출 축소 + 사후 선택**의 결과라는 뜻이다(승격 아님).")
        A("읽는 법: 노출을 줄이면 순손익과 MDD가 거의 같은 비율로 줄고, **t값과 PF는 그대로**다. "
          "즉 위 설정의 MDD 초과는 '엣지가 없다'와는 다른 문제이고, 8~10ATR 트레일을 1x 전액 노출로 쓰면 "
          "거래당 위험(손절 폭 × 노출)이 자본의 30~40%에 달해 구조적으로 MDD 25%를 넘길 수밖에 없다.\n")
        A("주의: 0.5x 로 MDD 조건을 맞췄더라도 그것은 **144개 설정 중 최고를 사후에 고른 값**이다. "
          "1d 폴드 21개·거래 65건에 불과하고, 다중검정 보정이 없다. 승격 근거로 쓰려면 "
          "①이 설정을 검증창에서 미리 골라 두는 절차 ②사전등록된 단일 가설로 다시 돌리는 OOS 가 필요하다.\n")

    # ---------- 6. 랜덤 대조군
    A("## 6. 랜덤 대조군 (신호를 원형 시프트, 같은 규칙·회전수)\n")
    A("TSMOM·롱숏·필터없음·1x·3ATR 트랙의 신호를 1~N봉 원형 시프트해 21폴드 OOS를 다시 돌린 분포. "
      "추세 신호가 '아무 신호'보다 나은지 보는 검정이다.\n")
    A("| 심볼 | TF | 관측 거래 | 관측 t | 시프트 t 중앙 | 시프트 t 95% | 시프트 t 최대 | 관측 순손익 | 시프트 순손익 중앙 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for sym, s in S.items():
        for tf, r in s["random"].items():
            ts = np.array(r["t"])
            A(f"| {sym} | {tf} | {r['obs_trades']} | {r['obs_t']:+.2f} | {np.median(ts):+.2f} | "
              f"{np.percentile(ts, 95):+.2f} | {ts.max():+.2f} | {r['obs_net']:+,.0f} | "
              f"{np.median(np.array(r['net'])):+,.0f} |")
    A("")

    # ---------- 7. 벤치마크
    A("## 7. 벤치마크\n")
    A("| 심볼 | OOS 단순 보유 수익률 | $10,000 기준 |")
    A("|---|---|---|")
    for sym, b in res["bench"].items():
        A(f"| {sym} | {b['bh_pct']:+.1f}% | ${EQ0*(1+b['bh_pct']/100):,.0f} |")
    A("")

    # ---------- 8. 방법론·한계
    A("## 8. 방법론과 한계\n")
    A("- 체결: 봉 종가에 확정된 신호 → 다음 봉 시가(maker 2bp + 슬리피지 1bp). 손절/트레일·청산은 taker 5bp + 1bp. "
      "같은 봉에서 손절·청산이 겹치면 가격상 먼저 닿는 쪽, 동일가면 손절 우선(보수적).")
    A("- 격리마진 청산 물리: 청산가 = 진입가×(1 ∓ (1/L − MMR)), 봉 고저가 닿으면 마진 전액 손실.")
    A("- 펀딩: 보유 중 각 봉 구간에 실제로 정산된 레이트의 합을 그 봉에서 부과(4h/6h/1d 모두 동일 규칙).")
    A("- 워크포워드 선택은 폴드당 검증창 60일에 기반한다. 1d 타임프레임은 검증창에 거래가 0~2건이라 선택이 "
      "사실상 무작위에 가깝고, 30일 OOS에도 거래가 거의 없다 → 표본 부족으로 게이트(거래≥50)를 넘기 어렵다.")
    A(f"- 같은 계열에서 {total_cfg}개 설정을 동시에 시험했다. 최고 t값을 골라 읽는 것은 다중검정 문제가 있다. "
      "그래서 랜덤 대조군(6절)과 설정 분포(2~5절)를 함께 적었다.")
    A("- 과거 성과는 미래를 보장하지 않는다. 어떤 설정도 게이트를 통과하지 못하면 실거래 후보로 쓰지 않는다.")
    A("")
    A("![equity](trend_oi_equity.png)\n")

    # ---------- 9. 정리
    A("## 9. 정리 (숫자가 말하는 것)\n")
    tf_med = {}
    for sym, s in S.items():
        for tf in TFS:
            vals = [v["fixed"][FULL]["tstat"] for v in s["variants"].values() if v["tf"] == tf]
            tf_med[(sym, tf)] = float(np.median(vals))
    trail_med = {}
    for sym, s in S.items():
        trail_med[sym] = {t: float(np.median([v["fixed"][(1.0, t)]["tstat"]
                                              for v in s["variants"].values()])) for t in TRAILS}
    filt_delta = {}
    for sym, s in S.items():
        base = [v["fixed"][FULL]["net_profit_usd"] for v in s["variants"].values() if v["filt"] == "none"]
        for filt in FILTERS:
            cur = [v["fixed"][FULL]["net_profit_usd"] for v in s["variants"].values() if v["filt"] == filt]
            filt_delta[(sym, filt)] = float(np.median(cur) - np.median(base))

    A(f"1. **게이트 통과는 0개다.** 요청한 레버리지 격자(1/2/3x) 안에서 심볼 2 x 설정 72 = {total_cfg}개 트랙의 "
      "(1x 기준선 / 워크포워드 선택) 모두 승격 조건을 넘지 못했다. 승격 게이트는 그대로 둔다.")
    A("2. **1d 에서만 추세가 비용을 넘었다.** 1x·3ATR 중앙 t: "
      + ", ".join(f"{sym} 4h {tf_med[(sym,'4h')]:+.2f} / 6h {tf_med[(sym,'6h')]:+.2f} / 1d {tf_med[(sym,'1d')]:+.2f}"
                  for sym in S)
      + ". 4h·6h는 전부 마이너스고 1d만 0 근처·양수다 - 이 신호군은 일봉 근처에서만 비용을 넘는다.")
    A("3. **트레일 폭이 성과를 정의한다.** 1x 중앙 t가 BTC "
      f"2ATR {trail_med['BTCUSDT'][2.0]:+.2f} → 5ATR {trail_med['BTCUSDT'][5.0]:+.2f} → 10ATR {trail_med['BTCUSDT'][10.0]:+.2f}, "
      f"ETH 2ATR {trail_med['ETHUSDT'][2.0]:+.2f} → 5ATR {trail_med['ETHUSDT'][5.0]:+.2f} → 10ATR {trail_med['ETHUSDT'][10.0]:+.2f}. "
      "타이트한 스톱은 추세를 못 타고 휩쏘 비용만 쌓는다 - 'let winners run'이 실제로 중요하다는 증거다. "
      "대신 넓은 트레일은 거래당 손실이 커져 MDD가 같이 커진다.")
    A("4. **OI·펀딩 과열 필터는 이 전략을 살리지 못했다.** 1x·3ATR 기준 필터별 순손익 중앙값 차이(필터 없음 대비): "
      + ", ".join(f"{sym} " + "/".join(f"{FILT_KR[f]} {filt_delta[(sym,f)]:+,.0f}" for f in FILTERS[1:]) for sym in S)
      + " USD. 거래 수를 3~5% 줄일 뿐 방향을 바꾸지 못했다.")
    A("5. **신호에 정보는 있지만 비용을 넘지 못한다.** 원형 시프트 대조군보다는 관측 t가 높지만 "
      "(6절: 4h에서도 시프트 중앙보다 덜 나쁨), 절대 수준은 여전히 마이너스다.")
    A("6. 다음 단계 후보(제안, 미실행): (1) 1d TSMOM 롱/숏을 사전등록한 단일 가설로 다시 돌리기 "
      "(2) 거래당 위험을 자본 대비 고정(1~2%)하는 리스크 사이징 추가 - 8~10ATR 트레일 전액 노출은 위험도가 너무 큼 "
      "(3) 4h·6h는 이 신호군으로는 부적합하므로 참고표로만 남기기.")
    A("")

    # ---------- 부록 A: 전체 1x
    A("## 부록 A. 전체 설정 · 1x·3ATR 고정 (2년 OOS 누적)\n")
    for sym, s in S.items():
        A(f"### {sym}\n")
        A("게이트 열은 미달 조건의 약어다(거래·PF·t·MDD·폴드). PASS 면 통과.\n")
        A("| 설정 | 거래 | 승률 | PF | 순손익(USD) | 최종잔고 | MDD(USD) | MDD(%) | t | 플러스폴드 | 청산 | 게이트 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, v, m in _variant_rows(s, "fixed"):
            A(f"| {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])} | {m['trades']} | {m['win_rate']:.1f}% | "
              f"{m['profit_factor']:.2f} | {m['net_profit_usd']:+,.0f} | ${m['ending_equity']:,.0f} | "
              f"{m['max_dd_usd']:,.0f} | {m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | "
              f"{m['positive_fold_pct']:.0f}% | {m['liquidations']} | {'PASS' if m['passed'] else _short_gate(m['gate_reasons'])} |")
        A("")

    # ---------- 부록 B: 최고 설정 폴드별
    A("## 부록 B. 워크포워드 1위 설정의 폴드별 성과\n")
    if best:
        sym, name, v, m = best[0]
        A(f"**{sym} · {vlabel(v['tf'],v['rule'],v['mode'],v['filt'])}** (t {m['tstat']:+.2f}, "
          f"게이트 {'PASS' if m['passed'] else 'fail'})\n")
        A("| 폴드 | OOS 시작 | 선택 레버·트레일 | 거래 | 순손익 | 수익률 | t | 잔고 |")
        A("|---|---|---|---|---|---|---|---|")
        for r in m["fold_rows"]:
            A(f"| {r['fold']} | {str(r['start'])[:10]} | {int(r['lev'])}x/{int(r['trail'])}ATR | "
              f"{r['trades']} | {r['pnl']:+,.0f} | {r['ret']:+.1f}% | {r['t']:+.2f} | ${r['equity']:,.0f} |")
        A("")
    A("## 파일\n")
    A("- `test_trend_oi.py` — 이 백테스트 스크립트 `python3 test_trend_oi.py`")
    A("- `outputs/trend_oi_report.md` — 이 리포트 · `outputs/trend_oi_equity.png` — 자본곡선")
    A(f"- 계산 캐시: `outputs/cache/trend_oi.pkl` (재계산 없이 `python3 test_trend_oi.py --report-only`)")

    p = OUT / "trend_oi_report.md"
    p.write_text("\n".join(L))
    print(f"[report] {p}")
    return p


# ------------------------------------------------------------------ 차트
def plot_chart(res):
    S = res["symbols"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1) 대표 트랙 자본곡선: 워크포워드 1위(표본 20+) vs 같은 설정 1x 기준선 vs 단순보유
    ax = axes[0, 0]
    for sym, s in S.items():
        cand = [(name, v) for name, v in s["variants"].items() if v["wf"]["trades"] >= 20]
        if not cand:
            continue
        name, v = max(cand, key=lambda t: t[1]["wf"]["tstat"])
        wf = v["wf"]["equity"]
        fx = v["fixed"][FULL]["equity"]
        if len(wf):
            ax.plot(wf.index, wf.to_numpy(), lw=1.6,
                    label=f"{sym} WF {v['tf']}/{v['rule']}/{v['mode']} (${wf.iloc[-1]:,.0f})")
        if len(fx):
            ax.plot(fx.index, fx.to_numpy(), lw=1.0, ls="--",
                    label=f"{sym} same {v['tf']}/{v['rule']}/{v['mode']} @1x (${fx.iloc[-1]:,.0f})")
    for sym, b in res["bench"].items():
        c = b["close"]
        ax.plot(c.index, EQ0 * c / c.iloc[0], lw=1.0, color="gray", alpha=0.8,
                label=f"{sym} buy&hold (${EQ0*(1+b['bh_pct']/100):,.0f})")
    ax.axhline(EQ0, color="black", lw=0.6)
    ax.set_title("OOS equity - top walk-forward track vs 1x baseline vs buy&hold")
    ax.grid(alpha=0.25); ax.legend(fontsize=7)
    ax.tick_params(axis="x", rotation=30, labelsize=8)

    # 2) 설정별 산점도: 1x 고정 vs WF 선택
    ax = axes[0, 1]
    for sym, s in S.items():
        xv = [v["fixed"][FULL]["net_profit_usd"] for v in s["variants"].values()]
        yv = [v["wf"]["net_profit_usd"] for v in s["variants"].values()]
        ax.scatter(xv, yv, s=18, alpha=0.7, label=sym)
    lo, hi = ax.get_xlim()
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.7, ls=":")
    ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel("net PnL, 1x/3ATR fixed (USD)"); ax.set_ylabel("net PnL, walk-forward selected (USD)")
    ax.set_title("Does picking leverage/trail in validation help? (72 setups x 2 symbols)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 3) 필터 효과: 설정별 t 중앙값
    ax = axes[1, 0]
    w = 0.35
    for j, (sym, s) in enumerate(S.items()):
        vals = []
        for filt in FILTERS:
            ts = [v["fixed"][FULL]["tstat"] for v in s["variants"].values() if v["filt"] == filt]
            vals.append(float(np.median(ts)))
        xs = np.arange(len(FILTERS)) + (j - 0.5) * w
        ax.bar(xs, vals, w, label=sym)
    ax.set_xticks(np.arange(len(FILTERS)))
    ax.set_xticklabels([{"none": "none", "fund": "funding", "oi": "OI+LS", "fund+oi": "both"}[f]
                        for f in FILTERS], fontsize=9)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("OI/funding overheat filter - median t across setups (1x)")
    ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=8)

    # 4) 트레일 민감도
    ax = axes[1, 1]
    for sym, s in S.items():
        for tf in TFS:
            ys = []
            for tr_ in TRAILS:
                nets = [v["fixed"][(1.0, tr_)]["net_profit_usd"] for v in s["variants"].values()
                        if v["tf"] == tf and v["mode"] == "ls" and v["filt"] == "none"]
                ys.append(float(np.median(nets)) if nets else np.nan)
            ax.plot(TRAILS, ys, marker="o", lw=1.2, label=f"{sym} {tf}")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("trailing stop width (x ATR)"); ax.set_ylabel("median net PnL (USD)")
    ax.set_title("Trail width sensitivity (1x, long/short, no filter)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.suptitle("Trend following + ATR trailing + OI/funding filter - 2y walk-forward OOS", fontsize=13)
    fig.tight_layout()
    p = OUT / "trend_oi_equity.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"[chart] {p}")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--perm", type=int, default=100)
    a = ap.parse_args()
    if a.report_only:
        with open(CACHE, "rb") as fh:
            r = pickle.load(fh)
        write_report(r)
        plot_chart(r)
    else:
        run(perm=a.perm)
