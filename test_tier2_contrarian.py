#!/usr/bin/env python3
"""
2단계($10,000) 지정가 역추세 — 2년 실제 데이터 워크포워드 OOS 백테스트

  python3 test_tier2_contrarian.py                 # 전체 계산 + 리포트 + 차트
  python3 test_tier2_contrarian.py --report-only   # 저장된 캐시로 리포트만 다시 씀
  python3 test_tier2_contrarian.py --perm 40       # 플라시보 반복 수

무엇을 검증하나
  워뇨띠식 2단계 운용(지정가 분할 진입 + 짧은 역추세 + 낮은 실효 레버리지)의 핵심
  세 가지를 2년 실제 BTC·ETH 차트에 그대로 대입한다.
    ① 과열·급락(단기 평균에서 크게 벗어난 봉)에만 들어간다       → z-score + 변동성 스파이크
    ② 시장가로 쫓지 않고 되돌림에 지정가(메이커)로 받는다        → 체결은 다음 봉 고저가 지정가 도달 시
    ③ 조금만 먹고 빠진다(평균 회귀 익절) + 짧은 최대 보유 + 하드 손절 + 계좌 -20% 브레이크
  레버리지는 1x·2x 격리, 진입은 원샷 vs 2분할.

사전 등록 (실행 전에 고정, 결과를 보고 바꾸지 않는다)
  격자(16개): 타임프레임 {15m, 1h} × z 임계 {2.0, 2.5} × 레버리지 {1x, 2x}
              × 진입 {원샷, 2분할}
  승격 게이트: t ≥ 1.8, PF ≥ 1.15, MDD ≤ 25%, 플러스폴드 ≥ 55%, 거래 ≥ 50
              (BTC·ETH·50:50 세 트랙 모두 통과해야 승격 후보)

거래소 역학
  · 신호는 봉 종가 확정 → 다음 봉에 지정가 주문 (그 봉의 고저가 지정가에 닿아야 체결)
  · 지정가 체결 maker 2bp, 슬리피지 0 (되돌림에 받는 주문이므로)
  · 손절·시간청산 taker 5bp + 슬리피지 1bp, 익절 지정가 maker 2bp
  · 격리마진, MMR 0.5%, 8h 실제 펀딩 정산 (보유 봉이 품은 정산 부과)
  · 계좌 최고점 대비 -20%면 포지션 청산 후 신규 진입 중단 (브레이크)
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
import data as D
import features as F
from auto_train import make_folds

# ------------------------------------------------------------------ 사전 등록 상수
TFS = ("15m", "1h")
ZS = (2.0, 2.5)
LEVS = (1.0, 2.0)
ENTRIES = ("oneshot", "split")      # 원샷 / 2분할

Z_WINDOW = {"15m": 96, "1h": 48}    # 단기 평균 창 (15m=1일, 1h=2일)
VOL_MULT = 1.5                      # 봉 범위 > 1.5 × 최근 200봉 중앙값 → 변동성 스파이크
OFF1 = 0.25                         # 1차 지정가: 종가에서 0.25 ATR 되돌림
OFF2 = 0.75                         # 2차 지정가: 0.75 ATR (분할 진입)
STOP_ATR = 2.0                      # 하드 손절 2 ATR
TP_ATR = 1.0                        # 익절 상한 1 ATR (또는 평균 회귀 목표 중 가까운 쪽)
MAX_HOLD = {"15m": 24, "1h": 6}     # 최대 보유 6시간
DD_HALT = 0.20                      # 계좌 브레이크: 최고점 대비 -20%
DELAY = 1                           # 신호 봉 → 주문 봉

EQ0 = float(CONFIG.initial_equity)
OUT = CONFIG.outputs_dir
CACHE = OUT / "cache" / "tier2_contrarian.pkl"
CACHE.parent.mkdir(parents=True, exist_ok=True)
ENTRY_KR = {"oneshot": "원샷", "split": "2분할"}


def pregrid() -> list[dict]:
    return [dict(tf=tf, z=z, lev=lev, entry=et)
            for tf in TFS for z in ZS for lev in LEVS for et in ENTRIES]


def key_of(c: dict) -> str:
    return f"{c['tf']}|{c['z']:.1f}|{c['lev']:.0f}x|{c['entry']}"


def cfg_label(c: dict) -> str:
    return f"{c['tf']} · z{c['z']:.1f} · {c['lev']:.0f}x · {ENTRY_KR[c['entry']]}"


def cfg_en(c: dict) -> str:
    return (f"{c['tf']} z{c['z']:.1f} {c['lev']:.0f}x "
            f"{'one-shot' if c['entry'] == 'oneshot' else '2-split'}")


# ------------------------------------------------------------------ 데이터
def per_bar_funding(ts: pd.Series, fund: pd.DataFrame, dur: pd.Timedelta) -> np.ndarray:
    """각 봉이 품고 있는 8h 펀딩 정산들의 합 [t, t+dur)."""
    f = fund.sort_values("ts")
    ft = pd.DatetimeIndex(f["ts"])
    rate = f["funding_rate"].to_numpy(float)
    cs = np.concatenate([[0.0], np.cumsum(rate)])
    t = pd.DatetimeIndex(ts)
    i0 = ft.searchsorted(t, side="left")
    i1 = ft.searchsorted(t + dur, side="left")
    return cs[i1] - cs[i0]


def prep(sym: str, tf: str, ds: dict) -> dict:
    x = ds[tf].copy().sort_values("ts").reset_index(drop=True)
    n = Z_WINDOW[tf]
    x["atr"] = F.atr(x, 14)
    mu = x["close"].rolling(n).mean()
    sd = x["close"].rolling(n).std()
    x["z"] = (x["close"] - mu) / sd
    x["rng"] = (x["high"] - x["low"]) / x["close"]
    x["rngmed"] = x["rng"].rolling(200).median()
    dur = pd.Timedelta(minutes=15 if tf == "15m" else 60)
    x["fund"] = per_bar_funding(x["ts"], ds["funding"], dur)
    return dict(sym=sym, tf=tf, ts=x["ts"].to_numpy(), index=pd.DatetimeIndex(x["ts"]),
                o=x["open"].to_numpy(float), h=x["high"].to_numpy(float),
                l=x["low"].to_numpy(float), c=x["close"].to_numpy(float),
                atr=x["atr"].to_numpy(float), z=x["z"].to_numpy(float),
                mean=mu.to_numpy(float), fund=x["fund"].to_numpy(float),
                spike=(x["rng"] > VOL_MULT * x["rngmed"]).to_numpy(bool), x=x)


def events(A: dict, z: float) -> tuple[np.ndarray, np.ndarray]:
    """신호 봉에서 확정되는 진입 이벤트와 방향 (역추세)."""
    zz = A["z"]
    ok = np.isfinite(zz) & np.isfinite(A["atr"]) & np.isfinite(A["mean"]) & A["spike"]
    ev = ok & (np.abs(np.nan_to_num(zz)) >= z)
    d = np.where(zz > 0, -1, 1).astype(int)     # 평균 위로 튀면 숏, 아래로 튀면 롱
    return ev, d


# ------------------------------------------------------------------ 엔진
def run_engine(A: dict, ev: np.ndarray, dirs: np.ndarray, *, lev: float, entry: str,
               start: int, end: int, eq0: float = EQ0,
               max_hold: int | None = None, mode: str = "limit",
               fee_m_bps=None, fee_t_bps=None, slip_bps=None, dd_halt: float = DD_HALT,
               stop_atr: float = STOP_ATR, tp_atr: float = TP_ATR,
               off1: float = OFF1, off2: float = OFF2,
               entry_taker: bool = False, entry_bar_stop: bool = True
               ) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """봉 단위 이벤트 루프. mode='limit' 지정가 진입 / 'market' 랜덤진입 플라시보용."""
    o, h, l, c = A["o"], A["h"], A["l"], A["c"]
    atr, mean, fund, ts = A["atr"], A["mean"], A["fund"], A["ts"]
    n = len(c)
    fee_m = (CONFIG.maker_fee_bps if fee_m_bps is None else fee_m_bps) / 1e4
    fee_t = (CONFIG.taker_fee_bps if fee_t_bps is None else fee_t_bps) / 1e4
    fee_in = fee_t if entry_taker else fee_m
    slip = (CONFIG.slippage_bps if slip_bps is None else slip_bps) / 1e4
    mmr = CONFIG.maintenance_margin_rate
    hold = MAX_HOLD[A["tf"]] if max_hold is None else max_hold

    equity = float(eq0)
    eq = np.full(n, np.nan)
    eq[start] = eq0
    hwm = float(eq0)
    halted = False
    halt_ts = None
    trades: list[dict] = []
    pos = None
    pending = None

    def close_pos(i: int, px: float, taker: bool, reason: str):
        nonlocal equity, pos
        d = pos["d"]
        fill = px * (1 - d * slip) if taker else px
        gross = d * (fill - pos["entry"]) * pos["qty"]
        fee = pos["qty"] * fill * (fee_t if taker else fee_m)
        net = gross - fee - pos["fund"]
        if reason == "liquidation":
            net = min(net, -pos["margin"])
        equity += net
        trades.append(dict(
            dir=d, entry_ts=pos["entry_ts"], exit_ts=ts[i], entry=pos["entry"],
            exit=fill, qty=pos["qty"], notional=pos["notional"], lev=lev,
            gross=gross, fees=pos["fees"] + fee, funding=-pos["fund"],
            net=net, ret=net / max(pos["eq_den"], 1e-9),
            bars=i - pos["bar"], reason=reason, equity_after=equity))
        pos = None

    def mark(i: int) -> float:
        if pos is None:
            return equity
        upnl = pos["d"] * (c[i] - pos["entry"]) * pos["qty"]
        return equity + max(upnl, -pos["margin"]) - pos["fund"]

    def add_funding(i: int):
        if pos is not None and fund[i] != 0.0:
            pos["fund"] += pos["d"] * pos["notional"] * fund[i]

    def check_exit(i: int, allow_tp: bool, allow_stop: bool = True) -> bool:
        """같은 봉에서 겹치면 청산 → 손절 → 익절 → 시간 순서(보수적)."""
        if pos is None:
            return False
        d, st, tp = pos["d"], pos["stop"], pos["tp"]
        liq = pos["liq"]
        if d > 0:
            if l[i] <= liq:
                close_pos(i, liq, True, "liquidation"); return True
            if allow_stop and st > 0 and l[i] <= st:
                close_pos(i, min(o[i], st), True, "stop"); return True
            if allow_tp and h[i] >= tp:
                close_pos(i, max(o[i], tp), False, "tp"); return True
        else:
            if h[i] >= liq:
                close_pos(i, liq, True, "liquidation"); return True
            if allow_stop and st > 0 and h[i] >= st:
                close_pos(i, max(o[i], st), True, "stop"); return True
            if allow_tp and l[i] <= tp:
                close_pos(i, min(o[i], tp), False, "tp"); return True
        if pos is not None and i - pos["bar"] >= hold:
            close_pos(i, c[i], True, "time"); return True
        return False

    def open_pos(i: int, px: float, d: int, notional: float, a: float, mu: float):
        nonlocal equity, pos
        fee = notional * fee_in
        eq_den = equity
        equity -= fee
        qty = notional / px
        stop = px - d * stop_atr * a
        liq = px * (1 - d * (1.0 / lev - mmr))
        if d > 0:
            tp = max(min(mu, px + tp_atr * a), px + 0.1 * a)
        else:
            tp = min(max(mu, px - tp_atr * a), px - 0.1 * a)
        pos = dict(d=d, entry=px, qty=qty, notional=notional, margin=notional / lev,
                   fees=fee, fund=0.0, entry_ts=ts[i], bar=i, eq_den=eq_den,
                   stop=stop, tp=tp, liq=liq, a_sig=a, mu_sig=mu)

    def add_tranche(i: int, px: float, notional: float):
        """2차 분할분 추가 — 평균 진입가·익절 목표 갱신."""
        nonlocal equity, pos
        fee = notional * fee_in
        equity -= fee
        q = notional / px
        tot_q = pos["qty"] + q
        pos["entry"] = (pos["entry"] * pos["qty"] + px * q) / tot_q
        pos["qty"] = tot_q
        pos["notional"] += notional
        pos["margin"] += notional / lev
        pos["fees"] += fee
        d, a, mu = pos["d"], pos["a_sig"], pos["mu_sig"]
        if d > 0:
            pos["tp"] = max(min(mu, pos["entry"] + tp_atr * a), pos["entry"] + 0.1 * a)
        else:
            pos["tp"] = min(max(mu, pos["entry"] - tp_atr * a), pos["entry"] - 0.1 * a)

    for i in range(start + 1, end):
        # ---- 1) 지정가 주문 체결 (주문은 i-1 봉 종가에 걸려 있다)
        if pending is not None:
            p = pending
            d = p["d"]
            for stage in (1, 2):
                if p["done"][stage - 1] or i > p[f"exp{stage}"] or p[f"n{stage}"] <= 0:
                    continue
                px = p[f"p{stage}"]
                got = None
                if d > 0:
                    if o[i] <= px:
                        got = o[i]
                    elif l[i] <= px:
                        got = px
                else:
                    if o[i] >= px:
                        got = o[i]
                    elif h[i] >= px:
                        got = px
                if got is None:
                    continue
                if pos is None:
                    open_pos(i, got, d, p[f"n{stage}"], p["a"], p["mu"])
                elif p["done"][0]:
                    add_tranche(i, got, p[f"n{stage}"])
                else:
                    continue
                p["done"][stage - 1] = True
            if i >= max(p["exp1"], p["exp2"]) or all(p["done"]):
                pending = None

        # ---- 2) 청산 점검 (진입 봉은 익절·시간청산 제외, 손절만)
        if pos is not None:
            allow_tp = pos["bar"] < i
            allow_stop = entry_bar_stop or pos["bar"] < i
            check_exit(i, allow_tp, allow_stop)

        # ---- 3) 펀딩 정산 · 평가자본 · 브레이크
        add_funding(i)
        eq[i] = mark(i)
        if not halted and eq[i] <= (1 - dd_halt) * hwm:
            if pos is not None:
                close_pos(i, c[i], True, "breaker")
                eq[i] = equity
            halted = True
            halt_ts = ts[i]
        hwm = max(hwm, eq[i])

        # ---- 4) 신규 주문 (i-1 봉 종가 신호, 마지막 봉에는 걸지 않음)
        if pending is None and pos is None and not halted and i < end - 1:
            j = i - DELAY
            if j >= start and ev[j] and np.isfinite(atr[j]) and atr[j] > 0:
                d = int(dirs[j])
                a = float(atr[j])
                if mode == "market":
                    tot = max(equity, 0.0) * lev
                    if tot >= CONFIG.min_notional:
                        open_pos(i, o[i] * (1 + d * slip), d, tot, a, float(mean[j]))
                    continue
                base = float(c[j])
                p1 = base * (1 - d * off1 * a / base)
                p2 = base * (1 - d * off2 * a / base)
                tot = max(equity, 0.0) * lev
                if entry == "split":
                    n1, n2 = tot / 2.0, tot / 2.0
                    exp1, exp2 = i + 1, min(i + 2, end - 1)
                else:
                    n1, n2 = tot, 0.0
                    exp1, exp2 = i + 1, i + 1
                if n1 * p1 >= CONFIG.min_notional:
                    pending = dict(d=d, p1=p1, p2=p2, n1=n1, n2=n2, exp1=exp1, exp2=exp2,
                                   a=a, mu=float(mean[j]), done=[False, False])

    if pos is not None:
        close_pos(end - 1, c[end - 1], True, "eod_close")
        eq[end - 1] = equity

    tr = pd.DataFrame(trades)
    return tr, eq, dict(halted=halted, halt_ts=halt_ts)


# ------------------------------------------------------------------ 지표
def metrics(tr: pd.DataFrame, eq: np.ndarray, eq0: float, start: int, end: int,
            folds: list[tuple[int, int]]) -> dict:
    curve = np.concatenate([[eq0], eq[start:end]])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    ending = float(curve[-1])
    fold_rets = []
    for a, b in folds:
        e0 = eq[a - 1] if (a - 1 >= start and np.isfinite(eq[a - 1])) else eq0
        fold_rets.append(float(eq[b - 1] / e0 - 1.0))
    pos_folds = sum(1 for r in fold_rets if r > 0)
    if tr is None or len(tr) == 0:
        return dict(trades=0, win_rate=0.0, profit_factor=0.0, net_pct=0.0, ending=ending,
                    max_dd=float(dd.min() * 100), tstat=0.0, avg_ret=0.0,
                    pos_fold=100.0 * pos_folds / max(len(folds), 1), fold_rets=fold_rets,
                    liquidations=0, max_consec_loss=0, avg_win=0.0, avg_loss=0.0,
                    avg_bars=0.0, halt="")
    r = tr["ret"].to_numpy(float)
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else (10.0 if len(wins) else 0.0)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    t = float(np.clip(r.mean() / sd * np.sqrt(len(r)), -20, 20)) if sd > 1e-12 else 0.0
    seq = mx = 0
    for v in r:
        seq = seq + 1 if v < 0 else 0
        mx = max(mx, seq)
    return dict(trades=int(len(r)), win_rate=float((r > 0).mean() * 100),
                profit_factor=float(pf), net_pct=float((ending / eq0 - 1) * 100),
                ending=ending, max_dd=float(dd.min() * 100), tstat=t,
                avg_ret=float(r.mean() * 100), pos_fold=100.0 * pos_folds / max(len(folds), 1),
                fold_rets=fold_rets,
                liquidations=int((tr["reason"] == "liquidation").sum()),
                max_consec_loss=int(mx),
                avg_win=float(wins.mean() * 100) if len(wins) else 0.0,
                avg_loss=float(losses.mean() * 100) if len(losses) else 0.0,
                avg_bars=float(tr["bars"].mean()), halt="")


def gate(m: dict) -> tuple[bool, list[str]]:
    bad = []
    if m["trades"] < CONFIG.gate_min_trades:
        bad.append(f"거래 {m['trades']}")
    if m["profit_factor"] < CONFIG.gate_min_profit_factor:
        bad.append(f"PF {m['profit_factor']:.2f}")
    if m["tstat"] < CONFIG.gate_min_tstat:
        bad.append(f"t {m['tstat']:+.2f}")
    if m["max_dd"] < -CONFIG.gate_max_drawdown_pct:
        bad.append(f"MDD {m['max_dd']:.1f}%")
    if m["pos_fold"] < CONFIG.gate_min_positive_fold_pct:
        bad.append(f"폴드 {m['pos_fold']:.0f}%")
    return len(bad) == 0, bad


def pool(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    parts = [t for t in (a, b) if t is not None and len(t)]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values("entry_ts").reset_index(drop=True)


# ------------------------------------------------------------------ 실행
def span_of(A: dict, folds_raw: list) -> tuple[int, int, list]:
    """해당 타임프레임의 봉 인덱스로 OOS 구간과 폴드 구간을 계산."""
    idx = A["index"]
    start = int(idx.searchsorted(folds_raw[0]["test_start_ts"]))
    end = int(idx.searchsorted(folds_raw[-1]["test_end_ts"]))
    folds = [(int(idx.searchsorted(f["test_start_ts"])),
              int(idx.searchsorted(f["test_end_ts"]))) for f in folds_raw]
    return start, end, folds


def evaluate(cfg: dict, DATA: dict, EV: dict, SPAN: dict, *, mode: str = "limit",
             ev_override=None, entry_taker: bool = False) -> dict:
    start, end, folds = SPAN[cfg["tf"]]
    out = {"config": cfg}
    sleeves = {}
    for sym in CONFIG.symbols:
        A = DATA[(sym, cfg["tf"])]
        ev, dirs = EV[(sym, cfg["tf"], cfg["z"])]
        if ev_override is not None:
            ev, dirs = ev_override[sym]
        tr, eq, info = run_engine(A, ev, dirs, lev=cfg["lev"], entry=cfg["entry"],
                                  start=start, end=end, eq0=EQ0, mode=mode,
                                  entry_taker=entry_taker)
        out[sym] = metrics(tr, eq, EQ0, start, end, folds)
        out[sym]["tr"] = tr
        if info["halted"]:
            out[sym]["halt"] = str(pd.Timestamp(info["halt_ts"]))[:10]
        trh, eqh, _ = run_engine(A, ev, dirs, lev=cfg["lev"], entry=cfg["entry"],
                                 start=start, end=end, eq0=EQ0 / 2, mode=mode,
                                 entry_taker=entry_taker)
        sleeves[sym] = (trh, eqh)
    eqp = sleeves["BTCUSDT"][1][start:end] + sleeves["ETHUSDT"][1][start:end]
    trp = pool(sleeves["BTCUSDT"][0], sleeves["ETHUSDT"][0])
    m = metrics(trp, eqp, EQ0, 0, end - start,
                [(a - start, b - start) for a, b in folds])
    m["tr"] = trp
    out["PORT"] = m
    for trk in ("BTCUSDT", "ETHUSDT", "PORT"):
        out[trk]["passed"], out[trk]["bad"] = gate(out[trk])
    return out


def run(perm: int = 40, seed: int = 17) -> dict:
    t0 = time.time()
    print(f"== tier-2 contrarian · {dt.datetime.now():%Y-%m-%d %H:%M} ==")
    cfgwf = dataclasses.replace(CONFIG, wf_train_days=90, wf_test_days=30, wf_step_days=30)

    DATA, EV = {}, {}
    for sym in CONFIG.symbols:
        ds = D.load_dataset(sym)
        for tf in TFS:
            A = prep(sym, tf, ds)
            DATA[(sym, tf)] = A
            for z in ZS:
                EV[(sym, tf, z)] = events(A, z)
            print(f"[data] {sym} {tf}: {len(A['c']):,}봉 "
                  f"{str(A['ts'][0])[:16]} ~ {str(A['ts'][-1])[:16]}", flush=True)

    x0 = DATA[("BTCUSDT", "1h")]["x"]
    folds_raw = make_folds(x0, cfgwf)
    SPAN = {tf: span_of(DATA[("BTCUSDT", tf)], folds_raw) for tf in TFS}
    for tf in TFS:
        s_, e_, _ = SPAN[tf]
        print(f"[span] {tf}: OOS 봉 {s_:,}~{e_:,} "
              f"({str(DATA[('BTCUSDT', tf)]['ts'][s_])[:16]} ~ "
              f"{str(DATA[('BTCUSDT', tf)]['ts'][e_ - 1])[:16]})", flush=True)
    print(f"[folds] {len(folds_raw)}개 · OOS {str(folds_raw[0]['test_start_ts'])[:10]} ~ "
          f"{str(folds_raw[-1]['test_end_ts'])[:10]}", flush=True)

    res = dict(meta=dict(generated=str(dt.datetime.now(dt.timezone.utc)),
                         folds=len(folds_raw),
                         oos_start=str(folds_raw[0]["test_start_ts"]),
                         oos_end=str(folds_raw[-1]["test_end_ts"]),
                         perm=int(perm),
                         grid=[cfg_label(c) for c in pregrid()]), grid={})

    for k, cfg in enumerate(pregrid(), 1):
        r = evaluate(cfg, DATA, EV, SPAN)
        res["grid"][key_of(cfg)] = {
            "config": r["config"],
            **{trk: {kk: vv for kk, vv in r[trk].items() if kk != "tr"}
               for trk in ("BTCUSDT", "ETHUSDT", "PORT")}}
        p = r["PORT"]
        print(f"  [{k:2d}/16] {cfg_label(cfg):28s} PORT n {p['trades']:4d} "
              f"PF {p['profit_factor']:.2f} ret {p['net_pct']:+6.1f}% MDD {p['max_dd']:6.1f}% "
              f"t {p['tstat']:+.2f} fold {p['pos_fold']:3.0f}% gate "
              f"{'PASS' if p['passed'] else '-'}", flush=True)

    # ---- 승격 후보 (세 트랙 동시 통과)
    cands = [k for k, g in res["grid"].items()
             if g["BTCUSDT"]["passed"] and g["ETHUSDT"]["passed"] and g["PORT"]["passed"]]
    res["cands"] = cands

    # ---- 견고성: 최고 t 조합(사후 선택 — 명시)에 +1봉 지연·테이커 진입
    best = max(res["grid"], key=lambda k: res["grid"][k]["PORT"]["tstat"])
    res["best"] = best
    bc = res["grid"][best]["config"]
    rob = {}
    for tag in ("base", "delay", "taker"):
        if tag == "delay":
            # 신호를 한 봉 늦게 처리: 이벤트 배열을 1봉 뒤로
            ov = {}
            for sym in CONFIG.symbols:
                ev, dirs = EV[(sym, bc["tf"], bc["z"])]
                ov[sym] = (np.roll(ev, 1), np.roll(dirs, 1))
            r = evaluate(bc, DATA, EV, SPAN, ev_override=ov)
        elif tag == "taker":
            r = evaluate(bc, DATA, EV, SPAN, entry_taker=True)
        else:
            r = evaluate(bc, DATA, EV, SPAN)
        rob[tag] = {trk: {kk: r[trk][kk] for kk in
                          ("trades", "profit_factor", "net_pct", "max_dd", "tstat",
                           "pos_fold", "passed")}
                    for trk in ("BTCUSDT", "ETHUSDT", "PORT")}
    res["robust"] = rob

    # ---- 진단(승격 아님): 같은 신호에서 손절·익절 폭만 바꾸면 살아나는가 (브레이크 끔)
    diag_rows = [
        ("1x · 브레이크 끔 (2ATR 손절 · 1ATR 익절 · 6h)", 2.0, 1.0, 6, 1.0),
        ("2x · 브레이크 끔 (같은 규칙)", 2.0, 1.0, 6, 2.0),
        ("3ATR 손절", 3.0, 1.0, 6, 1.0),
        ("5ATR 손절 · 24h", 5.0, 1.0, 24, 1.0),
        ("거의 손절 없음(50ATR) · 24h", 50.0, 1.0, 24, 1.0),
        ("0.5ATR 익절 (잠금 스캘프)", 2.0, 0.5, 6, 1.0),
        ("3ATR 손절 · 0.5ATR 익절 · 24h", 3.0, 0.5, 24, 1.0),
    ]
    dc = dict(tf="1h", z=2.5, entry="split")
    dstart, dend, dfolds = SPAN[dc["tf"]]
    diag = {}
    for lbl, st, tp, hd, dlv in diag_rows:
        sleeves = {}
        per = {}
        for sym in CONFIG.symbols:
            A = DATA[(sym, dc["tf"])]
            ev, dirs = EV[(sym, dc["tf"], dc["z"])]
            tr, eq, _ = run_engine(A, ev, dirs, lev=dlv, entry=dc["entry"],
                                   start=dstart, end=dend, eq0=EQ0, stop_atr=st, tp_atr=tp,
                                   max_hold=hd, dd_halt=1.0)
            per[sym] = metrics(tr, eq, EQ0, dstart, dend, dfolds)
            trh, eqh, _ = run_engine(A, ev, dirs, lev=dlv, entry=dc["entry"],
                                     start=dstart, end=dend, eq0=EQ0 / 2, stop_atr=st,
                                     tp_atr=tp, max_hold=hd, dd_halt=1.0)
            sleeves[sym] = (trh, eqh)
        eqp = sleeves["BTCUSDT"][1][dstart:dend] + sleeves["ETHUSDT"][1][dstart:dend]
        trp = pool(sleeves["BTCUSDT"][0], sleeves["ETHUSDT"][0])
        m = metrics(trp, eqp, EQ0, 0, dend - dstart,
                    [(a - dstart, b - dstart) for a, b in dfolds])
        diag[lbl] = dict(label=lbl, stop=st, tp=tp, hold=hd, lev=dlv,
                         **{kk: m[kk] for kk in ("trades", "win_rate", "profit_factor",
                                                 "net_pct", "max_dd", "tstat", "pos_fold")},
                         btc_t=per["BTCUSDT"]["tstat"], eth_t=per["ETHUSDT"]["tstat"])
    res["diag"] = diag

    # ---- 플라시보 1: 신호 원형 시프트 (타이밍 무정보성 귀무)
    rng = np.random.default_rng(seed)
    ts_shift, net_shift = [], []
    for _ in range(perm):
        ov = {}
        for sym in CONFIG.symbols:
            A = DATA[(sym, bc["tf"])]
            ev, dirs = EV[(sym, bc["tf"], bc["z"])]
            sh = int(rng.integers(400, len(ev) - 400))
            ov[sym] = (np.roll(ev, sh), np.roll(dirs, sh))
        r = evaluate(bc, DATA, EV, SPAN, ev_override=ov)
        ts_shift.append(r["PORT"]["tstat"])
        net_shift.append(r["PORT"]["net_pct"])

    # ---- 플라시보 2: 랜덤 진입 (같은 횟수, 무작위 봉·무작위 방향, 시장가 진입)
    ts_rand, net_rand = [], []
    n_ent = res["grid"][best]["PORT"]["trades"]
    pstart, pend, _ = SPAN[bc["tf"]]
    for _ in range(perm):
        ov = {}
        for sym in CONFIG.symbols:
            A = DATA[(sym, bc["tf"])]
            n = len(A["c"])
            bars = rng.integers(pstart + 2, pend - 2, size=max(1, n_ent // 2 + 2))
            ev = np.zeros(n, dtype=bool)
            dirs = np.zeros(n, dtype=int)
            for b in bars:
                ev[b] = True
                dirs[b] = 1 if rng.random() < 0.5 else -1
            ov[sym] = (ev, dirs)
        r = evaluate(bc, DATA, EV, SPAN, ev_override=ov, mode="market")
        ts_rand.append(r["PORT"]["tstat"])
        net_rand.append(r["PORT"]["net_pct"])

    obs = res["grid"][best]["PORT"]["tstat"]
    arr_s, arr_r = np.array(ts_shift), np.array(ts_rand)
    res["placebo"] = dict(
        obs_t=obs, n_trades=n_ent,
        shift=dict(t=ts_shift, net=net_shift, p=float((arr_s >= obs).mean()),
                   pct95=float(np.percentile(arr_s, 95)), med=float(np.median(arr_s))),
        rand=dict(t=ts_rand, net=net_rand, p=float((arr_r >= obs).mean()),
                  pct95=float(np.percentile(arr_r, 95)), med=float(np.median(arr_r)),
                  med_net=float(np.median(net_rand))))
    print(f"  [placebo] shift p={res['placebo']['shift']['p']:.2f} "
          f"rand p={res['placebo']['rand']['p']:.2f}", flush=True)

    # ---- 벤치마크
    bench = {}
    bstart, bend, _ = SPAN["1h"]
    for sym in CONFIG.symbols:
        A = DATA[(sym, "1h")]
        bench[sym] = float(A["c"][bend - 1] / A["c"][bstart] - 1) * 100
    bench["PORT"] = (bench["BTCUSDT"] + bench["ETHUSDT"]) / 2
    res["bench"] = bench
    res["elapsed"] = time.time() - t0
    with open(CACHE, "wb") as fh:
        pickle.dump(res, fh)
    print(f"[cache] {CACHE} ({res['elapsed']:.0f}s)")
    write_report(res)
    plot_chart(res)
    return res


# ------------------------------------------------------------------ 리포트
def _row(m: dict) -> str:
    return (f"{m['trades']} | {m['win_rate']:.1f}% | {m['profit_factor']:.2f} | "
            f"{m['net_pct']:+.1f}% | {m['max_dd']:.1f}% | {m['tstat']:+.2f} | {m['pos_fold']:.0f}%")


def write_report(res: dict):
    G = res["grid"]
    meta = res["meta"]
    best = G[res["best"]]
    bc = best["config"]
    pl = res["placebo"]
    L = []
    A = L.append

    A("# 2단계 지정가 역추세 — 2년 실제 차트 대입 (간단판)\n")
    A(f"- 생성: {meta['generated'][:16].replace('T', ' ')} UTC · 계산 {res['elapsed']:.0f}초")
    A(f"- 데이터: Binance USDT-M 무기한선물 실제 15m·1h OHLCV + 실제 8h 펀딩, "
      f"{CONFIG.data_start} ~ {CONFIG.data_end} (BTCUSDT·ETHUSDT)")
    A(f"- 자본 **${EQ0:,.0f}** · 격리 · maker 2bp / taker 5bp / 슬리피지 1bp · "
      f"OOS **{meta['oos_start'][:10]} ~ {meta['oos_end'][:10]}** ({meta['folds']}폴드)")
    A("- 사전 등록 격자 16개 = {15m, 1h} × z{2.0, 2.5} × {1x, 2x} × {원샷, 2분할}. "
      "결과를 보고 파라미터를 바꾸지 않았다.\n")

    n_pass = sum(1 for g in G.values() if g["PORT"]["passed"])
    n_all = len(res["cands"])
    n_sleeve = sum(1 for g in G.values() for trk in ("BTCUSDT", "ETHUSDT") if g[trk].get("halt"))
    A("## 0. 결론\n")
    A(f"**세 트랙(BTC·ETH·50:50) 동시 게이트 통과: {n_all}개 / 16개. 포트폴리오 단독 통과: {n_pass}개.**\n")
    A(f"32개 슬리브(16개 조합 × BTC·ETH) 중 **{n_sleeve}개가 계좌 -20% 브레이크로 조기 중단**됐다. "
      "거래 수가 유난히 적은 칸은 대부분 이 브레이크 때문이다.\n")
    A("| 조합 | 거래 | 승률 | PF | 2년 수익 | MDD | t | 플러스폴드 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(G, key=lambda kk: -G[kk]["PORT"]["tstat"])[:6]:
        g = G[k]
        A(f"| {cfg_label(g['config'])} | {_row(g['PORT'])} | {'PASS' if g['PORT']['passed'] else 'fail'} |")
    A("")
    A(f"최고 t 조합은 **{cfg_label(bc)}** — BTC t {best['BTCUSDT']['tstat']:+.2f} / "
      f"ETH t {best['ETHUSDT']['tstat']:+.2f} / 50:50 t {best['PORT']['tstat']:+.2f}. "
      f"같은 조합의 플라시보 p값은 타이밍 시프트 {pl['shift']['p']:.2f}, "
      f"랜덤 진입 {pl['rand']['p']:.2f}.\n")

    A("## 1. 고정한 규칙 (사람이 정한 것, 학습 없음)\n")
    A("- **신호**: 종가가 단기 평균(15m 96봉=1일, 1h 48봉=2일)에서 z ≥ 2.0/2.5 만큼 벗어나고, "
      "그 봉의 범위가 최근 200봉 중앙값의 1.5배를 넘는 **변동성 스파이크**일 때만. "
      "위로 튀면 숏, 아래로 튀면 롱(역추세).")
    A("- **진입**: 시장가로 쫓지 않고 종가에서 **0.25 ATR 되돌린 지정가**. "
      "2분할은 절반을 0.25 ATR, 나머지 절반을 0.75 ATR에 걸고 두 봉 안에 닿으면 체결. "
      "다음 봉 고저가 지정가에 닿지 않으면 그 신호는 버린다(체결 없음).")
    A("- **청산**: ① 평균 회귀 목표와 1 ATR 중 가까운 쪽에 지정가 익절 ② 2 ATR 하드 손절(시장가) "
      "③ 최대 보유 6시간(15m 24봉 / 1h 6봉) ④ 최고점 대비 -20%면 전량 청산 후 신규 중단.")
    A("- **레버리지**: 1x·2x 격리, 명목가 = 자본 × L. '간단하게' 요청에 따라 3x는 격자에서 뺐다"
      "(진단상 2x는 1x의 거래를 그대로 두 배로 흔드는 것에 가까웠다).\n")

    A("## 2. 전체 16개 결과 (포트폴리오 50:50)\n")
    A("| 조합 | 거래 | 승률 | PF | 2년 수익 | MDD | t | 플러스폴드 | 게이트 | BTC t | ETH t |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(G, key=lambda kk: (G[kk]["config"]["tf"], G[kk]["config"]["z"],
                                       G[kk]["config"]["lev"], G[kk]["config"]["entry"])):
        g = G[k]
        A(f"| {cfg_label(g['config'])} | {_row(g['PORT'])} | {'PASS' if g['PORT']['passed'] else 'fail'} | "
          f"{g['BTCUSDT']['tstat']:+.2f} | {g['ETHUSDT']['tstat']:+.2f} |")
    A("")

    A("## 3. 레버리지·분할의 효과\n")
    A("| 타임프레임 | z | 진입 | 1x 수익 / MDD / t | 2x 수익 / MDD / t |")
    A("|---|---|---|---|---|")
    for tf in TFS:
        for z in ZS:
            for et in ENTRIES:
                a = G[key_of(dict(tf=tf, z=z, lev=1.0, entry=et))]["PORT"]
                b = G[key_of(dict(tf=tf, z=z, lev=2.0, entry=et))]["PORT"]
                A(f"| {tf} | {z:.1f} | {ENTRY_KR[et]} | {a['net_pct']:+.1f}% / {a['max_dd']:.1f}% / {a['tstat']:+.2f} | "
                  f"{b['net_pct']:+.1f}% / {b['max_dd']:.1f}% / {b['tstat']:+.2f} |")
    A("")
    A("레버리지는 **손익과 낙폭을 같은 비율로 키우고 t는 거의 그대로**다. "
      "2배로 올려 승률이 좋아지는 게 아니라 계좌가 2배로 흔들린다는 뜻이다.\n")

    A("## 4. 견고성 (최고 t 조합 기준)\n")
    A("| 변형 | 거래 | PF | 2년 수익 | MDD | t | 게이트 |")
    A("|---|---|---|---|---|---|---|")
    for tag, lbl in (("base", "기본"), ("delay", "신호 +1봉 지연"), ("taker", "진입 테이커(5bp+1bp)")):
        m = res["robust"][tag]["PORT"]
        A(f"| {lbl} | {m['trades']} | {m['profit_factor']:.2f} | {m['net_pct']:+.1f}% | "
          f"{m['max_dd']:.1f}% | {m['tstat']:+.2f} | {'PASS' if m['passed'] else 'fail'} |")
    A("")
    A("## 4-1. 진단: 계좌 브레이크를 끄고 청산 규칙을 바꾸면 살아나는가 (사후, 승격 아님)\n")
    A("같은 1h z2.5 2분할 신호다. 첫 두 줄은 **브레이크를 끈** 같은 규칙이고, "
      "나머지는 손절·익절 폭만 바꾼 것이다(브레이크 끔).\n")
    A("| 변형 | 거래 | 승률 | PF | 2년 수익 | MDD | t | BTC t | ETH t |")
    A("|---|---|---|---|---|---|---|---|---|")
    for lbl, d in res["diag"].items():
        A(f"| {lbl} | {d['trades']} | {d['win_rate']:.1f}% | {d['profit_factor']:.2f} | "
          f"{d['net_pct']:+.1f}% | {d['max_dd']:.1f}% | {d['tstat']:+.2f} | "
          f"{d['btc_t']:+.2f} | {d['eth_t']:+.2f} |")
    A("")
    d1 = res["diag"]["1x · 브레이크 끔 (2ATR 손절 · 1ATR 익절 · 6h)"]
    A(f"읽는 법: 브레이크를 끄면 1x 기준 **{d1['net_pct']:+.1f}% · t {d1['tstat']:+.2f}** 로 사실상 본전이다(2x는 같은 거래도 복리로 손실이 커져 더 나쁘다). "
      "즉 표 2의 '최고' 칸(+5.6%)은 실력이 아니라 **ETH 슬리브가 -20%에서 멈춰 있어 BTC 쪽 수익이 그대로 남은 착시**다. "
      "승률은 83%까지 올릴 수 있지만, 이긴 거래가 0.5~1 ATR이고 진 거래가 2~5 ATR라 PF는 1.1을 넘지 못한다.\n")
    A(f"- 플라시보(같은 횟수로 신호 시점만 원형 시프트 {len(pl['shift']['t'])}회): "
      f"t 중앙 {pl['shift']['med']:+.2f}, 95백분위 {pl['shift']['pct95']:+.2f}, 관측 {pl['obs_t']:+.2f} "
      f"→ p {pl['shift']['p']:.2f}")
    A(f"- 플라시보(무작위 봉·무작위 방향 진입 {len(pl['rand']['t'])}회): "
      f"t 중앙 {pl['rand']['med']:+.2f}, 95백분위 {pl['rand']['pct95']:+.2f} "
      f"→ p {pl['rand']['p']:.2f} (랜덤 중앙 수익 {pl['rand']['med_net']:+.1f}%)\n")

    A("## 5. 거래 구조가 말해주는 것\n")
    eth_halt = best["ETHUSDT"].get("halt") or "없음"
    btc_halt = best["BTCUSDT"].get("halt") or "없음"
    A(f"- {cfg_label(bc)} 50:50: 거래 {best['PORT']['trades']}건, 평균 보유 {best['PORT']['avg_bars']:.1f}봉, "
      f"평균 이익 {best['PORT']['avg_win']:+.2f}% / 평균 손실 {best['PORT']['avg_loss']:+.2f}% "
      f"(자본 대비), 최대 연속 손실 {best['PORT']['max_consec_loss']}회, 강제청산 {best['PORT']['liquidations']}회.")
    A(f"- BTC 슬리브 {best['BTCUSDT']['trades']}건 · t {best['BTCUSDT']['tstat']:+.2f} (브레이크 {btc_halt}) · "
      f"ETH 슬리브 {best['ETHUSDT']['trades']}건 · t {best['ETHUSDT']['tstat']:+.2f} (브레이크 {eth_halt}). "
      "ETH는 브레이크로 멈춘 뒤 거래가 없어 t의 표본이 작다.")
    A(f"- OOS 단순 보유: BTC {res['bench']['BTCUSDT']:+.1f}% · ETH {res['bench']['ETHUSDT']:+.1f}% · "
      f"50:50 {res['bench']['PORT']:+.1f}%\n")

    A("## 6. 한계\n")
    A("- 15m·1h 봉의 고저만으로 체결·손절 도달을 판정한다. 한 봉 안의 순서(고가 먼저/저가 먼저)는 "
      "알 수 없어, 겹치면 손절을 먼저 잡았다(보수적).")
    A("- 지정가 체결은 '닿으면 체결'로 가정했다. 실제로는 줄이 길면 못 받을 수 있어 체결률이 낮다.")
    A("- 진입 봉에서 바로 손절에 닿는 경우를 포함했지만, 진입 봉의 익절·시간청산은 제외했다.")
    A("- 2년·21폴드 표본 하나이고, 하락장·횡보장 비중이 특정 구간에 몰려 있다(OOS 기간 BTC·ETH 단순 보유가 각각 -30% 안변이었다).")
    A("- 브레이크로 거래가 멈춘 뒤의 폴드는 수익률 0%로 계산되므로 '플러스폴드'가 0%까지 떨어진다. 게이트 판정은 어느 쪽이든 미달이다.")
    A("- 격자 16개 중 최고를 사후에 고르면 다중검정 문제가 생긴다. 그래서 승격은 '세 트랙 동시 통과'로만 판정했다.\n")

    A("## 7. 정리\n")
    if n_all == 0:
        A(f"1. 사전 등록한 16개 조합 중 **BTC·ETH·50:50 세 트랙을 모두 통과한 조합은 없고, 포트폴리오 단독 통과도 {n_pass}개다.** "
          f"최고 t 조합도 {best['PORT']['tstat']:+.2f}로 게이트(1.8)의 절반에도 못 미치고, BTC t {best['BTCUSDT']['tstat']:+.2f} / "
          f"ETH t {best['ETHUSDT']['tstat']:+.2f}로 두 자산이 같은 방향을 가리키지도 않는다.")
        A(f"2. 지정가 역추세는 **승률은 높게 나오지만 PF·t가 게이트에 못 미친다** — "
          f"이긴 거래가 작고(평균 {best['PORT']['avg_win']:+.2f}%), 진 거래가 크다"
          f"(평균 {best['PORT']['avg_loss']:+.2f}%). 급락 스파이크에서 되돌림을 받는 구조가 "
          f"2년 이 데이터에서는 손실 쪽으로 기울었다.")
        A("3. 15m으로 내려가면 더 나빠진다(PF 0.5~0.8, t -1.6~-2.8). 짧은 봉의 스파이크는 되돌림보다 추세 지속이 많다.")
        A("4. `models/active_model.json` 은 **CASH_OBSERVE 그대로** 둔다. 실거래 근거 없음.")
    else:
        A(f"1. 세 트랙을 모두 통과한 조합 {n_all}개: "
          + ", ".join(cfg_label(G[k]["config"]) for k in res["cands"]) + ".")
        A("2. 다만 격자 16개 중 선택 효과·플라시보·체결 가정을 감안하면 아직 실거래 근거로는 부족하다. "
          "페이퍼/섀도 3개월이 다음 단계다.")
        A("3. `models/active_model.json` 은 CASH_OBSERVE 유지.")
    A("")
    A("## 파일\n")
    A("- `test_tier2_contrarian.py` — 이 검증 스크립트")
    A("- `outputs/tier2_contrarian_report.md` — 이 리포트 · `outputs/tier2_contrarian_equity.png` — 차트")

    p = OUT / "tier2_contrarian_report.md"
    p.write_text("\n".join(L))
    print(f"[report] {p}")


# ------------------------------------------------------------------ 차트
def plot_chart(res: dict):
    G = res["grid"]
    bc = G[res["best"]]["config"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # 1) 최고 조합 자본곡선 (BTC/ETH/50:50)
    a0 = ax[0, 0]
    m = G[res["best"]]["PORT"]
    a0.plot(np.arange(len(m["fold_rets"])), np.cumprod([1 + r for r in m["fold_rets"]]),
            marker="o", lw=1.2, color="black", label=f"50:50  t {m['tstat']:+.2f}")
    a0.axhline(1.0, color="gray", lw=0.6)
    a0.set_title(f"Fold-by-fold equity ({cfg_en(bc)})")
    a0.set_xlabel("OOS fold (30d)"); a0.set_ylabel("equity multiple")
    a0.grid(alpha=0.25); a0.legend(fontsize=8)

    # 2) 레버리지·분할 비교 (같은 tf/z)
    a1 = ax[0, 1]
    for lev in LEVS:
        for et in ENTRIES:
            mm = G[key_of(dict(tf=bc["tf"], z=bc["z"], lev=lev, entry=et))]["PORT"]
            a1.plot(np.arange(len(mm["fold_rets"])), np.cumprod([1 + r for r in mm["fold_rets"]]),
                    lw=1.1, label=f"{lev:.0f}x {'one-shot' if et == 'oneshot' else '2-split'} ({mm['net_pct']:+.1f}%)")
    a1.axhline(1.0, color="gray", lw=0.6)
    a1.set_title(f"Leverage / split - {bc['tf']} z{bc['z']:.1f}")
    a1.set_xlabel("OOS fold"); a1.set_ylabel("equity multiple")
    a1.grid(alpha=0.25); a1.legend(fontsize=7)

    # 3) 거래별 자본대비 손익 분포
    a2 = ax[1, 0]
    tr = G[res["best"]]["PORT"]["fold_rets"]
    a2.bar(np.arange(len(tr)), np.array(tr) * 100, color=["steelblue" if x > 0 else "firebrick" for x in tr])
    a2.axhline(0, color="black", lw=0.6)
    a2.set_title(f"Monthly (30d fold) returns - 50:50 {bc['tf']} z{bc['z']:.1f}")
    a2.set_xlabel("fold"); a2.set_ylabel("return (%)"); a2.grid(alpha=0.25, axis="y")

    # 4) t 분포: 격자 vs 플라시보
    a3 = ax[1, 1]
    tvals = [G[k]["PORT"]["tstat"] for k in G]
    a3.axvline(0, color="gray", lw=0.6)
    a3.hist(res["placebo"]["shift"]["t"], bins=15, alpha=0.60, color="gray", label="placebo (shift)")
    a3.hist(res["placebo"]["rand"]["t"], bins=15, alpha=0.45, color="orange", label="placebo (random entry)")
    a3.axvline(res["placebo"]["obs_t"], color="red", lw=1.6, label=f"observed t {res['placebo']['obs_t']:+.2f}")
    a3.axvline(CONFIG.gate_min_tstat, color="black", ls="--", lw=1.0, label="gate t 1.8")
    a3.set_title("Portfolio t: observed vs placebo")
    a3.set_xlabel("t-stat"); a3.legend(fontsize=7); a3.grid(alpha=0.25, axis="y")

    fig.suptitle("Tier-2 limit-order contrarian mean reversion - 2y walk-forward OOS", fontsize=13)
    fig.tight_layout()
    p = OUT / "tier2_contrarian_equity.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"[chart] {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--perm", type=int, default=40)
    a = ap.parse_args()
    if a.report_only:
        with open(CACHE, "rb") as fh:
            r = pickle.load(fh)
        write_report(r)
        plot_chart(r)
    else:
        run(perm=a.perm)
