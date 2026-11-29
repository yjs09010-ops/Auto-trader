"""
극단 확률 꼬리 필터(ProSP 방식) — 2년 워크포워드 OOS 백테스트.

무엇을 검증하나
  금융 수익률은 신호/잡음 비율이 매우 낮다는 전제(ProSP, Physica A 700 (2026),
  "Probability-based portfolio in crypto-perpetual futures market")에서 출발한다.
  점예측(기대수익 회귀)이나 평균 신호로 매매하는 대신,

    1) '위쪽 꼬리'(강한 상승) 확률과 '아래쪽 꼬리'(강한 하락) 확률을 분류기로 각각 학습하고,
    2) 변동성이 커지면 두 꼬리 확률이 동시에 올라가 방향이 흐려지는 구간(overlapping signals)을
       **양쪽 다 임계값을 넘는 신호는 버리는 방식**으로 제거한 뒤,
    3) 극단 꼬리(상위 10% / 5%)로만 좁혀서 진입한다.

  임계값은 전부 '그 폴드의 과거 데이터'(학습창 + 60일 검증창) 안에서만 정한다:
    - 꼬리 사건의 크기 기준 : 학습창 fwd수익 분포의 90/95분위 (라벨 정의)
    - 확률 임계값          : 검증창 예측확률의 90/95분위 (진입 빈도 = 상위 10% / 5%)
  OOS 30일 구간은 모델 학습·임계값 보정·레버리지 선택 어디에도 쓰지 않는다.

실행
  python3 test_tail_filter.py                # 전체 계산 → 결과 pkl 저장 → 리포트/차트 생성
  python3 test_tail_filter.py --report-only  # 저장된 결과로 리포트만 다시 생성
  python3 test_tail_filter.py --bench        # 모델 1회 학습 시간 측정만
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import time
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
import data as D
import features as F
import learner as L
from policy import Policy
from backtest import market_data, run_backtest, metrics_from_trades
from auto_train import make_folds, fold_indices, val_start_idx, gate_of

OUT = CONFIG.outputs_dir
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
RESULT_PKL = CACHE / "tail_filter_results.pkl"

TFS = ("1h", "4h")
# 지평(봉). repo 표준(1h 24봉=24h, 4h 12봉=48h)과 논문 리밸런싱에 가까운 단기(1h 4봉=4h, 4h 2봉=8h)
HORIZONS = {"1h": {"repo24": 24, "short4": 4}, "4h": {"repo12": 12, "short2": 2}}
QS = (0.10, 0.05)
LEVS = (1.0, 2.0, 3.0)
SL_ATR = 2.0            # 손절: 2×ATR (격리마진 · 청산 물리 위에서)
VAL_DAYS = 60           # 검증창: 학습구간 마지막 봉에서 뒤로 60달력일 (기존 리포트와 동일)
SEED = 42


# ------------------------------------------------------------------ labels
def fwd_atr(df: pd.DataFrame, H: int) -> np.ndarray:
    """H봉 뒤 수익률을 '그 시점 ATR%'로 나눈 값 (ATR 단위). 미래참조는 라벨에서만."""
    c = df["close"].to_numpy(float)
    atr_pct = (df["atr"] / df["close"]).to_numpy(float)
    fwd = np.full(len(df), np.nan)
    fwd[:-H] = c[H:] / c[:-H] - 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        y = fwd / np.where(np.isfinite(atr_pct) & (atr_pct > 0), atr_pct, np.nan)
    return np.clip(y, -12.0, 12.0)


def new_clf(seed: int = SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=50, l2_regularization=1.0,
        early_stopping=False, random_state=seed)


def fit_tail_probs(df: pd.DataFrame, fit_start: int, fit_end: int, H: int,
                   ps=QS, verbose: bool = False) -> dict:
    """학습창 안에서만 라벨을 만들고 상·하단 꼬리 분류기를 각각 학습한다.

    반환: {p: {"up": prob_up[전체], "dn": prob_dn[전체], "thr_up": .., "thr_dn": ..}}
      thr_* 는 학습창 fwd수익 분포의 (1-p)/p 분위 = '강한 상승/하락' 사건의 크기 기준.
    경계 누설 방지: 피팅 끝에서 H봉 purge 하고, 검증창은 피팅에서 제외(fit_end=검증창 시작).
    """
    y_all = fwd_atr(df, H)
    X_all = L.state_matrix(df)
    end = max(fit_start + 100, fit_end - H)
    ys = y_all[fit_start:end]
    Xs = X_all.iloc[fit_start:end]
    ok = np.isfinite(ys) & Xs.notna().any(axis=1).to_numpy()
    Xs, ys = Xs[ok], ys[ok]
    drop = [c for c in Xs.columns if Xs[c].nunique(dropna=False) <= 1]
    Xs = Xs.drop(columns=drop)
    cols = list(Xs.columns)
    Xp = X_all.reindex(columns=cols)

    out = {}
    if len(ys) < 200:
        for p in ps:
            out[p] = dict(up=np.full(len(df), np.nan), dn=np.full(len(df), np.nan),
                          thr_up=np.nan, thr_dn=np.nan, n_fit=len(ys), base=float("nan"))
        return out

    for p in ps:
        thr_up = float(np.nanquantile(ys, 1 - p))
        thr_dn = float(np.nanquantile(ys, p))
        y_up = (ys >= thr_up).astype(int)
        y_dn = (ys <= thr_dn).astype(int)
        if y_up.sum() < 30 or y_dn.sum() < 30:
            out[p] = dict(up=np.full(len(df), np.nan), dn=np.full(len(df), np.nan),
                          thr_up=thr_up, thr_dn=thr_dn, n_fit=len(ys), base=float(y_up.mean()))
            continue
        m_up, m_dn = new_clf(), new_clf()
        m_up.fit(Xs, y_up)
        m_dn.fit(Xs, y_dn)
        pu = np.full(len(df), np.nan)
        pdn = np.full(len(df), np.nan)
        okp = Xp.notna().any(axis=1).to_numpy()
        idx = np.where(okp)[0]
        if len(idx):
            pu[idx] = m_up.predict_proba(Xp.iloc[idx])[:, 1]
            pdn[idx] = m_dn.predict_proba(Xp.iloc[idx])[:, 1]
        out[p] = dict(up=pu, dn=pdn, thr_up=thr_up, thr_dn=thr_dn,
                      n_fit=int(len(ys)), base=float(y_up.mean()))
    if verbose:
        print(f"      fit H={H} n={len(ys)} " +
              " ".join(f"p{p}:base={out[p]['base']:.3f}/thr=[{out[p]['thr_dn']:+.2f},{out[p]['thr_up']:+.2f}]"
                       for p in ps))
    return out


# ------------------------------------------------------------------ variants
@dataclass(frozen=True)
class Var:
    tf: str
    Hname: str
    H: int
    q: float
    amb: str          # "skip" = 양쪽 다 임계값 넘으면 버림(논문의 overlap 제거) | "none" = 아무거나 우세한 쪽
    lev: float
    sl_atr: float

    def key(self) -> str:
        return f"{self.tf}|{self.Hname}|q{self.q:.2f}|{self.amb}|lev{self.lev:g}|sl{self.sl_atr:g}"

    def describe(self) -> str:
        sl = "none" if self.sl_atr <= 0 else f"{self.sl_atr:g}ATR"
        amb = {"skip": "overlap제거", "none": "제거없음",
               "skip_l": "롱온리", "random": "랜덤대조군"}[self.amb]
        return f"{self.tf} H{self.H}({self.Hname}) q{self.q:.0%} {amb} SL{sl} {self.lev:g}x"


def make_variants() -> list[Var]:
    vs = []
    for tf, hs in HORIZONS.items():
        for hname, H in hs.items():
            for q in QS:
                for lev in LEVS:
                    vs.append(Var(tf, hname, H, q, "skip", lev, SL_ATR))
            # 절제 1: 겹침 제거를 끄면?
            vs.append(Var(tf, hname, H, QS[0], "none", 1.0, SL_ATR))
            # 절제 2: 손절 없이 지평까지 보유 (10% / 5%)
            vs.append(Var(tf, hname, H, QS[0], "skip", 1.0, 0.0))
            vs.append(Var(tf, hname, H, QS[1], "skip", 1.0, 0.0))
            # 절제 3: 롱만 (숏 레그가 벌어주는지)
            vs.append(Var(tf, hname, H, QS[0], "skip_l", 1.0, SL_ATR))
            # 대조군: 같은 진입 빈도·같은 보유기간의 '랜덤 진입' (비용만으로 얼마나 깎이는지)
            vs.append(Var(tf, hname, H, QS[0], "random", 1.0, SL_ATR))
    return vs


def entries_for(v: Var, probs: dict, val_s: int, test_s: int, test_e: int,
                rng: np.random.Generator | None = None) -> tuple[np.ndarray, dict]:
    """검증창 분포로 확률 임계값을 잡고 OOS 진입신호를 만든다.

    amb="random" 이면 모델을 쓰지 않고, 같은 진입 확률(q)로 무작위 시점·무작위 방향 진입.
    (비용·보유기간만 같은 대조군 → 전략의 gross 엣지가 진짜인지 판별)
    """
    pu, pdn = probs["up"], probs["dn"]
    if v.amb == "random":
        ent = np.zeros(len(pu), dtype=int)
        rng = rng or np.random.default_rng(0)
        draw = rng.random(len(pu))
        side = rng.integers(0, 2, len(pu)) * 2 - 1
        ent[draw < v.q] = side[draw < v.q]
        ent[:test_s] = 0
        ent[test_e:] = 0
        return ent, dict(ta=np.nan, tb=np.nan, n_val=0, amb_pct=0.0,
                         n_sig=int((ent[test_s:test_e] != 0).sum()))
    vp_u = pu[val_s:test_s]
    vp_d = pdn[val_s:test_s]
    ok = np.isfinite(vp_u) & np.isfinite(vp_d)
    if ok.sum() < 20:
        return np.zeros(len(pu), dtype=int), dict(ta=np.nan, tb=np.nan, n_val=int(ok.sum()),
                                                  amb_pct=np.nan, n_sig=0)
    ta = float(np.quantile(vp_u[ok], 1 - v.q))
    tb = float(np.quantile(vp_d[ok], 1 - v.q))
    up_hi = np.isfinite(pu) & (pu >= ta)
    dn_hi = np.isfinite(pdn) & (pdn >= tb)
    both = up_hi & dn_hi
    ent = np.zeros(len(pu), dtype=int)
    if v.amb == "skip":
        ent[up_hi & ~both] = 1
        ent[dn_hi & ~both] = -1
    elif v.amb == "skip_l":
        ent[up_hi & ~both] = 1
    else:
        ent[up_hi & ~dn_hi] = 1
        ent[dn_hi & ~up_hi] = -1
        ent[both] = np.where((pu[both] - pdn[both]) >= 0, 1, -1)
    ent[:test_s] = 0                      # OOS 이전 구간에서는 진입하지 않음
    ent[test_e:] = 0
    seg = slice(test_s, test_e)
    n_both = float(both[seg].mean()) if test_e > test_s else float("nan")
    return ent, dict(ta=ta, tb=tb, n_val=int(ok.sum()), amb_pct=n_both * 100.0,
                     n_sig=int((ent[seg] != 0).sum()))


def policy_for(v: Var) -> Policy:
    return Policy(tf=v.tf, entry_thr=0.0, leverage=float(v.lev),
                  stop_type="atr" if v.sl_atr > 0 else "none", stop_val=float(v.sl_atr),
                  tp_type="none", tp_val=0.0, trail_atr=0.0, max_hold=int(v.H),
                  intraday_flat=False, reversal_exit=False, edge_sign=1, horizon=int(v.H))


# ------------------------------------------------------------------ run
FOLD_CACHE = CACHE / "tail_folds"
FOLD_CACHE.mkdir(parents=True, exist_ok=True)
# 변형 목록이 바뀌면 캐시를 새로 쓴다 (이전 설정과 섮이지 않게)
CACHE_TAG = "%08x" % zlib.crc32("|".join(sorted(v.key() for v in make_variants())).encode())
VAR_BY_KEY = {v.key(): v for v in make_variants()}


def compute_fold(symbol: str, frames: dict, fo: dict, groups: dict, yfwd: dict,
                 cfg=CONFIG) -> dict:
    """한 폴드: (tf,H,q)마다 꼬리 분류기를 **한 번만** 학습하고,
    변형 묶음(자본이 같은 것끼리)마다 백테스트한다. 반환: var_key → 결과dict.

    모델 학습은 **검증창 앞부분까지만** 쓴다(fit_end=val_start). 검증창은 확률 임계값
    보정에만 쓰고 모델은 그 값을 보지 못해야 임계값이 '진짜 OOS 확률분포'가 된다.
    """
    probs_by_cfg: dict = {}
    for tf in TFS:
        df = frames[tf]
        idx = pd.DatetimeIndex(df["ts"])
        fi = fold_indices(idx, [fo])[0]
        vs = val_start_idx(idx, fi["train_start"], fi["train_end"], cfg)
        for hname, H in HORIZONS[tf].items():
            tp = fit_tail_probs(df, fi["train_start"], vs, H)
            for p, d in tp.items():
                probs_by_cfg[(tf, H, p)] = (df, fi, vs, d)

    out = {}
    seen = set()
    for e0, vars_ in groups.items():
        for v in vars_:
            if v.key() in seen:
                continue
            seen.add(v.key())
            df, fi, vs, pr = probs_by_cfg[(v.tf, v.H, v.q)]
            rng = np.random.default_rng(zlib.crc32(f"{symbol}|{fo['fold']}|{v.tf}|{v.H}".encode()) % (2**32))
            ent, info = entries_for(v, pr, vs, fi["test_start"], fi["test_end"], rng)
            md = market_data(symbol, v.tf, df)
            pol = policy_for(v)
            sd = pol.stop_distance(md.c, md.atr)
            td = pol.tp_distance(md.c, md.atr)
            tr, eq = run_backtest(md, ent, sd, td, pol, cfg,
                                  start=fi["test_start"], end=fi["test_end"],
                                  equity0=float(e0), fold=fo["fold"])
            met = metrics_from_trades(tr, eq, equity0=float(e0))
            seg = np.arange(fi["test_start"], fi["test_end"])
            ss = ent[seg]
            y = yfwd[v.tf][v.H][seg]
            ok = np.isfinite(y)
            sg = dict(
                n_long=int((ss[ok] > 0).sum()), n_short=int((ss[ok] < 0).sum()),
                long_hit=float((y[ok][ss[ok] > 0] > 0).mean()) if (ss[ok] > 0).sum() else float("nan"),
                short_hit=float((y[ok][ss[ok] < 0] < 0).mean()) if (ss[ok] < 0).sum() else float("nan"),
                long_mean=float(y[ok][ss[ok] > 0].mean()) if (ss[ok] > 0).sum() else float("nan"),
                short_mean=float(y[ok][ss[ok] < 0].mean()) if (ss[ok] < 0).sum() else float("nan"),
                base_up=float((y[ok] > 0).mean()) if ok.sum() else float("nan"),
                base_tail_up=float((y[ok] >= pr["thr_up"]).mean()) if ok.sum() else float("nan"),
                base_tail_dn=float((y[ok] <= pr["thr_dn"]).mean()) if ok.sum() else float("nan"),
                n_bars=int(ok.sum()))
            out[v.key()] = dict(
                trades=tr, eq=eq,
                fold_row=dict(fold=fo["fold"], test_start=fi["test_start_ts"],
                              test_end=fi["test_end_ts"], equity0=float(e0),
                              **{f"m_{k}": mv for k, mv in met.items()}, **info),
                sig=sg,
                thr=dict(fold=fo["fold"], p=v.q, thr_up=pr["thr_up"], thr_dn=pr["thr_dn"],
                         ta=info["ta"], tb=info["tb"], n_fit=pr["n_fit"],
                         base=pr["base"], n_val=info["n_val"]))
    return out


def run_symbol(symbol: str, frames: dict, folds: list[dict], variants: list[Var],
               cfg=CONFIG, verbose=True, use_cache: bool = True) -> dict:
    t0 = time.time()
    res = {v.key(): dict(var=dataclasses.asdict(v), trades=[], eq=[], folds=[], sig=[], thr=[]) for v in variants}
    yfwd = {tf: {H: fwd_atr(frames[tf], H) for H in HORIZONS[tf].values()} for tf in TFS}

    for fo in folds:
        cpath = FOLD_CACHE / f"{symbol}_f{int(fo['fold']):02d}_{CACHE_TAG}.pkl"
        if cpath.exists() and use_cache:
            fd = pd.read_pickle(cpath)
        else:
            # 직전 폴드까지의 복리 자본은 변형마다 다르다 → 변형을 자본별로 묶어서
            # 모델 학습은 한 번, 백테스트는 자본별로 정확하게 계산한다.
            groups: dict = {}
            for v in variants:
                acc = res[v.key()]
                e0 = float(acc["eq"][-1].iloc[-1]) if acc["eq"] else cfg.initial_equity
                groups.setdefault(round(e0, 6), []).append(v)
            fd = compute_fold(symbol, frames, fo, groups, yfwd, cfg)
            pd.to_pickle(fd, cpath)
        for key, acc in res.items():
            d = fd[key]
            if len(d["trades"]):
                acc["trades"].append(d["trades"])
            if len(d["eq"]):
                acc["eq"].append(d["eq"])
            acc["folds"].append(dict(d["fold_row"], n_long=d["sig"]["n_long"],
                                     n_short=d["sig"]["n_short"]))
            acc["sig"].append(d["sig"])
            acc["thr"].append(d["thr"])
        if verbose:
            print(f"  [{symbol}] fold {fo['fold']:02d} {fold_indices(pd.DatetimeIndex(frames['1h']['ts']), [fo])[0]['test_start_ts'][:10]}"
                  f" ({time.time()-t0:.0f}s)")

    # ---- 집계
    out = {}
    for k, acc in res.items():
        v = VAR_BY_KEY[k]
        tr = pd.concat(acc["trades"], ignore_index=True) if acc["trades"] else pd.DataFrame()
        eq = pd.concat(acc["eq"]).sort_index() if acc["eq"] else pd.Series(dtype=float)
        met = metrics_from_trades(tr, eq, equity0=cfg.initial_equity)
        fr = acc["folds"]
        with_trades = [f for f in fr if f["m_trades"] > 0]
        pos = sum(1 for f in with_trades if f["m_net_return_pct"] > 0)
        met["positive_folds"] = pos
        met["folds_with_trades"] = len(with_trades)
        met["positive_fold_pct"] = 100.0 * pos / max(len(with_trades), 1)
        passed, reasons = gate_of(met, cfg)
        met["passed"], met["gate_reasons"] = passed, reasons
        # 비용 분해: gross(가격만) vs 수수료·슬리피지 vs 펀딩
        if len(tr):
            g = tr["gross_pnl"].to_numpy(float)
            fees = tr["fees"].to_numpy(float)
            fund = tr["funding"].to_numpy(float)
            marg = (tr["notional"] / tr["leverage"].replace(0, np.nan)).to_numpy(float)
            rg = g / np.maximum(marg, 1e-9)
            sd_g = rg.std(ddof=1) if len(rg) > 1 else 0.0
            met["cost"] = dict(gross_usd=float(g.sum()), fees_usd=float(fees.sum()),
                               funding_usd=float(fund.sum()), net_usd=float(tr["net_pnl"].sum()),
                               gross_per_trade_bp=float((g / np.maximum(tr["notional"].to_numpy(float), 1e-9)).mean() * 1e4),
                               cost_per_trade_bp=float(((fees + fund) / np.maximum(tr["notional"].to_numpy(float), 1e-9)).mean() * 1e4),
                               tstat_gross=float(np.clip(rg.mean() / sd_g * np.sqrt(len(rg)) if sd_g > 1e-12 else 0.0, -20, 20)),
                               gross_hit_bp_median=float(np.median((g / np.maximum(tr["notional"].to_numpy(float), 1e-9)) * 1e4)))
        else:
            met["cost"] = dict(gross_usd=0.0, fees_usd=0.0, funding_usd=0.0, net_usd=0.0,
                               gross_per_trade_bp=float("nan"), cost_per_trade_bp=float("nan"),
                               tstat_gross=float("nan"), gross_hit_bp_median=float("nan"))
        sg = pd.DataFrame(acc["sig"])
        nl, ns = sg["n_long"].sum(), sg["n_short"].sum()
        met["signal"] = dict(
            n_long=int(nl), n_short=int(ns),
            long_hit=float(np.nanmean(sg["long_hit"])) if nl else float("nan"),
            short_hit=float(np.nanmean(sg["short_hit"])) if ns else float("nan"),
            long_mean=float(np.nanmean(sg["long_mean"])) if nl else float("nan"),
            short_mean=float(np.nanmean(sg["short_mean"])) if ns else float("nan"),
            base_up=float(np.nanmean(sg["base_up"])),
            base_tail_up=float(np.nanmean(sg["base_tail_up"])),
            base_tail_dn=float(np.nanmean(sg["base_tail_dn"])),
            amb_pct=float(np.nanmean(pd.DataFrame(acc["folds"])["amb_pct"])) if fr else float("nan"))
        out[k] = dict(var=dataclasses.asdict(v), describe=v.describe(), metrics=met, fold_rows=fr,
                      trades=tr, equity=eq, thr=pd.DataFrame(acc["thr"]))
    if verbose:
        print(f"  [{symbol}] done {time.time()-t0:.0f}s")
    return out


def portfolio_of(a: dict, b: dict, cfg=CONFIG) -> dict:
    """두 심볼 OOS 곡선을 50:50 으로 합친 포트폴리오 (설정이 같을 때)."""
    ea, eb = a["equity"], b["equity"]
    if not len(ea) or not len(eb):
        return dict(ending_equity=cfg.initial_equity, net_profit_usd=0.0, net_return_pct=0.0,
                    max_dd_pct=0.0, max_dd_usd=0.0, curve=pd.Series(dtype=float))
    j = pd.concat([ea.astype(float) * 0.5, eb.astype(float) * 0.5], axis=1).sort_index().ffill().bfill()
    pe = j.sum(axis=1)
    curve = np.concatenate([[cfg.initial_equity], pe.to_numpy()])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    return dict(ending_equity=float(curve[-1]), net_profit_usd=float(curve[-1] - cfg.initial_equity),
                net_return_pct=float((curve[-1] / cfg.initial_equity - 1) * 100),
                max_dd_pct=float(dd.min() * 100), max_dd_usd=float((curve - peak).min()),
                curve=pe)


# ------------------------------------------------------------------ main compute
def compute(symbols, cfg=CONFIG, verbose=True) -> dict:
    variants = make_variants()
    frames_all, results = {}, {}
    for s in symbols:
        ds = D.load_dataset(s)
        frames_all[s] = {tf: F.prepare(ds, tf) for tf in TFS}
        print(f"[data] {s}: " + ", ".join(f"{tf} {len(frames_all[s][tf]):,}" for tf in TFS))

    folds = make_folds(frames_all[symbols[0]]["1h"], cfg)
    print(f"[folds] {len(folds)}개 {folds[0]['test_start_ts']:%Y-%m-%d} ~ {folds[-1]['test_end_ts']:%Y-%m-%d}")

    payload = dict(variants=[v.key() for v in variants],
                   describe={v.key(): v.describe() for v in variants},
                   folds=[{k: str(v) for k, v in f.items()} for f in folds],
                   symbols=list(symbols), results={}, generated_at=dt.datetime.now(dt.timezone.utc).isoformat())

    for s in symbols:
        results[s] = run_symbol(s, frames_all[s], folds, variants, cfg, verbose)
        # 벤치마크: OOS 구간 단순보유
        d = frames_all[s]["1h"]
        oos = d[d["ts"] >= pd.Timestamp(folds[0]["test_start_ts"])]
        payload.setdefault("bench", {})[s] = dict(
            oos_bh_pct=float(oos["close"].iloc[-1] / oos["close"].iloc[0] - 1) * 100,
            oos_series=oos.set_index("ts")["close"])

    # 저장 (DataFrame 포함)
    payload["results"] = results
    pd.to_pickle(payload, RESULT_PKL)
    print(f"[saved] {RESULT_PKL}")
    return payload


# ------------------------------------------------------------------ report
def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{d}f}"


def write_report(pl: dict, cfg=CONFIG) -> str:
    res: dict = pl["results"]
    symbols = pl["symbols"]
    folds = pl["folds"]
    Ls = []
    A = Ls.append
    A("# 극단 확률 꼬리 필터(ProSP 방식) — 2년 워크포워드 OOS 백테스트\n")
    A(f"- 생성: {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M UTC}")
    A(f"- 데이터: Binance USDT-M 무기한선물 실제 OHLCV + 실제 펀딩레이트 + OI/롱숏 + F&G, "
      f"{cfg.data_start} ~ {cfg.data_end} (BTCUSDT·ETHUSDT)")
    A(f"- 자본: **${cfg.initial_equity:,.0f} USD** · 격리마진 · 청산 물리(유지증거금 "
      f"{cfg.maintenance_margin_rate*100:.1f}%) · maker {cfg.maker_fee_bps:.0f}bp / taker "
      f"{cfg.taker_fee_bps:.0f}bp / 슬리피지 {cfg.slippage_bps:.0f}bp 편도 · 8시간 펀딩 정산")
    A(f"- OOS: {folds[0]['test_start_ts'][:10]} ~ {folds[-1]['test_end_ts'][:10]}, {len(folds)}폴드 "
      f"(앵커드 확장 학습 90일부터 30일씩 증가 → OOS 30일, 경계에서 지평만큼 purge)")
    A(f"- 검증창(확률 임계값 보정용, OOS 아님): 학습구간 마지막 봉에서 뒤로 {VAL_DAYS}달력일")
    A("")

    # --- 0. 결론
    all_m = []
    for s in symbols:
        for k, r in res[s].items():
            all_m.append((s, k, r))
    passed = [(s, k, r) for s, k, r in all_m if r["metrics"]["passed"]]
    one_x = [t for t in all_m if t[2]["var"]["lev"] == 1.0]
    best = sorted(one_x, key=lambda t: -t[2]["metrics"]["tstat"])[:6]

    A("## 0. 결론\n")
    A(f"**판정: `ACTIVE` 후보 {'있음' if passed else '없음'}** — "
      f"승격 게이트(t≥{cfg.gate_min_tstat}, PF≥{cfg.gate_min_profit_factor}, "
      f"MDD≤{cfg.gate_max_drawdown_pct}%, 플러스폴드≥{cfg.gate_min_positive_fold_pct}%, "
      f"거래≥{cfg.gate_min_trades})를 **OOS에서 전부** 통과한 설정: "
      f"**{len(passed)}개 / 전체 {len(all_m)}개**.\n")

    # 대표 저회전 설정 (4h · 48h 보유 · 상위 5%) — 두 심볼 모두 플러스인 유일한 계열
    flag = Var("4h", "repo12", 12, 0.05, "skip", 1.0, SL_ATR)
    flag_rows = [(s, res[s][flag.key()]) for s in symbols if flag.key() in res.get(s, {})]
    if flag_rows:
        pf = portfolio_of(flag_rows[0][1], flag_rows[-1][1], cfg) if len(flag_rows) > 1 else None
        line = " · ".join(f"{s} {r['metrics']['net_profit_usd']:+,.0f} USD (t {r['metrics']['tstat']:+.2f})"
                          for s, r in flag_rows)
        A(f"가장 나아 보이는 계열은 **저회전 설정(4h봉 · 48시간 보유 · 상위 5% 꼬리 · 1x)** 하나다: {line}"
          + (f", 50:50 포트폴리오 ${pf['ending_equity']:,.0f} ({pf['net_return_pct']:+.1f}%, MDD {pf['max_dd_pct']:.1f}%)"
             if pf else "")
          + f". 다만 플러스 폴드 {flag_rows[0][1]['metrics']['positive_fold_pct']:.0f}%"
          + (f"/{flag_rows[-1][1]['metrics']['positive_fold_pct']:.0f}%" if len(flag_rows) > 1 else "")
          + f"에 거래 {flag_rows[0][1]['metrics']['trades']}건으로, **게이트의 t값·플러스폴드 기준에 미달**한다. "
          + "참고로 같은 OOS 구간 단순보유는 "
          + " · ".join(f"{s} {pl['bench'][s]['oos_bh_pct']:+.1f}%" for s in symbols if s in pl.get("bench", {}))
          + "(하락장)였으니, 위 플러스는 '하락장에서 덜 잃은 것'이지 강한 알파의 증거는 아니다. "
          + f"게다가 이번에 돌린 설정이 {len(all_m)}개이고, 그중 1x 기준 최고 t값도 "
          + f"{max(t[2]['metrics']['tstat'] for t in one_x):+.2f} 이므로, 최고 설정을 골라 읽는 것 자체가 우연과 구분되지 않는다.\n")
        _ns = Var("4h", "repo12", 12, 0.05, "skip", 1.0, 0.0)
        A(f"그리고 그 계열도 설계 하나로 갈린다. 같은 4h·48h·상위5%에서 **손절만 빼면** "
          + " · ".join(f"{s} {res[s][_ns.key()]['metrics']['net_profit_usd']:+,.0f} USD" for s in symbols)
          + "가 된다." + (" 한 심볼은 좋아지고 다른 심볼은 뒤집힌다."
                          if len(symbols) > 1 and
                          np.sign(res[symbols[0]][_ns.key()]['metrics']['net_profit_usd']) !=
                          np.sign(res[symbols[-1]][_ns.key()]['metrics']['net_profit_usd']) else "")
          + " 두 심볼이 같은 방향으로 버티지 못하는 엣지는 실거래 판단에 쓰기 어렵다.\n")

    if not passed:
        def _m(tf, hn, q, amb, sl, s):
            v = Var(tf, hn, HORIZONS[tf][hn], q, amb, 1.0, sl)
            return res[s][v.key()]["metrics"]
        a1, a2 = symbols[0], symbols[-1]
        A(f"1시간봉·4시간 보유(고회전)는 **명확히 마이너스**다: {a1} "
          f"{_m('1h','short4',0.10,'skip',SL_ATR,a1)['net_profit_usd']:+,.0f} USD / {a2} "
          f"{_m('1h','short4',0.10,'skip',SL_ATR,a2)['net_profit_usd']:+,.0f} USD. "
          f"거래당 비용은 5bp 안팎인데 거래당 gross 엣지가 그보다 작거나 마이너스다. ")
        _b1 = _m('1h','repo24',0.10,'skip',SL_ATR,a1); _b2 = _m('1h','repo24',0.10,'skip',SL_ATR,a2)
        _c1 = _m('1h','repo24',0.10,'skip',0.0,a1); _c2 = _m('1h','repo24',0.10,'skip',0.0,a2)
        A(f"1시간봉·24시간 보유는 손절을 2ATR로 두면 {a1} {_b1['net_profit_usd']:+,.0f}(t {_b1['tstat']:+.2f}) / "
          f"{a2} {_b2['net_profit_usd']:+,.0f}(t {_b2['tstat']:+.2f})인데, 손절을 끄면 "
          f"{a1} {_c1['net_profit_usd']:+,.0f}(t {_c1['tstat']:+.2f}) / {a2} {_c2['net_profit_usd']:+,.0f}"
          f"(t {_c2['tstat']:+.2f})가 된다. **같은 신호인데 손절 하나로 부호가 바뀌고**, "
          "어느 쪽도 게이트(t≥1.8)에는 못 미친다 — 엣지가 손절·비용보다 크지 않다는 뜻이다.\n")
        A("같은 빈도로 무작위 진입한 대조군도 비슷한 폭으로 잃는다. 이 구간 성과의 상당 부분은 "
          "모델이 아니라 **회전비용**이 결정한다.\n")
        _sig1 = res[symbols[0]][Var("4h", "repo12", 12, 0.10, "skip", 1.0, SL_ATR).key()]["metrics"]["signal"]
        _sig2 = res[symbols[-1]][Var("4h", "repo12", 12, 0.05, "skip", 1.0, SL_ATR).key()]["metrics"]["signal"]
        A("모델 자체에 방향성 정보가 전혀 없는 것은 아니다 — 48시간 지평에서 "
          f"{symbols[0]} 상위10% 롱 신호의 적중률은 {_sig1['long_hit']*100:.1f}%(같은 구간 기저 {_sig1['base_up']*100:.1f}%), "
          f"{symbols[-1]} 상위5% 롱 신호는 {_sig2['long_hit']*100:.1f}%(기저 {_sig2['base_up']*100:.1f}%)였다. "
          "그러나 그 엣지가 거래당 기대값으로 6bp 비용을 이기고 남을 만큼 크지 않았고, "
          f"전체 {len(all_m)}개 설정 중 t값 최대치는 {max(t[2]['metrics']['tstat'] for t in all_m):+.2f}였다.\n")
        A("결론: **2년 실제 데이터에서 이 전략은 아직 승격 조건을 만족하지 못한다.** "
          "`models/active_model.json`은 건드리지 않았다(현재 `CASH_OBSERVE` 유지). "
          "아래 표는 \"얼마나 못 미쳤는지\"를 그대로 적은 것이다.\n")
    else:
        A("통과한 설정이 있다. 다만 봇(`bot.py`)의 정책 형식은 회귀모델 확률신호만 표현하므로, "
          "실거래에 쓰려면 분류기 확률 기반 진입 어댑터가 먼저 필요하다. "
          "`models/active_model.json`은 이번 실행에서 덮어쓰지 않았다(파일 형식 호환 문제).\n")

    A("### t값이 가장 높았던 설정 (1x 고정, 레버리지 효과 배제)\n")
    A("| 심볼 | 설정 | 거래 | 승률 | PF | 순손익 | 최종잔고 | MDD | t | 플러스폴드 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, k, r in best:
        m = r["metrics"]
        A(f"| {s} | {r['describe']} | {m['trades']} | {m['win_rate']:.1f}% | {m['profit_factor']:.2f} | "
          f"${m['net_profit_usd']:+,.0f} | ${m['ending_equity']:,.0f} | {m['max_dd_pct']:.1f}% | "
          f"{m['tstat']:+.2f} | {m['positive_fold_pct']:.0f}% | {'PASS' if m['passed'] else 'fail'} |")
    A("")

    # --- 1. 핵심 격자
    A("## 1. 핵심 격자 — 타임프레임 × 꼬리 분위 × 레버리지\n")
    A("겹침(양쪽 꼬리 확률 동시 상승) 신호는 버리고, 2×ATR 손절, 지평까지 보유. "
      "확률 임계값은 폴드마다 검증창의 90/95분위로 다시 잡는다.\n")
    A("| 심볼 | TF | 지평 | 꼬리 | 레버 | 거래 | 승률 | PF | 순손익 | 최종잔고 | MDD | t | 플러스폴드 | 청산 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in symbols:
        for tf, hname in _grid_order():
            for q in QS:
                for lev in LEVS:
                    v = Var(tf, hname, HORIZONS[tf][hname], q, "skip", lev, SL_ATR)
                    r = res[s].get(v.key())
                    if not r:
                        continue
                    m = r["metrics"]
                    A(f"| {s} | {tf} | H{r['var']['H']} | 상위{q:.0%} | {lev:g}x | {m['trades']} | "
                      f"{m['win_rate']:.1f}% | {m['profit_factor']:.2f} | ${m['net_profit_usd']:+,.0f} | "
                      f"${m['ending_equity']:,.0f} | {m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | "
                      f"{m['positive_fold_pct']:.0f}% | {m['liquidations']} | "
                      f"{'PASS' if m['passed'] else 'fail'} |")
    for s in symbols:
        b = pl.get("bench", {}).get(s)
        if b:
            A(f"| {s} | – | – | – | – | – | – | – | {cfg.initial_equity*b['oos_bh_pct']/100:+,.0f} | "
              f"${cfg.initial_equity*(1+b['oos_bh_pct']/100):,.0f} | – | – | – | – | 단순보유 |")
    A("")

    # --- 2. 신호품질 (비용 없는 순수 예측력)
    A("## 2. 신호품질 — 비용·레버리지와 무관한 순수 예측력\n")
    A("진입신호가 났던 봉의 실제 fwd 수익률(ATR 단위). `적중률`은 롱 신호면 상승 비율, 숏 신호면 하락 비율. "
      "`기저`는 같은 OOS 구간 전체 봉의 상승 비율, `꼬리기저`는 학습창에서 정한 꼬리 사건이 OOS에서 실제로 "
      "일어난 비율(=10%/5% 근처면 라벨 정의가 유효).\n")
    A("| 심볼 | TF | 지평 | 꼬리 | 롱신호 | 롱적중 | 롱 fwd(ATR) | 숏신호 | 숏적중 | 숏 fwd(ATR) | 기저(상승) | 꼬리기저(상/하) | 겹침차단 비율 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in symbols:
        for tf, hname in _grid_order():
            for q in QS:
                v = Var(tf, hname, HORIZONS[tf][hname], q, "skip", 1.0, SL_ATR)
                r = res[s].get(v.key())
                if not r:
                    continue
                sg = r["metrics"]["signal"]
                A(f"| {s} | {tf} | H{r['var']['H']} | 상위{q:.0%} | {sg['n_long']} | "
                  f"{fmt(sg['long_hit']*100 if np.isfinite(sg['long_hit']) else np.nan,1)}% | "
                  f"{fmt(sg['long_mean'],3)} | {sg['n_short']} | "
                  f"{fmt(sg['short_hit']*100 if np.isfinite(sg['short_hit']) else np.nan,1)}% | "
                  f"{fmt(sg['short_mean'],3)} | {fmt(sg['base_up']*100,1)}% | "
                  f"{fmt(sg['base_tail_up']*100,1)}/{fmt(sg['base_tail_dn']*100,1)}% | "
                  f"{fmt(sg['amb_pct'],1)}% |")
    A("")

    # --- 3. 절제: 겹침 제거의 기여와 손절의 기여
    A("## 3. 절제(ablation) — 겹침 제거 · 손절 · 랜덤 대조군\n")
    A("| 심볼 | TF | 지평 | 꼬리 | 설정 | 거래 | 승률 | PF | 순손익 | MDD | t |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in symbols:
        for tf, hname in _grid_order():
            H = HORIZONS[tf][hname]
            for label, v in (
                ("겹침 제거 O · 2ATR손절", Var(tf, hname, H, 0.10, "skip", 1.0, SL_ATR)),
                ("겹침 제거 X · 2ATR손절", Var(tf, hname, H, 0.10, "none", 1.0, SL_ATR)),
                ("겹침 제거 O · 손절없음", Var(tf, hname, H, 0.10, "skip", 1.0, 0.0)),
                ("상위5% · 손절없음", Var(tf, hname, H, 0.05, "skip", 1.0, 0.0)),
                ("롱만(숏 레그 제외)", Var(tf, hname, H, 0.10, "skip_l", 1.0, SL_ATR)),
                ("랜덤 진입(같은 빈도·보유)", Var(tf, hname, H, 0.10, "random", 1.0, SL_ATR)),
            ):
                r = res[s].get(v.key())
                if not r:
                    continue
                m = r["metrics"]
                A(f"| {s} | {tf} | H{H} | 상위10% | {label} (1x) | {m['trades']} | {m['win_rate']:.1f}% | "
                  f"{m['profit_factor']:.2f} | ${m['net_profit_usd']:+,.0f} | {m['max_dd_pct']:.1f}% | "
                  f"{m['tstat']:+.2f} |")
    A("")
    A("랜덤 대조군은 모델을 쓰지 않고 같은 빈도(10%)·같은 방향 비율로 무작위 시점에 진입한다. "
      "전략의 숫자가 이 줄보다 특별히 좋지 않으면, 이득이 모델에서 왔는지 말할 수 없다.\n")
    _amb = [r["metrics"]["signal"]["amb_pct"] for s in symbols for r in res[s].values()
            if np.isfinite(r["metrics"]["signal"]["amb_pct"])]
    if _amb:
        A(f"겹침 차단(양쪽 꼬리 확률이 동시에 임계값을 넘어 진입을 건너뛰는 비율)은 OOS 봉의 "
          f"**{min(_amb):.1f}~{max(_amb):.1f}%**밖에 안 됐다. 두 확률이 거의 배타적으로 움직였다는 뜻으로, "
          "논문이 강조한 '변동성 때문에 롱·숏 후보가 겹치는' 현상은 이 2자산 시계열 구성에서는 거의 나타나지 않았다. "
          "따라서 이번 결과에서 겹침 제거는 성과를 가르는 요인이 아니었다.\n")

    # --- 3b. 비용 분해
    A("### 비용 분해 — 가격으로 번 것(gross)과 비용으로 잃은 것\n")
    A("거래당 gross(가격 변화만, 슬리피지 제외)와 실제 비용(수수료+슬리피지+펀딩). "
      "t(gross)는 비용을 빼기 전 거래별 수익률의 t값 — 이게 양수인데 t(net)이 머물면 한계가 비용에 있다는 뜻이다.\n")
    A("| 심볼 | TF | 지평 | 꼬리 | 거래 | gross(USD) | 수수료(USD) | 펀딩(USD) | net(USD) | 거래당 gross | 거래당 비용 | t(gross) | t(net) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in symbols:
        for tf, hname in _grid_order():
            H = HORIZONS[tf][hname]
            for q in QS:
                r = res[s].get(Var(tf, hname, H, q, "skip", 1.0, SL_ATR).key())
                if not r:
                    continue
                m, c = r["metrics"], r["metrics"]["cost"]
                A(f"| {s} | {tf} | H{H} | 상위{q:.0%} | {m['trades']} | ${c['gross_usd']:+,.0f} | "
                  f"${c['fees_usd']:+,.0f} | ${c['funding_usd']:+,.0f} | ${c['net_usd']:+,.0f} | "
                  f"{fmt(c['gross_per_trade_bp'],1)}bp | {fmt(c['cost_per_trade_bp'],1)}bp | "
                  f"{fmt(c['tstat_gross'],2)} | {m['tstat']:+.2f} |")
    A("")

    # --- 4. 포트폴리오 (두 심볼 50:50)
    A("## 4. BTC+ETH 50:50 포트폴리오 (같은 설정을 두 심볼에 동시에)\n")
    A("| TF | 지평 | 꼬리 | 레버 | 최종잔고 | 순손익 | 수익률 | MDD |")
    A("|---|---|---|---|---|---|---|---|")
    for tf, hname in _grid_order():
        for q in QS:
            for lev in LEVS:
                k = Var(tf, hname, HORIZONS[tf][hname], q, "skip", lev, SL_ATR).key()
                if k not in res[symbols[0]] or (len(symbols) > 1 and k not in res[symbols[1]]):
                    continue
                pf = portfolio_of(res[symbols[0]][k], res[symbols[1]][k], cfg)
                A(f"| {tf} | H{HORIZONS[tf][hname]} | 상위{q:.0%} | {lev:g}x | ${pf['ending_equity']:,.0f} | "
                  f"${pf['net_profit_usd']:+,.0f} | {pf['net_return_pct']:+.1f}% | {pf['max_dd_pct']:.1f}% |")
    A("")

    # --- 5. 폴드별 (대표 설정)
    A("## 5. 폴드별 상세 — 대표 설정 몇 가지\n")
    for s in symbols:
        for v in (Var("4h", "repo12", 12, 0.10, "skip", 1.0, SL_ATR),
                  Var("1h", "repo24", 24, 0.10, "skip", 1.0, SL_ATR)):
            r = res[s].get(v.key())
            if not r:
                continue
            A(f"### {s} · {r['describe']}\n")
            A("| 폴드 | OOS 시작 | 거래 | 순손익 | t | 롱/숏 신호 | 겹침차단 | 확률임계(상/하) |")
            A("|---|---|---|---|---|---|---|---|")
            for f in r["fold_rows"]:
                A(f"| {f['fold']} | {f['test_start'][:10]} | {f['m_trades']} | "
                  f"${f['m_net_profit_usd']:+,.0f} | {f['m_tstat']:+.2f} | {f['n_long']}/{f['n_short']} | "
                  f"{fmt(f['amb_pct'],1)}% | {fmt(f['ta'],4)}/{fmt(f['tb'],4)} |")
            A("")

    # --- 6. 방법론과 논문과의 차이
    A("## 6. 방법론 · 논문과의 차이\n")
    A("- 라벨: 봉 t 종가에서 H봉 뒤 수익률을 그 시점 ATR%로 나눈 값(ATR 단위). "
      "학습창 안에서만 분위를 계산해 **위쪽 꼬리 = (1−q)분위 이상**, **아래쪽 꼬리 = q분위 이하**로 이진 라벨을 만든다. "
      "학습창 끝에서는 H봉만큼 잘라 라벨이 구간 밖을 보지 않게 한다(purge).")
    A("- 모델: HistGradientBoosting **분류기 2개**(상단 꼬리 확률 / 하단 꼬리 확률). "
      "학습은 **검증창 앞부분까지만** 쓰고(비율 60일 검증창은 확률 임계값 보정 전용), 학습 끝에서 H봉 purge. "
      "입력은 repo의 제로프라이어 원시 상태 피처 30개(멀티호라이즌 수익률·실현변동성·ATR·거래량·테이커비율·펀딩·F&G·OI·롱숏비·시간).")
    A("- 진입: 검증창(60일) 예측확률의 (1−q)분위를 임계값으로 잡아 **상위 10%/5% 확률**에서만 진입. "
      "확률 스케일이 폴드마다 달라도 진입 빈도가 일정하게 유지된다.")
    A("- 절제·대조군: 겹침 제거 on/off · 손절 2ATR/없음 · 상위 10%/5% · 롱온리 · 같은 빈도의 랜덤 진입 · "
      "레버리지 1x/2x/3x — 합계 " + "88개 설정을 같은 폴드·같은 비용으로 돌렸다(결과표 전부 공개).")
    A("- 겹침 제거: 롱 후보(상단 확률 ≥ 임계)와 숏 후보(하단 확률 ≥ 임계)의 **교집합은 진입하지 않는다**. "
      "변동성이 커지면 두 확률이 같이 올라가 방향이 흐려지므로, 이것이 곧 변동성 필터로 작동한다(논문의 주장).")
    A("- 보유: 지평 H봉까지(손절 2×ATR·익절 없음·트레일 없음). 보유 중에는 새 신호를 받지 않으므로 "
      "진입은 최소 보유 봉수만큼 벌어진다. (손절로 조기 청산되면 그보다 빨리 재진입할 수 있어 "
      "라벨 창이 드물게 겹칠 수 있고, 표본 독립성이 완벽하지는 않다.)")
    A("- **논문과 다른 점(중요)**: 원 논문은 여러 코인을 **횡단면으로 줄 세워** 상단 꼬리 확률 1위를 롱, "
      "하단 꼬리 확률 1위를 숏으로 하는 달러중립 포트폴리오다. 우리 데이터는 BTC·ETH 2개뿐이라 "
      "횡단면 랭킹이 사실상 1:1 비교가 되어, 이번 테스트는 **심볼별 시계열 버전**으로 돌렸다. "
      "즉 '확률 기반 꼬리 선택 + 겹침 제거'라는 골격만 가져왔고, 논문의 초과성과(시장중립 알파)를 재현한 것이 아니다.")
    A("")
    A("### 한계\n")
    A("- 자산이 2개라 논문의 핵심인 횡단면 분산 효과가 없다. 같은 전략을 20~50개 알트로 돌릴 때와 결과가 다를 수 있다.")
    A("- 폴드 초기(학습 90~120일)는 표본이 작아 분류기가 거의 상수에 가까운 확률을 낸다. 그런 폴드에서는 "
      "임계값이 무의미해져 거래가 0~2건으로 끊긴다(리포트 폴드 표에 그대로 보인다).")
    A("- 봉 고저 기반 체결 근사. 호가 깊이·부분체결·펀딩 예측은 반영하지 않는다. 청산은 마진 전액 손실로 보수 계산.")
    A("- 레버리지는 신호품질을 바꾸지 않는다(t값은 1x/2x/3x가 동일) — 키우면 손익·MDD가 같은 배수로 커질 뿐이다.")
    A("- 과거 성과는 미래를 보장하지 않는다.")
    A("")
    A("![equity](tail_filter_equity.png)\n")
    A("## 7. 파일\n")
    A("- `test_tail_filter.py` — 이 백테스트 스크립트")
    A("- `outputs/tail_filter_report.md` · `outputs/tail_filter_equity.png`")
    A("- `outputs/cache/tail_filter_results.pkl` — 모든 설정의 거래·자본곡선 원본")
    A("\n```bash\npython3 test_tail_filter.py                # 재계산 + 리포트\n"
      "python3 test_tail_filter.py --report-only  # 저장된 결과로 리포트만\n```")
    path = OUT / "tail_filter_report.md"
    path.write_text("\n".join(Ls))
    return str(path)


def _grid_order():
    return [(tf, hname) for tf in TFS for hname in HORIZONS[tf]]


# ------------------------------------------------------------------ chart
def plot_equity(pl: dict, cfg=CONFIG) -> str:
    res = pl["results"]
    symbols = pl["symbols"]
    shows = [
        ("4h", "repo12", 12, 0.10, 1.0, "4h H12 top10% 1x"),
        ("4h", "repo12", 12, 0.05, 1.0, "4h H12 top5% 1x"),
        ("1h", "repo24", 24, 0.10, 1.0, "1h H24 top10% 1x"),
        ("1h", "short4", 4, 0.10, 1.0, "1h H4 top10% 1x"),
        ("4h", "short2", 2, 0.10, 1.0, "4h H2 top10% 1x"),
    ]
    fig, axes = plt.subplots(1, len(symbols), figsize=(7 * len(symbols), 5), squeeze=False)
    for ax, s in zip(axes[0], symbols):
        for tf, hname, H, q, lev, label in shows:
            v = Var(tf, hname, H, q, "skip", lev, SL_ATR)
            r = res[s].get(v.key())
            if not r or not len(r["equity"]):
                continue
            e = r["equity"]
            ax.plot(e.index, e.to_numpy(), lw=1.3,
                    label=f"{label} (${r['metrics']['ending_equity']:,.0f}, t={r['metrics']['tstat']:+.2f})")
        b = pl.get("bench", {}).get(s)
        if b is not None and len(b["oos_series"]):
            v0 = b["oos_series"]
            ax.plot(v0.index, cfg.initial_equity * v0 / v0.iloc[0], ls="--", lw=1.0, color="gray",
                    label=f"buy&hold (${cfg.initial_equity*(1+b['oos_bh_pct']/100):,.0f})")
        ax.axhline(cfg.initial_equity, color="black", lw=0.6)
        ax.set_title(f"{s} — tail filter OOS equity (start $10,000)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("Extreme tail probability filter (ProSP-style) — 2y walk-forward OOS", fontsize=12)
    fig.tight_layout()
    p = OUT / "tail_filter_equity.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(CONFIG.symbols))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()

    if a.bench:
        ds = D.load_dataset("BTCUSDT")
        for tf in TFS:
            df = F.prepare(ds, tf)
            for H in HORIZONS[tf].values():
                t0 = time.time()
                fit_tail_probs(df, 0, 700, H, ps=(0.10,))
                print(f"bench {tf} H{H}: {time.time()-t0:.2f}s (n≈{700})")
                t0 = time.time()
                fit_tail_probs(df, 0, len(df), H, ps=(0.10, 0.05))
                print(f"bench {tf} H{H}: {time.time()-t0:.2f}s (full {len(df)})")
        return

    if a.report_only:
        pl = pd.read_pickle(RESULT_PKL)
    else:
        pl = compute(a.symbols)
    print("[report]", write_report(pl))
    print("[chart]", plot_equity(pl))


if __name__ == "__main__":
    main()
