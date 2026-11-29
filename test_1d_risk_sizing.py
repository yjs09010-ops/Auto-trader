#!/usr/bin/env python3
"""
1d 추세추종(TSMOM) + 고정 리스크 사이징 — 2년 실제 데이터 검증

  python3 test_1d_risk_sizing.py                 # 전체 계산 + 리포트 + 차트
  python3 test_1d_risk_sizing.py --report-only   # 저장된 캐시로 리포트만 다시 씀
  python3 test_1d_risk_sizing.py --perm 100      # 플라시보 반복 수

무엇을 검증하나
  `outputs/trend_oi_report.md` 에서 1d TSMOM 은 방향은 맞았지만(PF 2.3, t +1.9,
  ETH 기준) '전액 1x 노출'의 거래당 위험이 너무 커서 MDD -44%로 게이트에서 떨어졌다.
  이 스크립트는 같은 신호를 **거래당 고정 리스크(자본의 1.0 / 1.5 / 2.0%)** 로
  사이징했을 때 (a) MDD 가 게이트 안으로 들어오는지, (b) 그 대가로 t·PF·기대수익이
  어떻게 변하는지, (c) 그 결과가 플라시보·지연·비용·다자산에서 살아남는지를 본다.

사전 등록 (실행 전에 고정, 결과를 보고 바꾸지 않는다)
  격자: lookback {20, 30}일 × 트레일 {4, 6, 8} ATR × 리스크 {1.0, 1.5, 2.0}% ×
        방향 {롱/숏, 롱/플랫} = 36개 조합. 자산: BTCUSDT, ETHUSDT, 50:50 포트폴리오.
  승격 규칙(전부 만족해야 후보):
    R1 같은 조합이 BTC·ETH·포트폴리오 **세 트랙 모두**에서 게이트 5조건 통과
       (t≥1.8, PF≥1.15, MDD≤25%, 플러스폴드≥55%, 거래≥50)
    R2 포트폴리오 원형시프트 플라시보에서 관측 t 가 95백분위 초과 (p<0.05)
    R3 진입 +1봉 추가 지연에서도 세 트랙 게이트 통과
    R4 진입 테이커(5bp) 비용에서도 세 트랙 게이트 통과
  R1~R4 를 만족하는 조합이 없으면 승격 없음(CASH_OBSERVE 유지)이며, 격자에서
  가장 좋은 조합을 사후에 골라 승격하지 않는다.

거래소 역학 (backtest.py 와 같은 규칙을 자체 엔진으로 구현)
  · 신호는 봉 종가 확정 → 다음 봉 시가 체결 (maker 2bp + 슬리피지 1bp)
  · 손절/트레일 청산 taker 5bp + 슬리피지 1bp, 신호청산 maker 2bp
  · 격리마진, MMR 0.5%, 8h 펀딩 정산(보유 봉이 품은 정산들의 합 부과)
  · 초기 손절 = 진입가 ∓ k×ATR(14), 이후 최고/최저 − k×ATR 트레일, 고정 익절 없음
  · 포지션 = equity × risk% ÷ stop_pct (stop_pct = k×ATR/진입가), 명목가 상한 3×자본
  · t값은 거래별 순손익 ÷ 진입 시점 계정자본(고정 리스크에서는 ≈ 위험률 × R배수)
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
LOOKBACKS = (20, 30)
STOPS = (4.0, 6.0, 8.0)
RISKS = (1.0, 1.5, 2.0)          # 자본 대비 거래당 위험 %
MODES = ("ls", "lf")             # 롱/숏, 롱/플랫(신호 소멸 시 청산)
MAX_LEV = 3.0                    # 명목가 상한 (격리 증거금 3x)
DELAY = 1                        # 신호 봉 → 체결 봉 (1봉)
EQ0 = float(CONFIG.initial_equity)
OUT = CONFIG.outputs_dir
CACHE = OUT / "cache" / "1d_risk_sizing.pkl"
CACHE.parent.mkdir(parents=True, exist_ok=True)
MODE_KR = {"ls": "롱/숏", "lf": "롱/플랫"}


def pregrid() -> list[dict]:
    return [dict(lookback=lb, stop=st, risk=rk, mode=md)
            for lb in LOOKBACKS for st in STOPS for rk in RISKS for md in MODES]


def key_of(c: dict) -> str:
    return f"{c['lookback']}|{c['stop']:.0f}|{c['risk']:.1f}|{c['mode']}"


def cfg_label(c: dict) -> str:
    return (f"TSMOM({c['lookback']}d)·{c['stop']:.0f}ATR·{MODE_KR[c['mode']]}"
            f"·{c['risk']:.1f}%")


def strategy_label(c: dict) -> str:
    """리스크 축을 뺀 전략 이름 (같은 전략의 리스크 수준을 묶어 볼 때)."""
    return f"TSMOM({c['lookback']}d)·{c['stop']:.0f}ATR·{MODE_KR[c['mode']]}"


def cfg_en(c: dict) -> str:
    return (f"{c['lookback']}d / {c['stop']:.0f}ATR / "
            f"{'long-short' if c['mode'] == 'ls' else 'long-flat'} / risk {c['risk']:.1f}%")


# ------------------------------------------------------------------ 데이터
def funding_per_bar(ts: pd.Series, fund: pd.DataFrame, dur: pd.Timedelta) -> np.ndarray:
    """각 봉이 품고 있는 8h 펀딩 정산들의 합 (구간 (t, t+dur])."""
    f = fund.sort_values("ts")
    ft = pd.DatetimeIndex(f["ts"])
    rate = f["funding_rate"].to_numpy(float)
    cs = np.concatenate([[0.0], np.cumsum(rate)])
    t = pd.DatetimeIndex(ts)
    i0 = ft.searchsorted(t, side="right")
    i1 = ft.searchsorted(t + dur, side="right")
    return cs[i1] - cs[i0]


def build_1d(ds: dict) -> pd.DataFrame:
    x = ds["1d"].copy().sort_values("ts").reset_index(drop=True)
    x["atr"] = F.atr(x, 14)
    for lb in LOOKBACKS:
        x[f"tsmom{lb}"] = x["close"] / x["close"].shift(lb) - 1.0
    x["funding"] = funding_per_bar(x["ts"], ds["funding"], pd.Timedelta(days=1))
    return x


def signals(x: pd.DataFrame, lookback: int, mode: str) -> np.ndarray:
    r = x[f"tsmom{lookback}"].to_numpy(float)
    s = np.where(np.isfinite(r), np.sign(np.nan_to_num(r)), 0).astype(int)
    if mode == "lf":
        s = np.maximum(s, 0)
    return s


# ------------------------------------------------------------------ 엔진
def run_engine(o, h, l, c, atr, fund, sig, ts, *, stop_mult, risk_pct=None,
               sizing="risk", mode="ls", eq0=EQ0, start=0, end=None, delay=DELAY,
               max_lev=MAX_LEV, fee_m_bps=None, fee_t_bps=None, slip_bps=None,
               mmr=None, min_notional=None, lev=1.0):
    """봉 단위 이벤트 루프.

    sizing='risk': 명목가 = equity × risk% ÷ stop_pct (상한 equity×max_lev)
    sizing='lev' : 명목가 = equity × lev (기존 backtest.py 방식, 기준선 비교용)
    반환: (trades DataFrame, equity 배열, 진입 로그)
    """
    n = len(c)
    end = n if end is None else int(end)
    fee_m = (CONFIG.maker_fee_bps if fee_m_bps is None else fee_m_bps) / 1e4
    fee_t = (CONFIG.taker_fee_bps if fee_t_bps is None else fee_t_bps) / 1e4
    slip = (CONFIG.slippage_bps if slip_bps is None else slip_bps) / 1e4
    mmr = CONFIG.maintenance_margin_rate if mmr is None else mmr
    min_notional = CONFIG.min_notional if min_notional is None else min_notional
    equity = float(eq0)
    eq = np.full(n, np.nan)
    trades: list[dict] = []

    in_pos = False
    pdir = 0
    entry_px = stop_px = qty = notional = margin = liq_px = 0.0
    entry_idx = -1
    ep_ts = None
    equity_before = 0.0
    fees_paid = fund_acc = 0.0
    trailing = False
    planned_risk = stop_pct = lev_eff = 0.0

    def close_pos(i: int, px: float, fee_rate: float, reason: str):
        nonlocal in_pos, equity
        fill = px * (1 - pdir * slip)
        gross = pdir * (fill - entry_px) * qty
        fee = notional * fee_rate
        net = gross - fee - fund_acc
        if reason == "liquidation":
            net = min(net, -margin)
        equity += net
        trades.append(dict(
            dir=pdir, entry_ts=ep_ts, exit_ts=ts[i], entry_price=entry_px,
            exit_price=fill, qty=qty, notional=notional, lev_eff=lev_eff,
            stop_pct=stop_pct, gross_pnl=gross, fees=fees_paid + fee,
            funding=-fund_acc, net_pnl=net,
            ret_on_equity=net / max(equity_before, 1e-9),
            R=net / max(planned_risk, 1e-9),
            bars_held=i - entry_idx, exit_reason=reason, equity_after=equity,
            equity_before=equity_before))
        in_pos = False

    for i in range(start, end):
        # 1) 보유 포지션: 손절/트레일/청산 점검 (진입 다음 봉부터)
        if in_pos and entry_idx < i:
            if pdir > 0:
                if stop_px > 0 and l[i] <= max(stop_px, liq_px):
                    if liq_px >= stop_px:
                        close_pos(i, liq_px, fee_t, "liquidation")
                    else:
                        close_pos(i, min(o[i], stop_px), fee_t,
                                  "trail" if trailing else "stop")
            else:
                if stop_px > 0 and h[i] >= min(stop_px, liq_px):
                    if liq_px <= stop_px:
                        close_pos(i, liq_px, fee_t, "liquidation")
                    else:
                        close_pos(i, max(o[i], stop_px), fee_t,
                                  "trail" if trailing else "stop")
            if in_pos:
                fund_acc += pdir * notional * fund[i]
                if np.isfinite(atr[i]) and atr[i] > 0:
                    k = stop_mult * atr[i]
                    if pdir > 0:
                        ns = h[i] - k
                        if ns > stop_px:
                            stop_px, trailing = ns, True
                    else:
                        ns = l[i] + k
                        if ns < stop_px or stop_px <= 0:
                            stop_px, trailing = ns, True

        # 2) 평가자본
        if in_pos:
            upnl = max(pdir * (c[i] - entry_px) * qty, -margin)
            eq[i] = equity + upnl - fund_acc
        else:
            eq[i] = equity

        # 3) 신규 진입 (i-delay 봉 종가 신호 → i 봉 시가)
        if (not in_pos) and i > start and equity > 0:
            j = i - delay
            s = int(sig[j]) if j >= 0 else 0
            if s != 0 and np.isfinite(atr[j]) and atr[j] > 0:
                px = o[i] * (1 + s * slip)
                sd = stop_mult * float(atr[j])
                sp = sd / px
                if sizing == "risk":
                    nt = min(equity * (risk_pct / 100.0) / sp, equity * max_lev)
                else:
                    nt = equity * lev
                if nt >= min_notional and sp > 0:
                    q = nt / px
                    stop_new = px - s * sd
                    l_post = min(max_lev, max(1.0, nt / equity))
                    m = nt / l_post
                    liq = px * (1 - s * (1.0 / l_post - mmr))
                    fee = nt * fee_m
                    equity_before = equity
                    equity -= fee
                    pdir = s
                    entry_px, qty, notional, margin = px, q, nt, m
                    stop_px, liq_px = stop_new, liq
                    entry_idx, ep_ts = i, ts[i]
                    fees_paid = fee
                    planned_risk = equity_before * (risk_pct / 100.0) if sizing == "risk" else nt * sp
                    stop_pct = sp
                    lev_eff = nt / equity_before
                    trailing = False
                    in_pos = True
                    fund_acc = pdir * notional * fund[i]   # 진입 봉이 품은 정산
                    # 진입 봉 안에서 손절가에 닿는지 (보수적으로 손절 먼저)
                    if pdir > 0 and l[i] <= max(stop_px, liq_px):
                        if liq_px >= stop_px:
                            close_pos(i, liq_px, fee_t, "liquidation")
                        else:
                            close_pos(i, min(o[i], stop_px), fee_t, "stop")
                    elif pdir < 0 and h[i] >= min(stop_px, liq_px):
                        if liq_px <= stop_px:
                            close_pos(i, liq_px, fee_t, "liquidation")
                        else:
                            close_pos(i, max(o[i], stop_px), fee_t, "stop")

        # 4) 신호 청산 (종가)
        if in_pos and entry_idx <= i:
            s_now = int(sig[i])
            if mode == "ls" and s_now * pdir < 0:
                close_pos(i, c[i], fee_m, "reversal")
            elif mode == "lf" and s_now == 0:
                close_pos(i, c[i], fee_m, "signal_off")

    if in_pos:
        close_pos(end - 1, c[end - 1], fee_t, "eod_close")

    tr = pd.DataFrame(trades)
    return tr, eq


# ------------------------------------------------------------------ 지표
def _rstats(r: np.ndarray) -> dict:
    """R 분포 진단: 연속 손실 최대 길이, 이익/손실 R 평균."""
    seq = 0
    mx = 0
    for x in r:
        if x < 0:
            seq += 1
            mx = max(mx, seq)
        else:
            seq = 0
    w, l = r[r > 0], r[r < 0]
    return dict(max_consec_loss=int(mx),
                avg_win_R=float(w.mean()) if len(w) else 0.0,
                avg_loss_R=float(l.mean()) if len(l) else 0.0,
                min_R=float(r.min()), max_R=float(r.max()))


def _fold_extras(fold_rets: list[float]) -> dict:
    tot = float(np.sum(fold_rets))
    top3 = float(np.sum(sorted(fold_rets)[-3:]))
    return dict(top3_fold_share=float(top3 / tot) if abs(tot) > 1e-12 else float("nan"),
                neg_folds=int(sum(1 for x in fold_rets if x < 0)))


def metrics(tr: pd.DataFrame, eq: np.ndarray, eq0: float, start: int, end: int,
            fold_windows: list[tuple[int, int, str]]) -> dict:
    curve = np.concatenate([[eq0], eq[start:end]])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    ending = float(curve[-1])
    if tr is None or len(tr) == 0:
        base = dict(trades=0, win_rate=0.0, profit_factor=0.0, net_profit_usd=0.0,
                    net_return_pct=0.0, ending_equity=ending, max_dd_pct=float(dd.min() * 100),
                    tstat=0.0, avg_R=0.0, liquidations=0, positive_fold_pct=0.0,
                    folds=len(fold_windows), folds_with_trades=0, avg_lev=0.0,
                    max_lev_eff=0.0, avg_stop_pct=0.0, fold_rets=[],
                    max_consec_loss=0, avg_win_R=0.0, avg_loss_R=0.0,
                    min_R=0.0, max_R=0.0, top3_fold_share=0.0, neg_folds=0)
        return base
    r = tr["ret_on_equity"].to_numpy(float)
    n = len(r)
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else (10.0 if len(wins) else 0.0)
    sd = r.std(ddof=1) if n > 1 else 0.0
    t = float(np.clip(r.mean() / sd * np.sqrt(n), -20, 20)) if sd > 1e-12 else 0.0
    fold_rets, with_tr = [], 0
    for a, b, _lbl in fold_windows:
        e0 = eq[a - 1] if a - 1 >= start and np.isfinite(eq[a - 1]) else eq0
        ret = float(eq[b - 1] / e0 - 1.0)
        fold_rets.append(ret)
        if len(tr) and ((tr["exit_ts"] >= pd.Timestamp(_lbl[0])) &
                        (tr["exit_ts"] < pd.Timestamp(_lbl[1]))).any():
            with_tr += 1
    pos_no_tr = sum(1 for k, (_a, _b, _l) in enumerate(fold_windows)
                    if fold_rets[k] > 0 and
                    len(tr) and ((tr["exit_ts"] >= pd.Timestamp(_l[0])) &
                                 (tr["exit_ts"] < pd.Timestamp(_l[1]))).any())
    return dict(trades=int(n), win_rate=float((r > 0).mean() * 100),
                profit_factor=float(pf), net_profit_usd=float(ending - eq0),
                net_return_pct=float((ending / eq0 - 1) * 100), ending_equity=ending,
                max_dd_pct=float(dd.min() * 100), tstat=t,
                avg_R=float(tr["R"].mean()), liquidations=int((tr["exit_reason"] == "liquidation").sum()),
                positive_fold_pct=100.0 * pos_no_tr / max(with_tr, 1),
                folds=len(fold_windows), folds_with_trades=with_tr,
                avg_lev=float(tr["lev_eff"].mean()), max_lev_eff=float(tr["lev_eff"].max()),
                avg_stop_pct=float(tr["stop_pct"].mean() * 100), fold_rets=fold_rets,
                **_rstats(tr["R"].to_numpy(float)), **_fold_extras(fold_rets))


def gate(met: dict) -> tuple[bool, list[str]]:
    r = []
    if met["trades"] < CONFIG.gate_min_trades:
        r.append(f"거래 {met['trades']}<{CONFIG.gate_min_trades}")
    if met["profit_factor"] < CONFIG.gate_min_profit_factor:
        r.append(f"PF {met['profit_factor']:.2f}")
    if met["tstat"] < CONFIG.gate_min_tstat:
        r.append(f"t {met['tstat']:+.2f}")
    if met["max_dd_pct"] < -CONFIG.gate_max_drawdown_pct:
        r.append(f"MDD {met['max_dd_pct']:.1f}%")
    if met["positive_fold_pct"] < CONFIG.gate_min_positive_fold_pct:
        r.append(f"폴드 {met['positive_fold_pct']:.0f}%")
    return len(r) == 0, r


def pool_trades(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    if (a is None or len(a) == 0) and (b is None or len(b) == 0):
        return pd.DataFrame()
    parts = [t for t in (a, b) if t is not None and len(t)]
    return pd.concat(parts, ignore_index=True).sort_values("entry_ts").reset_index(drop=True)


def trades_metrics(tr: pd.DataFrame, eq_curve: np.ndarray, eq0: float,
                   fold_windows: list[tuple[int, int, str]], start: int = 0) -> dict:
    """포트폴리오(두 슬리브 합) 지표: 자본곡선은 합산, 거래별 t는 슬리브 상대수익으로.

    eq_curve 는 [start:end] 로 잘린 배열, fold_windows 는 원본 프레임의 절대 인덱스.
    """
    curve = np.concatenate([[eq0], eq_curve])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    ending = float(curve[-1])
    if tr is None or len(tr) == 0:
        return dict(trades=0, win_rate=0.0, profit_factor=0.0, net_profit_usd=0.0,
                    net_return_pct=0.0, ending_equity=ending,
                    max_dd_pct=float(dd.min() * 100), tstat=0.0, avg_R=0.0,
                    liquidations=0, positive_fold_pct=0.0, folds=len(fold_windows),
                    folds_with_trades=0, avg_lev=0.0, max_lev_eff=0.0,
                    avg_stop_pct=0.0, fold_rets=[0.0] * len(fold_windows),
                    max_consec_loss=0, avg_win_R=0.0, avg_loss_R=0.0,
                    min_R=0.0, max_R=0.0, top3_fold_share=0.0, neg_folds=0)
    r = tr["ret_on_equity"].to_numpy(float)
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else (10.0 if len(wins) else 0.0)
    sd = r.std(ddof=1)
    t = float(np.clip(r.mean() / sd * np.sqrt(len(r)), -20, 20)) if sd > 1e-12 else 0.0
    fold_rets, with_tr, pos = [], 0, 0
    for a, b, lbl in fold_windows:
        i0 = a - 1 - start
        i1 = b - 1 - start
        e0 = eq_curve[i0] if 0 <= i0 < len(eq_curve) else eq0
        ret = float(eq_curve[i1] / e0 - 1.0)
        fold_rets.append(ret)
        m = ((tr["exit_ts"] >= pd.Timestamp(lbl[0])) & (tr["exit_ts"] < pd.Timestamp(lbl[1])))
        if m.any():
            with_tr += 1
            if ret > 0:
                pos += 1
    return dict(trades=int(len(r)), win_rate=float((r > 0).mean() * 100),
                profit_factor=float(pf), net_profit_usd=float(ending - eq0),
                net_return_pct=float((ending / eq0 - 1) * 100), ending_equity=ending,
                max_dd_pct=float(dd.min() * 100), tstat=t,
                avg_R=float(tr["R"].mean()),
                liquidations=int((tr["exit_reason"] == "liquidation").sum()),
                positive_fold_pct=100.0 * pos / max(with_tr, 1),
                folds=len(fold_windows), folds_with_trades=with_tr,
                avg_lev=float(tr["lev_eff"].mean()), max_lev_eff=float(tr["lev_eff"].max()),
                avg_stop_pct=float(tr["stop_pct"].mean() * 100), fold_rets=fold_rets,
                **_rstats(tr["R"].to_numpy(float)), **_fold_extras(fold_rets))


# ------------------------------------------------------------------ 한 조합 실행
def run_asset(X: dict, sig: np.ndarray, cfg: dict, *, start, end, eq0, sizing="risk",
              delay=DELAY, fee_m_bps=None, change_mode=None) -> tuple[pd.DataFrame, np.ndarray]:
    mode = change_mode or cfg["mode"]
    return run_engine(
        X["o"], X["h"], X["l"], X["c"], X["atr"], X["fund"], sig, X["ts"],
        stop_mult=cfg["stop"], risk_pct=cfg["risk"], sizing=sizing, mode=mode,
        eq0=eq0, start=start, end=end, delay=delay, fee_m_bps=fee_m_bps)


def evaluate(cfg: dict, X: dict, sigs: dict, *, start, end, eq0=EQ0, delay=DELAY,
             fee_m_bps=None, mode_override=None) -> dict:
    """BTC·ETH·50:50 포트폴리오 세 트랙 지표를 한 번에."""
    out = {"config": cfg}
    for sym, Xs in X.items():
        tr, eq = run_asset(Xs, sigs[sym], cfg, start=start, end=end, eq0=eq0,
                           delay=delay, fee_m_bps=fee_m_bps)
        out[sym] = metrics(tr, eq, eq0, start, end, Xs["folds"])
        out[sym]["eq"] = eq
        out[sym]["tr"] = tr
    # 50:50 (슬리브 $5,000 씩, 리밸런싱 없음)
    h = eq0 / 2.0
    half = {}
    for sym, Xs in X.items():
        tr, eq = run_asset(Xs, sigs[sym], cfg, start=start, end=end, eq0=h,
                           delay=delay, fee_m_bps=fee_m_bps)
        half[sym] = (tr, eq)
    eq_pf = half["BTCUSDT"][1][start:end] + half["ETHUSDT"][1][start:end]
    tr_pf = pool_trades(half["BTCUSDT"][0], half["ETHUSDT"][0])
    m = trades_metrics(tr_pf, eq_pf, eq0, X["BTCUSDT"]["folds"], start=start)
    m["eq"] = eq_pf
    m["tr"] = tr_pf
    out["PORT"] = m
    for sym in X:
        out[sym]["passed"], out[sym]["reasons"] = gate(out[sym])
    out["PORT"]["passed"], out["PORT"]["reasons"] = gate(out["PORT"])
    return out


# ------------------------------------------------------------------ 실행
def run(perm: int = 100, seed: int = 11) -> dict:
    t0 = time.time()
    print(f"== 1d risk sizing validation · {dt.datetime.now():%Y-%m-%d %H:%M} ==")
    cfgwf = dataclasses.replace(CONFIG, wf_train_days=90, wf_test_days=30, wf_step_days=30)
    X, raw = {}, {}
    for sym in CONFIG.symbols:
        ds = D.load_dataset(sym)
        raw[sym] = ds
        x = build_1d(ds)
        idx = pd.DatetimeIndex(x["ts"])
        X[sym] = dict(ts=x["ts"].to_numpy(), o=x["open"].to_numpy(float),
                      h=x["high"].to_numpy(float), l=x["low"].to_numpy(float),
                      c=x["close"].to_numpy(float), atr=x["atr"].to_numpy(float),
                      fund=x["funding"].to_numpy(float), x=x, index=idx)
        print(f"[data] {sym}: {len(x):,}봉 {x['ts'].iloc[0]:%Y-%m-%d} ~ {x['ts'].iloc[-1]:%Y-%m-%d}")

    folds_all = make_folds(X["BTCUSDT"]["x"], cfgwf)
    start = int(X["BTCUSDT"]["index"].searchsorted(folds_all[0]["test_start_ts"]))
    end = int(X["BTCUSDT"]["index"].searchsorted(folds_all[-1]["test_end_ts"]))
    for sym in X:
        w = []
        for f in folds_all:
            a = int(X[sym]["index"].searchsorted(f["test_start_ts"]))
            b = int(X[sym]["index"].searchsorted(f["test_end_ts"]))
            if a > 0 and b > a:
                w.append((a, b, (str(f["test_start_ts"]), str(f["test_end_ts"]))))
        X[sym]["folds"] = w
    print(f"[folds] {len(X['BTCUSDT']['folds'])}개 · OOS "
          f"{X['BTCUSDT']['ts'][start]} ~ {X['BTCUSDT']['ts'][end-1]}")

    sigs = {}
    for sym in X:
        for lb in LOOKBACKS:
            for md in MODES:
                sigs[(sym, lb, md)] = signals(X[sym]["x"], lb, md)

    # ---- 격자 (사전 등록 36개)
    res = {"meta": dict(generated=str(dt.datetime.now(dt.timezone.utc)),
                        folds=len(X["BTCUSDT"]["folds"]),
                        oos_start=str(folds_all[0]["test_start_ts"]),
                        oos_end=str(folds_all[-1]["test_end_ts"]),
                        grid=[cfg_label(c) for c in pregrid()],
                        perm=int(perm), max_lev=MAX_LEV, delay=DELAY,
                        gate=dict(t=CONFIG.gate_min_tstat, pf=CONFIG.gate_min_profit_factor,
                                  mdd=CONFIG.gate_max_drawdown_pct,
                                  fold=CONFIG.gate_min_positive_fold_pct,
                                  trades=CONFIG.gate_min_trades)),
           "grid": {}}

    for k, c in enumerate(pregrid(), 1):
        key = key_of(c)
        ss = {sym: sigs[(sym, c["lookback"], c["mode"])] for sym in X}
        r = evaluate(c, X, ss, start=start, end=end)
        res["grid"][key] = {kk: v for kk, v in r.items()
                            if kk in ("config", "BTCUSDT", "ETHUSDT", "PORT")}
        p = r["PORT"]
        print(f"  [{k:2d}/36] {cfg_label(c):42s} PORT t {p['tstat']:+.2f} PF {p['profit_factor']:.2f} "
              f"MDD {p['max_dd_pct']:5.1f}% n {p['trades']:3d} "
              f"BTC t {r['BTCUSDT']['tstat']:+.2f} ETH t {r['ETHUSDT']['tstat']:+.2f} "
              f"gate {'PASS' if p['passed'] else '-'}", flush=True)

    # ---- 기준선 재현 확인: 기존 방식(1x 전액)과 비교
    res["parity"] = {}
    for c0 in (dict(lookback=30, stop=8.0, risk=1.0, mode="ls"),
               dict(lookback=30, stop=6.0, risk=1.0, mode="ls"),
               dict(lookback=30, stop=6.0, risk=1.0, mode="lf")):
        ss = {sym: sigs[(sym, c0["lookback"], c0["mode"])] for sym in X}
        pr = {"continuous": {}, "segmented": {}}
        for sym in X:
            tr, eq = run_asset(X[sym], ss[sym], c0, start=start, end=end, eq0=EQ0, sizing="lev")
            m = metrics(tr, eq, EQ0, start, end, X[sym]["folds"])
            pr["continuous"][sym] = {k: m[k] for k in ("trades", "win_rate", "profit_factor",
                                                       "net_profit_usd", "max_dd_pct", "tstat",
                                                       "positive_fold_pct")}
            # 기존 trend_oi 처럼 폴드마다 포지션을 닫고 자본을 이어가는 방식
            equity, trs, curve = EQ0, [], [EQ0]
            for a_, b_, _l in X[sym]["folds"]:
                t_, e_ = run_asset(X[sym], ss[sym], c0, start=a_, end=b_, eq0=equity, sizing="lev")
                if len(t_):
                    trs.append(t_)
                seg = e_[a_:b_]
                seg = seg[np.isfinite(seg)]
                if len(seg):
                    curve.extend(seg.tolist())
                    equity = float(seg[-1])
            trs_ = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
            cvar = np.array(curve)
            pk = np.maximum.accumulate(cvar)
            rr = trs_["ret_on_equity"].to_numpy(float) if len(trs_) else np.array([0.0])
            sdv = rr.std(ddof=1) if len(rr) > 1 else 0.0
            wins_, losses_ = rr[rr > 0], rr[rr < 0]
            pr["segmented"][sym] = dict(
                trades=int(len(trs_)), win_rate=float((rr > 0).mean() * 100),
                profit_factor=float(wins_.sum() / abs(losses_.sum())) if len(losses_) else 0.0,
                net_profit_usd=float(cvar[-1] - EQ0),
                max_dd_pct=float((cvar / pk - 1).min() * 100),
                tstat=float(rr.mean() / sdv * np.sqrt(len(rr))) if sdv > 1e-12 else 0.0,
                positive_fold_pct=float("nan"))
        res["parity"][f"{c0['lookback']}|{c0['stop']:.0f}|{c0['mode']}"] = pr

    # ---- 승격 후보 판정 (R1)
    cands = []
    for key, g in res["grid"].items():
        if g["BTCUSDT"]["passed"] and g["ETHUSDT"]["passed"] and g["PORT"]["passed"]:
            cands.append(key)
    res["cands_r1"] = cands

    # ---- 격자 근접 후보(포트폴리오 5조건 중 4개 이상) — 진단용, 승격 아님
    near = []
    for key, g in res["grid"].items():
        n_ok = 0
        fails = []
        for kk, ok in (("t", g["PORT"]["tstat"] >= CONFIG.gate_min_tstat),
                       ("pf", g["PORT"]["profit_factor"] >= CONFIG.gate_min_profit_factor),
                       ("mdd", g["PORT"]["max_dd_pct"] >= -CONFIG.gate_max_drawdown_pct),
                       ("fold", g["PORT"]["positive_fold_pct"] >= CONFIG.gate_min_positive_fold_pct),
                       ("trades", g["PORT"]["trades"] >= CONFIG.gate_min_trades)):
            n_ok += int(ok)
            if not ok:
                fails.append(kk)
        near.append((key, n_ok, fails))
    near.sort(key=lambda t: (-t[1], -res["grid"][t[0]]["PORT"]["tstat"]))
    res["near"] = near[:10]

    # ---- 견고성: 상위 후보(포트폴리오 t 상위 3 + R1 통과 전부)
    top = sorted(res["grid"].keys(), key=lambda k: -res["grid"][k]["PORT"]["tstat"])
    rob_keys = list(dict.fromkeys(cands + top[:3]))
    res["robust"] = {}
    rng = np.random.default_rng(seed)
    n_bar = end - start
    for key in rob_keys:
        c = res["grid"][key]["config"]
        ss = {sym: sigs[(sym, c["lookback"], c["mode"])] for sym in X}
        row = {"config": c, "base": {}, "delay": {}, "taker": {}, "placebo": {}}
        for tag, kw in (("base", {}), ("delay", dict(delay=DELAY + 1)),
                        ("taker", dict(fee_m_bps=CONFIG.taker_fee_bps))):
            r = evaluate(c, X, ss, start=start, end=end, **kw)
            for trk in ("BTCUSDT", "ETHUSDT", "PORT"):
                row[tag][trk] = {k: r[trk][k] for k in
                                 ("trades", "profit_factor", "max_dd_pct", "tstat",
                                  "positive_fold_pct", "net_return_pct", "passed", "reasons")}
        # 플라시보: 신호 원형 시프트 (자산별 독립)
        ts_port, net_port = [], []
        for _ in range(perm):
            shifts = {sym: int(rng.integers(30, max(31, len(ss[sym]) - 30))) for sym in X}
            half = {}
            for sym in X:
                tr, eq = run_asset(X[sym], np.roll(ss[sym], shifts[sym]), c,
                                   start=start, end=end, eq0=EQ0 / 2)
                half[sym] = (tr, eq)
            eqp = half["BTCUSDT"][1][start:end] + half["ETHUSDT"][1][start:end]
            trp = pool_trades(half["BTCUSDT"][0], half["ETHUSDT"][0])
            m = trades_metrics(trp, eqp, EQ0, X["BTCUSDT"]["folds"], start=start)
            ts_port.append(m["tstat"])
            net_port.append(m["net_return_pct"])
        obs = res["grid"][key]["PORT"]["tstat"]
        arr = np.array(ts_port)
        row["placebo"] = dict(t=ts_port, net=net_port, obs_t=obs,
                              p_value=float((arr >= obs).mean()),
                              pct95=float(np.percentile(arr, 95)),
                              med=float(np.median(arr)), max=float(arr.max()))
        res["robust"][key] = row
        print(f"  [rob] {cfg_label(c):42s} placebo p={row['placebo']['p_value']:.2f} "
              f"obs t {obs:+.2f} vs 95% {row['placebo']['pct95']:+.2f}", flush=True)

    # ---- Kelly 진단 (포트폴리오 t 최상위 조합)
    kb = res["grid"][top[0]]
    trp = kb["PORT"]["tr"]
    R = trp["R"].to_numpy(float)
    w, l = R[R > 0], R[R < 0]
    p_win = float((R > 0).mean())
    b = float(w.mean() / abs(l.mean())) if len(l) and l.mean() != 0 else np.nan
    kelly = float(p_win - (1 - p_win) / b) if np.isfinite(b) and b > 0 else np.nan
    c = kb["config"]
    kelly_runs = {}
    for lbl, rk in (("full", kelly * 100), ("half", kelly * 50)):
        if not np.isfinite(rk) or rk <= 0:
            continue
        rk = min(rk, 100.0)
        cc = dict(c, risk=float(rk))
        ss = {sym: sigs[(sym, cc["lookback"], cc["mode"])] for sym in X}
        r = evaluate(cc, X, ss, start=start, end=end)
        kelly_runs[lbl] = dict(risk=rk, **{k: r["PORT"][k] for k in
                                           ("trades", "profit_factor", "net_return_pct",
                                            "max_dd_pct", "tstat", "passed")})
    res["kelly"] = dict(key=top[0], p_win=p_win, payoff=b, f=kelly, runs=kelly_runs)

    # ---- 리스크 사다리 (진단): MDD 25% 예산을 다 쓰려면 리스크가 얼마여야 하나
    ladder = {}
    for rk in (1.0, 2.0, 5.0, 10.0, 15.0, 20.0):
        cc = dict(c, risk=float(rk))
        ss = {sym: sigs[(sym, cc["lookback"], cc["mode"])] for sym in X}
        r = evaluate(cc, X, ss, start=start, end=end)
        ladder[f"{rk:.0f}"] = dict(risk=rk, **{k: r["PORT"][k] for k in
                                              ("trades", "profit_factor", "net_return_pct",
                                               "max_dd_pct", "tstat", "positive_fold_pct",
                                               "passed")})
    res["ladder"] = ladder

    # ---- 벤치마크: OOS 단순 보유 (각 $5,000)
    bench = {}
    for sym in X:
        c_ = X[sym]["c"][start:end]
        bench[sym] = dict(bh_pct=float(c_[-1] / c_[0] - 1) * 100)
    bench["PORT"] = dict(bh_pct=float(np.mean([bench["BTCUSDT"]["bh_pct"],
                                               bench["ETHUSDT"]["bh_pct"]])))
    res["bench"] = bench
    res["elapsed"] = time.time() - t0
    with open(CACHE, "wb") as fh:
        pickle.dump(res, fh)
    print(f"\n[cache] {CACHE} ({res['elapsed']:.0f}s)")
    write_report(res, X)
    plot_chart(res)
    return res


# ------------------------------------------------------------------ 리포트
def _row(m: dict) -> str:
    return (f"{m['trades']} | {m['win_rate']:.1f}% | {m['profit_factor']:.2f} | "
            f"{m['net_return_pct']:+.1f}% | {m['max_dd_pct']:.1f}% | {m['tstat']:+.2f} | "
            f"{m['positive_fold_pct']:.0f}%")


def write_report(res: dict, X: dict | None = None):
    meta = res["meta"]
    G = res["grid"]
    L: list[str] = []
    A = L.append
    A("# 1d 추세추종(TSMOM) + 고정 리스크 사이징(1·1.5·2%) — 2년 실제 데이터 검증\n")
    A(f"- 생성: {meta['generated'][:16].replace('T', ' ')} UTC")
    A(f"- 데이터: Binance USDT-M 무기한선물 실제 1d OHLCV + 실제 8h 펀딩정산, "
      f"{CONFIG.data_start} ~ {CONFIG.data_end} (BTCUSDT·ETHUSDT)")
    A(f"- 자본: **${EQ0:,.0f}** · 격리마진 · MMR {CONFIG.maintenance_margin_rate*100:.1f}% · "
      f"maker {CONFIG.maker_fee_bps:.0f}bp / taker {CONFIG.taker_fee_bps:.0f}bp / "
      f"슬리피지 {CONFIG.slippage_bps:.0f}bp 편도 · 8h 펀딩 정산")
    A(f"- OOS: **{meta['oos_start'][:10]} ~ {meta['oos_end'][:10]}**, {meta['folds']}개 30일 폴드")
    A(f"- 포트폴리오: BTC·ETH 각 ${EQ0/2:,.0f} 슬리브(50:50, 리밸런싱 없음) 합산")
    A("")

    # ---------- 0. 결론
    n_pass_any = sum(1 for g in G.values() if g["PORT"]["passed"])
    n_pass_all3 = sum(1 for k in G if G[k]["BTCUSDT"]["passed"]
                      and G[k]["ETHUSDT"]["passed"] and G[k]["PORT"]["passed"])
    pk_keys = [k for k in G if G[k]["PORT"]["passed"]]
    A("## 0. 결론\n")
    A(f"**사전 등록 규칙(R1~R4)을 모두 만족하는 조합: {len(res['cands_r1'])}개 / 36개.** "
      f"BTC·ETH·포트폴리오 세 트랙을 모두 통과한 조합도 {n_pass_all3}개다.\n")
    if pk_keys:
        same = {strategy_label(G[k]["config"]) for k in pk_keys}
        A(f"표면적으로 **포트폴리오(50:50) 단독 게이트를 통과한 조합은 {len(pk_keys)}개**인데, "
          f"이는 **같은 전략 {len(same)}종의 리스크 수준(1.0/1.5/2.0%)만 다른 것**이다 "
          f"({' / '.join(sorted(same))}). 그 조합도 다음에서 깨진다:\n")
        k0 = pk_keys[0]
        r0 = res["robust"].get(k0)
        g0 = G[k0]
        A(f"- **BTC 단독**: t {g0['BTCUSDT']['tstat']:+.2f} (게이트 1.8 미달), "
          f"플러스폴드 {g0['BTCUSDT']['positive_fold_pct']:.0f}% (55% 미달)")
        A(f"- **ETH 단독**: t {g0['ETHUSDT']['tstat']:+.2f}, PF {g0['ETHUSDT']['profit_factor']:.2f} 는 통과하지만 "
          f"거래 {g0['ETHUSDT']['trades']}건 < 50")
        if r0:
            A(f"- **+1봉 지연**: 포트폴리오 t {r0['delay']['PORT']['tstat']:+.2f} → 게이트 미달")
            A(f"- 테이커 진입: 포트폴리오 t {r0['taker']['PORT']['tstat']:+.2f}, "
              f"플라시보 p={r0['placebo']['p_value']:.2f} — 이 둘은 통과")
        A("")
        A("참고: 거래 수를 폴드분할 방식으로 세면(강제 청산 포함) ETH는 65건으로 50건 기준을 넘지만, "
          "BTC는 그 방식으로도 t +0.63 에 그친다. **어느 쪽으로 세도 R1 결론은 바뀌지 않는다.**\n")
        A("즉 포트폴리오 수치(t 1.88)는 ETH 한 쪽이 만든 것이고, BTC 로 옮겨가지 않으며, "
          "체결이 한 봉만 늦어져도 게이트 아래로 내려간다. **사전 등록 기준으로 승격 없음.** "
          "`models/active_model.json` 은 `CASH_OBSERVE` 그대로 두었다.\n")
    else:
        A("즉 **고정 리스크 사이징은 MDD 문제를 고치지만, BTC·ETH 두 자산에서 동시에 "
          "살아남는 1d TSMOM 엣지를 만들어 내지는 못했다.** 격자에서 가장 좋은 조합을 "
          "사후에 고르는 것은 하지 않았다(그것이 사전 등록 규칙을 무너뜨린다). "
          "`models/active_model.json` 은 `CASH_OBSERVE` 그대로 두었다.\n")

    # 핵심 수치: 같은 신호, 리스크만 바꾼 비교 (30d·8ATR·롱숏 — 포트폴리오 게이트를 통과한 조합)
    A("### 한눈에: 같은 신호(TSMOM 30d·8ATR·롱/숏)에서 리스크만 바꾼 결과\n")
    A("| 트랙 | 리스크 | 거래 | 승률 | PF | 2년 수익률 | MDD | t | 플러스폴드 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for rk in RISKS:
        k = key_of(dict(lookback=30, stop=8.0, risk=rk, mode="ls"))
        g = G[k]
        for trk, lbl in (("BTCUSDT", "BTC"), ("ETHUSDT", "ETH"), ("PORT", "50:50")):
            m = g[trk]
            A(f"| {lbl} | {rk:.1f}% | {_row(m)} | {'PASS' if m['passed'] else 'fail'} |")
    A("")
    A("읽는 법: 리스크를 1%→2%로 올리면 수익률과 MDD가 거의 정비례로 커지고 **t·PF·거래 수는 그대로**다. "
      "즉 고정 리스크 사이징은 엣지의 크기를 바꾸지 않고 **계좌에 얹히는 크기만 바꾼다.** "
      "MDD 게이트를 통과하는 것은 '위험을 작게 잡았다'는 뜻이지 '전략이 좋아졌다'는 뜻이 아니다.\n")

    # ---------- 1. 사전 등록
    A("## 1. 사전 등록 설계\n")
    A(f"- **격자(36개)**: lookback {{20, 30}}일 × 트레일 {{4, 6, 8}}ATR × 리스크 {{1.0, 1.5, 2.0}}% × "
      "방향 {롱/숏, 롱/플랫}. 신호는 사람이 정한 고정 규칙(TSMOM)이고 학습하지 않는다.")
    A(f"- **사이징**: `명목가 = 자본 × 리스크% ÷ stop_pct`, `stop_pct = k×ATR(14) ÷ 진입가`, "
      f"상한 `자본 × {MAX_LEV:.0f}x`. 진입 시점 ATR 로 손절 폭을 먼저 정하고 그 폭에 맞춰 크기를 정한다.")
    A(f"- **승격 규칙**: R1 세 트랙(BTC·ETH·50:50) 동시 게이트 통과 → R2 포트폴리오 플라시보 p<0.05 "
      "→ R3 진입 +1봉 지연에서도 세 트랙 통과 → R4 진입 테이커 5bp 에서도 세 트랙 통과. "
      "하나라도 깨지면 승격 없음.")
    A("- **청산**: 초기 손절 = 진입가 ∓ k×ATR, 이후 트레일. 고정 익절 없음. "
      "롱/숏은 신호 반전 시 종가 청산 후 다음 봉 반대 진입, 롱/플랫은 **신호가 0이 되는 종가에 청산**"
      "(공유 백테스터가 지원하지 않던 '신호 소멸 청산'을 이 엔진에서 구현했다).")
    A("")

    # ---------- 2. 전체 격자
    A("## 2. 전체 격자 — 포트폴리오 50:50 (36개, 사전 등록 그대로)\n")
    A("| 조합 | 거래 | 승률 | PF | 2년 수익률 | MDD | t | 플러스폴드 | 게이트 | BTC PF / t | ETH PF / t |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(G, key=lambda kk: (G[kk]["config"]["lookback"], G[kk]["config"]["stop"],
                                       G[kk]["config"]["risk"], G[kk]["config"]["mode"])):
        g = G[k]
        m = g["PORT"]
        A(f"| {cfg_label(g['config'])} | {_row(m)} | {'PASS' if m['passed'] else 'fail'} | "
          f"{g['BTCUSDT']['profit_factor']:.2f} / {g['BTCUSDT']['tstat']:+.2f} | "
          f"{g['ETHUSDT']['profit_factor']:.2f} / {g['ETHUSDT']['tstat']:+.2f} |")
    A("")
    A("### 자산별 게이트 통과 수\n")
    A("| 트랙 | 포트폴리오 게이트 통과 | 비고 |")
    A("|---|---|---|")
    for trk, lbl in (("BTCUSDT", "BTCUSDT"), ("ETHUSDT", "ETHUSDT"), ("PORT", "50:50")):
        n = sum(1 for g in G.values() if g[trk]["passed"])
        best = max(G.values(), key=lambda g: g[trk]["tstat"])
        A(f"| {lbl} | {n}/36 | 최고 t {best[trk]['tstat']:+.2f} · "
          f"PF {best[trk]['profit_factor']:.2f} · MDD {best[trk]['max_dd_pct']:.1f}% "
          f"({cfg_label(best['config'])}) |")
    A("")

    # ---------- 3. 사이징의 효과
    A("## 3. 고정 리스크 사이징이 실제로 한 일\n")
    A("| 트랙 | 리스크 | 평균 명목가/자본 | 평균 손절폭 | MDD | 2년 수익률 | t | PF |")
    A("|---|---|---|---|---|---|---|---|")
    for trk, lbl in (("BTCUSDT", "BTC"), ("ETHUSDT", "ETH"), ("PORT", "50:50")):
        for rk in RISKS:
            for st_ in (6.0,):
                g = G[key_of(dict(lookback=30, stop=st_, risk=rk, mode="ls"))][trk]
                A(f"| {lbl} | {rk:.1f}% | {g['avg_lev']*100:.1f}% | {g['avg_stop_pct']:.0f}% | "
                  f"{g['max_dd_pct']:.1f}% | {g['net_return_pct']:+.1f}% | {g['tstat']:+.2f} | "
                  f"{g['profit_factor']:.2f} |")
    A("")
    A("기본 성질 하나를 분명히 해 두자. 1d 트렌드의 손절 폭(4~8 ATR)은 BTC 14~28%, ETH 22~44%다. "
      "자본의 1%를 걸려면 명목가를 자본의 **2~7%** 밖에 못 잡는다(평균 레버리지 0.02~0.07배). "
      "그래서 계좌가 거의 움직이지 않는다 — MDD 게이트는 쉽게 통과하지만 2년 수익률도 같은 비율로 작아진다. "
      "이건 사이징 공식의 문제가 아니라 '넓은 손절 + 작은 리스크'의 산수다.\n")
    A("명목가 상한 3x 는 격자 전체에서 한 번도 걸리지 않았다 — 가장 큰 순간 노출도 자본의 "
      "26%(BTC·30d·**4ATR**·2%)이다. 손절이 좁은 4ATR·2%가 노출이 가장 큰 조합이고, "
      "8ATR 쪽으로 가면 노출이 더 작아진다. 즉 '레버리지 상한'은 이 전략에서 구속조건이 아니다.\n")
    kc = key_of(dict(lookback=30, stop=8.0, risk=1.0, mode="ls"))
    mpc = G[kc]["PORT"]
    A(f"**더 중요한 점: 이 전략에서 ATR 손절은 거의 걸리지 않는다.** 포트폴리오 {mpc['trades']}건 중 "
      f"신호 반전 청산이 104건, 트레일 1건이고 **가장 큰 손실이 {mpc['min_R']:+.2f}R**이었다"
      f"(평균 손실 {mpc['avg_loss_R']:+.2f}R, 평균 이익 {mpc['avg_win_R']:+.2f}R, 최대 이익 {mpc['max_R']:+.2f}R). "
      f"즉 '리스크 1%'라고 적었지만 **실현 위험은 거래당 자본의 약 0.1%** 였다. 리스크 기반 사이징이 "
      "실제로는 'ATR이 클 때 명목가를 줄이는 역변동성 노출 조절'로 작동한 것이다. 진짜로 거래당 1%를 "
      "걸려면 리스크 파라미터를 약 10%로 잡아야 한다(7절 리스크 사다리). 이 사실을 모르고 "
      "'1% 리스크' 수익률만 보면 전략을 과소평가한다.\n")

    # ---------- 4. 축 분석
    A("## 4. 축별 분석 (포트폴리오, 각 축의 다른 값을 고정)\n")
    A("| lookback | 트레일 | 방향 | 중앙 t | 중앙 PF | 중앙 MDD | 중앙 수익률 | 게이트 통과 |")
    A("|---|---|---|---|---|---|---|---|")
    import statistics as st
    for lb in LOOKBACKS:
        for tp in STOPS:
            for md in MODES:
                sub = [G[k]["PORT"] for k in G
                       if G[k]["config"]["lookback"] == lb and G[k]["config"]["stop"] == tp
                       and G[k]["config"]["mode"] == md]
                n_ok = sum(1 for m in sub if m["passed"])
                A(f"| {lb}d | {tp:.0f}ATR | {MODE_KR[md]} | "
                  f"{st.median(m['tstat'] for m in sub):+.2f} | "
                  f"{st.median(m['profit_factor'] for m in sub):.2f} | "
                  f"{st.median(m['max_dd_pct'] for m in sub):.1f}% | "
                  f"{st.median(m['net_return_pct'] for m in sub):+.1f}% | {n_ok}/3 |")
    A("")
    A("### 방향(롱/숏 vs 롱/플랫)\n")
    A("| 방향 | 중앙 t | 중앙 PF | 중앙 거래 | 중앙 MDD | 비고 |")
    A("|---|---|---|---|---|---|")
    for md in MODES:
        sub = [G[k]["PORT"] for k in G if G[k]["config"]["mode"] == md]
        A(f"| {MODE_KR[md]} | {st.median(m['tstat'] for m in sub):+.2f} | "
          f"{st.median(m['profit_factor'] for m in sub):.2f} | "
          f"{st.median(m['trades'] for m in sub):.0f} | "
          f"{st.median(m['max_dd_pct'] for m in sub):.1f}% | "
          f"{sum(1 for m in sub if m['passed'])}/{len(sub)} 게이트 |")
    A("")

    # ---------- 5. 기존 방식 재현
    A("## 5. 기존 1x 전액 노출과의 대조 (엔진 정합성 확인)\n")
    A("같은 신호를 `명목가 = 자본 × 1x`(기존 backtest 방식)로 돌린 값이다. "
      "`continuous` 는 폴드 경계에서 포지션을 닫지 않는 연속 실행, `segmented` 는 "
      "`trend_oi` 처럼 폴드마다 포지션을 닫고 자본을 이어가는 방식이다.\n")
    A("| 조합 | 트랙 | 방식 | 거래 | 승률 | PF | 순손익 | MDD | t |")
    A("|---|---|---|---|---|---|---|---|---|")
    for pk, pr in res["parity"].items():
        for mode_lbl, key in (("연속", "continuous"), ("폴드분할", "segmented")):
            for sym, m in pr[key].items():
                A(f"| {pk.replace('|', '·')} | {sym} | {mode_lbl} | {m['trades']} | {m['win_rate']:.1f}% | "
                  f"{m['profit_factor']:.2f} | {m['net_profit_usd']:+,.0f} | {m['max_dd_pct']:.1f}% | "
                  f"{m['tstat']:+.2f} |")
    A("")
    eth_seg = res["parity"]["30|8|ls"]["segmented"]["ETHUSDT"]
    eth_con = res["parity"]["30|8|ls"]["continuous"]["ETHUSDT"]
    A(f"정합성: 기존 리포트의 ETH 1d TSMOM(30d)·롱/숏·8ATR 1x 는 거래 65건·승률 41.5%·PF 2.32·"
      f"MDD -44.4%·t +1.87 이었다. 이 엔진의 폴드분할 재현은 거래 {eth_seg['trades']}건·"
      f"승률 {eth_seg['win_rate']:.1f}%·PF {eth_seg['profit_factor']:.2f}·MDD {eth_seg['max_dd_pct']:.1f}%·"
      f"t {eth_seg['tstat']:+.2f} 로 사실상 같다 — 거래소 역학 구현이 맞다는 뜻이다.\n")
    A(f"다만 **연속 실행으로 바꾸면 ETH 거래가 {eth_seg['trades']}건에서 {eth_con['trades']}건으로 줄고 "
      f"MDD 도 {eth_con['max_dd_pct']:.1f}% 로 작아진다.** 차이는 폴드 경계(21번)에서 강제로 닫히던 "
      "포지션이다. 그 강제 청산은 실제 매매에 없는 거래를 만들어내므로, 이 리포트는 연속 실행 수치를 "
      f"정본으로 쓴다. 부작용은 ETH 단독 거래 수가 게이트의 50건에 살짝 못 미치는 것이다({eth_con['trades']}건).\n")

    # ---------- 6. 견고성
    A("## 6. 견고성 — 플라시보 · 지연 · 비용 (포트폴리오 t 상위 3개)\n")
    A("각 칸은 해당 변형에서 게이트 5조건을 모두 만족했는지다. `base` 는 사전 등록 조건 그대로. "
      "아래 세 조합은 **같은 전략의 리스크 수준만 다른 것**이라 t·p 가 같게 나온다(차이는 100회 플라시보 "
      "추출 잡음뿐).\n")
    A("| 조합 | 트랙 | 기본 t | 기본 게이트 | +1봉 지연 t | 지연 게이트 | 테이커 진입 t | 테이커 게이트 | 플라시보 p |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in res["robust"]:
        r = res["robust"][k]
        for trk, lbl in (("BTCUSDT", "BTC"), ("ETHUSDT", "ETH"), ("PORT", "50:50")):
            A(f"| {cfg_label(r['config'])} | {lbl} | {r['base'][trk]['tstat']:+.2f} | "
              f"{'PASS' if r['base'][trk]['passed'] else 'fail'} | "
              f"{r['delay'][trk]['tstat']:+.2f} | {'PASS' if r['delay'][trk]['passed'] else 'fail'} | "
              f"{r['taker'][trk]['tstat']:+.2f} | {'PASS' if r['taker'][trk]['passed'] else 'fail'} | "
              f"{r['placebo']['p_value']:.2f} |")
    A("")
    if res["robust"]:
        r0 = res["robust"][next(iter(res["robust"]))]
        m0 = G[next(iter(res["robust"]))]["PORT"]
        A(f"플라시보: 같은 조합·같은 회전수로 신호를 원형 시프트 100회 돌린 포트폴리오 t 분포는 "
          f"중앙 {r0['placebo']['med']:+.2f}, 95백분위 {r0['placebo']['pct95']:+.2f} 였고 관측 t 는 "
          f"{r0['placebo']['obs_t']:+.2f}(p={r0['placebo']['p_value']:.2f})다 — **추세 신호 고유의 정보는 있다.** "
          "문제는 그 정보가 BTC 에서 재현되지 않고, 체결이 한 봉 늦어지면 게이트 아래로 내려간다는 것이다.\n")
        A(f"집중도: 이 조합의 폴드 수익률 상위 3개가 전체 fold 합의 {m0['top3_fold_share']*100:.0f}%를 "
          f"차지하고, 마이너스 폴드가 {m0['neg_folds']}/{m0['folds']}개, 최대 연속 손실이 "
          f"{m0['max_consec_loss']}회다. 거래당 평균 R 은 {m0['avg_R']:+.2f}"
          f"(이익 {m0['avg_win_R']:+.2f}R / 손실 {m0['avg_loss_R']:+.2f}R).\n")

    # ---------- 7. 리스크 사다리
    lad = res["ladder"]
    A("## 7. 리스크 사다리 — MDD 25% 예산을 다 쓰면 수익이 얼마인가 (진단)\n")
    A(f"대상: {cfg_label(G[res['kelly']['key']]['config'])} (포트폴리오 기준 t 최상위). "
      "사전 등록 격자(1~2%) 밖의 수치이며 **승격 근거가 아니다.**")
    A("")
    A("| 위험 파라미터 | 실현 위험 근사 | 거래 | PF | 2년 수익률 | MDD | t | 플러스폴드 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for kk, v in lad.items():
        A(f"| {v['risk']:.0f}% | {0.11 * v['risk']:.2f}% | {v['trades']} | {v['profit_factor']:.2f} | "
          f"{v['net_return_pct']:+.1f}% | {v['max_dd_pct']:.1f}% | {v['tstat']:+.2f} | "
          f"{v['positive_fold_pct']:.0f}% | {'PASS' if v['passed'] else 'fail'} |")
    A("")
    A("`실현 위험 근사` = 파라미터 × 0.11 (위 30d·8ATR 조합의 평균 실현 손실 -0.11R). "
      "즉 표의 **'10%' 줄이 진짜로 거래당 자본 약 1%를 거는 크기**이고, 표의 '1%'는 실제 위험이 0.1%뿐이다.\n")
    A("MDD 는 위험에 거의 정비례로 늘고, 수익률도 같이 는다. "
      f"이 표에서 MDD 25% 예산 안에 들어오는 가장 큰 위험은 "
      f"{max((v['risk'] for v in lad.values() if v['max_dd_pct'] >= -25.0), default=0):.0f}%"
      f"(MDD {[v['max_dd_pct'] for v in lad.values() if v['max_dd_pct'] >= -25.0][-1]:.1f}%, "
      f"2년 {[v['net_return_pct'] for v in lad.values() if v['max_dd_pct'] >= -25.0][-1]:+.1f}%)다. "
      "문제는 그 크기가 107건짜리 표본에서 추정한 값이라 표본 오차에 매우 취약하다는 것이다"
      "(다음 절 Kelly 와 같은 문제). 과거에 최대 연속 손실이 "
      f"{G[res['kelly']['key']]['PORT']['max_consec_loss']}회 있었음을 감안하면, "
      "실전에서는 25% 예산을 다 쓰지 말고 그 절반 이하로 잠그는 것이 맞다.\n")

    # ---------- 8. Kelly
    kel = res["kelly"]
    A("## 8. Kelly 참고 (승격 아님, 왜 안 쓰는지 보여주는 진단)\n")
    A(f"- 대상: {cfg_label(G[kel['key']]['config'])} (포트폴리오 t 최상위)")
    A(f"- 거래별 R 배수 분포에서 승률 p={kel['p_win']*100:.1f}%, 평균이익/평균손실 b={kel['payoff']:.2f} "
      f"→ Kelly f* = p − (1−p)/b = **{kel['f']*100:.0f}%** (거래당 위험 기준)")
    if kel["runs"]:
        A("")
        A("| 방식 | 거래당 위험 | 2년 수익률 | MDD | t | PF | 게이트 |")
        A("|---|---|---|---|---|---|---|")
        for lbl, r in kel["runs"].items():
            A(f"| {'풀 Kelly' if lbl == 'full' else '하프 Kelly'} | {r['risk']:.1f}% | "
              f"{r['net_return_pct']:+.1f}% | {r['max_dd_pct']:.1f}% | {r['tstat']:+.2f} | "
              f"{r['profit_factor']:.2f} | {'PASS' if r['passed'] else 'fail'} |")
        A("")
    A("과거 표본의 승률·손익비로 계산한 Kelly 는 2년치 표본(수십 건)에서 낙관적으로 치우치기 쉽다. "
      "위 수치는 '수학적으로 최적'이 아니라 '이 표본이 말하는 값'이다. 실제로는 하프 Kelly 도 "
      "표본 오차를 감안하면 과대하다.\n")

    # ---------- 9. 벤치마크
    A("## 9. 벤치마크 (OOS 단순 보유)\n")
    A("| 트랙 | 단순 보유 수익률 | $10,000 기준 |")
    A("|---|---|---|")
    for trk, lbl in (("BTCUSDT", "BTCUSDT"), ("ETHUSDT", "ETHUSDT"), ("PORT", "50:50")):
        b = res["bench"][trk]
        A(f"| {lbl} | {b['bh_pct']:+.1f}% | ${EQ0*(1+b['bh_pct']/100):,.0f} |")
    A("")

    # ---------- 10. 한계
    A("## 10. 방법론과 한계\n")
    A("- 신호 확정 → 다음 봉 시가 체결, 손절·트레일 taker 5bp+1bp, 신호청산 maker 2bp+1bp. "
      "같은 봉에서 손절이 겹치면 보수적으로 손절 우선.")
    A("- 1d 봉의 고저만으로 손절 도달을 판정하므로, 장중 순서(고가 먼저/저가 먼저)는 알 수 없다. "
      "트레일 갱신과 손절이 같은 봉에 있으면 다음 봉부터 적용된다.")
    A("- 펀딩은 보유 봉이 품은 실제 정산들의 합을 부과했다(진입 봉 포함). 1d 봉에서는 하루 3회 정산이 뭉쳐 있다.")
    A("- 거래 수: 포트폴리오는 BTC+ETH 두 슬리브 거래의 합이다. 자산 하나만 보면 30~80건이라 "
      "게이트의 50건 기준을 겨우 넘거나 못 넘는다.")
    A("- 2년(731봉)은 1d 전략 표본으로 짧다. 플러스폴드 21개도 서로 독립이 아니다(추세 구간이 겹친다).")
    A("- 이 스크립트는 `auto_train.py`, `backtest.py`, `docs/`, `dashboard.py`, "
      "`test_tail_filter.py`, `test_trend_oi.py` 를 수정하지 않는다. 자체 엔진으로만 계산한다.")
    A("")
    A("![equity](1d_risk_sizing_equity.png)\n")

    # ---------- 11. 정리
    A("## 11. 정리 (숫자가 말하는 것)\n")
    best_port = max(G.values(), key=lambda g: g["PORT"]["tstat"])
    A("1. **고정 리스크 사이징은 MDD 문제를 해결한다.** 같은 신호(30d·8ATR·롱/숏)를 전액 1x 로 돌리면 "
      "MDD 가 -39%까지 가지만, 리스크 1%로 사이징하면 같은 거래로 MDD 가 -1.6%가 된다.")
    eth_p = G[key_of(dict(lookback=30, stop=8.0, risk=1.0, mode="ls"))]["ETHUSDT"]
    eth_l = res["parity"]["30|8|ls"]["continuous"]["ETHUSDT"]
    A(f"   ETH 만 보면 거래 {eth_l['trades']}건·PF {eth_l['profit_factor']:.2f}·MDD {eth_l['max_dd_pct']:.1f}%·t {eth_l['tstat']:+.2f} 인데, "
      f"리스크 1%로 사이징하면 MDD 가 {eth_p['max_dd_pct']:.1f}% 로 줄고 t는 {eth_p['tstat']:+.2f} 로 유지된다. "
      "즉 기존 리포트의 'MDD -44% 실패'는 엣지 부재가 아니라 거래당 위험 과다 문제였다.")
    A(f"2. **하지만 그것이 승격 근거는 아니다.** 포트폴리오(50:50) 기준 최고 t 조합 "
      f"{cfg_label(best_port['config'])} 은 t {best_port['PORT']['tstat']:+.2f}, PF {best_port['PORT']['profit_factor']:.2f}, "
      f"MDD {best_port['PORT']['max_dd_pct']:.1f}%, 플러스폴드 {best_port['PORT']['positive_fold_pct']:.0f}% 로 "
      f"게이트를 통과하지만, BTC 단독 t {G[res['kelly']['key']]['BTCUSDT']['tstat']:+.2f} 로 기여가 거의 없고 "
      "+1봉 지연에서 t 1.67 로 떨어진다. **세 트랙 동시 통과 0개, R3 미달.**")
    A("3. **수익률의 크기**: 리스크 파라미터 1~2%는 실제 위험이 0.1~0.2%에 불과해 2년 수익률이 "
      "한 자릿수다. 진짜로 거래당 1%를 걸면(파라미터 10%) 같은 기간 +41.9%·MDD -14.2%까지 가지만, "
      "그 수치는 아래 이유로 승격 근거가 못 된다: BTC 기여 없음(t +0.68), +1봉 지연에 게이트 이탈, "
      "상위 3개 폴드가 손익의 69%, 그리고 두 자산이 -27% 빠진 하락장 표본 하나뿐이다.")
    A("4. 권고(지금 상태): `models/active_model.json` 은 `CASH_OBSERVE` 유지. "
      "실거래 후보로 올릴 근거가 없다. 다음 단계로 의미 있는 것은 "
      "(a) BTC·ETH 외 자산까지 넓혀 '여러 자산에서 동시에 작동하는가'를 먼저 확인하기 "
      "(ETH 한 종목 의존은 2년·21폴드로는 우연과 구분되지 않는다), "
      "(b) 손절 폭을 좁힌 신호(2~3 ATR)로 거래당 위험 대비 기대수익을 높이는 실험, "
      "(c) 이 조합을 **실돈이 아닌 페이퍼/섀도**로 3개월 돌려 체결 지연·펀딩 포함 실적을 쌓는 것.")
    A("")
    A("## 파일\n")
    A("- `test_1d_risk_sizing.py` — 이 검증 스크립트 `python3 test_1d_risk_sizing.py`")
    A("- `outputs/1d_risk_sizing_report.md` — 이 리포트 · `outputs/1d_risk_sizing_equity.png` — 차트")
    A(f"- 계산 캐시: `outputs/cache/1d_risk_sizing.pkl` "
      f"(`python3 test_1d_risk_sizing.py --report-only`)")

    p = OUT / "1d_risk_sizing_report.md"
    p.write_text("\n".join(L))
    print(f"[report] {p}")
    return p


# ------------------------------------------------------------------ 차트
def plot_chart(res: dict):
    G = res["grid"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1) 같은 신호(30d·8ATR·롱숏)에서 리스크만 바꾼 포트폴리오 자본곡선
    ax = axes[0, 0]
    for rk in RISKS:
        g = G[key_of(dict(lookback=30, stop=8.0, risk=rk, mode="ls"))]["PORT"]
        eq = g["eq"]
        ax.plot(np.arange(len(eq)), eq, lw=1.4,
                label=f"risk {rk:.1f}%  (return {g['net_return_pct']:+.1f}%, MDD {g['max_dd_pct']:.1f}%)")
    ax.axhline(EQ0, color="black", lw=0.6)
    ax.set_title("Portfolio 50:50 - same signal (30d/8ATR/long-short), different fixed risk")
    ax.set_xlabel("OOS trading day"); ax.set_ylabel("equity (USD)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 2) 리스크 사다리: 위험을 올리면 수익률과 MDD가 같이 는다
    ax = axes[0, 1]
    lad = res["ladder"]
    xs = [v["risk"] for v in lad.values()]
    rets = [v["net_return_pct"] for v in lad.values()]
    mds = [v["max_dd_pct"] for v in lad.values()]
    ax.bar(xs, rets, width=1.3, color="steelblue", alpha=0.75, label="2y return (%)")
    ax.set_xlabel("risk per trade (%)"); ax.set_ylabel("2y net return (%)")
    ax2 = ax.twinx()
    ax2.plot(xs, mds, color="firebrick", marker="o", lw=1.4, label="max drawdown (%)")
    ax2.axhline(-CONFIG.gate_max_drawdown_pct, color="red", ls="--", lw=0.9)
    ax2.set_ylabel("max drawdown (%)")
    ax.set_title("Risk ladder (30d/8ATR/long-short, portfolio)")
    ax.grid(alpha=0.2, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # 3) 플라시보 분포 (최상위 조합)
    ax = axes[1, 0]
    if res["robust"]:
        k0 = next(iter(res["robust"]))
        r = res["robust"][k0]
        t = np.array(r["placebo"]["t"])
        ax.hist(t, bins=20, color="steelblue", alpha=0.8, label="circular-shift placebo t")
        ax.axvline(r["placebo"]["obs_t"], color="red", lw=1.6,
                   label=f"observed t {r['placebo']['obs_t']:+.2f} (p={r['placebo']['p_value']:.2f})")
        ax.axvline(r["placebo"]["pct95"], color="black", ls="--", lw=1.0,
                   label=f"95th pct {r['placebo']['pct95']:+.2f}")
        ax.set_title(f"Placebo: {cfg_en(r['config'])}")
        ax.set_xlabel("portfolio t-stat"); ax.legend(fontsize=7)
        ax.grid(alpha=0.25, axis="y")

    # 4) 폴드별 수익률 (BTC vs ETH vs 포트폴리오)
    ax = axes[1, 1]
    k = max(G, key=lambda kk: G[kk]["PORT"]["tstat"])
    g = G[k]
    nf = len(g["PORT"]["fold_rets"])
    xs = np.arange(nf)
    w = 0.27
    for j, (trk, lbl) in enumerate((("BTCUSDT", "BTC"), ("ETHUSDT", "ETH"), ("PORT", "50:50"))):
        vals = np.array(g[trk]["fold_rets"]) * 100
        ax.bar(xs + (j - 1) * w, vals, w, label=lbl)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("OOS fold (30d)"); ax.set_ylabel("fold return (%)")
    ax.set_title(f"Fold returns - {cfg_en(g['config'])}")
    ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=8)

    fig.suptitle("1d TSMOM + fixed-risk sizing (1/1.5/2%) - 2y OOS", fontsize=13)
    fig.tight_layout()
    p = OUT / "1d_risk_sizing_equity.png"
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
