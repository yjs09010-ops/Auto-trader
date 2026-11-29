"""
세 가지 후보 전략군 (모두 "봉 종가 신호 → 다음 봉 시가 진입").

Family A  15m 인트라데이 플랫 (오버나이트 없음)
  - 변동성 돌파(돈치안) + 변동성 백분위 필터
  - 선택적으로 ML 확률 게이트 (상승/하락 지속 확률)
  - ATR 기반 손절/익절, UTC 자정 전 강제 청산

Family B  1h 추세/모멘텀 + 변동성 레짐 필터 + ATR 트레일링
  - EMA 배열 정렬 + 기울기, ATR 백분위 레짐(너무 죽은 장 회피)
  - 초기 ATR 손절 + 샹들리에 트레일, 최대 보유 24~48시간

Family C  4h 거시 추세 + 펀딩/심리 필터 + 트레일링
  - EMA50/100 위 + 기울기, 펀딩 과열·F&G 극단 회피
  - ATR 트레일, 최대 보유 5~10일

파라미터는 모두 '학습 구간 안'에서만 고른다 (auto_train.py).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from backtest import StrategySpec


# ------------------------------------------------------------------ labels
def triple_barrier_labels(df: pd.DataFrame, tp_mult: float, sl_mult: float,
                          horizon: int, intraday: bool = True) -> pd.Series:
    """
    롱 기준 트리플 배리어 라벨: +tp_mult*ATR 먼저 → 1, -sl_mult*ATR 먼저 → 0,
    수평선 도달 없음/일자 종료 → NaN(학습 제외). 같은 봉 양쪽이면 손절 우선(0).
    """
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    a = df["atr"].to_numpy(float)
    day = df["ts"].dt.strftime("%Y-%m-%d").to_numpy()
    n = len(df)
    y = np.full(n, np.nan)
    for i in range(n - 2):
        if not np.isfinite(a[i]) or a[i] <= 0:
            continue
        up = c[i] + tp_mult * a[i]
        dn = c[i] - sl_mult * a[i]
        last = min(n - 1, i + horizon)
        for j in range(i + 1, last + 1):
            if intraday and day[j] != day[i]:
                break
            if l[j] <= dn:
                y[i] = 0.0
                break
            if h[j] >= up:
                y[i] = 1.0
                break
    return pd.Series(y, index=df.index, name="label")


# ------------------------------------------------------------------ families
def signal_A(df: pd.DataFrame, p: dict, probs: np.ndarray | None = None) -> StrategySpec:
    """15m 변동성 돌파 (+ ML 확률 게이트)."""
    lb = p["lookback"]
    hi = df[f"don_hi{lb}"].to_numpy(float)
    lo = df[f"don_lo{lb}"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr_pctile = df["atr_pctile"].to_numpy(float)
    hour = df["hour"].to_numpy(int)

    long_raw = (c > hi)
    short_raw = (c < lo)
    vol_ok = atr_pctile >= p["vol_q"] if p["vol_q"] > 0 else np.ones(len(df), bool)
    vol_ok = np.nan_to_num(vol_ok, nan=False).astype(bool)

    # 세션 필터: 유동성이 얇은 UTC 18~22시(미국장 늦은 시간) 신규 진입 회피 옵션
    hours_ok = np.ones(len(df), bool)
    if p.get("avoid_hours"):
        a, b = p["avoid_hours"]
        hours_ok = ~((hour >= a) & (hour <= b))

    ent = np.zeros(len(df), int)
    ent[long_raw & vol_ok & hours_ok] = 1
    ent[short_raw & vol_ok & hours_ok] = -1

    if probs is not None and p.get("ml_thr"):
        thr = p["ml_thr"]
        pr = np.nan_to_num(probs, nan=0.5)
        ent = np.where((ent > 0) & (pr >= thr), 1,
                       np.where((ent < 0) & (pr <= 1 - thr), -1, 0))

    atr = df["atr"].to_numpy(float)
    return StrategySpec(
        family="A", params=dict(p),
        entries=ent,
        stop_dist=p["stop_atr"] * atr,
        tp_dist=p["tp_atr"] * atr,
        trail_atr_mult=0.0,
        max_hold=p.get("max_hold", 32),
        intraday_flat=True)


def signal_B(df: pd.DataFrame, p: dict) -> StrategySpec:
    """1h 추세/모멘텀 + 변동성 레짐 + ATR 트레일."""
    c = df["close"].to_numpy(float)
    ef = df[f"ema{p['fast']}"].to_numpy(float)
    es = df[f"ema{p['slow']}"].to_numpy(float)
    slope = df["ema_slope"].to_numpy(float)
    pct = df["atr_pctile"].to_numpy(float)

    long_ok = (c > ef) & (ef > es) & (slope > 0)
    short_ok = (c < ef) & (ef < es) & (slope < 0)
    if p["regime"]:
        lo_q, hi_q = p["regime"]
        ok = (pct >= lo_q) & (pct <= hi_q)
        long_ok &= ok
        short_ok &= ok
    ent = np.zeros(len(df), int)
    ent[np.nan_to_num(long_ok, nan=False)] = 1
    ent[np.nan_to_num(short_ok, nan=False)] = -1

    atr = df["atr"].to_numpy(float)
    return StrategySpec(
        family="B", params=dict(p),
        entries=ent,
        stop_dist=p["stop_atr"] * atr,
        tp_dist=None,
        trail_atr_mult=p["trail_atr"],
        max_hold=p["max_hold"],
        intraday_flat=False)


def signal_C(df: pd.DataFrame, p: dict) -> StrategySpec:
    """4h 거시 추세 + 펀딩/공포탐욕 필터."""
    c = df["close"].to_numpy(float)
    ema_ = df[f"ema{p['ema']}"].to_numpy(float)
    ema_sl = df[f"ema{p['ema']}"].shift(p["slope_bars"]).to_numpy(float)
    funding = df["funding"].to_numpy(float)
    fng = df["fng"].to_numpy(float)

    long_ok = (c > ema_) & (ema_ > ema_sl)
    short_ok = (c < ema_) & (ema_ < ema_sl)
    if p["funding_filter"]:
        # 롱은 펀딩 과열(롱 쏠림) 회피, 숏은 음의 과열 회피
        fq = np.nanquantile(np.abs(funding), 0.95)
        long_ok &= funding < fq
        short_ok &= funding > -fq
    if p["fng_filter"]:
        long_ok &= fng < 80          # 극단 탐욕에서 추격매수 금지
        short_ok &= fng > 20         # 극단 공포에서 투매 추격 금지
    ent = np.zeros(len(df), int)
    ent[np.nan_to_num(long_ok, nan=False)] = 1
    ent[np.nan_to_num(short_ok, nan=False)] = -1

    atr = df["atr"].to_numpy(float)
    return StrategySpec(
        family="C", params=dict(p),
        entries=ent,
        stop_dist=p["stop_atr"] * atr,
        tp_dist=None,
        trail_atr_mult=p["trail_atr"],
        max_hold=p["max_hold"],
        intraday_flat=False)


def make_spec(df: pd.DataFrame, family: str, p: dict,
              probs: np.ndarray | None = None) -> StrategySpec:
    if family == "A":
        return signal_A(df, p, probs)
    if family == "B":
        return signal_B(df, p)
    if family == "C":
        return signal_C(df, p)
    raise ValueError(family)


# ------------------------------------------------------------------ grid
GRID = {
    "A": [dict(lookback=lb, vol_q=vq, ml_thr=mt, stop_atr=1.5, tp_atr=2.5,
               max_hold=32, avoid_hours=(18, 22))
          for lb in (24, 48, 96)
          for vq in (0.0, 0.55)
          for mt in (None, 0.55, 0.60)],
    "B": [dict(fast=fa, slow=sl, regime=rg, stop_atr=2.0, trail_atr=tr, max_hold=mh)
          for (fa, sl) in ((20, 60), (40, 120))
          for rg in (None, (0.30, 0.95))
          for tr in (2.5, 3.5)
          for mh in (24, 48)],
    "C": [dict(ema=50, slope_bars=6, funding_filter=ff, fng_filter=fg,
               stop_atr=2.5, trail_atr=tr, max_hold=mh)
          for ff in (False, True)
          for fg in (False, True)
          for tr in (3.0, 4.0)
          for mh in (30, 60)],
}

TF = {"A": "15m", "B": "1h", "C": "4h"}
BARS_PER_DAY = {"15m": 96, "1h": 24, "4h": 6}


def family_grid(family: str) -> list[dict]:
    return GRID[family]


def label_params(family: str, p: dict) -> dict:
    if family == "A":
        return dict(tp_mult=p["tp_atr"], sl_mult=p["stop_atr"], horizon=p["max_hold"])
    if family == "B":
        return dict(tp_mult=4.0, sl_mult=p["stop_atr"], horizon=p["max_hold"])
    return dict(tp_mult=6.0, sl_mult=p["stop_atr"], horizon=p["max_hold"])
