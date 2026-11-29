"""
피처 계산. 모든 값은 '해당 봉의 종가 시점까지' 알 수 있는 정보만 쓴다.

시간 맞춤
  - 봉 t 의 피처 = t 종가까지의 가격/거래량/펀딩/OI/F&G
  - 신호는 t 종가에 확정, 진입은 t+1 시가 (전략/백테스트 공통)
  - 라벨(미래 참조)은 labeling.py / strategies.py 에서만, 학습 구간 안에서만 만든다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def rolling_rank(s: pd.Series, n: int) -> pd.Series:
    """현재 값이 최근 n봉에서 차지하는 백분위 (0~1)."""
    return s.rolling(n).apply(lambda x: (x[-1] >= x).mean(), raw=True)


def build_features(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    x = df.copy()
    c, h, l, v = x["close"], x["high"], x["low"], x["volume"]

    x["ret1"] = c.pct_change()
    for n in (2, 4, 8, 16, 32, 48, 64, 96):
        x[f"ret{n}"] = c.pct_change(n)

    for n in (8, 20, 21, 40, 50, 60, 100, 120, 200):
        x[f"ema{n}"] = ema(c, n)
    x["ema_slope"] = (x["ema21"] - x["ema21"].shift(6)) / x["ema21"]
    x["ema_spread"] = (x["ema8"] - x["ema21"]) / x["ema21"]
    x["trend_align"] = np.sign((x["ema8"] > x["ema21"]).astype(int) * 1.0 +
                               (x["ema21"] > x["ema50"]).astype(int) * 1.0 - 1.0)

    x["atr"] = atr(x, 14)
    x["atr_pct"] = x["atr"] / c
    x["atr_pctile"] = rolling_rank(x["atr_pct"], 480)
    x["range_pct"] = (h - l) / c
    x["body_pct"] = (c - x["open"]) / c
    x["up_wick"] = (h - np.maximum(c, x["open"])) / c
    x["dn_wick"] = (np.minimum(c, x["open"]) - l) / c

    x["rv16"] = x["ret1"].rolling(16).std()
    x["rv24"] = x["ret1"].rolling(24).std()
    x["rv96"] = x["ret1"].rolling(96).std()
    x["rv_ratio"] = x["rv24"] / x["rv96"].replace(0, np.nan)
    x["rsi14"] = rsi(c, 14)
    x["rsi2"] = rsi(c, 2)

    x["vol_mean"] = v.rolling(96).mean()
    x["vol_std"] = v.rolling(96).std()
    x["vol_z"] = (v - x["vol_mean"]) / x["vol_std"].replace(0, np.nan)
    x["taker_ratio"] = x["taker_buy_base"] / v.replace(0, np.nan)
    x["taker_ratio_z"] = ((x["taker_ratio"] - x["taker_ratio"].rolling(96).mean()) /
                          x["taker_ratio"].rolling(96).std().replace(0, np.nan))

    # 돈치안 채널 (현재 봉 제외 = shift(1): 돌파 판정에는 과거 N봉만 사용)
    for n in (12, 24, 48, 96, 192):
        x[f"don_hi{n}"] = h.rolling(n).max().shift(1)
        x[f"don_lo{n}"] = l.rolling(n).min().shift(1)
        x[f"don_pos{n}"] = (c - x[f"don_lo{n}"]) / (x[f"don_hi{n}"] - x[f"don_lo{n}"]).replace(0, np.nan)

    # 시장 심리
    x["funding"] = x.get("funding_rate", pd.Series(0.0, index=x.index)).fillna(0.0)
    bpd = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}[tf]
    x["funding_3d"] = x["funding"].rolling(3 * bpd).sum()
    x["funding_z"] = ((x["funding"] - x["funding"].rolling(90).mean()) /
                      x["funding"].rolling(90).std().replace(0, np.nan))
    x["fng"] = x.get("fng", pd.Series(50.0, index=x.index)).ffill().fillna(50.0)
    x["fng_chg"] = x["fng"].diff(3)
    if "oi" in x.columns and x["oi"].notna().any():
        bars_day = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}[tf]
        x["oi_chg"] = x["oi"].pct_change(bars_day)
        x["oi_z"] = ((x["oi"] - x["oi"].rolling(10 * bars_day).mean()) /
                     x["oi"].rolling(10 * bars_day).std().replace(0, np.nan))
        x["ls_top_z"] = ((x["ls_top"] - x["ls_top"].rolling(10 * bars_day).mean()) /
                         x["ls_top"].rolling(10 * bars_day).std().replace(0, np.nan))
        x["taker_ls_z"] = ((x["taker_ls"] - x["taker_ls"].rolling(10 * bars_day).mean()) /
                           x["taker_ls"].rolling(10 * bars_day).std().replace(0, np.nan))
    else:
        x["oi_chg"], x["oi_z"], x["ls_top_z"], x["taker_ls_z"] = 0.0, 0.0, 0.0, 0.0

    # 시간
    x["hour"] = x["ts"].dt.hour
    x["dow"] = x["ts"].dt.dayofweek
    x["hour_sin"] = np.sin(2 * np.pi * x["hour"] / 24)
    x["hour_cos"] = np.cos(2 * np.pi * x["hour"] / 24)

    return x


FEATURE_COLS = [
    "ret1", "ret2", "ret4", "ret8", "ret16", "ret32", "ret48", "ret96",
    "ema_spread", "ema_slope", "trend_align",
    "atr_pct", "atr_pctile", "range_pct", "body_pct", "up_wick", "dn_wick",
    "rv24", "rv96", "rv_ratio", "rsi14", "rsi2",
    "vol_z", "taker_ratio_z",
    "don_pos24", "don_pos48", "don_pos96", "don_pos192",
    "funding", "funding_3d", "funding_z", "fng", "fng_chg",
    "oi_chg", "oi_z", "ls_top_z", "taker_ls_z",
    "hour_sin", "hour_cos", "dow",
]


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    return X


def prepare(symbol_data: dict, tf: str) -> pd.DataFrame:
    """데이터셋 → 피처 붙은 봉 DataFrame."""
    from data import merge_market_context
    base = symbol_data[tf]
    merged = merge_market_context(base, tf, symbol_data.get("funding"),
                                  symbol_data.get("fng"), symbol_data.get("metrics"))
    return build_features(merged, tf)


def build_live(df: pd.DataFrame, tf: str, funding: pd.DataFrame | None = None,
               fng_df: pd.DataFrame | None = None, metrics: pd.DataFrame | None = None) -> pd.DataFrame:
    """실시간/과거 봉 → 피처. data.merge_market_context 와 같은 시간 규칙."""
    from data import merge_market_context
    merged = merge_market_context(df, tf, funding, fng_df, metrics)
    return build_features(merged, tf)
