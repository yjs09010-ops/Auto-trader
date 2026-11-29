"""
제로 프라이어(tabula rasa) 방향 모델 + 정책 탐색기.

사람이 만든 매매 규칙(EMA 교차, RSI, 돌파 …)을 고정 규칙으로 쓰지 않는다.
입력은 '시장 상태의 원시 표현'만:
  멀티호라이즌 수익률 · 실현변동성 · ATR · 거래량 · 테이커비율 ·
  펀딩(현재/3일누적/z) · 공포탐욕 · 미결제약약정 변화 · 롱숏비 · 시간
출력은 봉마다의 기대수익(ATR 단위) 하나다.

방향/플랫, 레버리지, 손절, 익절, 트레일, 보유기간, 일자청산, 신호반전청산은
모두 학습창 안에서 정책 탐색(policy search)이 수치 최적화로 고른다.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CONFIG
from policy import Policy, HORIZON, TF_BARS_PER_DAY

try:
    import lightgbm  # noqa: F401
    HAS_LGB = True
except Exception:  # noqa: BLE001
    HAS_LGB = False


# ---- 원시 상태 표현 (제로 프라이어) ----
STATE_FEATURES = [
    "ret1", "ret2", "ret4", "ret8", "ret16", "ret32", "ret64", "ret96",
    "rv16", "rv96", "rv_ratio", "atr_pct", "range_pct", "body_pct",
    "vol_z", "taker_ratio", "taker_ratio_z",
    "funding", "funding_3d", "funding_z", "fng", "fng_chg",
    "oi_chg", "oi_z", "ls_top_z", "taker_ls_z",
    "hour_sin", "hour_cos", "dow",
]


def state_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in STATE_FEATURES if c in df.columns]
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    return X


def make_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """미래 horizon봉 수익률을 그 시점 ATR%로 나눈 값 (ATR 단위 기대수익)."""
    c = df["close"].to_numpy(float)
    atr_pct = (df["atr"] / df["close"]).to_numpy(float)
    fwd = np.full(len(df), np.nan)
    fwd[:-horizon] = c[horizon:] / c[:-horizon] - 1.0
    y = fwd / np.where(np.isfinite(atr_pct) & (atr_pct > 0), atr_pct, np.nan)
    y = np.clip(y, -12, 12)
    return pd.Series(y, index=df.index)


def _new_model(seed: int = 42):
    if HAS_LGB:
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15,
                                 min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
                                 reg_lambda=1.0, random_state=seed, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        max_iter=140, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=250,
        l2_regularization=1.0, early_stopping=False, random_state=seed)


def fit_direction_model(df: pd.DataFrame, fit_start: int, fit_end: int, tf: str,
                        purge: int | None = None, seed: int = 42):
    h = HORIZON[tf]
    purge = h if purge is None else purge
    end = max(fit_start + 100, fit_end - purge)
    y = make_target(df, h).iloc[fit_start:end]
    X = state_matrix(df).iloc[fit_start:end]
    m = y.notna()
    X, y = X[m], y[m]
    drop = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=drop)
    cols = list(X.columns)
    if len(y) < 200:
        return None, cols
    model = _new_model(seed)
    model.fit(X, y)
    return model, cols


def predict_edge(model, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.full(len(df), np.nan)
    if model is None:
        return out
    X = state_matrix(df).reindex(columns=cols)
    ok = X.notna().any(axis=1).to_numpy()
    idx = np.where(ok)[0]
    if len(idx):
        out[idx] = model.predict(X.iloc[idx])
    return out


def save_model(model, path, feature_cols: list[str], tf: str):
    with open(path, "wb") as f:
        pickle.dump({"model": model, "features": feature_cols, "tf": tf}, f)


def load_model(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["model"], d["features"]


# --------------------------------------------------------------- search space
LEVERAGES = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
THRESHOLDS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
STOPS = (("none", 0.0), ("atr", 1.0), ("atr", 2.0), ("atr", 3.0), ("atr", 4.0),
         ("pct", 1.0), ("pct", 2.0), ("pct", 3.0), ("pct", 5.0), ("pct", 8.0))
TPS = (("none", 0.0), ("atr", 2.0), ("atr", 3.0), ("atr", 4.0), ("atr", 6.0),
       ("pct", 2.0), ("pct", 4.0), ("pct", 6.0), ("pct", 10.0))
TRAILS = (0.0, 1.5, 2.0, 3.0, 5.0)
HOLDS = {"15m": (8, 16, 32, 96, 288), "1h": (6, 12, 24, 72, 168),
         "4h": (3, 6, 12, 30, 60), "1d": (3, 5, 10, 20, 30)}
TFS = ("15m", "1h", "4h", "1d")


def sample_policies(n: int, seed: int) -> list[Policy]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    # 결정적 코어: 타임프레임마다 중립 정책 하나 (탐색이 완전히 비지 않도록)
    for ti, tf in enumerate(TFS):
        p = Policy(tf=tf, entry_thr=0.10, leverage=2.0, stop_type="atr", stop_val=2.0,
                   tp_type="none", tp_val=0.0, trail_atr=0.0,
                   max_hold=HOLDS[tf][2], intraday_flat=False, reversal_exit=False,
                   horizon=HORIZON[tf])
        out.append(p)
        seen.add(policy_key(p))
    while len(out) < n:
        tf = TFS[rng.integers(len(TFS))]
        st, sv = STOPS[rng.integers(len(STOPS))]
        tt, tv = TPS[rng.integers(len(TPS))]
        p = Policy(
            tf=tf,
            entry_thr=float(THRESHOLDS[rng.integers(len(THRESHOLDS))]),
            leverage=float(LEVERAGES[rng.integers(len(LEVERAGES))]),
            stop_type=st, stop_val=float(sv),
            tp_type=tt, tp_val=float(tv),
            trail_atr=float(TRAILS[rng.integers(len(TRAILS))]),
            max_hold=int(HOLDS[tf][rng.integers(len(HOLDS[tf]))]),
            intraday_flat=bool(rng.integers(2)),
            reversal_exit=bool(rng.integers(2)),
            edge_sign=int(1 if rng.integers(2) else -1),
            horizon=HORIZON[tf])
        k = policy_key(p)
        if k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def policy_key(p: Policy) -> tuple:
    return (p.tf, round(p.entry_thr, 3), p.leverage, p.stop_type, p.stop_val,
            p.tp_type, p.tp_val, p.trail_atr, p.max_hold, p.intraday_flat,
            p.reversal_exit, p.edge_sign)
