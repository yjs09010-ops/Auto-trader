"""
Family A 의 ML 확률 게이트.

- 목표: 앞으로 horizon 봉 안에 +tp_mult*ATR 에 먼저 닿는지(1) / -sl_mult*ATR 에 먼저 닿는지(0)
  → '롱 관점의 지속 확률'. 숏 신호에는 1-p 를 쓴다.
- 학습 데이터는 항상 학습 구간 안에서만 만든다 (라벨이 미래를 보므로 경계에서 purge).
- 모델은 sklearn HistGradientBoosting (LightGBM 있으면 자동 사용).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import feature_matrix

try:  # 선택적
    import lightgbm as lgb  # noqa: F401
    HAS_LGB = True
except Exception:  # noqa: BLE001
    HAS_LGB = False


def _new_model(seed: int = 42):
    if HAS_LGB:
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
                                  reg_lambda=1.0, random_state=seed, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=150,
        l2_regularization=1.0, early_stopping=False, random_state=seed)


def fit_model(df: pd.DataFrame, labels: pd.Series, fit_start: int, fit_end: int,
              purge: int = 0, seed: int = 42):
    """labels 는 미리 계산된 트리플배리어 라벨(전체 길이, NaN 허용)."""
    end = max(fit_start + 50, fit_end - purge)
    X = feature_matrix(df).iloc[fit_start:end]
    y = labels.iloc[fit_start:end]
    mask = y.notna()
    X2, y2 = X[mask], y[mask].astype(int)
    drop = [c for c in X2.columns if X2[c].nunique(dropna=False) <= 1]
    X2 = X2.drop(columns=drop)
    cols = list(X2.columns)
    if len(y2) < 300 or y2.nunique() < 2:
        return None, cols
    w = np.where(y2 == 1, 0.5 / max(y2.mean(), 1e-6), 0.5 / max(1 - y2.mean(), 1e-6))
    m = _new_model(seed)
    try:
        m.fit(X2, y2, sample_weight=w)
    except TypeError:
        m.fit(X2, y2)
    return m, cols


def predict_proba(model, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.full(len(df), np.nan)
    if model is None:
        return out
    X = feature_matrix(df).reindex(columns=cols)
    valid = X.notna().any(axis=1)
    idx = np.where(valid.to_numpy())[0]
    if len(idx) == 0:
        return out
    out[idx] = model.predict_proba(X.iloc[idx])[:, 1]
    return out


def save_model(model, path, feature_cols: list[str]):
    import pickle
    with open(path, "wb") as f:
        pickle.dump({"model": model, "features": feature_cols}, f)


def load_model(path):
    import pickle
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["model"], d["features"]
