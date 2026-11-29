"""
학습되는 정책(Policy) 한 벌.

여기 값은 사람이 정한 전략 규칙이 아니라, auto_train.py 의 정책 탐색이
매 학습창 안에서 새로 고르는 '행동 파라미터'다.
  - 방향/플랫: model 이 예측한 기대수익(ATR 단위) 임계값 entry_thr
  - 레버리지 / 손절 / 익절 / 트레일 / 보유기간 / 일자청산 / 신호반전청산
모두 models/active_model.json 에 그대로 저장되고 bot.py 가 그대로 따른다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field

import numpy as np

TF_BARS_PER_DAY = {"15m": 96, "1h": 24, "4h": 6, "1d": 1}

# 모델이 맞히려는 미래 지평(봉). 정책 탐색이 '어느 지평의 모델을 쓸지'는 못 고르지만
# 보유기간은 max_hold 로 학습된다.
HORIZON = {"15m": 32, "1h": 24, "4h": 12, "1d": 7}


@dataclass
class Policy:
    tf: str
    entry_thr: float
    leverage: float
    stop_type: str          # atr | pct | none
    stop_val: float
    tp_type: str            # atr | pct | none
    tp_val: float
    trail_atr: float        # 0 = 트레일 없음
    max_hold: int
    intraday_flat: bool
    reversal_exit: bool
    edge_sign: int = 1        # 모델 예측을 그대로 쓸지(+1) 뒤집을지(-1) — 학습되는 값
    horizon: int = 0
    model: str = "gbr_edge"
    meta: dict = field(default_factory=dict)

    def stop_distance(self, price: np.ndarray, atr: np.ndarray) -> np.ndarray:
        if self.stop_type == "atr":
            return self.stop_val * atr
        if self.stop_type == "pct":
            return price * self.stop_val / 100.0
        return np.zeros_like(price)

    def tp_distance(self, price: np.ndarray, atr: np.ndarray) -> np.ndarray:
        if self.tp_type == "atr":
            return self.tp_val * atr
        if self.tp_type == "pct":
            return price * self.tp_val / 100.0
        return np.full_like(price, np.nan)

    def entries_from_edge(self, edge: np.ndarray) -> np.ndarray:
        e = np.nan_to_num(edge, nan=0.0) * (1 if self.edge_sign >= 0 else -1)
        ent = np.zeros(len(e), dtype=int)
        ent[e > self.entry_thr] = 1
        ent[e < -self.entry_thr] = -1
        return ent

    def describe(self) -> str:
        st = "none" if self.stop_type == "none" else f"{self.stop_type}{self.stop_val:g}"
        tt = "none" if self.tp_type == "none" else f"{self.tp_type}{self.tp_val:g}"
        return (f"{self.tf} thr={self.entry_thr:g} lev={self.leverage:g}x "
                f"{'flip' if self.edge_sign < 0 else 'dir'} "
                f"SL={st} TP={tt} trail={self.trail_atr:g} hold={self.max_hold} "
                f"{'intraday' if self.intraday_flat else 'multi-day'}"
                f"{' rev' if self.reversal_exit else ''}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in keys})


def save_policy(p: Policy, path):
    path.write_text(json.dumps(p.to_dict(), ensure_ascii=False, indent=2))


def load_policy(path) -> Policy:
    return Policy.from_dict(json.loads(path.read_text()))
