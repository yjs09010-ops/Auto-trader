"""
런타임 리스크 가드 — 학습된 정책을 '거래소가 허용하는 범위' 안에서만 집행한다.

  · 승격 상태 확인: active_model.json 의 status 가 ACTIVE 가 아니면 신규 진입 금지 (CASH_OBSERVE)
  · 레버리지: 정책이 학습한 값을 그대로 쓰되, 거래소 상한(10x)을 넘지 않게 자른다
  · 격리마진: 주문 전 격리 설정 강제
  · 보호주문: 정책에 손절이 있으면 손절 트리거 주문을 반드시 함께 낸다
  · 계좌 비상 브레이크(선택, .env): EMERGENCY_MAX_DD_PCT / EMERGENCY_DAILY_LOSS_PCT
      0 이면 꺼짐. 켜면 계좌 단위로만 작동하며 정책의 규칙을 바꾸지 않는다.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, asdict
from pathlib import Path

from config import CONFIG
from policy import Policy


@dataclass
class RiskState:
    equity: float
    peak_equity: float
    day_key: str
    day_start_equity: float
    halted: bool = False
    halt_reason: str = ""
    updated_at: str = ""

    @classmethod
    def load(cls, path: Path, equity: float) -> "RiskState":
        if path.exists():
            try:
                d = json.loads(path.read_text())
                return cls(**d)
            except Exception:  # noqa: BLE001
                pass
        return cls(equity=equity, peak_equity=equity, day_key="", day_start_equity=equity)

    def save(self, path: Path):
        self.updated_at = dt.datetime.now(dt.timezone.utc).isoformat()
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2))


class RiskGuard:
    def __init__(self, cfg=CONFIG, state: RiskState | None = None):
        self.cfg = cfg
        self.path = cfg.state_dir / "risk_state.json"
        self.state = state or RiskState.load(self.path, cfg.paper_equity)

    # ---- 계좌 단위 평가 ----
    def update_equity(self, equity: float, now: dt.datetime | None = None):
        now = now or dt.datetime.now(dt.timezone.utc)
        day = now.strftime("%Y-%m-%d")
        s = self.state
        if s.day_key != day:
            s.day_key = day
            s.day_start_equity = equity
            s.halted = False
            s.halt_reason = ""
        s.equity = equity
        s.peak_equity = max(s.peak_equity, equity)
        dd = self.cfg.emergency_max_dd_pct
        dl = self.cfg.emergency_daily_loss_pct
        if dd > 0 and equity <= s.peak_equity * (1 - dd / 100):
            s.halted = True
            s.halt_reason = f"EMERGENCY_MAX_DD_PCT {dd}%"
        if dl > 0 and equity <= s.day_start_equity * (1 - dl / 100):
            s.halted = True
            s.halt_reason = f"EMERGENCY_DAILY_LOSS_PCT {dl}%"
        s.save(self.path)

    # ---- 진입 전 점검 ----
    def check_entry(self, symbol: str, policy: Policy, status: str,
                    leverage_ok: bool = True) -> tuple[bool, list[str]]:
        reasons = []
        if status != "ACTIVE":
            reasons.append(f"모델 상태 {status} → 신규 진입 금지")
        if self.state.halted:
            reasons.append(f"계좌 비상 브레이크: {self.state.halt_reason}")
        if policy.leverage > self.cfg.max_leverage_venue:
            reasons.append(f"레버리지 {policy.leverage}x > 거래소 상한 {self.cfg.max_leverage_venue}x")
        if not leverage_ok:
            reasons.append("레버리지/마진 설정 실패")
        return (len(reasons) == 0), reasons

    def effective_leverage(self, policy: Policy) -> float:
        return float(min(policy.leverage, self.cfg.max_leverage_venue))

    def describe(self) -> str:
        s = self.state
        return (f"equity=${s.equity:,.2f} peak=${s.peak_equity:,.2f} "
                f"day={s.day_key or '-'} halted={s.halted} {s.halt_reason}")
