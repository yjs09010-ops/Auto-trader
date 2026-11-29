"""
auto-trader 고정 설계도 — 거래소 역학만 고정한다.

원칙 (사용자 지시: "완전 제로 상태에서", "레버리지도 손절도 익절도 싹 처음부터 스스로 학습")
  - 레버리지·손절·익절·보유기간·타임프레임·진입규칙은 이 파일에 고정값으로 두지 않는다.
    전부 auto_train.py 의 정책 탐색(policy learner)이 학습 구간 안에서 스스로 고른다.
  - 여기 남는 것은 오직 '거래소가 정한 물리'와 '승격 게이트'다.
      수수료·슬리피지·격리마진 유지증거금·청산 계산·펀딩 정산
  - 계좌 단위 비상 킬스위치만 .env 로 선택적으로 켤 수 있다 (기본 꺼짐).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Config:
    # ---- 자산 / 검증 구간 ----
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    quote: str = "USDT"
    data_start: str = "2024-11-27"
    data_end: str = "2026-11-27"

    # ---- 자본 (사용자 지정: $10,000) ----
    initial_equity: float = 10_000.0
    initial_equity_ccy: str = "USD"

    # ---- 거래소 역학 (학습 대상 아님) ----
    margin_mode: str = "isolated"          # 격리 마진 고정
    maintenance_margin_rate: float = 0.005 # 유지증거금 0.5% (BTC tier-1 근사)
    maker_fee_bps: float = 2.0             # 편도 2bp
    taker_fee_bps: float = 5.0             # 편도 5bp (손절/청산)
    slippage_bps: float = 1.0              # 편도 1bp
    funding_settlement_hours: tuple = (0, 8, 16)
    max_leverage_venue: float = 10.0       # 거래소가 허용하는 상한 (탐색공간 상한일 뿐, 고정 사용 아님)
    min_notional: float = 5.0

    # ---- 학습/검증 절차 ----
    wf_train_days: int = 90            # 최소 초기 학습일 (이후 30일씩 확장)
    wf_test_days: int = 30
    wf_step_days: int = 30
    val_fraction: float = 0.30             # 학습구간 뒤 30% 는 정책 선택용 (OOS 아님)
    val_days: int | None = None            # 정수면 학습구간 뒤쪽 '정확히 N달력일'을 검증창으로 (val_fraction 대신)
    search_candidates: int = 100           # 폴드마다 뽑는 정책 후보 수
    search_seed: int = 7

    # ---- 승격 게이트 (유일한 고정 판정 기준) ----
    gate_min_tstat: float = 1.8
    gate_min_profit_factor: float = 1.15
    gate_max_drawdown_pct: float = 25.0
    gate_min_positive_fold_pct: float = 55.0
    gate_min_trades: int = 50

    # ---- 계좌 비상 브레이크 (선택, 기본 꺼짐) ----
    emergency_max_dd_pct: float = field(default_factory=lambda: _env_float("EMERGENCY_MAX_DD_PCT", 0.0))
    emergency_daily_loss_pct: float = field(default_factory=lambda: _env_float("EMERGENCY_DAILY_LOSS_PCT", 0.0))

    # ---- 경로 ----
    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"
    outputs_dir: Path = ROOT / "outputs"
    logs_dir: Path = ROOT / "logs"
    state_dir: Path = ROOT / "state"
    active_model_path: Path = ROOT / "models" / "active_model.json"

    # ---- 봇 ----
    mode: str = field(default_factory=lambda: os.environ.get("MODE", "paper"))
    exchange: str = field(default_factory=lambda: os.environ.get("EXCHANGE", "bitget"))
    loop_interval_sec: int = 60
    paper_equity: float = field(default_factory=lambda: _env_float("PAPER_EQUITY", 10_000.0))
    retrain_every_days: int = 7
    max_slippage_bps_live: float = 8.0

    @property
    def round_trip_bps(self) -> float:
        return 2 * (self.maker_fee_bps + self.slippage_bps)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
        d["symbols"] = list(self.symbols)
        d["funding_settlement_hours"] = list(self.funding_settlement_hours)
        return d


CONFIG = Config()
for _d in (CONFIG.data_dir, CONFIG.models_dir, CONFIG.outputs_dir, CONFIG.logs_dir, CONFIG.state_dir):
    _d.mkdir(parents=True, exist_ok=True)

TIMEFRAMES = ("15m", "1h", "4h", "1d")
