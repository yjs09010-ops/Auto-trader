"""
이벤트 기반 백테스터 — 거래소 역학만 구현하고, 전략 결정은 전부 policy 가 들고 온다.

  - 진입: 봉 종가에 확정된 방향 신호 → 다음 봉 시가 체결 (maker 2bp + 슬리피지 1bp)
  - 청산: 손절/트레일은 taker 5bp, 익절·시간·신호반전·일자청산은 maker 2bp, 모두 슬리피지 1bp
  - 펀딩: 00/08/16 UTC 정산 시각에 보유 중이면 실제 정산레이트 부과 (롱이 +면 지불)
  - 격리 마진: 명목가 = 진입자본 × (학습된 레버리지), 마진 = 명목가/레버리지
      청산가 = 진입가 × (1 - 1/L + MMR)  (롱)   진입가 × (1 + 1/L - MMR)  (숏)
      봉 고저가 청산가를 건드리면 그 포지션의 마진 전액을 잃고 청산 (손실은 마진으로 한정)
  - 같은 봉에서 손절·익절·청산이 겹치면 가격상 먼저 닿는 쪽, 동일가면 손절 우선
  - 구간 끝에 남은 포지션은 마지막 봉 종가로 청산
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import CONFIG

warnings.filterwarnings("ignore", message="no explicit representation of timezones")

TRADE_COLS = [
    "symbol", "tf", "fold", "dir", "entry_ts", "exit_ts", "entry_price", "exit_price",
    "qty", "notional", "leverage", "liq_price", "gross_pnl", "fees", "funding",
    "net_pnl", "ret_on_equity", "bars_held", "exit_reason", "equity_after",
]


@dataclass
class MarketData:
    symbol: str
    tf: str
    ts: np.ndarray
    index: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    funding: np.ndarray
    day_key: np.ndarray
    hour: np.ndarray
    on_settlement: np.ndarray
    last_of_day: np.ndarray
    n: int
    bars_per_day: float = 1.0
    df: pd.DataFrame | None = None


_MD_CACHE: dict = {}


def market_data(symbol: str, tf: str, df: pd.DataFrame) -> MarketData:
    key = (symbol, tf)
    if key in _MD_CACHE:
        return _MD_CACHE[key]
    index = pd.DatetimeIndex(df["ts"])
    # pandas 3 의 DatetimeIndex.asi8 단위는 해상도에 따라 us/ns 로 달라진다 →
    # 시간/일자 경계는 반드시 속성에서 직접 꺼내 쓴다.
    day_key = index.normalize().asi8
    hour = index.hour.to_numpy().astype(np.int64)
    minute = index.minute.to_numpy()
    sec = index.second.to_numpy()
    last_of_day = np.zeros(len(df), dtype=bool)
    last_of_day[:-1] = day_key[1:] != day_key[:-1]
    last_of_day[-1] = True
    md = MarketData(
        symbol=symbol, tf=tf, ts=df["ts"].to_numpy(), index=index,
        o=df["open"].to_numpy(float), h=df["high"].to_numpy(float),
        l=df["low"].to_numpy(float), c=df["close"].to_numpy(float),
        atr=df["atr"].to_numpy(float),
        funding=df["funding"].to_numpy(float) if "funding" in df else np.zeros(len(df)),
        day_key=day_key, hour=hour,
        on_settlement=(minute == 0) & (sec == 0),
        last_of_day=last_of_day, n=len(df), df=df)
    _MD_CACHE[key] = md
    return md


def run_backtest(md: MarketData, entries: np.ndarray, stop_dist: np.ndarray,
                 tp_dist: np.ndarray | None, policy, cfg=CONFIG,
                 start: int | None = None, end: int | None = None,
                 equity0: float | None = None, fold: int = -1) -> tuple[pd.DataFrame, pd.Series]:
    """반환: (trades DataFrame, 봉별 평가자본 Series)."""
    n = md.n
    start = 0 if start is None else int(start)
    end = n if end is None else int(end)
    equity0 = float(CONFIG.initial_equity if equity0 is None else equity0)
    if end - start < 3:
        return pd.DataFrame(columns=TRADE_COLS), pd.Series(dtype=float)

    o, hi, lo, cl = md.o, md.h, md.l, md.c
    atr, fund, day_key, ts = md.atr, md.funding, md.day_key, md.ts
    hour, on_settlement = md.hour, md.on_settlement
    settle_hours = cfg.funding_settlement_hours

    fee_m = cfg.maker_fee_bps / 1e4
    fee_t = cfg.taker_fee_bps / 1e4
    slip = cfg.slippage_bps / 1e4
    mmr = cfg.maintenance_margin_rate
    L = float(policy.leverage)
    max_hold = int(policy.max_hold)
    intraday = bool(policy.intraday_flat)
    reversal = bool(policy.reversal_exit)
    last_of_day = md.last_of_day

    equity = equity0
    eq_bar = np.full(n, np.nan)
    trades: list[dict] = []

    # position scalars
    in_pos = False
    pdir = 0
    entry_px = stop_px = tp_px = liq_px = 0.0
    qty = notional = margin = 0.0
    entry_idx = 0
    ep_ts = ts[0]
    fees_paid = fund_acc = 0.0
    trailing = False
    hi_since = lo_since = 0.0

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
            symbol=md.symbol, tf=md.tf, fold=fold, dir=pdir,
            entry_ts=ep_ts, exit_ts=ts[i], entry_price=entry_px, exit_price=fill,
            qty=qty, notional=notional, leverage=L, liq_price=liq_px,
            gross_pnl=gross, fees=fees_paid + fee, funding=-fund_acc,
            net_pnl=net, ret_on_equity=net / max(margin, 1e-9),
            bars_held=i - entry_idx, exit_reason=reason, equity_after=equity))
        in_pos = False

    cur_day = day_key[start]
    day_start_eq = equity
    em_dd = cfg.emergency_daily_loss_pct
    em_max = cfg.emergency_max_dd_pct
    peak_eq = equity
    halted = False

    for i in range(start, end):
        if day_key[i] != cur_day:
            cur_day = day_key[i]
            day_start_eq = equity
            halted = halted and (em_max > 0)

        # 1) 보유 포지션 청산 점검
        if in_pos and entry_idx < i:
            # 손절가와 청산가 중 먼저 닿는 것
            if pdir > 0:
                first = max(stop_px, liq_px) if stop_px > 0 else liq_px
                hit = lo[i] <= first
                is_liq = (liq_px >= stop_px) or stop_px <= 0
            else:
                first = min(stop_px, liq_px) if stop_px > 0 else liq_px
                hit = hi[i] >= first
                is_liq = (liq_px <= stop_px) or stop_px <= 0

            if hit:
                if is_liq:
                    close_pos(i, liq_px, fee_t, "liquidation")
                else:
                    px = min(o[i], first) if pdir > 0 else max(o[i], first)
                    close_pos(i, px, fee_t, "trail" if trailing else "stop")
            elif tp_px > 0 and ((pdir > 0 and hi[i] >= tp_px) or (pdir < 0 and lo[i] <= tp_px)):
                close_pos(i, tp_px, fee_m, "take_profit")

            if in_pos:
                if on_settlement[i] and hour[i] in settle_hours:
                    fund_acc += pdir * notional * fund[i]
                # 트레일 갱신
                if policy.trail_atr > 0 and np.isfinite(atr[i]):
                    k = policy.trail_atr * atr[i]
                    if pdir > 0:
                        ns = hi[i] - k
                        if ns > stop_px:
                            stop_px, trailing = ns, True
                    else:
                        ns = lo[i] + k
                        if ns < stop_px or stop_px <= 0:
                            stop_px, trailing = ns, True
                held = i - entry_idx
                if held >= max_hold:
                    close_pos(i, cl[i], fee_m, "max_hold")
                elif intraday and last_of_day[i]:
                    close_pos(i, cl[i], fee_m, "intraday_flat")

        # 2) 평가자본
        if in_pos:
            upnl = pdir * (cl[i] - entry_px) * qty
            upnl = max(upnl, -margin)
            eq_mark = equity + upnl - fund_acc
        else:
            eq_mark = equity
        eq_bar[i] = eq_mark
        peak_eq = max(peak_eq, eq_mark)
        if not halted:
            if em_dd > 0 and eq_mark <= day_start_eq * (1 - em_dd / 100):
                halted = True
            if em_max > 0 and eq_mark <= peak_eq * (1 - em_max / 100):
                halted = True

        # 3) 신규 진입 (i-1 종가 신호 → i 시가)
        if (not in_pos) and (not halted) and i > start:
            sig = int(entries[i - 1])
            sd = float(stop_dist[i - 1]) if stop_dist is not None else 0.0
            if sig != 0:
                px = o[i] * (1 + sig * slip)
                eq_for_size = equity
                notional_new = eq_for_size * L
                if notional_new < cfg.min_notional:
                    continue
                q = notional_new / px
                stop_new = 0.0
                if sd > 0:
                    stop_new = px - sig * sd
                m = notional_new / L
                liq = px * (1 - sig * (1 / L - mmr))
                fee = notional_new * fee_m
                equity -= fee
                pdir = sig
                entry_px, qty, notional, margin = px, q, notional_new, m
                stop_px, tp_px, liq_px = stop_new, 0.0, liq
                if tp_dist is not None and np.isfinite(tp_dist[i - 1]) and tp_dist[i - 1] > 0:
                    tp_px = px + sig * float(tp_dist[i - 1])
                entry_idx, ep_ts, fees_paid, fund_acc = i, ts[i], fee, 0.0
                trailing = False
                in_pos = True
                hi_since, lo_since = hi[i], lo[i]

                # 진입 봉 안에서 닿는지 (보수적으로 손절/청산 먼저)
                if pdir > 0:
                    if lo[i] <= max(stop_px, liq_px):
                        if liq_px >= stop_px:
                            close_pos(i, liq_px, fee_t, "liquidation")
                        else:
                            close_pos(i, min(o[i], stop_px), fee_t, "stop")
                    elif tp_px > 0 and hi[i] >= tp_px:
                        close_pos(i, tp_px, fee_m, "take_profit")
                else:
                    if hi[i] >= min(stop_px if stop_px > 0 else liq_px, liq_px):
                        if liq_px <= stop_px or stop_px <= 0:
                            close_pos(i, liq_px, fee_t, "liquidation")
                        else:
                            close_pos(i, max(o[i], stop_px), fee_t, "stop")
                    elif tp_px > 0 and lo[i] <= tp_px:
                        close_pos(i, tp_px, fee_m, "take_profit")

        # 4) 신호 반전 청산 (종가)
        if in_pos and reversal and i > start and entries[i] * pdir < 0:
            close_pos(i, cl[i], fee_m, "reversal")

    if in_pos:
        close_pos(end - 1, cl[end - 1], fee_t, "eod_close")

    tr = pd.DataFrame(trades, columns=TRADE_COLS) if trades else pd.DataFrame(columns=TRADE_COLS)
    eq = pd.Series(eq_bar[start:end], index=md.index[start:end])
    return tr, eq


# ------------------------------------------------------------------ metrics
def metrics_from_trades(tr: pd.DataFrame, eq_bar: pd.Series | None = None,
                        equity0: float = CONFIG.initial_equity) -> dict:
    if tr is None or len(tr) == 0:
        return dict(trades=0, win_rate=0.0, profit_factor=0.0, net_return_pct=0.0,
                    net_profit_usd=0.0, ending_equity=equity0, max_dd_pct=0.0,
                    max_dd_usd=0.0, tstat=0.0, avg_ret_pct=0.0, sharpe=0.0,
                    long_pct=0.0, avg_bars=0.0, liquidations=0, avg_leverage=0.0)
    r = tr["ret_on_equity"].to_numpy(float)
    n = len(r)
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else (10.0 if len(wins) else 0.0)
    sd = r.std(ddof=1) if n > 1 else 0.0
    t = r.mean() / sd * np.sqrt(n) if sd > max(1e-9, abs(r.mean()) * 1e-6) else 0.0
    t = float(np.clip(t, -20, 20))

    if eq_bar is not None and len(eq_bar) > 0:
        curve = np.concatenate([[equity0], eq_bar.astype(float).to_numpy()])
    else:
        curve = np.concatenate([[equity0], equity0 * np.cumprod(1 + r)])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    mdd_pct = float(dd.min() * 100)
    mdd_usd = float((curve - peak).min())
    ending = float(curve[-1])
    # 일별 샤프
    if eq_bar is not None and len(eq_bar) > 2:
        d = eq_bar.astype(float).groupby(eq_bar.index.floor("D")).last()
        dr = d.pct_change().dropna()
        sharpe = float(dr.mean() / dr.std(ddof=1) * np.sqrt(365)) if dr.std(ddof=1) > 0 else 0.0
    else:
        sharpe = 0.0
    return dict(
        trades=int(n), win_rate=float((r > 0).mean() * 100), profit_factor=float(pf),
        net_return_pct=float((ending / equity0 - 1) * 100),
        net_profit_usd=float(ending - equity0), ending_equity=ending,
        max_dd_pct=mdd_pct, max_dd_usd=mdd_usd, tstat=float(t),
        avg_ret_pct=float(r.mean() * 100), sharpe=sharpe,
        long_pct=float((tr["dir"] > 0).mean() * 100), avg_bars=float(tr["bars_held"].mean()),
        liquidations=int((tr["exit_reason"] == "liquidation").sum()),
        avg_leverage=float(tr["leverage"].mean()))
