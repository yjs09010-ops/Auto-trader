"""
24/7 자동매매 봇 (paper 기본) — active_model.json 의 '학습된 정책'만 따른다.

  python3 bot.py --dry-run        설정·모델·거래소 연결·리스크 점검만 (주문 없음)
  python3 bot.py --paper-once     실시간 시세로 1회 판단 + 페이퍼 체결 기록
  python3 bot.py --loop           24/7 반복 (MODE=paper 기본, MODE=live + API 키면 실주문)
  python3 bot.py --loop --shadow  (paper 전용) 미승격 후보정책을 그림자로만 돌려보기
  python3 bot.py --retrain-now    auto_train.py 즉시 재학습 후 정책 다시 읽기

안전장치
  · status 가 CASH_OBSERVE 면 어떤 경우에도 신규 진입 없음 (현금 보유)
  · 레버리지·손절·익절·보유기간은 전부 active_model.json 의 학습값 (봇이 임의로 바꾸지 않음)
  · 주문 전 격리마진·레버리지 설정, 손절 정책이면 보호주문 동반
  · 계좌 비상 브레이크는 .env 로만 켠다 (기본 꺼짐)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG
import exchange as EX
import features as F
import learner as L
from policy import Policy
from risk import RiskGuard
from llm_advisor import LLMAdvisor, market_context

TRADE_LOG = CONFIG.logs_dir / "trades.csv"
STATE = CONFIG.state_dir / "paper_state.json"
POSITIONS = CONFIG.state_dir / "paper_positions.json"
ACTIVE = CONFIG.active_model_path

TRADE_FIELDS = ["ts", "mode", "symbol", "tf", "action", "dir", "price", "qty", "notional",
                "leverage", "fee", "funding", "pnl", "equity_after", "reason", "policy"]


# --------------------------------------------------------------- state
def load_json(p: Path, default):
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return default
    return default


def save_json(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def log_trade(row: dict):
    new = not TRADE_LOG.exists()
    TRADE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(TRADE_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in TRADE_FIELDS})


class PaperBroker:
    """실제 시세로 체결을 흉내내는 페이퍼 계좌 ($10,000 시작)."""

    def __init__(self):
        self.state = load_json(STATE, {"equity": CONFIG.paper_equity,
                                       "start": CONFIG.paper_equity,
                                       "positions": {}, "last_retrain": None,
                                       "last_funding": {}})
        if not STATE.exists():
            save_json(STATE, self.state)

    @property
    def equity(self) -> float:
        return float(self.state["equity"])

    def set_equity(self, v: float):
        self.state["equity"] = float(v)
        save_json(STATE, self.state)

    def positions(self) -> dict:
        return self.state.setdefault("positions", {})

    def save(self):
        save_json(STATE, self.state)


# --------------------------------------------------------------- model plan
def load_active() -> dict:
    if not ACTIVE.exists():
        raise SystemExit("models/active_model.json 이 없습니다. 먼저 `python3 auto_train.py` 를 실행하세요.")
    return json.loads(ACTIVE.read_text())


def plan_for(active: dict, symbol: str, shadow: bool) -> dict | None:
    status = active.get("status", "CASH_OBSERVE")
    if status == "ACTIVE" and symbol in active.get("models", {}):
        entry = active["models"][symbol]
        entry["_promoted"] = True
        return entry
    if shadow and symbol in active.get("shadow_models", {}):
        entry = dict(active["shadow_models"][symbol])
        entry["_promoted"] = False
        return entry
    return active.get("models", {}).get(symbol)


def load_policy_bundle(entry: dict) -> tuple[Policy, object, list[str]]:
    policy = Policy.from_dict(entry["policy"])
    mp = entry.get("model_path")
    if not mp or not Path(mp).exists():
        raise RuntimeError(f"모델 파일 없음: {mp}")
    model, cols = L.load_model(mp)
    return policy, model, cols


def live_features(symbol: str, tf: str, bars: int = 700) -> pd.DataFrame:
    k = EX.klines(symbol, tf, limit=bars)
    fund = EX.funding_history(symbol, days=90)
    fng = EX.fng()
    return F.build_live(k, tf, fund, fng)


def edge_now(df: pd.DataFrame, model, cols: list[str]) -> float:
    e = L.predict_edge(model, df, cols)
    v = e[-1]
    return float(v) if np.isfinite(v) else 0.0


# --------------------------------------------------------------- paper cycle
def paper_cycle(active: dict, shadow: bool, verbose: bool = True,
                advisor: LLMAdvisor | None = None) -> dict:
    broker = PaperBroker()
    risk = RiskGuard()
    equity = broker.equity
    risk.update_equity(equity)
    out = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "equity": equity, "actions": []}

    for symbol in CONFIG.symbols:
        entry = plan_for(active, symbol, shadow)
        if entry is None:
            if verbose:
                print(f"[{symbol}] 승격 모델 없음 → 현금 보유")
            continue
        try:
            policy, model, cols = load_policy_bundle(entry)
        except Exception as e:  # noqa: BLE001
            print(f"[{symbol}] 모델 로드 실패: {e}")
            continue

        df = live_features(symbol, policy.tf)
        if len(df) < 300:
            print(f"[{symbol}] 봉 부족({len(df)}) → 건너뜀")
            continue
        tick = EX.ticker(symbol)
        price = tick["last"] or float(df["close"].iloc[-1])
        edge = edge_now(df, model, cols)
        atr = float(df["atr"].iloc[-1]) if np.isfinite(df["atr"].iloc[-1]) else price * 0.01
        ent = policy.entries_from_edge(np.array([edge]))[0]
        pos = broker.positions().get(symbol)
        status = "ACTIVE" if entry.get("_promoted") else "SHADOW"
        now = dt.datetime.now(dt.timezone.utc)

        # ---------------- 보유 중: 청산 점검 ----------------
        if pos:
            d = int(pos["dir"])
            bar = df.iloc[-1]
            exit_reason, exit_px = None, None
            stop, tp = float(pos["stop"]), float(pos.get("tp") or 0)
            # 봉 고저 기준 손절/익절 (실시간이면 현재가도 포함)
            if d > 0:
                lo = min(float(bar["low"]), price)
                hi = max(float(bar["high"]), price)
                if stop > 0 and lo <= stop:
                    exit_reason, exit_px = "stop", stop
                elif tp > 0 and hi >= tp:
                    exit_reason, exit_px = "take_profit", tp
            else:
                hi = max(float(bar["high"]), price)
                lo = min(float(bar["low"]), price)
                if stop > 0 and hi >= stop:
                    exit_reason, exit_px = "stop", stop
                elif tp > 0 and lo <= tp:
                    exit_reason, exit_px = "take_profit", tp

            # 트레일 갱신
            if policy.trail_atr > 0 and np.isfinite(bar["atr"]):
                k = policy.trail_atr * float(bar["atr"])
                if d > 0:
                    ns = float(bar["high"]) - k
                    if ns > stop:
                        pos["stop"] = ns
                else:
                    ns = float(bar["low"]) + k
                    if ns < stop or stop <= 0:
                        pos["stop"] = ns

            held_bars = int(pos.get("bars", 0)) + 1
            pos["bars"] = held_bars
            if not exit_reason and policy.reversal_exit and ent * d < 0:
                exit_reason, exit_px = "reversal", price
            if not exit_reason and held_bars >= policy.max_hold:
                exit_reason, exit_px = "max_hold", price
            if not exit_reason and policy.intraday_flat and now.hour >= 23:
                exit_reason, exit_px = "intraday_flat", price

            # 펀딩 정산 (지난 사이 00/08/16 통과분)
            raw_lf = broker.state.get("last_funding", {}).get(symbol, 0)
            last_f = pd.Timestamp(raw_lf)
            last_f = last_f.tz_localize("UTC") if last_f.tzinfo is None else last_f.tz_convert("UTC")
            entry_t = pd.Timestamp(pos["entry_ts"])
            entry_t = entry_t.tz_localize("UTC") if entry_t.tzinfo is None else entry_t.tz_convert("UTC")
            for ts in pd.date_range(max(last_f, entry_t), now, freq="8h"):
                if ts.hour in (0, 8, 16) and ts > last_f:
                    fr = float(df["funding"].iloc[-1])
                    fee = d * float(pos["notional"]) * fr
                    pos["funding_acc"] = float(pos.get("funding_acc", 0)) + fee
                    broker.state.setdefault("last_funding", {})[symbol] = str(ts)

            if exit_reason:
                fill = float(exit_px) * (1 - d * CONFIG.slippage_bps / 1e4)
                fee_rate = CONFIG.taker_fee_bps if exit_reason in ("stop", "max_hold", "reversal",
                                                                  "intraday_flat", "eod_close") else CONFIG.maker_fee_bps
                fee = float(pos["notional"]) * fee_rate / 1e4
                pnl = d * (fill - float(pos["entry_price"])) * float(pos["qty"]) - fee - float(pos.get("funding_acc", 0))
                equity += pnl
                broker.set_equity(equity)
                log_trade(dict(ts=now.isoformat(), mode="paper" if entry.get("_promoted") else "shadow",
                               symbol=symbol, tf=policy.tf, action="exit", dir=d, price=fill,
                               qty=pos["qty"], notional=pos["notional"], leverage=pos["leverage"],
                               fee=fee, funding=pos.get("funding_acc", 0), pnl=pnl,
                               equity_after=equity, reason=exit_reason, policy=policy.describe()))
                broker.positions().pop(symbol, None)
                out["actions"].append(dict(symbol=symbol, action="exit", reason=exit_reason,
                                           price=fill, pnl=pnl, equity=equity))
                if advisor is not None and advisor.enabled:
                    try:
                        advisor.explain_trade(
                            dict(ts=now.isoformat(), symbol=symbol, action="exit", dir=d,
                                 price=round(fill, 4), reason=exit_reason,
                                 pnl_usd=round(pnl, 2), equity_usd=round(equity, 2)),
                            market_context(df, policy.describe(), edge))
                    except Exception as e:  # noqa: BLE001
                        print(f"[llm] explain 실패(무시): {e}")
                if verbose:
                    print(f"[{symbol}] 청산 {exit_reason} @ {fill:.2f} pnl=${pnl:+,.2f} eq=${equity:,.2f}")
                pos = None

        # ---------------- 미보유: 진입 ----------------
        if pos is None and ent != 0:
            ok, reasons = risk.check_entry(symbol, policy, status if entry.get("_promoted") else "SHADOW")
            if status == "SHADOW":
                ok, reasons = (not broker.state.get("shadow_blocked", False)), ["shadow: 실주문 아님"]
                ok = True
            if not ok:
                if verbose:
                    print(f"[{symbol}] 진입 거부: {', '.join(reasons)}")
            else:
                d = int(ent)
                if advisor is not None and advisor.enabled:
                    try:
                        verdict = advisor.regime_check(
                            symbol, d, market_context(df, policy.describe(), edge))
                        if not verdict.allow:
                            log_trade(dict(ts=now.isoformat(), symbol=symbol, tf=policy.tf,
                                           action="veto", dir=d, price=price, qty=0,
                                           notional=0, leverage=policy.leverage, fee=0, funding=0,
                                           pnl=0, equity_after=equity,
                                           reason=f"LLM veto({verdict.confidence:.2f}): {verdict.reason}",
                                           policy=policy.describe(), mode="paper"))
                            if verbose:
                                print(f"[{symbol}] LLM 거부권: {verdict.reason} ({verdict.source})")
                            continue
                        if verbose:
                            print(f"[{symbol}] LLM 점검 통과 ({verdict.confidence:.2f}) {verdict.reason}")
                    except Exception as e:  # noqa: BLE001
                        print(f"[llm] 점검 실패 → fail-open: {e}")
                fill = price * (1 + d * CONFIG.slippage_bps / 1e4)
                lev = risk.effective_leverage(policy)
                notional = equity * lev
                qty = notional / fill
                sd = float(policy.stop_distance(np.array([fill]), np.array([atr]))[0])
                td = float(policy.tp_distance(np.array([fill]), np.array([atr]))[0])
                stop = fill - d * sd if sd > 0 else 0.0
                tp = fill + d * td if np.isfinite(td) and td > 0 else 0.0
                fee = notional * CONFIG.maker_fee_bps / 1e4
                equity -= fee
                broker.set_equity(equity)
                broker.positions()[symbol] = dict(
                    dir=d, entry_price=fill, qty=qty, notional=notional, leverage=lev,
                    stop=stop, tp=tp, entry_ts=now.isoformat(), bars=0, funding_acc=0.0,
                    policy=policy.describe())
                log_trade(dict(ts=now.isoformat(), mode="paper" if entry.get("_promoted") else "shadow",
                               symbol=symbol, tf=policy.tf, action="entry", dir=d, price=fill,
                               qty=qty, notional=notional, leverage=lev, fee=fee, funding=0,
                               pnl=-fee, equity_after=equity, reason=f"edge={edge:+.2f}",
                               policy=policy.describe()))
                out["actions"].append(dict(symbol=symbol, action="entry", dir=d, price=fill,
                                           notional=notional, leverage=lev, equity=equity))
                if verbose:
                    print(f"[{symbol}] 진입 {'LONG' if d > 0 else 'SHORT'} @ {fill:.2f} "
                          f"{lev:g}x (edge {edge:+.2f}) SL={stop:.2f} TP={tp or 0:.2f}")

        if verbose:
            print(f"  · {symbol} {policy.tf} edge={edge:+.2f} thr={policy.entry_thr:g} "
                  f"price={price:.2f} pos={'보유' if symbol in broker.positions() else '없음'}")

    broker.save()
    out["equity"] = broker.equity
    return out


# --------------------------------------------------------------- live trading
def live_cycle(active: dict, verbose: bool = True, advisor: LLMAdvisor | None = None) -> dict:
    if not EX.LiveTrader.has_keys():
        raise SystemExit("MODE=live 인데 API_KEY/API_SECRET 이 없습니다. .env 를 채우거나 MODE=paper 로 두세요.")
    if active.get("status") != "ACTIVE":
        print(f"[live] 모델 상태 {active.get('status')} → 신규 진입 없음 (현금 보유)")
        return {"equity": None, "actions": []}
    try:
        trader = EX.LiveTrader()
    except ImportError:
        raise SystemExit("ccxt 가 필요합니다: pip install ccxt")
    risk = RiskGuard()
    equity = trader.equity_usdt()
    risk.update_equity(equity)
    out = {"equity": equity, "actions": []}
    for symbol, entry in active.get("models", {}).items():
        policy, model, cols = load_policy_bundle(entry)
        trader.prepare(symbol, risk.effective_leverage(policy))
        df = live_features(symbol, policy.tf)
        edge = edge_now(df, model, cols)
        ent = int(policy.entries_from_edge(np.array([edge]))[0])
        pos = trader.position(symbol)
        price = trader.last_price(symbol)
        atr = float(df["atr"].iloc[-1])
        if pos:
            if policy.reversal_exit and ent * pos["dir"] < 0:
                trader.market_order(symbol, "sell" if pos["dir"] > 0 else "buy", pos["qty"], True)
                out["actions"].append(dict(symbol=symbol, action="exit", reason="reversal"))
                if verbose:
                    print(f"[live] {symbol} 신호반전 청산")
        elif ent != 0:
            ok, reasons = risk.check_entry(symbol, policy, active["status"])
            if not ok:
                print(f"[live] {symbol} 진입 거부: {', '.join(reasons)}")
                continue
            if advisor is not None and advisor.enabled:
                try:
                    verdict = advisor.regime_check(symbol, ent,
                                                   market_context(df, policy.describe(), edge))
                    if not verdict.allow:
                        print(f"[live] {symbol} LLM 거부권: {verdict.reason}")
                        continue
                except Exception as e:  # noqa: BLE001
                    print(f"[llm] 점검 실패 → fail-open: {e}")
            lev = risk.effective_leverage(policy)
            notional = equity * lev
            qty = round(notional / price, 6)
            side = "buy" if ent > 0 else "sell"
            trader.market_order(symbol, side, qty)
            sd = float(policy.stop_distance(np.array([price]), np.array([atr]))[0])
            if sd > 0:
                stop_px = price - ent * sd
                trader.stop_order(symbol, "sell" if ent > 0 else "buy", qty, stop_px)
            log_trade(dict(ts=dt.datetime.now(dt.timezone.utc).isoformat(), mode="live",
                           symbol=symbol, tf=policy.tf, action="entry", dir=ent, price=price,
                           qty=qty, notional=notional, leverage=lev, fee=notional * CONFIG.maker_fee_bps / 1e4,
                           funding=0, pnl=0, equity_after=equity, reason=f"edge={edge:+.2f}",
                           policy=policy.describe()))
            out["actions"].append(dict(symbol=symbol, action="entry", dir=ent, price=price))
            if verbose:
                print(f"[live] {symbol} {'LONG' if ent > 0 else 'SHORT'} {qty} @ {price} lev={lev:g}x")
    return out


# --------------------------------------------------------------- commands
def cmd_dry_run(active: dict, shadow: bool, advisor: LLMAdvisor | None = None) -> int:
    print("== dry-run ==")
    print(f"status: {active.get('status')}  generated: {active.get('generated_at')}")
    print(f"capital: ${active.get('initial_equity', CONFIG.paper_equity):,.0f} "
          f"{active.get('currency','USD')}  margin={active.get('margin_mode')}")
    print(f"MODE={CONFIG.mode} EXCHANGE={CONFIG.exchange} keys={'yes' if EX.LiveTrader.has_keys() else 'no'}")
    risk = RiskGuard()
    print(f"risk: {risk.describe()}")
    print(f"llm : {advisor.status() if advisor else 'disabled'}")
    ok = True
    if active.get("status") != "ACTIVE":
        print("\n(참고) 미승격 후보(shadow) 점검 — 실주문·실거래 아님")
        shadow = True
    for s in CONFIG.symbols:
        entry = plan_for(active, s, shadow)
        if not entry:
            print(f"[{s}] 계획 없음 → 현금 보유")
            continue
        try:
            policy, model, cols = load_policy_bundle(entry)
        except Exception as e:  # noqa: BLE001
            print(f"[{s}] 모델 로드 실패: {e}")
            ok = False
            continue
        k = EX.klines(s, policy.tf, limit=300)
        tick = EX.ticker(s)
        print(f"[{s}] {policy.describe()} · {'승격' if entry.get('_promoted') else '그림자(미승격)'}")
        print(f"     실시간 봉 {len(k)}개 최신 {k['ts'].iloc[-1]} · 현재가 {tick['last']:.2f}")
        print(f"     위험: {policy.leverage:g}x 격리, 손절 {policy.stop_type}{policy.stop_val:g}, "
              f"최대보유 {policy.max_hold}봉")
    print("결과:", "OK" if ok else "확인 필요")
    return 0 if ok else 1


def cmd_retrain():
    print("== auto_train.py 재학습 시작 ==")
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "auto_train.py")],
                       cwd=str(Path(__file__).parent))
    print("재학습 종료:", r.returncode)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--paper-once", action="store_true")
    g.add_argument("--loop", action="store_true")
    g.add_argument("--retrain-now", action="store_true")
    ap.add_argument("--shadow", action="store_true", help="미승격 후보정책을 paper 그림자로만 실행")
    ap.add_argument("--auto-retrain", action="store_true", help="loop 중 주기적 재학습")
    a = ap.parse_args()

    if a.retrain_now:
        sys.exit(cmd_retrain())

    active = load_active()
    advisor = LLMAdvisor()
    if a.dry_run:
        sys.exit(cmd_dry_run(active, a.shadow, advisor))

    if a.paper_once:
        r = paper_cycle(active, a.shadow, advisor=advisor)
        print(f"완료: equity=${r['equity']:,.2f}")
        sys.exit(0)

    # loop
    print(f"[loop] MODE={CONFIG.mode} interval={CONFIG.loop_interval_sec}s "
          f"shadow={a.shadow} status={active.get('status')}")
    last_retrain = time.time()
    while True:
        try:
            active = load_active()
            if CONFIG.mode == "live" and not a.shadow:
                live_cycle(active, advisor=advisor)
            else:
                paper_cycle(active, a.shadow, verbose=True, advisor=advisor)
        except KeyboardInterrupt:
            print("중단")
            break
        except Exception as e:  # noqa: BLE001
            print(f"[error] {e}")
        if a.auto_retrain and (time.time() - last_retrain) > CONFIG.retrain_every_days * 86400:
            cmd_retrain()
            last_retrain = time.time()
        time.sleep(CONFIG.loop_interval_sec)


if __name__ == "__main__":
    main()
