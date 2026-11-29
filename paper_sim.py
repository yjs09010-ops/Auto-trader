"""
실제 과거 차트에 그대로 넣어보는 페이퍼 트레이딩 ($10,000 시작).

  python3 paper_sim.py                 # 최근 120일, active_model.json 의 정책
  python3 paper_sim.py --days 60
  python3 paper_sim.py --live          # Binance 덤프 대신 Bitget 실시간 캔들로 재생
  python3 paper_sim.py --symbol BTCUSDT

하는 일
  · policy 의 타임프레임 봉을 실제 OHLCV 그대로 재생 (진입 = 다음 봉 시가, 손절/익절/트레일/
    보유기간/신호반전/일자청산 모두 학습된 규칙)
  · 수수료·슬리피지·펀딩·격리마진 청산을 실제 숫자로 차감
  · 체결 로그(outputs/paper_sim_trades.csv)과 차트(outputs/paper_sim.png)를 저장
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
import data as D
import exchange as EX
import features as F
import learner as L
from policy import Policy
from backtest import market_data, run_backtest, metrics_from_trades


def load_plan(symbol: str, policy_kind: str) -> tuple[dict | None, str]:
    active = json.loads(CONFIG.active_model_path.read_text())
    if policy_kind == "active" and symbol in active.get("models", {}):
        return active["models"][symbol], "ACTIVE (promoted)"
    if policy_kind == "active":
        return None, "no promoted policy (CASH_OBSERVE)"
    if symbol in active.get("shadow_models", {}):
        return active["shadow_models"][symbol], "SHADOW (not promoted, no real orders)"
    if symbol in active.get("models", {}):
        return active["models"][symbol], "ACTIVE (promoted)"
    return None, "-"


def build_frame(symbol: str, tf: str, days: int, live: bool) -> pd.DataFrame:
    if live:
        bars = max(400, days * {"15m": 96, "1h": 24, "4h": 6, "1d": 1}[tf] + 400)
        k = EX.klines(symbol, tf, limit=min(bars, 5000))
        return F.build_live(k, tf, EX.funding_history(symbol, days=min(days + 60, 500)), EX.fng())
    ds = D.build_dataset(symbol)
    return F.prepare(ds, tf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--policy", default="shadow", choices=["shadow", "active"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    symbols = [a.symbol] if a.symbol else list(CONFIG.symbols)
    total0 = CONFIG.paper_equity
    weight = 1.0 / len(symbols)
    rows = []
    fig_rows = max(len(symbols), 1)
    fig, axes = plt.subplots(fig_rows + 1, 1, figsize=(14, 4.2 * fig_rows + 3),
                             gridspec_kw={"height_ratios": [3] * fig_rows + [2]})
    axes = np.atleast_1d(axes)

    curves = []
    summary = []
    for ax, symbol in zip(axes, symbols):
        plan, kind = load_plan(symbol, a.policy)
        print(f"[{symbol}] 정책: {kind}")
        if plan is None:
            print(f"[{symbol}] 정책 없음 (auto_train.py 먼저)")
            continue
        policy = Policy.from_dict(plan["policy"])
        model, cols = L.load_model(plan["model_path"])
        df = build_frame(symbol, policy.tf, a.days, a.live)
        edge = L.predict_edge(model, df, cols)
        ent = policy.entries_from_edge(edge)
        md = market_data(symbol, policy.tf, df)
        start = int(md.index.searchsorted(md.index[-1] - pd.Timedelta(days=a.days)))
        tr, eq = run_backtest(md, ent, policy.stop_distance(md.c, md.atr),
                              policy.tp_distance(md.c, md.atr), policy, CONFIG,
                              start=start, end=md.n, equity0=total0 * weight)
        met = metrics_from_trades(tr, eq, equity0=total0 * weight)
        if len(tr):
            rows.append(tr.assign(policy=policy.describe()))
        if len(eq):
            curves.append(eq)
        summary.append(dict(symbol=symbol, policy=policy.describe(), **met))

        d = df.iloc[start:]
        ax.plot(d["ts"], d["close"], color="#333", lw=0.9, label=f"{symbol} ({policy.tf})")
        if len(tr):
            lo = tr[tr["dir"] > 0]
            sh = tr[tr["dir"] < 0]
            ax.scatter(pd.to_datetime(lo["entry_ts"], utc=True), lo["entry_price"], marker="^",
                       s=14, color="#2ca02c", label="long entry", zorder=3, alpha=0.75)
            ax.scatter(pd.to_datetime(sh["entry_ts"], utc=True), sh["entry_price"], marker="v",
                       s=14, color="#d62728", label="short entry", zorder=3, alpha=0.75)
            ax.scatter(pd.to_datetime(lo["exit_ts"], utc=True), lo["exit_price"], marker="x",
                       s=10, color="#145214", label="long exit", zorder=2, alpha=0.6)
            ax.scatter(pd.to_datetime(sh["exit_ts"], utc=True), sh["exit_price"], marker="x",
                       s=10, color="#7f1414", label="short exit", zorder=2, alpha=0.6)
            liq = tr[tr["exit_reason"] == "liquidation"]
            if len(liq):
                ax.scatter(pd.to_datetime(liq["exit_ts"], utc=True), liq["exit_price"],
                           marker="X", s=90, color="black", label="liquidation", zorder=4)
        ax.set_title(f"{symbol} - {kind} - real chart replay ({a.days}d, "
                     f"${met['ending_equity']:,.0f}, {met['net_return_pct']:+.1f}%)")
        ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=3)
        ax.tick_params(axis="x", rotation=25, labelsize=8)

    ax = axes[-1]
    if curves:
        joined = pd.concat([c * (total0 * weight / (total0 * weight)) for c in curves], axis=1)
        joined = joined.ffill()
        port = joined.sum(axis=1) + total0 * (1 - weight * len(curves))
        ax.plot(port.index, port.to_numpy(), color="#4c78a8", lw=1.5, label="portfolio equity")
        ax.axhline(total0, color="black", lw=0.6)
        peak = np.maximum.accumulate(np.concatenate([[total0], port.to_numpy()]))
        curve = np.concatenate([[total0], port.to_numpy()])
        dd = (curve / peak - 1).min() * 100
        ax.set_title(f"Paper equity (start ${total0:,.0f}) -> ${curve[-1]:,.2f} "
                     f"({(curve[-1]/total0-1)*100:+.2f}%), MDD {dd:.1f}%")
        ending = float(curve[-1])
        mdd_usd = float((curve - peak).min())
    else:
        ax.set_title("Paper equity (no trades)")
        ending, mdd_usd = total0, 0.0
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    fig.suptitle("Paper trading simulation on real historical charts", fontsize=13)
    fig.tight_layout()
    out_png = CONFIG.outputs_dir / f"paper_sim{('_'+a.tag) if a.tag else ''}.png"
    fig.savefig(out_png, dpi=125)
    plt.close(fig)

    trades = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out_csv = CONFIG.outputs_dir / f"paper_sim_trades{('_'+a.tag) if a.tag else ''}.csv"
    trades.to_csv(out_csv, index=False)

    print("\n== paper simulation (real bars) ==")
    for s in summary:
        print(f"{s['symbol']:9s} {s['policy']}")
        print(f"   trades={s['trades']} win={s['win_rate']:.1f}% PF={s['profit_factor']:.2f} "
              f"net=${s['net_profit_usd']:+,.2f} ({s['net_return_pct']:+.2f}%) "
              f"MDD={s['max_dd_pct']:.2f}% (${s['max_dd_usd']:,.2f}) liq={s['liquidations']}")
    print(f"\nPORTFOLIO  ${total0:,.2f} → ${ending:,.2f}  "
          f"({(ending/total0-1)*100:+.2f}%, ${ending-total0:+,.2f})  MDD ${mdd_usd:,.2f}")
    if len(trades):
        print(f"fees total ${trades['fees'].sum():,.2f} · funding ${trades['funding'].sum():,.2f} · "
              f"liquidations {int((trades['exit_reason']=='liquidation').sum())}")
    print(f"\n[saved] {out_png}\n[saved] {out_csv}")


if __name__ == "__main__":
    main()
