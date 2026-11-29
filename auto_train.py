"""
제로 상태(zero-prior) 자기학습 자동매매 — 워크포워드 학습/검증기.

  python3 auto_train.py                  # BTC+ETH, 2년 전체
  python3 auto_train.py --symbols BTCUSDT
  python3 auto_train.py --quick          # 최근 3폴드만 (점검용)
  python3 auto_train.py --candidates 60  # 폴드당 정책 후보 수

학습하는 것 (사람이 정한 규칙 없음)
  · 방향/플랫      : 원시 시장상태 → 기대수익(ATR 단위) 회귀모델 + 진입 임계값
  · 레버리지        : 1x,2x,3x,5x,7x,10x 중 (격리마진·청산 물리로 평가)
  · 손절 / 익절     : 없음·ATR배수·% 중, 폭까지
  · 트레일 / 보유기간: 없음·ATR배수, 15m~1d 멀티데이 보유
  · 일자청산 여부 / 신호반전 청산 여부
  · 타임프레임      : 15m / 1h / 4h / 1d

절차 (폴드마다)
  학습 120일 중 앞 70%로 모델 학습 → 뒤 30%에서 정책 후보 탐색 → 다음 30일 OOS
  OOS는 정책 선택에 단 한 번도 쓰지 않는다.

자본: $10,000 USD 시작. 결과는 USD 잔고·순손익·MDD(USD,%)로 보고한다.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG, TIMEFRAMES
import data as D
import features as F
import learner as L
from policy import Policy, HORIZON, TF_BARS_PER_DAY
from backtest import market_data, run_backtest, metrics_from_trades

CACHE = CONFIG.outputs_dir / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
# ------------------------------------------------------------------ folds
def make_folds(df: pd.DataFrame, cfg=CONFIG, limit: int | None = None) -> list[dict]:
    """앵커드 확장(anchored) 워크포워드: 학습은 데이터 시작부터, 최소 학습일부터 30일씩 늘린다."""
    t = pd.to_datetime(df["ts"])
    start, end = t.iloc[0], t.iloc[-1]
    out, k = [], 0
    while True:
        tr_s = start
        tr_e = start + pd.Timedelta(days=cfg.wf_train_days + k * cfg.wf_step_days)
        te_e = tr_e + pd.Timedelta(days=cfg.wf_test_days)
        if te_e > end:
            break
        out.append(dict(fold=k, train_start_ts=tr_s, train_end_ts=tr_e,
                        test_start_ts=tr_e, test_end_ts=te_e))
        k += 1
    return out[-limit:] if limit else out


def val_start_idx(index: pd.DatetimeIndex, train_start: int, train_end: int, cfg=CONFIG) -> int:
    """검증구간(정책 선택용) 시작 인덱스. 학습구간 → 검증구간 → OOS 순서는 항상 지킨다.

    cfg.val_days 가 정수면: 학습구간 마지막 봉에서 뒤로 정확히 그 달력일 수만큼이 검증창.
    (모델 학습은 그 앞부분만 쓰고, 경계에서 horizon 만큼 purge — 미래정보 누설 없음)
    cfg.val_days 가 None 이면: 기존처럼 학습구간 뒤 val_fraction 비율.
    """
    lo = train_start + 1
    if cfg.val_days:
        t_end = index[train_end - 1]
        t_val = t_end - pd.Timedelta(days=int(cfg.val_days))
        v = int(index.searchsorted(t_val, side="left"))
        return min(max(v, lo), train_end - 1)
    frac = int(train_start + (1 - cfg.val_fraction) * (train_end - train_start))
    return min(max(frac, lo), train_end - 1)


def fold_indices(index: pd.DatetimeIndex, folds: list[dict]) -> list[dict]:
    out = []
    for fo in folds:
        i0 = int(index.searchsorted(fo["train_start_ts"]))
        i1 = int(index.searchsorted(fo["train_end_ts"]))
        i2 = int(index.searchsorted(fo["test_end_ts"]))
        if i2 <= i1 + 2:
            continue
        out.append(dict(fold=fo["fold"], train_start=i0, train_end=i1,
                        test_start=i1, test_end=i2,
                        test_start_ts=str(index[i1]), test_end_ts=str(index[i2 - 1])))
    return out


MIN_TRADES_VAL = {"15m": 8, "1h": 6, "4h": 4, "1d": 2}


def qualifies(met: dict, tf: str) -> bool:
    """검증구간에서 승격 게이트와 같은 방향의 최소 생존 조건."""
    need = MIN_TRADES_VAL.get(tf, 4)
    return (met["trades"] >= need and met["max_dd_pct"] >= -35.0
            and met["profit_factor"] >= 1.0 and met["tstat"] > 0)


def score_of(met: dict, tf: str = "1h") -> float:
    """선택 목적함수: t값, 표본 부족·과도한 낙폭은 감점 (게이트와 같은 방향)."""
    need = MIN_TRADES_VAL.get(tf, 4)
    sc = met["tstat"]
    if met["trades"] < need:
        sc -= 2.0 + 0.25 * (need - met["trades"])
    sc -= 0.06 * max(0.0, -met["max_dd_pct"] - 25.0)
    return sc


# ------------------------------------------------------------------ one symbol
def train_symbol(symbol: str, frames: dict, folds: list[dict], cfg=CONFIG,
                 n_candidates: int | None = None, verbose=True) -> dict:
    n_candidates = n_candidates or cfg.search_candidates
    edges_by_fold: dict = {}
    chosen_by_fold: dict = {}
    fold_rows = []
    all_trades, eq_pieces = [], []
    equity = cfg.initial_equity
    t_start = time.time()
    fold_ic: dict = {}

    for fo in folds:
        t_fold = time.time()
        # 타임프레임마다 자기 봉 인덱스로 폴드를 자른다
        tf_ind, edges = {}, {}
        for tf in TIMEFRAMES:
            df = frames[(symbol, tf)]
            fi = fold_indices(pd.DatetimeIndex(df["ts"]), [fo])[0]
            tf_ind[tf] = fi
            vs = val_start_idx(pd.DatetimeIndex(df["ts"]), fi["train_start"], fi["train_end"], cfg)
            tf_ind[tf]["val_start"] = vs
            m, cols = L.fit_direction_model(df, fi["train_start"], vs, tf)
            edges[tf] = L.predict_edge(m, df, cols)
            # 같은 모델을 OOS 구간에 그대로 적용 (선택에 쓴 모델과 동일해야 공정)
            if verbose:
                oos_edge = edges[tf][fi["test_start"]:fi["test_end"]]
                y = L.make_target(df, HORIZON[tf]).to_numpy()[fi["test_start"]:fi["test_end"]]
                ok = np.isfinite(oos_edge) & np.isfinite(y)
                ic = float(np.corrcoef(oos_edge[ok], y[ok])[0, 1]) if ok.sum() > 30 else float("nan")
                fold_ic.setdefault(tf, []).append(ic)

        candidates = L.sample_policies(
            n_candidates, cfg.search_seed + fo["fold"] * 101 + (0 if symbol == "BTCUSDT" else 7))
        best = None
        for p in candidates:
            md = market_data(symbol, p.tf, frames[(symbol, p.tf)])
            fi = tf_ind[p.tf]
            vs = fi["val_start"]
            ent = p.entries_from_edge(edges[p.tf])
            sd = p.stop_distance(md.c, md.atr)
            td = p.tp_distance(md.c, md.atr)
            tr, eq = run_backtest(md, ent, sd, td, p, cfg, start=vs, end=fi["train_end"],
                                  equity0=cfg.initial_equity, fold=fo["fold"])
            met = metrics_from_trades(tr, eq)
            sc = score_of(met, p.tf)
            key = (1 if qualifies(met, p.tf) else 0, sc)
            if best is None or key > best[0]:
                best = (key, p, met)
        _, policy, val_met = best

        md = market_data(symbol, policy.tf, frames[(symbol, policy.tf)])
        fi = tf_ind[policy.tf]
        ent = policy.entries_from_edge(edges[policy.tf])
        sd = policy.stop_distance(md.c, md.atr)
        td = policy.tp_distance(md.c, md.atr)
        tr, eq = run_backtest(md, ent, sd, td, policy, cfg,
                              start=fi["test_start"], end=fi["test_end"],
                              equity0=equity, fold=fo["fold"])
        met = metrics_from_trades(tr, eq, equity0=equity)
        tf_idx = pd.DatetimeIndex(frames[(symbol, policy.tf)]["ts"])
        val_days = float((tf_idx[fi["train_end"] - 1] - tf_idx[fi["val_start"]]).total_seconds() / 86400.0)
        if len(tr):
            all_trades.append(tr)
        if len(eq):
            eq_pieces.append(eq)
            equity = float(eq.iloc[-1])
        edges_by_fold[fo["fold"]] = edges
        chosen_by_fold[fo["fold"]] = policy
        fold_rows.append(dict(fold=fo["fold"], test_start=fi["test_start_ts"],
                              test_end=fi["test_end_ts"],
                              policy=policy.to_dict(), policy_str=policy.describe(),
                              val_t=val_met["tstat"], val_trades=val_met["trades"],
                              val_days=val_days,
                              **{f"m_{k}": v for k, v in met.items()}))
        if verbose:
            print(f"  {symbol} f{fo['fold']:02d} {fi['test_start_ts'][:10]} "
                  f"{policy.describe():56s} n={met['trades']:3d} "
                  f"ret={met['net_return_pct']:+7.1f}% eq=${met['ending_equity']:,.0f} "
                  f"t={met['tstat']:+.2f} liq={met['liquidations']} ({time.time()-t_fold:.0f}s)")

    tr = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    eq_curve = pd.concat(eq_pieces).sort_index() if eq_pieces else pd.Series(dtype=float)
    pooled = metrics_from_trades(tr, eq_curve, equity0=cfg.initial_equity)
    pos = int((pd.Series([r["m_net_return_pct"] for r in fold_rows]) > 0).sum())
    with_trades = int((pd.Series([r["m_trades"] for r in fold_rows]) > 0).sum())
    pooled.update(dict(
        folds=len(fold_rows), folds_with_trades=with_trades, positive_folds=pos,
        positive_fold_pct=100.0 * pos / max(with_trades, 1),
        fold_rows=fold_rows, trades_df=tr, equity=eq_curve,
        chosen_by_fold=chosen_by_fold, edges_by_fold=edges_by_fold,
        elapsed=time.time() - t_start, symbol=symbol,
        ic={k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            for k, v in fold_ic.items()}))
    pooled["passed"], pooled["gate_reasons"] = gate_of(pooled, cfg)
    return pooled


def run_frozen(symbol: str, frames: dict, folds: list[dict], chosen_by_fold: dict,
               edges_by_fold: dict, cfg=CONFIG) -> dict:
    """첫 폴드에서 고른 정책을 2년 내내 고정했을 때 (정책 안정성 점검)."""
    policy = chosen_by_fold[folds[0]["fold"]]
    trs, eqs, equity = [], [], cfg.initial_equity
    for fo in folds:
        md = market_data(symbol, policy.tf, frames[(symbol, policy.tf)])
        ind = fold_indices(md.index, [fo])[0]
        edge = edges_by_fold.get(fo["fold"], {}).get(policy.tf)
        if edge is None:
            continue
        ent = policy.entries_from_edge(edge)
        sd = policy.stop_distance(md.c, md.atr)
        td = policy.tp_distance(md.c, md.atr)
        tr, eq = run_backtest(md, ent, sd, td, policy, cfg,
                              start=ind["test_start"], end=ind["test_end"],
                              equity0=equity, fold=fo["fold"])
        if len(tr):
            trs.append(tr)
        if len(eq):
            eqs.append(eq)
            equity = float(eq.iloc[-1])
    tr = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
    eq = pd.concat(eqs).sort_index() if eqs else pd.Series(dtype=float)
    met = metrics_from_trades(tr, eq, equity0=cfg.initial_equity)
    met["policy"] = policy
    met["trades_df"] = tr
    met["equity"] = eq
    return met


def gate_of(met: dict, cfg=CONFIG) -> tuple[bool, list[str]]:
    r = []
    if met["trades"] < cfg.gate_min_trades:
        r.append(f"거래 {met['trades']}<{cfg.gate_min_trades}")
    if met["profit_factor"] < cfg.gate_min_profit_factor:
        r.append(f"PF {met['profit_factor']:.2f}<{cfg.gate_min_profit_factor}")
    if met["tstat"] < cfg.gate_min_tstat:
        r.append(f"t {met['tstat']:+.2f}<{cfg.gate_min_tstat}")
    if met["max_dd_pct"] < -cfg.gate_max_drawdown_pct:
        r.append(f"MDD {met['max_dd_pct']:.1f}%<-{cfg.gate_max_drawdown_pct}%")
    if met.get("positive_fold_pct", 0) < cfg.gate_min_positive_fold_pct:
        r.append(f"플러스 폴드 {met.get('positive_fold_pct', 0):.0f}%<{cfg.gate_min_positive_fold_pct}%")
    return len(r) == 0, r


# ------------------------------------------------------------------ deploy
def build_deploy_model(symbol: str, frames: dict, cfg=CONFIG, verbose=True) -> dict:
    """최근 120일로 모델 재학습 + 최근 30일에서 정책 재선택 (봇이 쓰는 최종본)."""
    df15 = frames[(symbol, "15m")]
    idx = pd.DatetimeIndex(df15["ts"])
    end_ts = idx[-1]
    deploy_days = max(120, cfg.wf_train_days)
    tr_start = int(idx.searchsorted(end_ts - pd.Timedelta(days=deploy_days)))
    tr_end = len(idx)
    val_s = val_start_idx(idx, tr_start, tr_end, cfg)

    edges, models, tf_val = {}, {}, {}
    for tf in TIMEFRAMES:
        df = frames[(symbol, tf)]
        idx_tf = pd.DatetimeIndex(df["ts"])
        s_tf = int(idx_tf.searchsorted(end_ts - pd.Timedelta(days=deploy_days)))
        v_tf = val_start_idx(idx_tf, s_tf, len(idx_tf), cfg)
        tf_val[tf] = v_tf
        m, cols = L.fit_direction_model(df, s_tf, v_tf, tf)
        edges[tf] = L.predict_edge(m, df, cols)
        models[tf] = (m, cols)

    best = None
    cands = L.sample_policies(cfg.search_candidates, cfg.search_seed + 999)
    for p in cands:
        md = market_data(symbol, p.tf, frames[(symbol, p.tf)])
        i1 = tf_val[p.tf]
        ent = p.entries_from_edge(edges[p.tf])
        sd = p.stop_distance(md.c, md.atr)
        td = p.tp_distance(md.c, md.atr)
        tr, eq = run_backtest(md, ent, sd, td, p, cfg, start=i1, end=md.n,
                              equity0=cfg.initial_equity)
        met = metrics_from_trades(tr, eq)
        s = score_of(met, p.tf)
        key = (1 if qualifies(met, p.tf) else 0, s)
        if best is None or key > best[0]:
            best = (key, p, met)
    _, policy, val_met = best

    entry = {"policy": policy.to_dict(), "policy_str": policy.describe(),
             "validation": {k: v for k, v in val_met.items() if not isinstance(v, (pd.DataFrame, pd.Series))},
             "trained_until": str(idx[-1])}
    m, cols = models[policy.tf]
    if m is not None:
        mpath = CONFIG.models_dir / f"{symbol}_{policy.tf}_edge.pkl"
        L.save_model(m, mpath, cols, policy.tf)
        entry["model_path"] = str(mpath)
    if verbose:
        print(f"[deploy] {symbol}: {policy.describe()} (val t={val_met['tstat']:+.2f}, n={val_met['trades']})")
    return entry


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(CONFIG.symbols))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--candidates", type=int, default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--val-days", type=int, default=None,
                    help="검증창을 학습구간 뒤쪽 정확한 달력일수로 고정 (예: 60). 미지정 시 val_fraction 비율")
    ap.add_argument("--train-days", type=int, default=None,
                    help="앵커드 학습구간의 최소 일수 (기본 90). 검증창을 늘릴 때의 대조군용")
    a = ap.parse_args()

    t0 = time.time()
    _kw = {}
    if a.val_days is not None:
        _kw["val_days"] = int(a.val_days)
    if a.train_days is not None:
        _kw["wf_train_days"] = int(a.train_days)
    cfg = dataclasses.replace(CONFIG, **_kw) if _kw else CONFIG
    print(f"== zero-prior auto_train {dt.datetime.now():%Y-%m-%d %H:%M} ==")
    frames = {}
    for s in a.symbols:
        ds = D.build_dataset(s, force=a.refresh)
        for tf in TIMEFRAMES:
            frames[(s, tf)] = F.prepare(ds, tf)
        print(f"[data] {s}: " + ", ".join(f"{tf} {len(frames[(s, tf)]):,}" for tf in TIMEFRAMES))

    folds_all = make_folds(frames[(a.symbols[0], "15m")], cfg,
                           limit=(a.max_folds or (3 if a.quick else None)))
    print(f"[folds] {len(folds_all)}개 {folds_all[0]['test_start_ts']:%Y-%m-%d} ~ "
          f"{folds_all[-1]['test_end_ts']:%Y-%m-%d}")
    print(f"[val] " + (f"최근 {cfg.val_days}달력일 고정 (val_days)" if cfg.val_days
                      else f"학습구간 뒤 {cfg.val_fraction:.0%} (val_fraction)"))

    results = {}
    _val_tag = f"_val{cfg.val_days}" if cfg.val_days else ""
    _tr_tag = f"_t{cfg.wf_train_days}" if a.train_days else ""
    for s in a.symbols:
        cp = CACHE / f"{s}_zero{_val_tag}{_tr_tag}.pkl"
        if cp.exists() and not a.no_cache:
            r = pd.read_pickle(cp)
            print(f"[cache] {s}")
        else:
            print(f"\n--- {s} 정책 학습 ---")
            r = train_symbol(s, frames, folds_all, cfg, a.candidates)
            pd.to_pickle(r, cp)
            print(f"  [IC] {s}: " + ", ".join(f"{k}={v:+.3f}" for k, v in r.get('ic', {}).items()))
            print(f"  >> {s}: n={r['trades']} PF={r['profit_factor']:.2f} t={r['tstat']:+.2f} "
                  f"eq=${r['ending_equity']:,.0f} ({r['net_return_pct']:+.1f}%) "
                  f"MDD={r['max_dd_pct']:.1f}% 폴드+={r['positive_fold_pct']:.0f}% "
                  f"{'PASS' if r['passed'] else 'fail'}")
        results[s] = r

    # 고정 정책 점검
    frozen = {}
    for s in a.symbols:
        if "edges_by_fold" in results[s]:
            frozen[s] = run_frozen(s, frames, folds_all, results[s]["chosen_by_fold"],
                                   results[s]["edges_by_fold"], cfg)
            print(f"[frozen] {s}: {frozen[s]['policy'].describe()} → "
                  f"t={frozen[s]['tstat']:+.2f} eq=${frozen[s]['ending_equity']:,.0f}")

    # 벤치마크
    bench = {}
    oos_start = pd.Timestamp(results[a.symbols[0]]["equity"].index[0])
    for s in a.symbols:
        df = frames[(s, "1h")]
        d = df[df["ts"] >= oos_start]
        bench[s] = dict(oos_bh_pct=float(d["close"].iloc[-1] / d["close"].iloc[0] - 1) * 100,
                        oos_daily=d.set_index("ts")["close"],
                        full_bh_pct=float(df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100)

    passed = [s for s in a.symbols if results[s]["passed"]]
    status = "ACTIVE" if passed else "CASH_OBSERVE"

    # 포트폴리오 ($10,000)
    alloc = {s: (1.0 / len(passed) if s in passed else 0.0) for s in a.symbols}
    port = portfolio_metrics(results, alloc, cfg)

    # 최근 구간으로 재선택한 '배포 후보' — ACTIVE 일 때만 실거래에 쓰인다.
    # CASH_OBSERVE 에서도 shadow 후보로 남겨 paper 재생/모니터링에만 쓴다.
    shadow = {}
    for s in a.symbols:
        try:
            shadow[s] = build_deploy_model(s, frames, cfg)
        except Exception as e:  # noqa: BLE001
            print(f"[deploy] {s} 실패: {e}")
    deploy = {s: shadow[s] for s in passed if s in shadow}

    active = {
        "status": status,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "initial_equity": cfg.initial_equity, "currency": cfg.initial_equity_ccy,
        "data_start": cfg.data_start, "data_end": cfg.data_end,
        "margin_mode": cfg.margin_mode,
        "procedure": {"train_days": cfg.wf_train_days, "val_days": cfg.val_days,
                      "val_fraction": cfg.val_fraction, "test_days": cfg.wf_test_days,
                      "step_days": cfg.wf_step_days,
                      "candidates": a.candidates or cfg.search_candidates,
                      "folds": len(folds_all)},
        "gate": {"min_tstat": cfg.gate_min_tstat, "min_profit_factor": cfg.gate_min_profit_factor,
                 "max_drawdown_pct": cfg.gate_max_drawdown_pct,
                 "min_positive_fold_pct": cfg.gate_min_positive_fold_pct,
                 "min_trades": cfg.gate_min_trades},
        "fees": {"maker_bps": cfg.maker_fee_bps, "taker_bps": cfg.taker_fee_bps,
                 "slippage_bps": cfg.slippage_bps, "mmr": cfg.maintenance_margin_rate},
        "emergency": {"max_dd_pct": cfg.emergency_max_dd_pct,
                      "daily_loss_pct": cfg.emergency_daily_loss_pct},
        "models": deploy,
        "shadow_models": shadow,
        "candidates": [{"symbol": s, **json_metrics(results[s]),
                        "passed": results[s]["passed"], "gate_reasons": results[s]["gate_reasons"]}
                       for s in a.symbols],
        "portfolio": port,
        "note": ("CASH_OBSERVE = 어떤 정책도 승격 게이트를 통과하지 못함. 봇은 신규 진입 없이 현금 보유. "
                 "ACTIVE = models 의 학습된 레버리지/손절/익절/보유정책을 그대로 사용. "
                 "shadow_models 는 최근 구간에서 다시 고른 후보로, paper 재생에만 쓰고 실주문에는 쓰지 않는다."),
    }
    CONFIG.active_model_path.write_text(json.dumps(active, ensure_ascii=False, indent=2, default=str))
    print(f"\n[active_model] {status} → {CONFIG.active_model_path}")

    report = write_report(results, frozen, bench, port, active, a, frames, folds_all, cfg)
    plot_equity(results, port, bench, CONFIG.outputs_dir / "equity_curve.png")
    plot_trades(results, frames, CONFIG.outputs_dir / "chart_trades.png")

    print(f"\n[report] {report}")
    print(f"[total] {time.time()-t0:.0f}s")
    print(f"[portfolio] ${port['ending_equity']:,.2f} ({port['net_profit_usd']:+,.2f} USD, "
          f"MDD {port['max_dd_pct']:.1f}% / ${port['max_dd_usd']:,.2f})")


def json_metrics(m: dict) -> dict:
    keys = ("trades", "win_rate", "profit_factor", "net_return_pct", "net_profit_usd",
            "ending_equity", "max_dd_pct", "max_dd_usd", "tstat", "sharpe", "positive_fold_pct",
            "folds", "folds_with_trades", "liquidations", "avg_leverage", "long_pct", "avg_bars")
    return {k: float(m[k]) for k in keys if k in m}


def portfolio_metrics(results: dict, alloc: dict, cfg=CONFIG) -> dict:
    """심볼별 OOS 자본곡선을 배분 비중으로 합쳐 $10,000 포트폴리오 곡선을 만든다."""
    total0 = cfg.initial_equity
    series, parts = [], {}
    for s, w in alloc.items():
        if w <= 0 or s not in results:
            continue
        eq = results[s]["equity"].astype(float)
        if len(eq) == 0:
            continue
        series.append(eq * w)          # 각 심볼 10,000 기준 곡선 → 비중만큼
        parts[s] = dict(weight=w, ending_equity=float(eq.iloc[-1] * w),
                        net_profit_usd=float(eq.iloc[-1] * w - w * total0),
                        net_return_pct=float((eq.iloc[-1] / total0 - 1) * 100))
    if not series:
        return dict(ending_equity=total0, net_profit_usd=0.0, net_return_pct=0.0,
                    max_dd_pct=0.0, max_dd_usd=0.0, parts={}, curve=pd.Series(dtype=float))
    joined = pd.concat(series, axis=1).sort_index()
    joined = joined.ffill().bfill()
    port_eq = joined.sum(axis=1)
    curve = np.concatenate([[total0], port_eq.to_numpy()])
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1
    return dict(ending_equity=float(curve[-1]), net_profit_usd=float(curve[-1] - total0),
                net_return_pct=float((curve[-1] / total0 - 1) * 100),
                max_dd_pct=float(dd.min() * 100), max_dd_usd=float((curve - peak).min()),
                parts=parts, curve=port_eq)


# ------------------------------------------------------------------ charts
def plot_equity(results, port, bench, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for s, r in results.items():
        if len(r["equity"]):
            ax.plot(r["equity"].index, r["equity"].to_numpy(), lw=1.4,
                    label=f"{s} (${r['ending_equity']:,.0f}, t={r['tstat']:+.2f})")
    for s, b in bench.items():
        if len(b["oos_daily"]):
            v = b["oos_daily"]
            ax.plot(v.index, CONFIG.initial_equity * v / v.iloc[0], ls="--", lw=1.0,
                    color="gray", label=f"{s} buy&hold (${CONFIG.initial_equity*(1+b['oos_bh_pct']/100):,.0f})")
    ax.axhline(CONFIG.initial_equity, color="black", lw=0.6)
    ax.set_title("OOS equity (USD, start $10,000)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=8)

    ax = axes[1]
    _c = port.get("curve")
    if _c is not None and len(_c):
        ax.plot(port["curve"].index, port["curve"].to_numpy(), color="#4c78a8", lw=1.6)
    else:
        ax.axhline(CONFIG.initial_equity, color="#4c78a8", lw=2.0)
        ax.text(0.5, 0.5, "CASH_OBSERVE - holding cash (no promoted policy)",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color="#444")
    ax.axhline(CONFIG.initial_equity, color="black", lw=0.6)
    ax.set_title(f"Portfolio ${port['ending_equity']:,.0f} "
                 f"({port['net_return_pct']:+.1f}%, MDD {port['max_dd_pct']:.1f}%)")
    ax.grid(alpha=0.25)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("Zero-prior self-learned policy - walk-forward OOS", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_trades(results, frames, path, days: int = 150):
    """실제 가격 차트 위에 OOS 진입/청산 마커 + 자본곡선 (최근 구간)."""
    syms = [s for s in results if len(results[s]["trades_df"])]
    if not syms:
        return
    fig, axes = plt.subplots(len(syms) + 1, 1, figsize=(14, 5 * len(syms) + 3),
                             gridspec_kw={"height_ratios": [3] * len(syms) + [2]})
    if len(syms) == 1:
        axes = np.array(axes)
    for ax, s in zip(axes, syms):
        tr = results[s]["trades_df"]
        cutoff = pd.Timestamp(tr["exit_ts"].max()) - pd.Timedelta(days=days)
        df = frames[(s, "1h")]
        d = df[df["ts"] >= cutoff]
        ax.plot(d["ts"], d["close"], color="#333", lw=1.0, label=f"{s} price (1h close)")
        t = tr[pd.to_datetime(tr["exit_ts"], utc=True) >= cutoff]
        longs = t[t["dir"] > 0]
        shorts = t[t["dir"] < 0]
        ax.scatter(pd.to_datetime(longs["entry_ts"], utc=True), longs["entry_price"],
                   marker="^", s=42, color="#2ca02c", label="long entry", zorder=3)
        ax.scatter(pd.to_datetime(longs["exit_ts"], utc=True), longs["exit_price"],
                   marker="x", s=30, color="#1f6f1f", label="long exit", zorder=3)
        ax.scatter(pd.to_datetime(shorts["entry_ts"], utc=True), shorts["entry_price"],
                   marker="v", s=42, color="#d62728", label="short entry", zorder=3)
        ax.scatter(pd.to_datetime(shorts["exit_ts"], utc=True), shorts["exit_price"],
                   marker="x", s=30, color="#8b1a1a", label="short exit", zorder=3)
        ax.set_title(f"{s} - OOS trades on real price chart (last {days}d)")
        ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=3)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax = axes[-1]
    for s in syms:
        eq = results[s]["equity"]
        ax.plot(eq.index[-2000:], eq.to_numpy()[-2000:], lw=1.3, label=f"{s} equity")
    ax.axhline(CONFIG.initial_equity, color="black", lw=0.6)
    ax.set_title("Equity (USD)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


# ------------------------------------------------------------------ report
def write_report(results, frozen, bench, port, active, args, frames, folds, cfg=CONFIG) -> "Path":
    L_ = []
    A = L_.append
    A("# 제로 상태 자기학습 자동매매 — 2년 워크포워드 OOS 리포트\n")
    A(f"- 생성: {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M UTC}")
    A(f"- 데이터: Binance USDT-M 무기한선물 실제 OHLCV 15m/1h/4h/1d + 실제 펀딩레이트 + OI/롱숏 + F&G, "
      f"{cfg.data_start} ~ {cfg.data_end}")
    A(f"- 자본: **${cfg.initial_equity:,.0f} USD** · 격리마진 · 청산 물리 반영 "
      f"(유지증거금 {cfg.maintenance_margin_rate*100:.1f}%)")
    A(f"- 비용: maker {cfg.maker_fee_bps:.0f}bp / taker {cfg.taker_fee_bps:.0f}bp / 슬리피지 "
      f"{cfg.slippage_bps:.0f}bp 편도, 8시간 펀딩 정산 반영")
    A(f"- OOS: {folds[0]['test_start_ts']:%Y-%m-%d} ~ {folds[-1]['test_end_ts']:%Y-%m-%d}, "
      f"{len(folds)}폴드 (학습 {cfg.wf_train_days}일 → 검증 → OOS {cfg.wf_test_days}일, "
      f"{cfg.wf_step_days}일 전진)")
    _vd = [fr["val_days"] for r in results.values() for fr in r["fold_rows"]]
    _vkind = (f"학습구간 마지막 봉에서 뒤로 **정확히 {cfg.val_days}달력일** 고정" if cfg.val_days
              else f"학습구간 뒤 {cfg.val_fraction:.0%} 비율")
    A(f"- 검증창(정책 선택용, OOS 아님): {_vkind}"
      + (f" · 실제 {min(_vd):.0f}~{max(_vd):.0f}일 (평균 {sum(_vd)/len(_vd):.1f}일)" if _vd else ""))
    A("")

    A("## 0. 결론\n")
    A(f"**판정: `{active['status']}`**")
    A("")
    A("| 심볼 | 거래 | 승률 | PF | 순손익(USD) | 최종잔고 | MDD(USD) | MDD(%) | t값 | 플러스폴드 | 청산 | 게이트 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        A(f"| {s} | {r['trades']} | {r['win_rate']:.1f}% | {r['profit_factor']:.2f} | "
          f"{r['net_profit_usd']:+,.2f} | ${r['ending_equity']:,.2f} | {r['max_dd_usd']:,.2f} | "
          f"{r['max_dd_pct']:.1f}% | {r['tstat']:+.2f} | {r['positive_fold_pct']:.0f}% | "
          f"{r['liquidations']} | {'PASS' if r['passed'] else 'fail'} |")
    for s, b in bench.items():
        A(f"| {s} 단순보유 | – | – | – | {cfg.initial_equity*b['oos_bh_pct']/100:+,.2f} | "
          f"${cfg.initial_equity*(1+b['oos_bh_pct']/100):,.2f} | – | – | – | – | – | – |")
    A(f"| **포트폴리오** | – | – | – | **{port['net_profit_usd']:+,.2f}** | "
      f"**${port['ending_equity']:,.2f}** | {port['max_dd_usd']:,.2f} | {port['max_dd_pct']:.1f}% | – | – | – | "
      f"{active['status']} |")
    A("")
    for s, r in results.items():
        if not r["passed"]:
            A(f"- {s} 게이트 미통과 사유: {', '.join(r['gate_reasons'])}")
    A("")
    if active["status"] == "CASH_OBSERVE":
        A("어떤 학습 정책도 OOS 게이트를 통과하지 못했다. **봇은 현금 보유(CASH_OBSERVE)** 상태로 "
          "돌아가며 신규 진입을 하지 않는다. 이 상태에서 레버리지·손절·익절을 억지로 켜지 않는다.\n")

    A("## 1. 학습된 정책 (폴드별로 스스로 고른 값)\n")
    A("| 심볼 | 폴드 | OOS | 검증일 | 타임프레임 | 진입임계 | 레버리지 | 손절 | 익절 | 트레일 | 보유(봉) | 일자청산 | 거래 | 순손익 | t |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for fr in r["fold_rows"]:
            p = fr["policy"]
            A(f"| {s} | {fr['fold']} | {fr['test_start'][:10]} | {fr.get('val_days', 0):.0f} | {p['tf']} | {p['entry_thr']:g} | "
              f"{p['leverage']:g}x | {p['stop_type']}{p['stop_val']:g} | {p['tp_type']}{p['tp_val']:g} | "
              f"{p['trail_atr']:g} | {p['max_hold']} | {'O' if p['intraday_flat'] else 'X'} | "
              f"{fr['m_trades']} | ${fr['m_net_profit_usd']:+,.0f} | {fr['m_tstat']:+.2f} |")
    A("")
    A("### 무엇을 자주 골랐나\n")
    for s, r in results.items():
        fr = pd.DataFrame(r["fold_rows"])
        tfs = fr["policy"].apply(lambda d: d["tf"]).value_counts().to_dict()
        levs = fr["policy"].apply(lambda d: d["leverage"]).value_counts().to_dict()
        intra = int(fr["policy"].apply(lambda d: d["intraday_flat"]).sum())
        A(f"- {s}: 타임프레임 {tfs} · 레버리지 {levs} · 일자청산 {intra}/{len(fr)}폴드 · "
          f"평균 거래당 레버리지 {r['avg_leverage']:.1f}x")
    A("")

    A("## 2. 고정 정책 점검 (정책 선택의 안정성)\n")
    A("첫 폴드에서 고른 정책을 2년 내내 바꾸지 않았을 때. 폴드마다 다시 고르는 것(위 표)과 "
      "크게 다르면 정책 선택 자체가 노이즈에 흔들린다는 뜻이다.\n")
    A("| 심볼 | 고정 정책 | 거래 | PF | 순손익 | 최종잔고 | MDD | t값 |")
    A("|---|---|---|---|---|---|---|---|")
    for s, f in frozen.items():
        A(f"| {s} | {f['policy'].describe()} | {f['trades']} | {f['profit_factor']:.2f} | "
          f"${f['net_profit_usd']:+,.0f} | ${f['ending_equity']:,.0f} | {f['max_dd_pct']:.1f}% | "
          f"{f['tstat']:+.2f} |")
    A("")

    A("## 3. 최근 구간 재선택 후보 (배포 후보 / 그림자)\n")
    A("봇이 지금 시점에 쓸 정책(최근 120일 학습 → 최근 "
      f"{cfg.val_days if cfg.val_days else '30'}일 검증으로 재선택). "
      "게이트를 통과하지 못했으면 **실거래에는 쓰지 않고 paper 재생에만** 쓴다.\n")
    A("| 심볼 | 후보 정책 | 검증 t | 검증 거래 |")
    A("|---|---|---|---|")
    for s, m in (active.get("shadow_models") or {}).items():
        v = m.get("validation", {})
        A(f"| {s} | {m.get('policy_str')} | {v.get('tstat', 0):+.2f} | {int(v.get('trades', 0))} |")
    A("")
    A("## 4. 방법론 (제로 프라이어)\n")
    A("- 입력은 시장 상태의 원시 표현만 쓴다: 멀티호라이즌 수익률(1~96봉), 실현변동성, ATR, "
      "거래량/테이커비율, 펀딩(현재·3일·z), 공포탐욕, 미결제약정 변화, 롱숏비, 시간. "
      "EMA 교차·RSI·돌파 같은 사람이 만든 규칙은 **모델 입력도, 고정 규칙도 아니다.**")
    A("- 방향/플랫: GradientBoosting 회귀모델이 예측한 'ATR 단위 미래수익'이 학습된 임계값을 넘을 때만 "
      "롱/숏, 아니면 플랫.")
    A(f"- 정책 탐색: 폴드마다 {args.candidates or CONFIG.search_candidates}개 후보를 무작위 추출해 "
      f"검증구간에서 t값(타임프레임별 최소 거래 미달 시 강한 감점)으로 고른다. 후보 공간은 타임프레임 4 × "
      f"레버리지 6 × 손절 10 × 익절 9 × 트레일 5 × 보유 5 × 일자청산 2 × 반전청산 2.")
    A("- OOS에는 선택된 정책 하나만 적용되며, 테스트 구간은 모델 학습·정책 선택 어디에도 쓰이지 않는다. "
      "모델 라벨(미래수익)은 학습구간 안에서만, 경계에서 horizon 만큼 purge.")
    A("- 청산 물리: 격리마진, 청산가 = 진입가×(1∓(1/L−MMR)). 봉 고저가 청산가를 건드리면 마진 전액 손실. "
      "같은 봉에서 손절·청산이 겹치면 가격상 먼저 닿는 쪽.")
    A("- 펀딩: 보유 중 00/08/16 UTC 정산을 실제 정산레이트로 손익에 반영.")
    A("")
    A("### 한계\n")
    A(f"- OOS 폴드는 {cfg.wf_test_days}일이고, 정책은 검증창("
      f"{str(cfg.val_days)+'일 고정' if cfg.val_days else f'{cfg.val_fraction:.0%} 비율'}) "
      "위에서 고른다. 검증 표본이 작을수록 선택 분산이 커진다. "
      "그래서 같은 절차를 반복하는 워크포워드 성과(위 표)를 판정 기준으로 삼았다.")
    A("- 시장 상태 → 기대수익 모델의 OOS 정보계수(IC)는 15m/1h/4h 에서 0.00~0.05 수준으로, "
      "비용(왕복 6~9bp × 레버리지)을 넘길 만큼 크지 않았다.")
    A("- 봉 고저 기반 체결 근사이며 호가 깊이·부분체결·펀딩 예측은 반영하지 않는다. "
      "청산은 마진 전액 손실로 보수적으로 계산했다.")
    A("- 과거 성과가 미래를 보장하지 않는다. ACTIVE 가 되더라도 paper 선행이 필요하다.")
    A("")
    A("![equity](equity_curve.png)\n")
    A("![trades](chart_trades.png)\n")
    A("## 5. 파일\n")
    A("- `models/active_model.json` — 판정 + 학습된 정책(레버리지·손절·익절·보유·타임프레임)")
    A("- `outputs/auto_train_report.md` — 이 리포트 · `equity_curve.png` · `chart_trades.png`")
    A("- `bot.py` — active_model.json 의 정책대로 paper/live 실행 · `paper_sim.py` — 실제 과거 봉 재생")
    A("\n```bash\npython3 auto_train.py          # 재학습 + 게이트 판정\n"
      "python3 paper_sim.py           # 실제 과거 데이터로 $10,000 페이퍼 시뮬\n"
      "python3 bot.py --dry-run       # 점검\npython3 bot.py --paper-once    # 실시간 1회\n"
      "python3 bot.py --loop          # 24/7\n```")
    path = CONFIG.outputs_dir / f"auto_train_report{('_'+args.tag) if args.tag else ''}.md"
    path.write_text("\n".join(L_))
    return path


if __name__ == "__main__":
    main()
