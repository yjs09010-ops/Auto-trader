#!/usr/bin/env python3
"""
auto-trader 대시보드 — 설치 없이 뜨는 실시간 웹 모니터.

  python3 dashboard.py                     # http://127.0.0.1:8080
  python3 dashboard.py --port 9000         # 포트 변경
  python3 dashboard.py --host 0.0.0.0      # 같은 LAN 에서도 접속 (제어 버튼은 localhost 전용)
  python3 dashboard.py --refresh 3         # 갱신 주기(초)

원칙
  · 표준 라이브러리(http.server.ThreadingHTTPServer)만 쓴다. 추가 설치 없음.
  · 화면은 /api/state 를 폴링해 그린다 (기본 5초). 페이지 전체를 다시 받지 않는다.
  · 시세는 exchange.py(Bitget 공개 REST)를 백그라운드 스레드에서 갱신한다.
    거래소가 막히거나 오프라인이어도 대시보드는 계속 뜨고, 마지막 값을 'stale' 로 표시한다.
  · 읽기 전용 패널은 파일만 읽는다. 파일이 없으면 '없음'으로 표시하고 멈추지 않는다.
  · 제어 버튼(bot.py --paper-once / auto_train.py)은 loopback 클라이언트 + 같은 origin 요청만 허용.

API
  GET  /                 대시보드 HTML
  GET  /api/state        모든 패널의 JSON 스냅샷
  GET  /outputs/<파일>   차트 PNG · 리포트 MD · CSV (outputs/ 안의 단일 파일만)
  GET  /logs/<파일>      logs/ 안의 단일 파일만
  GET  /health           {"ok": true}
  POST /api/action       {"action": "paper-once" | "auto-train"}  (localhost 전용)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"
STATE_DIR = ROOT / "state"
MODELS = ROOT / "models"

ACTIVE = MODELS / "active_model.json"
PAPER_STATE = STATE_DIR / "paper_state.json"
RISK_STATE = STATE_DIR / "risk_state.json"
TRADES = LOGS / "trades.csv"
TRAIN_LOG = LOGS / "train.log"
JOURNAL = LOGS / "trade_journal.md"
REPORT = OUTPUTS / "auto_train_report.md"
PSIM_TRADES = OUTPUTS / "paper_sim_trades_live.csv"
ACTION_LOG = LOGS / "dashboard_actions.log"

CHARTS = ("equity_curve.png", "chart_trades.png", "paper_sim_live.png", "paper_sim.png")
ACTIONS = {"paper-once": ("bot.py", "--paper-once"), "auto-train": ("auto_train.py",)}
BITGET_TICKER = "https://api.bitget.com/api/v2/mix/market/ticker"

try:  # 설정이 있으면 심볼 목록을 따른다 (없어도 대시보드는 뜬다)
    from config import CONFIG as _CFG  # noqa: E402

    SYMBOLS = tuple(getattr(_CFG, "symbols", ("BTCUSDT", "ETHUSDT")))
    MODE = getattr(_CFG, "mode", os.environ.get("MODE", "paper"))
except Exception:  # noqa: BLE001
    SYMBOLS = ("BTCUSDT", "ETHUSDT")
    MODE = os.environ.get("MODE", "paper")

REFRESH_SEC = 5.0
VERBOSE = False


# ------------------------------------------------------------------ helpers
def iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def iso_from_ts(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="seconds")


def mtime_iso(path: Path) -> str | None:
    try:
        return iso_from_ts(path.stat().st_mtime)
    except OSError:
        return None


def path_age(path: Path) -> int | None:
    try:
        return int(time.time() - path.stat().st_mtime)
    except OSError:
        return None


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text if limit is None else text[:limit]


def tail_text(path: Path, max_chars: int = 6000) -> str:
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            f.seek(max(0, size - max_chars))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def tail_lines(path: Path, n: int = 40, max_bytes: int = 96_000) -> list[str]:
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return data.splitlines()[-n:]


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            return [dict(r) for r in csv.DictReader(f)]
    except Exception:  # noqa: BLE001
        return []


def to_float(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        v = float(x)
    else:
        s = str(x).replace(",", "").replace("$", "").replace("+", "").strip()
        if s in ("", "-", "nan", "NaN", "None", "null"):
            return None
        try:
            v = float(s)
        except ValueError:
            return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def num(x) -> float | None:
    return to_float(x)


def to_iso_ts(s: str | None) -> str | None:
    """'2026-10-30 13:00:00+00:00' → '2026-10-30T13:00:00+00:00' (브라우저 Date 파싱용)."""
    if not s:
        return None
    s = str(s).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}", s):
        return s.replace(" ", "T", 1)
    return s


# ------------------------------------------------------------------ processes
def scan_procs() -> list[dict]:
    """/proc 를 훑어 이 프로젝트의 실행 중인 파이썬 작업을 찾는다 (Linux/mac 는 ps 로 대체)."""
    out: list[dict] = []
    me = os.getpid()
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for d in proc_root.iterdir():
            if not d.name.isdigit():
                continue
            pid = int(d.name)
            if pid == me:
                continue
            try:
                cmd = (d / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()
            except OSError:
                continue
            if cmd and "dashboard.py" not in cmd:
                out.append({"pid": pid, "cmd": cmd[:240]})
        return out
    try:  # macOS 등
        res = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=3)
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            pid_s, _, cmd = line.partition(" ")
            if pid_s.isdigit() and int(pid_s) != me and "dashboard.py" not in cmd:
                out.append({"pid": int(pid_s), "cmd": cmd.strip()[:240]})
    except Exception:  # noqa: BLE001
        pass
    return out


def procs_snapshot() -> dict:
    procs = scan_procs()

    def find(*needles: str) -> list[dict]:
        return [p for p in procs if all(n in p["cmd"] for n in needles)]

    bot = find("bot.py")
    return {
        "auto_train": find("auto_train.py"),
        "bot_loop": [p for p in bot if "--loop" in p["cmd"]],
        "bot_once": [p for p in bot if "--loop" not in p["cmd"]],
        "paper_sim": find("paper_sim.py"),
        "all": procs,
    }


# ------------------------------------------------------------------ tickers
class TickerFeed(threading.Thread):
    """exchange.py 시세를 주기적으로 갱신하는 백그라운드 스레드.

    /api/state 는 이 스레드의 캐시만 읽으므로 거래소가 느려도 화면이 멈추지 않는다.
    """

    def __init__(self, symbols: tuple[str, ...], interval: float = 5.0):
        super().__init__(daemon=True, name="ticker-feed")
        self.symbols = tuple(symbols)
        self.interval = max(1.0, float(interval))
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {s: {"symbol": s, "status": "loading"} for s in self.symbols}
        self._last_good: dict[str, dict] = {}
        self._stop = threading.Event()
        self.disabled = False

    # ---- background
    def run(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            for symbol in self.symbols:
                if self._stop.is_set():
                    break
                data = self._fetch(symbol)
                with self._lock:
                    self._data[symbol] = data
            elapsed = time.time() - started
            self._stop.wait(max(0.2, self.interval - elapsed))

    def stop(self) -> None:
        self._stop.set()

    # ---- read
    def snapshot(self) -> dict[str, dict]:
        if self.disabled:
            return {s: {"symbol": s, "status": "off"} for s in self.symbols}
        with self._lock:
            out = {k: dict(v) for k, v in self._data.items()}
        now = time.time()
        for d in out.values():
            ts = d.get("fetched_ts")
            d["age_sec"] = round(now - ts, 1) if isinstance(ts, (int, float)) else None
        return out

    # ---- fetch
    def _fetch(self, symbol: str) -> dict:
        errors: list[str] = []
        base: dict | None = None
        rich: dict = {}

        try:  # 1순위: 프로젝트의 exchange.py
            import exchange as EX  # noqa: F401  (import 비용은 최초 1회)

            t = EX.ticker(symbol)
            base = {
                "last": to_float(t.get("last")),
                "bid": to_float(t.get("bid")),
                "ask": to_float(t.get("ask")),
                "ts": str(t.get("ts")),
                "source": "exchange.py",
            }
        except Exception as e:  # noqa: BLE001
            errors.append(f"exchange.py: {type(e).__name__}: {e}")

        try:  # 24h 변동 등 추가 필드 (실패해도 무시)
            rich = self._rest(symbol)
        except Exception as e:  # noqa: BLE001
            errors.append(f"REST: {type(e).__name__}: {e}")

        if base is None and rich.get("last") is not None:
            base = {"last": rich["last"], "bid": rich.get("bid"), "ask": rich.get("ask"),
                    "ts": rich.get("ts"), "source": "bitget REST"}

        if base is None or base.get("last") is None:
            good = self._last_good.get(symbol)
            err = " | ".join(errors)[:400]
            if good:
                d = dict(good)
                d.update(status="ok", stale=True, error=err, fetched_ts=time.time())
                return d
            return {"symbol": symbol, "status": "unavailable", "last": None,
                    "error": err or "시세 없음", "fetched_ts": time.time()}

        d = {"symbol": symbol, "status": "ok", "stale": False, "error": " | ".join(errors)[:400]}
        d.update({k: v for k, v in rich.items() if v is not None})
        d.update(base)
        if d.get("ts") and not d.get("quote_ts"):
            d["quote_ts"] = d["ts"]
        d["fetched_ts"] = time.time()
        d["updated"] = iso_from_ts(d["fetched_ts"])
        self._last_good[symbol] = d
        return d

    @staticmethod
    def _rest(symbol: str, timeout: float = 6.0) -> dict:
        url = f"{BITGET_TICKER}?symbol={symbol}&productType=USDT-FUTURES"
        req = urllib.request.Request(url, headers={"User-Agent": "auto-trader-dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            js = json.loads(resp.read().decode("utf-8", "replace"))
        row = (js.get("data") or [{}])[0]
        ts = row.get("ts")
        return {
            "last": to_float(row.get("lastPr")),
            "bid": to_float(row.get("bidPr")),
            "ask": to_float(row.get("askPr")),
            "high24h": to_float(row.get("high24h")),
            "low24h": to_float(row.get("low24h")),
            "change24h": to_float(row.get("change24h")),
            "base_volume": to_float(row.get("baseVolume")),
            "quote_volume": to_float(row.get("usdtVolume") or row.get("quoteVolume")),
            "funding_rate": to_float(row.get("fundingRate")),
            "ts": iso_from_ts(int(ts) / 1000) if ts else None,
        }


TICKERS = TickerFeed(SYMBOLS, REFRESH_SEC)


# ------------------------------------------------------------------ report parsing
def report_section(text: str, heading: str, nxt: str | None) -> str:
    start = text.find(heading)
    if start < 0:
        return ""
    if nxt:
        end = text.find(nxt, start + len(heading))
        return text[start:end] if end > 0 else text[start:]
    return text[start:]


def parse_folds(report_text: str) -> list[dict]:
    """outputs/auto_train_report.md 의 '## 1. 학습된 정책' 폴드 표를 파싱한다."""
    section = report_section(report_text, "## 1.", "## 2.")
    if not section:
        return []
    rows: list[dict] = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 14:
            continue
        if cells[0] not in SYMBOLS or not cells[1].isdigit():
            continue
        rows.append({
            "symbol": cells[0],
            "fold": int(cells[1]),
            "oos": cells[2],
            "tf": cells[3],
            "thr": to_float(cells[4]),
            "lev": cells[5],
            "sl": cells[6],
            "tp": cells[7],
            "trail": cells[8],
            "hold": cells[9],
            "intraday": cells[10],
            "trades": to_float(cells[11]),
            "pnl": to_float(cells[12]),
            "tstat": to_float(cells[13]),
        })
    return rows


def folds_summary(folds: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in folds:
        d = out.setdefault(r["symbol"], {"folds": 0, "positive": 0, "pnl": 0.0, "trades": 0})
        d["folds"] += 1
        d["trades"] += int(r.get("trades") or 0)
        d["pnl"] += r.get("pnl") or 0.0
        if (r.get("pnl") or 0.0) > 0:
            d["positive"] += 1
    for d in out.values():
        d["positive_pct"] = round(100.0 * d["positive"] / d["folds"], 1) if d["folds"] else 0.0
        d["pnl"] = round(d["pnl"], 2)
    return out


# ------------------------------------------------------------------ state
def paper_snapshot(paper_raw: dict, active: dict) -> dict:
    start = to_float(paper_raw.get("start")) or to_float(active.get("initial_equity")) or 10_000.0
    equity = to_float(paper_raw.get("equity"))
    if equity is None:
        equity = start
    positions = paper_raw.get("positions") or {}
    pos_rows = []
    if isinstance(positions, dict):
        for sym, pos in positions.items():
            if not isinstance(pos, dict):
                continue
            pos_rows.append({
                "symbol": sym,
                "dir": pos.get("dir"),
                "qty": num(pos.get("qty")),
                "entry": num(pos.get("entry")),
                "notional": num(pos.get("notional")),
                "leverage": num(pos.get("leverage")),
                "stop": num(pos.get("stop")),
                "tp": num(pos.get("tp")),
                "tf": pos.get("tf"),
                "opened": pos.get("ts") or pos.get("opened_at"),
            })
    return {
        "exists": PAPER_STATE.exists(),
        "equity": equity,
        "start": start,
        "pnl_usd": equity - start,
        "pnl_pct": (equity - start) / start * 100.0 if start else 0.0,
        "positions": pos_rows,
        "positions_count": len(pos_rows),
        "last_retrain": paper_raw.get("last_retrain"),
        "mtime": mtime_iso(PAPER_STATE),
    }


def trades_snapshot() -> dict:
    raw = [r for r in read_csv_rows(TRADES) if r.get("ts") and r["ts"] != "ts"]
    rows = [{
        "ts": r.get("ts"),
        "mode": r.get("mode"),
        "symbol": r.get("symbol"),
        "tf": r.get("tf"),
        "action": r.get("action"),
        "dir": r.get("dir"),
        "price": num(r.get("price")),
        "qty": num(r.get("qty")),
        "notional": num(r.get("notional")),
        "leverage": num(r.get("leverage")),
        "fee": num(r.get("fee")),
        "pnl": num(r.get("pnl")),
        "equity_after": num(r.get("equity_after")),
        "reason": r.get("reason"),
        "policy": r.get("policy"),
    } for r in raw]
    return {
        "exists": TRADES.exists(),
        "count": len(rows),
        "sum_pnl": round(sum(r["pnl"] or 0.0 for r in rows), 2),
        "rows": rows[-25:][::-1],
        "mtime": mtime_iso(TRADES),
    }


def psim_snapshot() -> dict:
    raw = read_csv_rows(PSIM_TRADES)
    rows = []
    curve: list[list] = []
    for r in raw:
        eq = num(r.get("equity_after"))
        row = {
            "symbol": r.get("symbol"),
            "tf": r.get("tf"),
            "fold": r.get("fold"),
            "dir": num(r.get("dir")),
            "entry_ts": to_iso_ts(r.get("entry_ts")),
            "exit_ts": to_iso_ts(r.get("exit_ts")),
            "entry_price": num(r.get("entry_price")),
            "exit_price": num(r.get("exit_price")),
            "leverage": num(r.get("leverage")),
            "net_pnl": num(r.get("net_pnl")),
            "ret_on_equity": num(r.get("ret_on_equity")),
            "bars_held": num(r.get("bars_held")),
            "exit_reason": r.get("exit_reason"),
            "equity_after": eq,
            "policy": r.get("policy"),
        }
        rows.append(row)
        if eq is not None:
            curve.append([row["exit_ts"], eq])

    eqs = [v for _, v in curve]
    peak, mdd = None, 0.0
    for v in eqs:
        peak = v if peak is None else max(peak, v)
        if peak:
            mdd = min(mdd, v - peak)
    wins = sum(1 for r in rows if (r["net_pnl"] or 0) > 0)
    step = max(1, len(curve) // 240)
    thin = curve[::step]
    if curve and thin[-1] != curve[-1]:
        thin.append(curve[-1])
    return {
        "exists": PSIM_TRADES.exists(),
        "count": len(rows),
        "wins": wins,
        "win_rate": (100.0 * wins / len(rows)) if rows else 0.0,
        "net_pnl": round(sum(r["net_pnl"] or 0.0 for r in rows), 2),
        "final_equity": eqs[-1] if eqs else None,
        "first_equity": eqs[0] if eqs else None,
        "max_dd_usd": round(mdd, 2),
        "max_dd_pct": round(100.0 * mdd / peak, 2) if peak else 0.0,
        "mtime": mtime_iso(PSIM_TRADES),
        "rows": rows[-25:][::-1],
        "curve": thin,
        "curve_points": len(curve),
    }


def train_snapshot(procs: dict) -> dict:
    age = path_age(TRAIN_LOG)
    return {
        "log_path": "logs/train.log",
        "log_exists": TRAIN_LOG.exists(),
        "log_live": bool(age is not None and age < 120),
        "age_sec": age,
        "mtime": mtime_iso(TRAIN_LOG),
        "running": bool(procs.get("auto_train")),
        "pids": [p["pid"] for p in procs.get("auto_train", [])],
        "lines": tail_lines(TRAIN_LOG, 40),
        "report_mtime": mtime_iso(REPORT),
        "report_exists": REPORT.exists(),
    }


def journal_snapshot() -> dict:
    text = tail_text(JOURNAL, 6000)
    return {
        "exists": JOURNAL.exists(),
        "mtime": mtime_iso(JOURNAL),
        "lines": text.count("\n") + (1 if text else 0),
        "text": text.strip(),
    }


def advisor_snapshot() -> dict:
    try:
        from llm_advisor import LLMAdvisor

        adv = LLMAdvisor()
        return {
            "status": adv.status(),
            "enabled": bool(adv.enabled),
            "providers": [p.get("name") for p in adv.providers],
            "last_error": adv.last_error or "",
        }
    except Exception as e:  # noqa: BLE001
        return {"status": f"확인 불가: {type(e).__name__}: {e}", "enabled": False,
                "providers": [], "last_error": ""}


def charts_snapshot() -> list[dict]:
    out = []
    for name in CHARTS:
        p = OUTPUTS / name
        out.append({
            "name": name,
            "url": f"/outputs/{name}" + (f"?v={int(p.stat().st_mtime)}" if p.exists() else ""),
            "exists": p.exists(),
            "size": size_of(p),
            "mtime": mtime_iso(p),
        })
    return out


def build_state() -> dict:
    active = read_json(ACTIVE, {}) or {}
    paper_raw = read_json(PAPER_STATE, {}) or {}
    risk_raw = read_json(RISK_STATE, {}) or {}
    report_text = read_text(REPORT)
    procs = procs_snapshot()
    folds = parse_folds(report_text)

    return {
        "ok": True,
        "server_time": iso_now(),
        "refresh": REFRESH_SEC,
        "mode": MODE,
        "python": sys.version.split()[0],
        "root": str(ROOT),
        "status": active.get("status", "UNKNOWN"),
        "generated_at": active.get("generated_at"),
        "data_range": [active.get("data_start"), active.get("data_end")],
        "initial_equity": active.get("initial_equity"),
        "gate": active.get("gate", {}),
        "fees": active.get("fees", {}),
        "emergency": active.get("emergency", {}),
        "models": active.get("models", {}),
        "shadow_models": active.get("shadow_models", {}),
        "candidates": active.get("candidates", []),
        "portfolio": active.get("portfolio", {}),
        "note": active.get("note", ""),
        "active_exists": ACTIVE.exists(),
        "paper": paper_snapshot(paper_raw, active),
        "risk": {
            "equity": num(risk_raw.get("equity")),
            "peak_equity": num(risk_raw.get("peak_equity")),
            "day_key": risk_raw.get("day_key"),
            "halted": bool(risk_raw.get("halted")),
            "halt_reason": risk_raw.get("halt_reason") or "",
            "updated_at": risk_raw.get("updated_at"),
            "exists": RISK_STATE.exists(),
        },
        "tickers": TICKERS.snapshot(),
        "train": train_snapshot(procs),
        "folds": folds,
        "folds_summary": folds_summary(folds),
        "report": {"exists": REPORT.exists(), "mtime": mtime_iso(REPORT), "size": size_of(REPORT)},
        "trades": trades_snapshot(),
        "psim": psim_snapshot(),
        "charts": charts_snapshot(),
        "journal": journal_snapshot(),
        "advisor": advisor_snapshot(),
        "procs": procs,
        "jobs": JOBS.snapshot(),
    }


# ------------------------------------------------------------------ jobs (control buttons)
class JobManager:
    """paper-once / auto_train 을 백그라운드에서 하나씩만 돌린다."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def _prune(self) -> None:
        for job in self._jobs.values():
            rc = job["proc"].poll()
            if rc is not None and job.get("exit_code") is None:
                job["exit_code"] = rc
                job["finished_at"] = iso_now()
                try:
                    job["fh"].close()
                except Exception:  # noqa: BLE001
                    pass

    def start(self, action: str) -> dict:
        if action not in ACTIONS:
            return {"started": False, "error": f"알 수 없는 action: {action}"}
        with self._lock:
            self._prune()
            for name, job in self._jobs.items():
                if job["proc"].poll() is None:
                    return {"started": False,
                            "error": f"'{name}' 이(가) 아직 실행 중입니다 (pid {job['pid']}). 끝난 뒤 다시 누르세요.",
                            "running": name}
            cmd = [sys.executable, str(ROOT / ACTIONS[action][0]), *ACTIONS[action][1:]]
            LOGS.mkdir(parents=True, exist_ok=True)
            fh = open(ACTION_LOG, "a", encoding="utf-8")
            fh.write(f"\n===== {iso_now()} · {action} · {' '.join(cmd)}\n")
            fh.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            try:
                proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=env, start_new_session=True)
            except Exception as e:  # noqa: BLE001
                fh.write(f"실행 실패: {type(e).__name__}: {e}\n")
                fh.close()
                return {"started": False, "error": f"{type(e).__name__}: {e}"}
            self._jobs[action] = {"action": action, "cmd": " ".join(cmd), "pid": proc.pid,
                                  "started_at": iso_now(), "started_ts": time.time(), "proc": proc,
                                  "fh": fh, "exit_code": None, "finished_at": None}
        return {"started": True, "action": action, "pid": proc.pid, "log": "logs/dashboard_actions.log"}

    def snapshot(self) -> dict:
        with self._lock:
            self._prune()
            jobs = []
            for job in self._jobs.values():
                running = job["proc"].poll() is None
                jobs.append({
                    "action": job["action"],
                    "cmd": job["cmd"],
                    "pid": job["pid"],
                    "started_at": job["started_at"],
                    "finished_at": job["finished_at"],
                    "exit_code": job["exit_code"],
                    "running": running,
                    "elapsed": round(time.time() - job["started_ts"], 1),
                })
        return {
            "jobs": sorted(jobs, key=lambda j: j["started_at"], reverse=True),
            "any_running": any(j["running"] for j in jobs),
            "actions": {k: " ".join(v) for k, v in ACTIONS.items()},
            "log_tail": tail_lines(ACTION_LOG, 30),
        }


JOBS = JobManager()


# ------------------------------------------------------------------ HTTP
def is_loopback(addr: str) -> bool:
    ip = (addr or "").strip()
    if ip in ("127.0.0.1", "::1", "localhost"):
        return True
    return ip.startswith("::ffff:127.") or ip.startswith("127.")


CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".html": "text/html; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "auto-trader-dashboard/1.0"
    protocol_version = "HTTP/1.1"

    # ---- plumbing
    def log_message(self, fmt, *args):  # noqa: A003
        if VERBOSE:
            sys.stderr.write(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}\n")

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _file(self, base: Path, rel: str) -> None:
        name = urllib.parse.unquote(rel).strip("/")
        if not name or "/" in name or name.startswith(".") or "\\" in name:
            return self._json({"ok": False, "error": "허용되지 않은 경로"}, 400)
        path = (base / name).resolve()
        try:
            path.relative_to(base.resolve())
        except ValueError:
            return self._json({"ok": False, "error": "허용되지 않은 경로"}, 403)
        if not path.is_file():
            return self._json({"ok": False, "error": f"{name} 없음"}, 404)
        ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        try:
            data = path.read_bytes()
        except OSError as e:
            return self._json({"ok": False, "error": str(e)}, 500)
        self._send(200, data, ctype)

    # ---- GET
    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = HTML.replace("__REFRESH_MS__", str(int(REFRESH_SEC * 1000)))
            return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/state":
            try:
                return self._json(build_state())
            except Exception as e:  # noqa: BLE001
                return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
        if path == "/health":
            return self._json({"ok": True, "ts": iso_now()})
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        # 픽셀 트레이더 AI (실시간 학습 시뮬레이터) — docs/ 를 그대로 서빙
        if path in ("/pixel", "/pixel/", "/docs", "/docs/"):
            index = DOCS / "index.html"
            if not index.is_file():
                return self._json({"ok": False, "error": "docs/index.html 없음"}, 404)
            try:
                body = index.read_bytes()
            except OSError as e:
                return self._json({"ok": False, "error": str(e)}, 500)
            return self._send(200, body, "text/html; charset=utf-8")
        if path.startswith("/pixel/"):
            return self._file(DOCS, path[len("/pixel/"):])
        if path.startswith("/outputs/"):
            return self._file(OUTPUTS, path[len("/outputs/"):])
        if path.startswith("/logs/"):
            return self._file(LOGS, path[len("/logs/"):])
        return self._json({"ok": False, "error": "not found"}, 404)

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    # ---- POST
    def do_POST(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path != "/api/action":
            return self._json({"ok": False, "error": "not found"}, 404)
        client = self.client_address[0] if self.client_address else ""
        if not is_loopback(client):
            return self._json({"ok": False, "error": "제어 버튼은 localhost 에서만 동작합니다."}, 403)
        origin = self.headers.get("Origin")
        if origin:
            onet = urllib.parse.urlparse(origin).netloc
            if onet and onet != (self.headers.get("Host") or ""):
                return self._json({"ok": False, "error": "origin 불일치"}, 403)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > 8192:
            return self._json({"ok": False, "error": "요청이 너무 큽니다"}, 413)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            req = json.loads(raw or b"{}")
        except Exception:  # noqa: BLE001
            return self._json({"ok": False, "error": "JSON 아님"}, 400)
        action = (req or {}).get("action")
        result = JOBS.start(str(action))
        return self._json(result, 200 if result.get("started") else 409)


# ------------------------------------------------------------------ HTML
HTML = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>auto-trader · 대시보드</title>
<style>
:root{
  --bg:#0a0d13; --panel:#111722; --panel2:#0d131d; --line:#1d2736; --line2:#26344a;
  --text:#e7eefb; --muted:#8494ad; --dim:#5d6b82;
  --accent:#4cc2ff; --green:#2ee6a8; --red:#ff5f7e; --amber:#ffb545; --purple:#b088ff;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  background:radial-gradient(1200px 600px at 15% -10%,#101a2b 0%,var(--bg) 55%) fixed,var(--bg);
  color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Apple SD Gothic Neo','Malgun Gothic',sans-serif;
  -webkit-font-smoothing:antialiased; padding:0 18px 40px;
}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.top{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;
  gap:16px;padding:14px 2px 12px;background:linear-gradient(180deg,rgba(10,13,19,.96),rgba(10,13,19,.72));
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line);margin-bottom:16px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:38px;height:38px;border-radius:11px;display:grid;place-items:center;font-size:19px;
  background:linear-gradient(145deg,#16324a,#0f1b2a);border:1px solid var(--line2);box-shadow:0 0 24px rgba(76,194,255,.12)}
h1{font-size:17px;margin:0;letter-spacing:.2px}
.sub{margin:1px 0 0;color:var(--muted);font-size:11.5px}
.hdr{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.pill{padding:4px 11px;border-radius:999px;font-size:12px;font-weight:700;letter-spacing:.4px;border:1px solid}
.pill.ok{color:#04241a;background:var(--green);border-color:var(--green)}
.pill.warn{color:#2a1a00;background:var(--amber);border-color:var(--amber)}
.pill.err{color:#2a0710;background:var(--red);border-color:var(--red)}
.pill.idle{color:var(--muted);background:#151d29;border-color:var(--line2)}
.chip{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:8px;background:#131b27;
  border:1px solid var(--line);color:var(--muted);font-size:11.5px;white-space:nowrap}
.chip.ok{color:var(--green);border-color:rgba(46,230,168,.3)}
.chip.bad{color:var(--red);border-color:rgba(255,95,126,.3)}
.chip.warn{color:var(--amber);border-color:rgba(255,181,69,.3)}
.chip.pos{color:var(--green);background:rgba(46,230,168,.08);border-color:rgba(46,230,168,.25)}
.chip.neg{color:var(--red);background:rgba(255,95,126,.08);border-color:rgba(255,95,126,.25)}
button.ghost{background:#141c28;color:var(--muted);border:1px solid var(--line2);border-radius:8px;
  padding:5px 10px;font-size:11.5px;cursor:pointer}
button.ghost:hover{color:var(--text);border-color:#39506e}
.banner{margin:0 0 14px;padding:10px 14px;border-radius:10px;border:1px solid rgba(255,95,126,.35);
  background:rgba(255,95,126,.08);color:#ffc2cd;font-size:12.5px}
.hidden{display:none!important}
main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;max-width:1500px;margin:0 auto}
.card{background:linear-gradient(180deg,rgba(19,26,38,.95),rgba(13,18,27,.95));border:1px solid var(--line);
  border-radius:14px;padding:14px 15px 15px;min-width:0;box-shadow:0 8px 26px rgba(0,0,0,.25)}
.card>h2{margin:0 0 11px;font-size:12px;font-weight:700;letter-spacing:.7px;text-transform:uppercase;
  color:#a9bdd9;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.card>h2 .hint{font-size:10.5px;letter-spacing:0;text-transform:none;color:var(--dim);font-weight:500}
.span2{grid-column:span 2}
.span3{grid-column:span 3}
.body{min-width:0}
.empty{color:var(--dim);font-size:12.5px;padding:10px 2px}
.muted{color:var(--muted)}
.small{font-size:11.5px}
.dim{color:var(--dim)}
.pos{color:var(--green)}
.neg{color:var(--red)}
.warnc{color:var(--amber)}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.kv{display:flex;flex-wrap:wrap;gap:6px 16px;margin-bottom:10px}
.kv .k{color:var(--dim);font-size:11px}
.kv .v{font-size:12.5px}
.big{font-family:var(--mono);font-size:27px;font-weight:600;letter-spacing:-.5px;line-height:1.15}
table.t{width:100%;border-collapse:collapse;font-size:11.8px}
table.t th{position:sticky;top:0;background:#131b27;color:var(--dim);font-weight:600;text-align:right;
  padding:6px 7px;border-bottom:1px solid var(--line2);white-space:nowrap;font-size:10.5px;letter-spacing:.3px}
table.t th:first-child,table.t td:first-child{text-align:left}
table.t td{padding:5px 7px;border-bottom:1px solid rgba(29,39,54,.7);text-align:right;white-space:nowrap}
table.t tr:hover td{background:rgba(76,194,255,.04)}
.scroll{max-height:300px;overflow:auto;border-radius:8px;border:1px solid var(--line);background:var(--panel2)}
.scroll.tall{max-height:360px}
pre.log{margin:8px 0 0;padding:10px 12px;background:#080b11;border:1px solid var(--line);border-radius:9px;
  font-family:var(--mono);font-size:11px;line-height:1.55;color:#9fb3cd;max-height:190px;overflow:auto;white-space:pre-wrap;word-break:break-word}
pre.journal{margin:8px 0 0;padding:10px 12px;background:#080b11;border:1px solid var(--line);border-radius:9px;
  font-size:11.8px;line-height:1.6;color:#b6c6dc;max-height:230px;overflow:auto;white-space:pre-wrap}
.tick{display:flex;flex-direction:column;gap:2px;padding:10px 12px;border-radius:10px;background:var(--panel2);
  border:1px solid var(--line)}
.tick+.tick{margin-top:9px}
.tick-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.tick-top b{font-size:12.5px;letter-spacing:.4px}
.price{font-size:22px;font-weight:600;letter-spacing:-.4px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.policy{padding:9px 11px;border-radius:10px;background:var(--panel2);border:1px solid var(--line);margin-bottom:9px}
.policy:last-child{margin-bottom:0}
.policy-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.policy-head b{font-size:12.5px}
.tags{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.tag{padding:2px 7px;border-radius:6px;background:#101823;border:1px solid var(--line);font-size:10.8px;color:#9db0c9}
.tag b{color:var(--text);font-weight:600}
.btns{display:flex;flex-direction:column;gap:8px;margin-top:4px}
button.act{display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;
  background:linear-gradient(180deg,#17283a,#111b28);color:var(--text);border:1px solid #2a4059;
  border-radius:10px;padding:10px 12px;font-size:12.5px;cursor:pointer;text-align:left}
button.act:hover:not(:disabled){border-color:var(--accent);box-shadow:0 0 0 1px rgba(76,194,255,.2) inset}
button.act:disabled{opacity:.45;cursor:not-allowed}
button.act small{color:var(--dim);font-size:10.5px;font-family:var(--mono)}
.job{margin-top:9px;padding:9px 11px;border-radius:9px;background:var(--panel2);border:1px solid var(--line);font-size:11.5px}
.job .row{justify-content:space-between}
#curve-wrap{position:relative}
svg.curve{width:100%;height:auto;display:block}
#curve-tip{position:absolute;pointer-events:none;padding:5px 8px;border-radius:7px;background:#0b1220ee;
  border:1px solid var(--line2);font-size:11px;font-family:var(--mono);color:var(--text);white-space:nowrap;
  transform:translate(-50%,-120%);display:none;z-index:5}
.thumbs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.thumb{border:1px solid var(--line);border-radius:9px;overflow:hidden;background:#080b11;display:block;text-decoration:none}
.thumb img{width:100%;height:auto;display:block}
.thumb .cap{padding:5px 8px;font-size:10.5px;color:var(--dim);border-top:1px solid var(--line);font-family:var(--mono)}
.thumb:hover{border-color:#3a5675}
.toast{position:fixed;right:18px;bottom:18px;z-index:40;padding:11px 15px;border-radius:10px;font-size:12.5px;
  background:#122033;border:1px solid #2b4664;color:var(--text);box-shadow:0 12px 34px rgba(0,0,0,.5);display:none;max-width:420px}
.toast.ok{border-color:rgba(46,230,168,.45)}
.toast.bad{border-color:rgba(255,95,126,.5)}
.sep{height:1px;background:var(--line);margin:11px 0}
.note{font-size:11px;color:var(--dim);margin-top:8px;line-height:1.5}
@media(max-width:1150px){main{grid-template-columns:repeat(2,minmax(0,1fr))}.span3{grid-column:span 2}}
@media(max-width:760px){main{grid-template-columns:1fr}.span2,.span3{grid-column:span 1}.thumbs{grid-template-columns:1fr}}
</style>
</head>
<body>
<header class="top">
  <div class="brand">
    <span class="logo">⚙</span>
    <div><h1>auto-trader</h1><p class="sub">제로 상태 자기학습 · 페이퍼 모니터</p></div>
  </div>
  <div class="hdr">
    <span id="status-pill" class="pill idle">…</span>
    <span id="hdr-mode" class="chip">MODE=paper</span>
    <span id="hdr-time" class="chip mono">–</span>
    <span id="hdr-conn" class="chip">연결 중</span>
    <span id="hdr-count" class="chip mono">__REFRESH_MS__ms</span>
    <button id="pause-btn" class="ghost" type="button">일시정지</button>
    <a class="ghost" href="/pixel" target="_blank" rel="noopener" style="text-decoration:none">🎮 픽셀 트레이더 AI</a>
  </div>
</header>

<div id="banner" class="banner hidden"></div>

<main>
  <section class="card span2">
    <h2>시스템 · 승격 게이트 <span class="hint" id="gate-hint"></span></h2>
    <div id="gate-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card">
    <h2>실시간 시세 <span class="hint">exchange.py · Bitget</span></h2>
    <div id="tickers-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span2">
    <h2>학습된 정책 <span class="hint">레버리지 · 손절 · 익절 · 보유 · 타임프레임</span></h2>
    <div id="policy-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card">
    <h2>페이퍼 계좌 <span class="hint">state/paper_state.json</span></h2>
    <div id="account-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span2">
    <h2>학습 · 폴드 모니터 <span class="hint">logs/train.log · auto_train_report.md</span></h2>
    <div id="train-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card">
    <h2>제어 <span class="hint">localhost 전용</span></h2>
    <div id="control-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span3">
    <h2>폴드별 OOS 결과 <span class="hint" id="folds-hint"></span></h2>
    <div id="folds-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span2">
    <h2>자본곡선 <span class="hint">paper 재생 equity_after</span></h2>
    <div id="curve-wrap">
      <div id="curve-body"><div class="empty">불러오는 중…</div></div>
      <div id="curve-tip"></div>
    </div>
  </section>

  <section class="card">
    <h2>저장된 차트 <span class="hint">outputs/*.png</span></h2>
    <div id="charts-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span2">
    <h2>페이퍼 재생 체결 <span class="hint">outputs/paper_sim_trades_live.csv</span></h2>
    <div id="psim-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card">
    <h2>봇 체결 로그 <span class="hint">logs/trades.csv</span></h2>
    <div id="trades-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>

  <section class="card span3">
    <h2>AI 어드바이저 · 저널 <span class="hint">llm_advisor.py · logs/trade_journal.md</span></h2>
    <div id="advisor-body" class="body"><div class="empty">불러오는 중…</div></div>
  </section>
</main>

<div id="toast" class="toast"></div>

<script>
'use strict';
const REFRESH_MS = __REFRESH_MS__;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const isNum = (v) => v !== null && v !== undefined && v !== '' && !isNaN(Number(v));
const group = (s) => s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
const fmtNum = (v, d = 2) => {
  if (!isNum(v)) return '–';
  const n = Number(v);
  const parts = Math.abs(n).toFixed(d).split('.');
  const body = group(parts[0]) + (parts[1] ? '.' + parts[1] : '');
  return (n < 0 && Number(body.replace(/,/g, '')) !== 0 ? '-' : '') + body;
};
const fmtUsd = (v, d = 2) => isNum(v) ? (Number(v) < 0 && Number(Math.abs(Number(v)).toFixed(d)) !== 0 ? '-$' : '$') + fmtNum(Math.abs(Number(v)), d) : '–';
const fmtPct = (v, d = 2) => isNum(v) ? (Number(v) > 0 ? '+' : '') + Number(v).toFixed(d) + '%' : '–';
const tone = (v) => !isNum(v) ? '' : (Number(v) > 0 ? 'pos' : (Number(v) < 0 ? 'neg' : ''));
const fmtTs = (iso) => {
  if (!iso) return '–';
  const m = String(iso).match(/^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})/);
  if (!m) return String(iso).slice(0, 19);
  return m[1] + '-' + m[2] + '-' + m[3] + ' ' + m[4] + ':' + m[5] + ' UTC';
};
const agoTxt = (sec) => {
  if (!isNum(sec)) return '–';
  sec = Math.max(0, Math.round(Number(sec)));
  if (sec < 60) return sec + '초 전';
  if (sec < 3600) return Math.round(sec / 60) + '분 전';
  if (sec < 86400) return Math.round(sec / 3600) + '시간 전';
  return Math.round(sec / 86400) + '일 전';
};
const badge = (txt, cls) => '<span class="chip ' + cls + '">' + esc(txt) + '</span>';

let STATE = null;
let paused = false;
let countdown = REFRESH_MS / 1000;
let failures = 0;

async function load() {
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    if (!data.ok) throw new Error(data.error || 'state 오류');
    STATE = data;
    failures = 0;
    setConn(true);
    render(data);
  } catch (e) {
    failures++;
    setConn(false, e.message);
  }
  countdown = REFRESH_MS / 1000;
}

function setConn(ok, msg) {
  const c = $('hdr-conn');
  const b = $('banner');
  if (ok) {
    c.className = 'chip ok'; c.textContent = '● 연결됨';
    if (failures === 0) b.classList.add('hidden');
  } else {
    c.className = 'chip bad'; c.textContent = '● 끊김';
    b.classList.remove('hidden');
    b.textContent = '서버 응답 없음 (' + (msg || '연결 실패') + ') — dashboard.py 가 켜져 있는지 확인하세요. ' +
      (failures > 1 ? '(' + failures + '회 연속 실패)' : '');
  }
}

function render(s) {
  renderHeader(s);
  renderGate(s);
  renderTickers(s);
  renderPolicy(s);
  renderAccount(s);
  renderTrain(s);
  renderControl(s);
  renderFolds(s);
  renderCurve(s);
  renderCharts(s);
  renderPsim(s);
  renderTrades(s);
  renderAdvisor(s);
}

function renderHeader(s) {
  const pill = $('status-pill');
  const st = s.status || 'UNKNOWN';
  pill.className = 'pill ' + (st === 'ACTIVE' ? 'ok' : (st === 'CASH_OBSERVE' ? 'warn' : 'idle'));
  pill.textContent = st;
  $('hdr-mode').textContent = 'MODE=' + (s.mode || 'paper');
  $('hdr-time').textContent = fmtTs(s.server_time).replace(' UTC', '') + ' 기준';
}

function renderGate(s) {
  const a = s.active_exists;
  const g = s.gate || {};
  const cands = s.candidates || [];
  const models = s.models || {};
  const shadow = s.shadow_models || {};
  const st = s.status || 'UNKNOWN';
  const hintBits = [];
  hintBits.push('판정 ' + (st === 'ACTIVE' ? 'ACTIVE — 학습 정책으로 진입' : 'CASH_OBSERVE — 신규 진입 없음(현금 보유)'));
  if (s.generated_at) hintBits.push('생성 ' + fmtTs(s.generated_at));
  $('gate-hint').textContent = hintBits.join(' · ');

  const gateChips = [
    ['t ≥', g.min_tstat], ['PF ≥', g.min_profit_factor], ['MDD ≤', (g.max_drawdown_pct != null ? g.max_drawdown_pct + '%' : null)],
    ['+폴드 ≥', (g.min_positive_fold_pct != null ? g.min_positive_fold_pct + '%' : null)], ['거래 ≥', g.min_trades]
  ].filter(x => x[1] !== null && x[1] !== undefined)
   .map(x => '<span class="tag">' + esc(x[0]) + ' <b>' + esc(x[1]) + '</b></span>').join('');

  const rows = cands.map(c => {
    const reasons = (c.gate_reasons || []).join(', ');
    return '<tr>' +
      '<td><b>' + esc(c.symbol) + '</b></td>' +
      '<td>' + (c.passed ? '<span class="chip ok">PASS</span>' : '<span class="chip bad">FAIL</span>') + '</td>' +
      '<td class="mono">' + fmtNum(c.trades, 0) + '</td>' +
      '<td class="mono">' + fmtNum(c.win_rate, 1) + '%</td>' +
      '<td class="mono">' + fmtNum(c.profit_factor, 2) + '</td>' +
      '<td class="mono ' + tone(c.net_profit_usd) + '">' + fmtUsd(c.net_profit_usd, 2) + '</td>' +
      '<td class="mono neg">' + fmtNum(c.max_dd_pct, 1) + '%</td>' +
      '<td class="mono ' + tone(c.tstat) + '">' + fmtNum(c.tstat, 2) + '</td>' +
      '<td class="mono">' + fmtNum(c.positive_fold_pct, 1) + '%</td>' +
      '<td class="small dim" style="text-align:left;white-space:normal">' + esc(reasons || '–') + '</td>' +
      '</tr>';
  }).join('');

  let html = '';
  if (!a) {
    html += '<div class="empty">models/active_model.json 이 없습니다 — <code class="mono">python3 auto_train.py</code> 를 먼저 실행하세요.</div>';
  }
  html += '<div class="row" style="margin-bottom:9px">' +
    badge('판정 ' + st, st === 'ACTIVE' ? 'ok' : 'warn') +
    badge('승격 모델 ' + Object.keys(models).length + '개', Object.keys(models).length ? 'ok' : 'idle') +
    badge('그림자 후보 ' + Object.keys(shadow).length + '개', Object.keys(shadow).length ? 'warn' : 'idle') +
    (s.data_range && s.data_range[0] ? badge('데이터 ' + s.data_range[0] + ' ~ ' + s.data_range[1], 'idle') : '') +
    (s.initial_equity ? badge('자본 ' + fmtUsd(s.initial_equity, 0), 'idle') : '') +
    '</div>';
  html += '<div class="row" style="margin-bottom:10px">' + gateChips + '</div>';
  if (rows) {
    html += '<div class="scroll"><table class="t"><thead><tr>' +
      '<th>심볼</th><th>게이트</th><th>거래</th><th>승률</th><th>PF</th><th>순손익</th><th>MDD</th><th>t</th><th>+폴드</th><th style="text-align:left">미통과 사유</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table></div>';
  }
  $('gate-body').innerHTML = html;
}

function renderTickers(s) {
  const t = s.tickers || {};
  const syms = Object.keys(t);
  if (!syms.length) { $('tickers-body').innerHTML = '<div class="empty">시세 없음</div>'; return; }
  $('tickers-body').innerHTML = syms.map(sym => {
    const d = t[sym] || {};
    const price = d.last;
    const ch = isNum(d.change24h) ? Number(d.change24h) * 100 : null;
    const bit = [];
    if (d.status === 'loading') bit.push('<span class="chip idle">불러오는 중</span>');
    if (d.status === 'off') bit.push('<span class="chip idle">조회 꺼짐 (--no-ticker)</span>');
    if (d.stale) bit.push('<span class="chip warn">stale</span>');
    if (d.status === 'unavailable') bit.push('<span class="chip bad">시세 없음</span>');
    let sub = '';
    if (isNum(d.bid) && isNum(d.ask)) sub += '<span>bid ' + fmtNum(d.bid, 2) + '</span><span>ask ' + fmtNum(d.ask, 2) + '</span>';
    if (isNum(d.high24h) && isNum(d.low24h)) sub += '<span>24h ' + fmtNum(d.low24h, 2) + ' ~ ' + fmtNum(d.high24h, 2) + '</span>';
    return '<div class="tick">' +
      '<div class="tick-top"><b>' + esc(sym) + '</b><span class="small dim">' + esc(d.source || '') + '</span></div>' +
      '<div class="price mono ' + tone(ch) + '">' + (isNum(price) ? fmtNum(price, price >= 1000 ? 1 : 2) : '–') + '</div>' +
      '<div class="row">' + (ch !== null ? '<span class="chip ' + tone(ch) + '">' + fmtPct(ch, 2) + '</span><span class="small dim">24h</span>' : '') + bit.join('') + '</div>' +
      (sub ? '<div class="row small muted" style="gap:12px">' + sub + '</div>' : '') +
      '<div class="small dim">' + (d.updated ? '갱신 ' + fmtTs(d.updated) + (d.age_sec != null ? ' · ' + agoTxt(d.age_sec) : '') : '–') + '</div>' +
      (d.error && d.status !== 'ok' ? '<div class="small neg" style="white-space:normal">' + esc(d.error) + '</div>' : '') +
      (d.error && d.status === 'ok' && d.stale ? '<div class="small dim" style="white-space:normal">' + esc(d.error) + '</div>' : '') +
      '</div>';
  }).join('');
}

function policyBlock(sym, entry, tag, cls) {
  const p = entry.policy || {};
  const v = entry.validation || {};
  const sl = (p.stop_type && p.stop_type !== 'none') ? (p.stop_type + ' ' + fmtNum(p.stop_val, p.stop_val < 10 ? 1 : 0)) : '없음';
  const tp = (p.tp_type && p.tp_type !== 'none') ? (p.tp_type + ' ' + fmtNum(p.tp_val, p.tp_val < 10 ? 1 : 0)) : '없음';
  const tags = [
    ['TF', p.tf], ['진입임계', p.entry_thr], ['레버', p.leverage + 'x'],
    ['손절', sl], ['익절', tp], ['트레일', (p.trail_atr ? p.trail_atr + ' ATR' : '없음')],
    ['보유', p.max_hold + '봉'], ['일자청산', p.intraday_flat ? 'O' : 'X'],
    ['반전청산', p.reversal_exit ? 'O' : 'X'], ['부호', (p.edge_sign != null ? (p.edge_sign < 0 ? '뒤집기' : '그대로') : '–')]
  ].filter(x => x[1] !== null && x[1] !== undefined && x[1] !== '')
   .map(x => '<span class="tag">' + esc(x[0]) + ' <b>' + esc(x[1]) + '</b></span>').join('');
  const metrics = [];
  if (isNum(v.trades)) metrics.push('거래 ' + fmtNum(v.trades, 0));
  if (isNum(v.win_rate)) metrics.push('승률 ' + fmtNum(v.win_rate, 1) + '%');
  if (isNum(v.profit_factor)) metrics.push('PF ' + fmtNum(v.profit_factor, 2));
  if (isNum(v.tstat)) metrics.push('t ' + fmtNum(v.tstat, 2));
  if (isNum(v.max_dd_pct)) metrics.push('MDD ' + fmtNum(v.max_dd_pct, 1) + '%');
  if (isNum(v.net_return_pct)) metrics.push('수익 ' + fmtPct(v.net_return_pct, 1));
  return '<div class="policy">' +
    '<div class="policy-head"><b>' + esc(sym) + '</b>' + badge(tag, cls) +
      '<span class="small mono dim">' + esc(entry.policy_str || '') + '</span></div>' +
    '<div class="tags">' + tags + '</div>' +
    (metrics.length ? '<div class="row small muted" style="margin-top:6px;gap:12px">' + metrics.map(m => '<span>' + esc(m) + '</span>').join('') + '</div>' : '') +
    (entry.trained_until ? '<div class="small dim" style="margin-top:3px">학습 구간 끝 ' + fmtTs(entry.trained_until) + '</div>' : '') +
    '</div>';
}

function renderPolicy(s) {
  const models = s.models || {};
  const shadow = s.shadow_models || {};
  const parts = [];
  const mkeys = Object.keys(models);
  if (mkeys.length) {
    parts.push('<div class="small dim" style="margin:2px 0 7px">승격 모델 — ACTIVE 일 때 이 정책으로 실제 진입</div>');
    parts.push(mkeys.map(k => policyBlock(k, models[k], '승격', 'ok')).join(''));
  }
  const skeys = Object.keys(shadow);
  if (skeys.length) {
    if (parts.length) parts.push('<div class="sep"></div>');
    parts.push('<div class="small dim" style="margin:2px 0 7px">그림자 후보 — 최근 구간 재선택, paper 재생·그림자 실행에만 사용</div>');
    parts.push(skeys.map(k => policyBlock(k, shadow[k], '그림자', 'warn')).join(''));
  }
  if (!parts.length) parts.push('<div class="empty">학습된 정책이 없습니다 — <code class="mono">python3 auto_train.py</code> 결과가 필요합니다.</div>');
  $('policy-body').innerHTML = parts.join('');
}

function renderAccount(s) {
  const p = s.paper || {};
  const r = s.risk || {};
  const pnl = isNum(p.pnl_usd) ? p.pnl_usd : 0;
  let html = '<div class="row" style="justify-content:space-between;align-items:flex-end">' +
    '<div><div class="small dim">현재 자본</div><div class="big">' + fmtUsd(p.equity, 2) + '</div></div>' +
    '<div class="mono ' + tone(pnl) + '" style="font-size:17px;font-weight:600">' + fmtUsd(pnl, 2) + '<div class="small" style="text-align:right">' + fmtPct(p.pnl_pct, 2) + '</div></div>' +
    '</div>';
  html += '<div class="kv" style="margin-top:10px">' +
    '<div><div class="k">시작 자본</div><div class="v mono">' + fmtUsd(p.start, 2) + '</div></div>' +
    '<div><div class="k">보유 포지션</div><div class="v mono">' + fmtNum(p.positions_count, 0) + '개</div></div>' +
    '<div><div class="k">마지막 재학습</div><div class="v mono">' + fmtTs(p.last_retrain) + '</div></div>' +
    '</div>';
  if (p.positions && p.positions.length) {
    html += '<div class="scroll" style="max-height:150px"><table class="t"><thead><tr><th>심볼</th><th>방향</th><th>수량</th><th>진입</th><th>레버</th><th>손절</th></tr></thead><tbody>' +
      p.positions.map(x => '<tr><td>' + esc(x.symbol) + '</td><td>' + (Number(x.dir) >= 0 ? '<span class="pos">LONG</span>' : '<span class="neg">SHORT</span>') + '</td>' +
        '<td class="mono">' + fmtNum(x.qty, 4) + '</td><td class="mono">' + fmtNum(x.entry, 2) + '</td>' +
        '<td class="mono">' + fmtNum(x.leverage, 0) + 'x</td><td class="mono">' + fmtNum(x.stop, 2) + '</td></tr>').join('') +
      '</tbody></table></div>';
  } else {
    html += '<div class="note">보유 포지션 없음' + (s.status === 'CASH_OBSERVE' ? ' — CASH_OBSERVE 라 신규 진입도 없습니다.' : '') + '</div>';
  }
  html += '<div class="note">리스크: ' + (r.halted ? '<span class="neg">정지됨 (' + esc(r.halt_reason || '') + ')</span>' : '정상') +
    ' · peak ' + fmtUsd(r.peak_equity, 2) + ' · ' + esc(r.day_key || '') + '</div>';
  $('account-body').innerHTML = html;
}

function renderTrain(s) {
  const tr = s.train || {};
  const running = tr.running;
  const live = tr.log_live;
  const pill = running ? '<span class="chip ok">● 학습 중</span>' : (live ? '<span class="chip warn">● 최근 활동</span>' : '<span class="chip idle">대기</span>');
  let html = '<div class="row" style="justify-content:space-between">' +
    '<div class="row">' + pill +
      (tr.pids && tr.pids.length ? '<span class="small mono dim">pid ' + tr.pids.join(', ') + '</span>' : '') +
      '<span class="small dim">train.log ' + (tr.log_exists ? agoTxt(tr.age_sec) : '없음') + '</span>' +
    '</div>' +
    '<span class="small dim">' + esc(tr.report_exists ? 'report ' + agoTxt(Math.max(0, (new Date(s.server_time) - new Date(tr.report_mtime)) / 1000)) : 'report 없음') + '</span>' +
    '</div>';

  if (tr.log_exists && tr.lines && tr.lines.length) {
    html += '<pre class="log">' + esc(tr.lines.join('\n')) + '</pre>';
  } else if (running) {
    html += '<div class="note">auto_train.py 가 실행 중이지만 logs/train.log 가 없습니다 — 로그를 보려면 <code class="mono">python3 auto_train.py &gt;&gt; logs/train.log 2&gt;&amp;1</code> 로 실행하세요.</div>';
  } else {
    html += '<pre class="log">(train.log 없음 — 학습을 로그로 남기려면\npython3 auto_train.py &gt;&gt; logs/train.log 2&gt;&amp;1 로 실행)</pre>';
  }

  const fs = s.folds_summary || {};
  const keys = Object.keys(fs);
  if (keys.length) {
    html += '<div class="row small" style="margin-top:8px;gap:8px">' + keys.map(k => {
      const d = fs[k];
      return badge(k + ' 폴드 ' + d.folds + ' · 플러스 ' + d.positive + '/' + d.folds + ' (' + fmtNum(d.positive_pct, 0) + '%) · ' + fmtUsd(d.pnl, 0), (d.pnl >= 0 ? 'pos' : 'neg'));
    }).join('') + '</div>';
  }
  $('train-body').innerHTML = html;
  const pre = $('train-body').querySelector('pre.log');
  if (pre) pre.scrollTop = pre.scrollHeight;
}

function renderFolds(s) {
  const folds = s.folds || [];
  $('folds-hint').textContent = folds.length ? folds.length + '개 폴드 · report ' + fmtTs(s.report && s.report.mtime) : '';
  if (!folds.length) {
    $('folds-body').innerHTML = '<div class="empty">폴드 표를 찾지 못했습니다 — <code class="mono">outputs/auto_train_report.md</code> 를 먼저 생성하세요.</div>';
    return;
  }
  const rows = folds.map(f => '<tr>' +
    '<td><b>' + esc(f.symbol) + '</b></td>' +
    '<td class="mono dim">' + esc(f.fold) + '</td>' +
    '<td class="mono">' + esc(f.oos) + '</td>' +
    '<td class="mono">' + esc(f.tf) + '</td>' +
    '<td class="mono">' + fmtNum(f.thr, 2) + '</td>' +
    '<td class="mono">' + esc(f.lev) + '</td>' +
    '<td class="mono">' + esc(f.sl) + '</td>' +
    '<td class="mono">' + esc(f.tp) + '</td>' +
    '<td class="mono dim">' + esc(f.trail) + '</td>' +
    '<td class="mono">' + esc(f.hold) + '</td>' +
    '<td class="mono dim">' + esc(f.intraday) + '</td>' +
    '<td class="mono">' + fmtNum(f.trades, 0) + '</td>' +
    '<td class="mono ' + tone(f.pnl) + '">' + fmtUsd(f.pnl, 0) + '</td>' +
    '<td class="mono ' + tone(f.tstat) + '">' + (isNum(f.tstat) ? (Number(f.tstat) > 0 ? '+' : '') + fmtNum(f.tstat, 2) : '–') + '</td>' +
    '</tr>').join('');
  $('folds-body').innerHTML = '<div class="scroll tall"><table class="t"><thead><tr>' +
    '<th>심볼</th><th>폴드</th><th>OOS 시작</th><th>TF</th><th>진입</th><th>레버</th><th>손절</th><th>익절</th><th>트레일</th><th>보유</th><th>일자</th><th>거래</th><th>순손익</th><th>t</th>' +
    '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
    '<div class="note">각 폴드는 30일 OOS 에 선택된 정책 하나만 적용한 결과입니다. 게이트는 이 표가 아니라 심볼 전체 워크포워드 성과로 판정합니다.</div>';
}

function renderCurve(s) {
  const box = $('curve-body');
  const pts = (s.psim && s.psim.curve) || [];
  const sig = pts.length + ':' + (pts.length ? pts[0][1] + ':' + pts[pts.length - 1][1] + ':' + pts[pts.length - 1][0] : '');
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  if (pts.length < 2) {
    box.innerHTML = '<div class="empty">equity curve 데이터 없음 — <code class="mono">python3 paper_sim.py --live</code> 를 실행하세요.</div>';
    CURVE = null;
    return;
  }
  const W = 900, H = 300, PL = 68, PR = 14, PT = 16, PB = 30;
  const xs = pts.map(p => new Date(p[0]).getTime());
  const ys = pts.map(p => Number(p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.12 || Math.abs(y0) * 0.02 || 1;
  y0 -= pad; y1 += pad;
  const sx = t => PL + (x1 === x0 ? 0 : (t - x0) / (x1 - x0)) * (W - PL - PR);
  const sy = v => PT + (1 - (v - y0) / (y1 - y0 || 1)) * (H - PT - PB);
  const line = pts.map((p, i) => (i ? 'L' : 'M') + sx(xs[i]).toFixed(1) + ' ' + sy(ys[i]).toFixed(1)).join(' ');
  const area = line + ' L' + sx(xs[xs.length - 1]).toFixed(1) + ' ' + (H - PB) + ' L' + sx(xs[0]).toFixed(1) + ' ' + (H - PB) + ' Z';
  const yticks = [];
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (y1 - y0) * (i / 4);
    yticks.push('<line x1="' + PL + '" x2="' + (W - PR) + '" y1="' + sy(v).toFixed(1) + '" y2="' + sy(v).toFixed(1) + '" stroke="#1b2534" stroke-width="1"/>' +
      '<text x="' + (PL - 8) + '" y="' + (sy(v) + 3.5).toFixed(1) + '" fill="#5d6b82" font-size="10" text-anchor="end" font-family="ui-monospace,monospace">' + fmtNum(v, 0) + '</text>');
  }
  const xticks = [0, 0.5, 1].map(f => {
    const t = x0 + (x1 - x0) * f;
    const d = new Date(t);
    const label = String(d.getUTCMonth() + 1).padStart(2, '0') + '/' + String(d.getUTCDate()).padStart(2, '0');
    const xx = sx(t);
    const anchor = f === 0 ? 'start' : (f === 1 ? 'end' : 'middle');
    return '<text x="' + xx.toFixed(1) + '" y="' + (H - 10) + '" fill="#5d6b82" font-size="10" text-anchor="' + anchor + '" font-family="ui-monospace,monospace">' + label + '</text>';
  }).join('');
  const first = ys[0], last = ys[ys.length - 1];
  const chg = first ? (last - first) / first * 100 : 0;
  box.innerHTML = '<div class="row" style="justify-content:space-between;margin-bottom:6px">' +
      '<div class="row">' + badge(fmtUsd(last, 2), 'idle') + badge(fmtPct(chg, 2), tone(chg)) +
      badge('MDD ' + fmtNum(s.psim.max_dd_pct, 1) + '%', 'bad') + badge(s.psim.count + '체결', 'idle') + '</div>' +
      '<span class="small dim">' + fmtTs(pts[0][0]) + ' → ' + fmtTs(pts[pts.length - 1][0]) + '</span></div>' +
    '<svg class="curve" id="curve-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="equity curve">' +
      '<defs><linearGradient id="gfill" x1="0" y1="0" x2="0" y2="1">' +
        '<stop offset="0%" stop-color="#4cc2ff" stop-opacity="0.28"/><stop offset="100%" stop-color="#4cc2ff" stop-opacity="0"/></linearGradient></defs>' +
      yticks + '<path d="' + area + '" fill="url(#gfill)"/>' +
      '<path d="' + line + '" fill="none" stroke="#4cc2ff" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>' +
      '<line id="curve-hline" x1="0" x2="0" y1="' + PT + '" y2="' + (H - PB) + '" stroke="#4cc2ff" stroke-opacity="0.35" stroke-dasharray="3 3"/>' +
      '<circle id="curve-dot" r="3.4" fill="#4cc2ff" stroke="#0a0d13" stroke-width="1.5"/>' +
      xticks + '</svg>';
  CURVE = {xs, ys, sx, sy, W, H, PL, PR, PT, PB};
}

let CURVE = null;
(function initCurveHover() {
  const wrap = $('curve-wrap');
  const tip = $('curve-tip');
  wrap.addEventListener('mousemove', (e) => {
    if (!CURVE) { tip.style.display = 'none'; return; }
    const svg = $('curve-svg');
    if (!svg) { tip.style.display = 'none'; return; }
    const rect = svg.getBoundingClientRect();
    const xRel = (e.clientX - rect.left) / rect.width * CURVE.W;
    let best = 0, bestD = Infinity;
    for (let i = 0; i < CURVE.xs.length; i++) {
      const d = Math.abs(CURVE.sx(CURVE.xs[i]) - xRel);
      if (d < bestD) { bestD = d; best = i; }
    }
    const dot = $('curve-dot'), hl = $('curve-hline');
    const px = CURVE.sx(CURVE.xs[best]), py = CURVE.sy(CURVE.ys[best]);
    if (dot) { dot.setAttribute('cx', px); dot.setAttribute('cy', py); }
    if (hl) { hl.setAttribute('x1', px); hl.setAttribute('x2', px); }
    const wrapRect = wrap.getBoundingClientRect();
    tip.style.display = 'block';
    tip.style.left = ((e.clientX - wrapRect.left)) + 'px';
    tip.style.top = ((e.clientY - wrapRect.top) - 8) + 'px';
    tip.textContent = fmtTs(new Date(CURVE.xs[best]).toISOString()) + ' · ' + fmtUsd(CURVE.ys[best], 2);
  });
  wrap.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
})();

function renderCharts(s) {
  const box = $('charts-body');
  const charts = s.charts || [];
  const sig = charts.map(c => c.name + ':' + c.mtime).join('|');
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  const items = charts.filter(c => c.exists);
  if (!items.length) {
    box.innerHTML = '<div class="empty">outputs/*.png 없음 — <code class="mono">python3 auto_train.py</code> / <code class="mono">paper_sim.py</code> 를 실행하세요.</div>';
    return;
  }
  box.innerHTML = '<div class="thumbs">' + items.map(c =>
    '<a class="thumb" href="' + esc(c.url) + '" target="_blank" rel="noopener">' +
      '<img src="' + esc(c.url) + '" alt="' + esc(c.name) + '" loading="lazy">' +
      '<div class="cap">' + esc(c.name) + ' · ' + agoTxt((new Date(s.server_time) - new Date(c.mtime)) / 1000) + '</div>' +
    '</a>').join('') + '</div>';
}

function renderPsim(s) {
  const p = s.psim || {};
  let html = '<div class="row" style="margin-bottom:9px;gap:7px">' +
    badge('체결 ' + fmtNum(p.count, 0), 'idle') +
    badge('승률 ' + fmtNum(p.win_rate, 1) + '%', 'idle') +
    badge('순손익 ' + fmtUsd(p.net_pnl, 2), tone(p.net_pnl)) +
    badge('최종 ' + fmtUsd(p.final_equity, 2), 'idle') +
    badge('MDD ' + fmtNum(p.max_dd_pct, 1) + '%', 'bad') +
    '</div>';
  const rows = (p.rows || []);
  if (!rows.length) {
    html += '<div class="empty">페이퍼 재생 기록이 없습니다 — <code class="mono">python3 paper_sim.py --live</code></div>';
  } else {
    html += '<div class="scroll"><table class="t"><thead><tr>' +
      '<th>심볼</th><th>방향</th><th>진입</th><th>청산</th><th>진입가</th><th>청산가</th><th>레버</th><th>순손익</th><th>자본비중</th><th>봉</th><th>사유</th><th>자본</th>' +
      '</tr></thead><tbody>' + rows.map(r => '<tr>' +
        '<td>' + esc(r.symbol) + '</td>' +
        '<td>' + (Number(r.dir) >= 0 ? '<span class="pos">L</span>' : '<span class="neg">S</span>') + '</td>' +
        '<td class="mono dim">' + fmtTs(r.entry_ts) + '</td>' +
        '<td class="mono dim">' + fmtTs(r.exit_ts) + '</td>' +
        '<td class="mono">' + fmtNum(r.entry_price, 1) + '</td>' +
        '<td class="mono">' + fmtNum(r.exit_price, 1) + '</td>' +
        '<td class="mono">' + fmtNum(r.leverage, 0) + 'x</td>' +
        '<td class="mono ' + tone(r.net_pnl) + '">' + fmtUsd(r.net_pnl, 2) + '</td>' +
        '<td class="mono ' + tone(r.ret_on_equity) + '">' + (isNum(r.ret_on_equity) ? fmtPct(Number(r.ret_on_equity) * 100, 2) : '–') + '</td>' +
        '<td class="mono dim">' + fmtNum(r.bars_held, 0) + '</td>' +
        '<td class="small dim">' + esc(r.exit_reason || '') + '</td>' +
        '<td class="mono">' + fmtUsd(r.equity_after, 2) + '</td>' +
        '</tr>').join('') + '</tbody></table></div>';
  }
  $('psim-body').innerHTML = html;
}

function renderTrades(s) {
  const t = s.trades || {};
  let html = '<div class="row" style="margin-bottom:9px;gap:7px">' +
    badge('기록 ' + fmtNum(t.count, 0) + '건', 'idle') +
    badge('누적 손익 ' + fmtUsd(t.sum_pnl, 2), tone(t.sum_pnl)) + '</div>';
  const rows = t.rows || [];
  if (!rows.length) {
    html += '<div class="empty">아직 봇 체결 기록이 없습니다.' +
      (s.status === 'CASH_OBSERVE' ? '<br>CASH_OBSERVE 라 신규 진입을 하지 않는 것이 정상입니다.' : '') + '</div>';
  } else {
    html += '<div class="scroll"><table class="t"><thead><tr>' +
      '<th>시각</th><th>심볼</th><th>액션</th><th>방향</th><th>가격</th><th>손익</th><th>자본</th><th>사유</th>' +
      '</tr></thead><tbody>' + rows.map(r => '<tr>' +
        '<td class="mono dim">' + fmtTs(r.ts) + '</td>' +
        '<td>' + esc(r.symbol) + '</td>' +
        '<td class="small">' + esc(r.action || '') + '</td>' +
        '<td>' + (Number(r.dir) >= 0 ? '<span class="pos">L</span>' : '<span class="neg">S</span>') + '</td>' +
        '<td class="mono">' + fmtNum(r.price, 2) + '</td>' +
        '<td class="mono ' + tone(r.pnl) + '">' + fmtUsd(r.pnl, 2) + '</td>' +
        '<td class="mono">' + fmtUsd(r.equity_after, 2) + '</td>' +
        '<td class="small dim">' + esc(r.reason || '') + '</td>' +
        '</tr>').join('') + '</tbody></table></div>';
  }
  $('trades-body').innerHTML = html;
}

function renderAdvisor(s) {
  const a = s.advisor || {};
  const j = s.journal || {};
  let html = '<div class="row" style="margin-bottom:8px">' +
    (a.enabled ? badge('● enabled', 'ok') : badge('● disabled', 'idle')) +
    '<span class="small muted">' + esc(a.status || '') + '</span></div>';
  html += '<div class="note" style="margin:0 0 6px">어드바이저는 진입 거부권만 갖고, 포지션 크기·레버리지·손절·익절은 바꾸지 않습니다. 호출 실패는 fail-open(그냥 진행).</div>';
  html += '<div class="small dim">저널 logs/trade_journal.md ' + (j.exists ? fmtTs(j.mtime) + ' · ' + fmtNum(j.lines, 0) + '줄' : '없음') + '</div>';
  if (j.exists && j.text) {
    html += '<pre class="journal">' + esc(j.text) + '</pre>';
  } else {
    html += '<div class="note">아직 저널이 없습니다 — 청산 시 LLM 어드바이저가 켜져 있으면 여기에 2문장 설명이 쌓입니다.</div>';
  }
  if (a.last_error) html += '<div class="note neg">last_error: ' + esc(a.last_error) + '</div>';
  $('advisor-body').innerHTML = html;
}

function renderControl(s) {
  const jobs = (s.jobs && s.jobs.jobs) || [];
  const anyRunning = !!(s.jobs && s.jobs.any_running);
  const procs = s.procs || {};
  let html = '<div class="btns">' +
    '<button class="act" id="btn-paper-once" ' + (anyRunning ? 'disabled' : '') + '>' +
      '<span>▶ Paper 판단 1회<small style="display:block">bot.py --paper-once</small></span><span class="small dim">즉시</span></button>' +
    '<button class="act" id="btn-auto-train" ' + (anyRunning ? 'disabled' : '') + '>' +
      '<span>↻ 재학습 + 게이트 판정<small style="display:block">auto_train.py</small></span><span class="small dim">~수 분</span></button>' +
    '</div>';
  html += '<div class="note">localhost 에서만 실행됩니다. 결과는 logs/dashboard_actions.log 와 각 산출물에 남습니다.</div>';

  const live = [];
  if ((procs.auto_train || []).length) live.push('auto_train.py pid ' + procs.auto_train.map(p => p.pid).join(','));
  if ((procs.bot_loop || []).length) live.push('bot.py --loop pid ' + procs.bot_loop.map(p => p.pid).join(','));
  if ((procs.bot_once || []).length) live.push('bot.py 1회 실행 중');
  if ((procs.paper_sim || []).length) live.push('paper_sim.py 실행 중');
  html += '<div class="small dim" style="margin-top:8px">실행 중: ' + (live.length ? esc(live.join(' · ')) : '없음') + '</div>';

  if (jobs.length) {
    html += '<div class="sep"></div>';
    html += jobs.map(j => '<div class="job"><div class="row">' +
      '<b>' + esc(j.action) + '</b>' +
      (j.running ? '<span class="chip ok">실행 중 ' + fmtNum(j.elapsed, 0) + 's</span>'
                 : '<span class="chip ' + (j.exit_code === 0 ? 'ok' : 'bad') + '">종료 ' + esc(j.exit_code) + '</span>') +
      '</div><div class="small dim mono">pid ' + esc(j.pid) + ' · ' + esc(j.started_at) + '</div></div>').join('');
  }
  if (s.jobs && s.jobs.log_tail && s.jobs.log_tail.length) {
    html += '<pre class="log" style="max-height:130px">' + esc(s.jobs.log_tail.slice(-12).join('\n')) + '</pre>';
  }
  $('control-body').innerHTML = html;
  const b1 = $('btn-paper-once'), b2 = $('btn-auto-train');
  if (b1) b1.onclick = () => runAction('paper-once', 'Paper 판단 1회');
  if (b2) b2.onclick = () => runAction('auto-train', '재학습 + 게이트 판정');
}

async function runAction(action, label) {
  if (!confirm(label + ' 을(를) 지금 실행할까요?\n\n· 백그라운드로 돌고 대시보드는 계속 갱신됩니다.\n· localhost 에서만 동작합니다.')) return;
  try {
    const r = await fetch('/api/action', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action})});
    const j = await r.json();
    toast(j.ok ? (label + ' 시작됨 (pid ' + j.pid + ')') : (j.error || '실행 실패'), !!j.ok);
    load();
  } catch (e) {
    toast('실행 요청 실패: ' + e.message, false);
  }
}

let toastTimer = null;
function toast(msg, ok) {
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast ' + (ok ? 'ok' : 'bad');
  t.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.style.display = 'none'; }, 5200);
}

$('pause-btn').onclick = () => {
  paused = !paused;
  $('pause-btn').textContent = paused ? '재개' : '일시정지';
  $('pause-btn').style.color = paused ? 'var(--amber)' : '';
};

setInterval(() => {
  const el = $('hdr-count');
  if (paused) { el.textContent = '일시정지'; return; }
  countdown -= 1;
  if (countdown <= 0) { load(); return; }
  el.textContent = countdown + 's';
}, 1000);

document.addEventListener('visibilitychange', () => { if (!document.hidden && !paused) load(); });

load();
</script>
</body>
</html>
"""


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    global REFRESH_SEC, VERBOSE
    ap = argparse.ArgumentParser(description="auto-trader 실시간 웹 대시보드")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("PORT") or os.environ.get("DASHBOARD_PORT", 8080)),
                    help="포트. Render 같은 클라우드는 $PORT 를 자동 주입한다(우선 사용)")
    ap.add_argument("--host", default=os.environ.get("DASHBOARD_HOST", "127.0.0.1"))
    ap.add_argument("--refresh", type=float, default=float(os.environ.get("DASHBOARD_REFRESH", 5)),
                    help="화면 갱신 주기(초), 기본 5")
    ap.add_argument("--no-ticker", action="store_true", help="거래소 시세 조회를 끈다")
    ap.add_argument("--verbose", action="store_true", help="요청 로그 출력")
    args = ap.parse_args(argv)

    REFRESH_SEC = max(1.0, float(args.refresh))
    VERBOSE = bool(args.verbose)
    TICKERS.interval = REFRESH_SEC

    if args.no_ticker:
        TICKERS.disabled = True
    else:
        TICKERS.start()

    try:
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        print(f"포트 {args.port} 를 열 수 없습니다: {e}", file=sys.stderr)
        return 1
    httpd.daemon_threads = True

    host = args.host
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"auto-trader 대시보드 → http://{shown}:{args.port}  ({REFRESH_SEC:g}초 갱신 · Ctrl+C 로 종료)")
    if host not in ("127.0.0.1", "::1", "localhost"):
        print("  주의: 외부 인터페이스에 열렸습니다. 제어 버튼은 loopback 요청만 허용합니다.")

    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n종료합니다.")
    finally:
        TICKERS.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
