#!/usr/bin/env python3
"""
dashboard.py 스모크 테스트.

서버를 임시 포트로 띄워 `/`(HTTP 200 HTML)와 `/api/state`(유효 JSON)를 확인하고,
정적 차트·경로 보호까지 점검한 뒤 SIGINT 로 정상 종료시킨다.

  python3 test_dashboard.py
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED_KEYS = ("ok", "status", "gate", "candidates", "models", "shadow_models", "paper",
                 "risk", "tickers", "train", "folds", "trades", "psim", "charts",
                 "journal", "advisor", "jobs", "procs")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get(url: str, timeout: float = 10.0) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "dashboard-smoke-test"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def wait_up(base: str, proc: subprocess.Popen, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            out = (proc.stdout.read() or b"").decode("utf-8", "replace") if proc.stdout else ""
            raise SystemExit(f"서버가 조기 종료됨 (exit {proc.returncode})\n{out}")
        try:
            get(base + "/health", timeout=2.0)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.25)
    raise SystemExit(f"서버가 {timeout:g}초 안에 뜨지 않음: {last}")


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "dashboard.py"), "--port", str(port), "--host", "127.0.0.1"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        start_new_session=True,
    )
    checks: list[str] = []
    ok = True
    try:
        wait_up(base, proc)
        checks.append("서버 기동 (/health)")

        status, ctype, body = get(base + "/")
        assert status == 200, f"/ HTTP {status}"
        assert "text/html" in ctype, f"/ content-type {ctype}"
        assert b"auto-trader" in body and b"/api/state" in body, "/ 본문에 대시보드 마커 없음"
        assert b"__REFRESH_MS__" not in body, "/ 갱신주기 치환 안 됨"
        checks.append(f"/ → HTTP {status} · {len(body):,} bytes")

        status, ctype, body = get(base + "/api/state")
        assert status == 200, f"/api/state HTTP {status}"
        assert "application/json" in ctype, f"/api/state content-type {ctype}"
        state = json.loads(body.decode("utf-8"))
        assert state.get("ok") is True, "ok != true"
        missing = [k for k in REQUIRED_KEYS if k not in state]
        assert not missing, f"누락 키: {missing}"
        checks.append(f"/api/state → 유효 JSON · 판정 {state['status']} · 키 {len(state)}개")

        # 패널별 데이터가 실제 파일과 맞는지 가볍게 확인
        assert isinstance(state["candidates"], list) and state["candidates"], "candidates 비어 있음"
        assert state["paper"]["equity"] is not None, "paper equity 없음"
        assert len(state["folds"]) > 0, "folds 파싱 실패"
        assert state["tickers"], "tickers 비어 있음"
        checks.append(f"folds {len(state['folds'])}행 · candidates {len(state['candidates'])} · "
                      f"psim {state['psim']['count']}체결 · 시세 {sorted(state['tickers'])}")

        # 정적 차트
        for name in ("equity_curve.png", "chart_trades.png"):
            p = ROOT / "outputs" / name
            if not p.exists():
                continue
            status, ctype, body = get(f"{base}/outputs/{name}")
            assert status == 200 and ctype.startswith("image/png") and len(body) > 1000, f"/outputs/{name} 실패"
        checks.append("outputs/*.png 서빙")

        # 리포트 텍스트
        status, ctype, body = get(base + "/outputs/auto_train_report.md")
        assert status == 200 and b"CASH_OBSERVE" in body, "리포트 서빙 실패"
        checks.append("outputs/auto_train_report.md 서빙")

        # 경로 탈출 차단
        code = None
        try:
            code = get(base + "/outputs/../config.py")[0]
        except urllib.error.HTTPError as e:
            code = e.code
        assert code in (400, 403, 404), f"경로 보호 실패 (HTTP {code})"
        checks.append(f"/outputs/../config.py 차단 (HTTP {code})")

        # 제어 API: 잘못된 action 은 거부되어야 한다 (실제 학습은 띄우지 않는다)
        req = urllib.request.Request(base + "/api/action", data=json.dumps({"action": "nope"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("알 수 없는 action 이 통과됨")
        except urllib.error.HTTPError as e:
            assert e.code in (400, 409), f"action 검증 HTTP {e.code}"
        checks.append("POST /api/action 잘못된 action 거부")

    except AssertionError as e:
        ok = False
        print(f"FAIL: {e}", file=sys.stderr)
    finally:
        # 정상 종료: SIGINT → 서버가 server_close 후 exit 0
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        out = ""
        if proc.stdout:
            try:
                out = proc.stdout.read().decode("utf-8", "replace").strip()
            except Exception:  # noqa: BLE001
                pass
        # 포트가 닫혔는지
        time.sleep(0.3)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                print("FAIL: 종료 후에도 포트가 열려 있음", file=sys.stderr)
                ok = False
        except OSError:
            pass

    for line in checks:
        print(f"  ✓ {line}")
    print(f"  서버 종료 exit={proc.returncode}")
    if out:
        print("  server:", out.replace("\n", " | ")[:300])
    print("OK — dashboard 스모크 테스트 통과" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
