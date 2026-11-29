#!/usr/bin/env python3
"""docs/candles.json 생성기.

data/raw/BTCUSDT/BTCUSDT-1h-*.csv.gz (Binance 공식 1h 벌크 데이터) 를 이어 붙여
최근 N봉을 압축 배열 [ts, o, h, l, c, v] 형태로 docs/candles.json 에 저장한다.

- ts: unix seconds (UTC)
- 가격: 소수 1자리, 거래량: 소수 2자리 (BTCUSDT 1h 에서 정보 손실 없음)
- 정렬/중복제거/연속성 검사 결과를 stdout 에 남긴다.

사용:
    python3 scripts/build_candles.py            # 기본 4800봉
    python3 scripts/build_candles.py --n 6000
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "BTCUSDT")
OUT = os.path.join(ROOT, "docs", "candles.json")
INTERVAL_MS = 60 * 60 * 1000


def load_rows() -> list[list[str]]:
    files = sorted(glob.glob(os.path.join(RAW, "BTCUSDT-1h-*.csv.gz")))
    if not files:
        sys.exit(f"1h 원본이 없습니다: {RAW}")
    rows: dict[int, list[str]] = {}
    for path in files:
        with gzip.open(path, "rt", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header or header[0] != "open_time":
                sys.exit(f"예상과 다른 헤더: {path} -> {header}")
            for line in reader:
                if len(line) < 6:
                    continue
                ts = int(line[0])
                rows[ts] = line  # 중복이 있으면 나중 파일(최신) 우선
    ordered = [rows[k] for k in sorted(rows)]
    return ordered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4800, help="저장할 최근 봉 수 (기본 4800)")
    args = ap.parse_args()

    rows = load_rows()
    if len(rows) < args.n:
        sys.exit(f"봉이 부족합니다: {len(rows)} < {args.n}")
    rows = rows[-args.n:]

    candles = []
    for line in rows:
        ts_ms = int(line[0])
        o, h, l, c, v = (float(x) for x in line[1:6])
        # Binance 원본 그대로의 값인지 확인: OHLC 제약을 만족해야 한다.
        assert l <= min(o, c) and h >= max(o, c) and l <= h, line
        candles.append([
            ts_ms // 1000,
            round(o, 1),
            round(h, 1),
            round(l, 1),
            round(c, 1),
            round(v, 2),
        ])

    # 연속성 검사 (1h 간격, 누락 없음)
    gaps = [
        (candles[i][0], candles[i + 1][0])
        for i in range(len(candles) - 1)
        if candles[i + 1][0] - candles[i][0] != INTERVAL_MS // 1000
    ]
    if gaps:
        sys.exit(f"캔들 누락 {len(gaps)}건: {gaps[:5]}")

    payload = {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "source": "Binance spot klines (data/raw/BTCUSDT/BTCUSDT-1h-*.csv.gz)",
        "ts_unit": "seconds",
        "fields": ["ts", "o", "h", "l", "c", "v"],
        "first": datetime.fromtimestamp(candles[0][0], timezone.utc).isoformat(),
        "last": datetime.fromtimestamp(candles[-1][0], timezone.utc).isoformat(),
        "candles": candles,
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)

    size = os.path.getsize(OUT)
    print(f"wrote {OUT}")
    print(f"candles : {len(candles)}")
    print(f"range   : {payload['first']}  ~  {payload['last']}")
    print(f"size    : {size:,} bytes ({size/1024:.1f} KB)")
    print(f"price   : {candles[0][4]:,.1f} -> {candles[-1][4]:,.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
