"""
거래소 연결 — 시세(공개)와 주문(키 필요).

  · 시세/펀딩/OI/공포탐욕: Bitget 공개 REST (키 불필요, 실시간)
      - 선물 캔들: /api/v2/mix/market/candles
      - 펀딩 이력 : /api/v2/mix/market/history-fund-rate
      - OI        : /api/v2/mix/market/open-interest
      - F&G       : alternative.me
  · 주문(실거래): ccxt (Bitget / Binance USDT-M). 키가 없으면 paper 전용.
      - 격리마진 설정, 레버리지 설정, 시장가 진입, 손절 트리거 주문
ccxt 가 설치되어 있지 않아도 시세 조회·paper 모드는 그대로 동작한다.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd
import requests

BITGET = "https://api.bitget.com"
FNG_API = "https://api.alternative.me/fng/?limit=60&format=json"
TF_MAP = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}
TF_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def _get(url: str, params: dict | None = None, timeout: int = 20) -> dict:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------- market data
def klines(symbol: str, tf: str, limit: int = 700, venue: str = "bitget") -> pd.DataFrame:
    """완결된 봉만 반환 (마지막 진행 중 봉 제외)."""
    if venue == "bitget":
        out = []
        end = None
        while len(out) < limit:
            params = dict(symbol=symbol, productType="USDT-FUTURES",
                          granularity=TF_MAP[tf], limit=200)
            if end:
                params["endTime"] = str(end)
            js = _get(f"{BITGET}/api/v2/mix/market/candles", params)
            rows = js.get("data") or []
            if not rows:
                break
            out = rows + out
            end = int(rows[0][0]) - 1
            if len(rows) < 200:
                break
        if not out:
            raise RuntimeError(f"Bitget 캔들 없음: {symbol} {tf}")
        df = pd.DataFrame(out, columns=["open_time", "open", "high", "low", "close",
                                        "volume", "quote_volume"])
        for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"] = pd.to_numeric(df["open_time"])
    else:
        js = _get("https://data-api.binance.vision/api/v3/klines",
                  dict(symbol=symbol, interval=tf, limit=min(limit, 1000)))
        df = pd.DataFrame(js, columns=["open_time", "open", "high", "low", "close", "volume",
                                       "close_time", "quote_volume", "trades",
                                       "taker_buy_base", "taker_buy_quote", "ignore"])
        for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"] = pd.to_numeric(df["open_time"])

    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    # 마지막 봉이 아직 진행 중이면 버린다
    now_ms = int(time.time() * 1000)
    if len(df) and df["open_time"].iloc[-1] + TF_MS[tf] > now_ms:
        df = df.iloc[:-1]
    if "taker_buy_base" not in df.columns:
        df["taker_buy_base"] = np.nan
    return df[["ts", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]]


def funding_history(symbol: str, days: int = 120) -> pd.DataFrame:
    rows, page = [], None
    since = int((time.time() - days * 86_400) * 1000)
    for _ in range(10):
        params = dict(symbol=symbol, productType="USDT-FUTURES", pageSize=100)
        if page:
            params["idLessThan"] = page
        js = _get(f"{BITGET}/api/v2/mix/market/history-fund-rate", params)
        data = js.get("data") or []
        if not data:
            break
        rows += [(int(d["fundingTime"]), float(d["fundingRate"])) for d in data]
        page = str(data[-1]["fundingTime"])
        if int(data[-1]["fundingTime"]) < since:
            break
    if not rows:
        return pd.DataFrame(columns=["ts", "funding_rate"])
    df = pd.DataFrame(rows, columns=["ts", "funding_rate"]).drop_duplicates("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def fng() -> pd.DataFrame:
    js = _get(FNG_API)
    rows = [(int(d["timestamp"]), int(d["value"])) for d in js.get("data", [])]
    df = pd.DataFrame(rows, columns=["ts", "fng"])
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.normalize()
    return df.sort_values("ts").reset_index(drop=True)


def ticker(symbol: str) -> dict:
    js = _get(f"{BITGET}/api/v2/mix/market/ticker",
              dict(symbol=symbol, productType="USDT-FUTURES"))
    d = (js.get("data") or [{}])[0]
    return dict(symbol=symbol, last=float(d.get("lastPr", 0)), bid=float(d.get("bidPr", 0)),
                ask=float(d.get("askPr", 0)), ts=pd.Timestamp(int(d.get("ts", time.time() * 1000)),
                                                              unit="ms", tz="UTC"))


def open_interest(symbol: str) -> float:
    js = _get(f"{BITGET}/api/v2/mix/market/open-interest",
              dict(symbol=symbol, productType="USDT-FUTURES"))
    d = js.get("data") or {}
    lst = d.get("openInterestList") or [{}]
    return float(lst[0].get("size", "nan"))


# --------------------------------------------------------------- live trading
class LiveTrader:
    """ccxt 기반 실주문. 키가 없으면 생성되지 않는다 (paper 전용)."""

    def __init__(self, venue: str | None = None):
        import ccxt  # noqa: F401  (없으면 여기서 ImportError → 호출부에서 안내)
        self.venue = (venue or os.environ.get("EXCHANGE", "bitget")).lower()
        self.ccxt = ccxt
        cls = getattr(ccxt, self.venue)
        opts = {"apiKey": os.environ["API_KEY"], "secret": os.environ["API_SECRET"],
                "enableRateLimit": True, "options": {"defaultType": "swap"}}
        if self.venue == "bitget" and os.environ.get("API_PASSPHRASE"):
            opts["password"] = os.environ["API_PASSPHRASE"]
        self.ex = cls(opts)
        if os.environ.get("SANDBOX", "0") == "1":
            self.ex.set_sandbox_mode(True)

    @staticmethod
    def has_keys() -> bool:
        return bool(os.environ.get("API_KEY") and os.environ.get("API_SECRET"))

    def market_symbol(self, symbol: str) -> str:
        return f"{symbol}:USDT"

    def prepare(self, symbol: str, leverage: float):
        ms = self.market_symbol(symbol)
        try:
            self.ex.set_margin_mode("isolated", ms)
        except Exception:  # noqa: BLE001  이미 격리면 예외
            pass
        self.ex.set_leverage(int(round(leverage)), ms)

    def balance_usdt(self) -> float:
        b = self.ex.fetch_balance()
        return float((b.get("USDT") or {}).get("free") or 0.0)

    def equity_usdt(self) -> float:
        b = self.ex.fetch_balance()
        return float((b.get("USDT") or {}).get("total") or 0.0)

    def position(self, symbol: str) -> dict | None:
        pos = self.ex.fetch_positions([self.market_symbol(symbol)])
        for p in pos:
            amt = float(p.get("contracts") or 0)
            if amt:
                return dict(dir=1 if p["side"] == "long" else -1, qty=amt,
                            entry=float(p.get("entryPrice") or 0),
                            notional=float(p.get("notional") or 0),
                            stop=float((p.get("stopLossPrice") or 0) or 0))
        return None

    def market_order(self, symbol: str, side: str, qty: float, reduce_only: bool = False):
        return self.ex.create_order(self.market_symbol(symbol), "market", side, qty,
                                    None, {"reduceOnly": reduce_only})

    def stop_order(self, symbol: str, side: str, qty: float, stop_price: float):
        params = {"stopPrice": stop_price, "reduceOnly": True,
                  "triggerPrice": stop_price}
        return self.ex.create_order(self.market_symbol(symbol), "market", side, qty,
                                    None, params)

    def last_price(self, symbol: str) -> float:
        return float(self.ex.fetch_ticker(self.market_symbol(symbol))["last"])
