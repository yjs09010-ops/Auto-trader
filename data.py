"""
데이터 수집/정리 계층.

소스 (무료, API 키 불필요)
  1) Binance Vision public dumps : USDT-M 선물 klines(15m/1h/4h), fundingRate, metrics(OI/롱숏비)
     - 월별 zip 우선, 최근 일자는 일별 zip 으로 보완
  2) OKX public API             : Binance 덤프가 아직 없는 최근 펀딩레이트 보완
  3) alternative.me             : 공포·탐욕 지수 (일별)

원칙
  - 모든 병합은 "그 시점에 알 수 있었던 값"만 쓴다 (펀딩은 정산시각 이후, F&G는 발표 다음날부터).
  - 어떤 피처도 미래 봉을 참조하지 않는다. 미래 참조가 필요한 라벨은 전략 모듈에서만 만든다.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

from config import CONFIG

VISION = "https://data.binance.vision/data/futures/um"
OKX = "https://www.okx.com"
FNG_API = "https://api.alternative.me/fng/?limit=0&format=json"
RAW = CONFIG.data_dir / "raw"
RAW.mkdir(parents=True, exist_ok=True)

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]

TF_MS = {"15m": 15 * 60_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def _get(url: str, timeout: int = 60, retries: int = 3) -> bytes | None:
    if requests is None:
        raise RuntimeError("requests 가 필요합니다: pip install -r requirements.txt")
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"download failed: {url} ({last})")


def _read_zip_csv(content: bytes, header: list[str] | None = None) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    name = z.namelist()[0]
    raw = z.read(name).decode()
    first = raw.splitlines()[0]
    has_header = any(c.isalpha() and c not in "eE" for c in first.split(",")[0])
    if has_header:
        return pd.read_csv(io.StringIO(raw), low_memory=False)
    return pd.read_csv(io.StringIO(raw), header=None, names=header, low_memory=False)


def _month_range(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield dt.date(y, m, 1)
        m += 1
        if m == 13:
            y, m = y + 1, 1


def _day_range(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


# ---------------------------------------------------------------- klines
def _klines_month(symbol: str, tf: str, month: dt.date) -> pd.DataFrame:
    f = RAW / symbol / f"{symbol}-{tf}-{month:%Y-%m}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    url = f"{VISION}/monthly/klines/{symbol}/{tf}/{symbol}-{tf}-{month:%Y-%m}.zip"
    content = _get(url)
    if content is None:
        return pd.DataFrame()
    df = _read_zip_csv(content, KLINE_COLS)
    df.columns = KLINE_COLS[: len(df.columns)]
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False, compression="gzip")
    return df


def _klines_day(symbol: str, tf: str, day: dt.date) -> pd.DataFrame:
    f = RAW / symbol / f"{symbol}-{tf}-{day:%Y-%m-%d}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    url = f"{VISION}/daily/klines/{symbol}/{tf}/{symbol}-{tf}-{day:%Y-%m-%d}.zip"
    content = _get(url)
    if content is None:
        return pd.DataFrame()
    df = _read_zip_csv(content, KLINE_COLS)
    df.columns = KLINE_COLS[: len(df.columns)]
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False, compression="gzip")
    return df


def fetch_klines(symbol: str, tf: str, start: str, end: str,
                 workers: int = 8, verbose: bool = True) -> pd.DataFrame:
    """USDT-M 무기한선물 klines. 월별 덤프 + 빠진 일자 일별 덤프."""
    s = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    today = dt.datetime.now(dt.timezone.utc).date()
    e = min(e, today)

    frames = []
    months = list(_month_range(s, e))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_klines_month, symbol, tf, m): m for m in months}
        for fut in as_completed(futs):
            df = fut.result()
            if len(df):
                frames.append(df)
    if not frames:
        raise RuntimeError(f"{symbol} {tf}: 월별 덤프 없음")

    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates("ts").sort_values("ts")
    have_days = set(df["ts"].dt.date.unique())

    # 월별 덤프가 없는 최근 일자 보완 (보통 최근 1~2일, 진행 중인 달 포함)
    need_days = [d for d in _day_range(max(s, (e - dt.timedelta(days=45))), e) if d not in have_days]
    if need_days:
        daily = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_klines_day, symbol, tf, d): d for d in need_days}
            for fut in as_completed(futs):
                try:
                    d2 = fut.result()
                except RuntimeError:
                    continue
                if len(d2):
                    daily.append(d2)
        if daily:
            d2 = pd.concat(daily, ignore_index=True)
            d2["ts"] = pd.to_datetime(d2["open_time"], unit="ms", utc=True)
            df = pd.concat([df, d2], ignore_index=True)
            df = df.drop_duplicates("ts").sort_values("ts")

    df = df[(df["ts"] >= pd.Timestamp(s, tz="UTC")) &
            (df["ts"] < pd.Timestamp(e, tz="UTC") + pd.Timedelta(days=1))]
    num = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
           "taker_buy_base", "taker_buy_quote"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df = df[["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades",
             "taker_buy_base", "taker_buy_quote"]]

    # 무결성: 간격 점검
    step = pd.Timedelta(milliseconds=TF_MS[tf])
    gaps = (df["ts"].diff() > step).sum()
    if verbose:
        print(f"[klines] {symbol} {tf}: {len(df):,}봉 {df['ts'].iloc[0]} ~ {df['ts'].iloc[-1]} "
              f"(간격누락 {gaps}곳)")
    return df


def resample_ohlcv(df15: pd.DataFrame, rule: str) -> pd.DataFrame:
    """15m → 1h/4h 재표집 (검증용 교차확인)."""
    x = df15.set_index("ts")
    out = pd.DataFrame({
        "open": x["open"].resample(rule, label="left", closed="left").first(),
        "high": x["high"].resample(rule, label="left", closed="left").max(),
        "low": x["low"].resample(rule, label="left", closed="left").min(),
        "close": x["close"].resample(rule, label="left", closed="left").last(),
        "volume": x["volume"].resample(rule, label="left", closed="left").sum(),
        "quote_volume": x["quote_volume"].resample(rule, label="left", closed="left").sum(),
        "taker_buy_base": x["taker_buy_base"].resample(rule, label="left", closed="left").sum(),
    }).dropna(subset=["open", "close"]).reset_index()
    return out


# ---------------------------------------------------------------- funding
def _funding_month(symbol: str, month: dt.date) -> pd.DataFrame:
    f = RAW / symbol / f"funding-{month:%Y-%m}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    url = f"{VISION}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month:%Y-%m}.zip"
    content = _get(url)
    if content is None:
        return pd.DataFrame()
    df = _read_zip_csv(content, ["calc_time", "funding_interval_hours", "last_funding_rate"])
    df.to_csv(f, index=False, compression="gzip")
    return df


def _okx_funding(symbol: str, since_ms: int) -> pd.DataFrame:
    """OKX 무기한 펀딩 이력 (Binance 덤프 공백 보완)."""
    inst = symbol.replace("USDT", "-USDT-SWAP")
    rows, before = [], None
    for _ in range(40):
        url = f"{OKX}/api/v5/public/funding-rate-history?instId={inst}&limit=100"
        if before:
            url += f"&before={before}"
        try:
            r = requests.get(url, timeout=30)
            data = r.json().get("data", [])
        except Exception:  # noqa: BLE001
            break
        if not data:
            break
        for d in data:
            t = int(d["fundingTime"])
            rows.append((t, float(d["realizedRate"])))
        before = data[-1]["fundingTime"]
        if int(before) < since_ms:
            break
        time.sleep(0.1)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["calc_time", "last_funding_rate"])
    return df


def fetch_funding(symbol: str, start: str, end: str) -> pd.DataFrame:
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    frames = []
    for m in _month_range(s, e):
        df = _funding_month(symbol, m)
        if len(df):
            frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    out["calc_time"] = pd.to_numeric(out["calc_time"], errors="coerce")
    out["last_funding_rate"] = pd.to_numeric(out["last_funding_rate"], errors="coerce")
    out = out.dropna(subset=["calc_time", "last_funding_rate"])

    s_ms = int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
    e_ms = int((pd.Timestamp(e, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    have = set(out["calc_time"].astype("int64") // 3_600_000)
    # 마지막 60일 중 8시간 간격 구멍이 있으면 OKX 로 보완
    recent_need = [ms for ms in range(max(s_ms, e_ms - 60 * 86_400_000), e_ms, 28_800_000)
                   if ms // 3_600_000 not in have]
    if len(recent_need) > 10:
        okx = _okx_funding(symbol, max(s_ms, e_ms - 60 * 86_400_000))
        if len(okx):
            okx["funding_interval_hours"] = 8
            out = pd.concat([out, okx], ignore_index=True)
    out = out.drop_duplicates("calc_time").sort_values("calc_time")
    out["ts"] = pd.to_datetime(out["calc_time"], unit="ms", utc=True)
    out = out[(out["ts"] >= pd.Timestamp(s, tz="UTC")) & (out["ts"] < pd.Timestamp(e, tz="UTC") + pd.Timedelta(days=1))]
    out = out.rename(columns={"last_funding_rate": "funding_rate"})[["ts", "funding_rate"]]
    out = out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return out


# ---------------------------------------------------------------- metrics (OI)
def _metrics_day(symbol: str, day: dt.date) -> pd.DataFrame:
    f = RAW / symbol / f"metrics-{day:%Y-%m-%d}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    url = f"{VISION}/daily/metrics/{symbol}/{symbol}-metrics-{day:%Y-%m-%d}.zip"
    content = _get(url)
    if content is None:
        return pd.DataFrame()
    df = _read_zip_csv(content)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False, compression="gzip")
    return df


def fetch_metrics(symbol: str, start: str, end: str, workers: int = 8,
                  verbose: bool = True) -> pd.DataFrame:
    """5분 간격 미결제약정/롱숏비. 일별 덤프밖에 없어 파일 수가 많다(약 730개/2년)."""
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    days = list(_day_range(s, e))
    frames = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_metrics_day, symbol, d): d for d in days}
        for fut in as_completed(futs):
            try:
                df = fut.result()
            except RuntimeError:
                continue
            if len(df):
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["create_time"], utc=True)
    ren = {"sum_open_interest": "oi_contracts", "sum_open_interest_value": "oi_value",
           "sum_toptrader_long_short_ratio": "ls_toptrader",
           "count_toptrader_long_short_ratio": "ls_toptrader_accounts",
           "count_long_short_ratio": "ls_accounts",
           "sum_taker_long_short_vol_ratio": "taker_ls"}
    df = df.rename(columns=ren)
    cols = ["ts"] + [c for c in ren.values() if c in df.columns]
    df = df[cols].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if verbose:
        print(f"[metrics] {symbol}: {len(df):,}행 {df['ts'].iloc[0]} ~ {df['ts'].iloc[-1]}")
    return df


# ---------------------------------------------------------------- fear & greed
def fetch_fng() -> pd.DataFrame:
    f = RAW / "fear_greed.csv.gz"
    try:
        content = _get(FNG_API)
        js = json.loads(content.decode())
        rows = [(int(d["timestamp"]), int(d["value"])) for d in js["data"]]
        df = pd.DataFrame(rows, columns=["ts", "fng"])
        df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        df = df.drop_duplicates("ts").sort_values("ts")
        df.to_csv(f, index=False, compression="gzip")
        return df
    except Exception as e:  # noqa: BLE001
        if f.exists():
            print(f"[fng] API 실패({e}) → 캐시 사용")
            return pd.read_csv(f, parse_dates=["ts"])
        raise


# ---------------------------------------------------------------- dataset
def build_dataset(symbol: str, with_metrics: bool = True, force: bool = False) -> dict:
    """심볼별 데이터셋을 만들어 data/{symbol}_dataset.pkl 로 캐시."""
    cache = CONFIG.data_dir / f"{symbol}_dataset.pkl"
    if cache.exists() and not force:
        return pd.read_pickle(cache)

    print(f"\n=== {symbol} 데이터 준비 ===")
    d15 = fetch_klines(symbol, "15m", CONFIG.data_start, CONFIG.data_end)
    d1h = fetch_klines(symbol, "1h", CONFIG.data_start, CONFIG.data_end)
    d4h = fetch_klines(symbol, "4h", CONFIG.data_start, CONFIG.data_end)
    d1d = fetch_klines(symbol, "1d", CONFIG.data_start, CONFIG.data_end)
    # 교차 확인: 15m 재표집과 직접 다운로드가 같은지
    for tf, direct in (("1h", d1h), ("4h", d4h), ("1d", d1d)):
        rs = resample_ohlcv(d15, tf if tf != "1d" else "1D")
        m = rs.merge(direct, on="ts", suffixes=("_rs", "_dl"))
        if len(m):
            diff = (m["close_rs"] - m["close_dl"]).abs().max()
            print(f"[check] {symbol} {tf}: 재표집 vs 직접 {(m['close_rs']-m['close_dl']).abs().max():.6f} "
                  f"(봉 {len(m):,})")
    funding = fetch_funding(symbol, CONFIG.data_start, CONFIG.data_end)
    print(f"[funding] {symbol}: {len(funding):,}건 {funding['ts'].min()} ~ {funding['ts'].max()}")
    metrics = pd.DataFrame()
    if with_metrics:
        metrics = fetch_metrics(symbol, CONFIG.data_start, CONFIG.data_end)
    fng = fetch_fng()

    ds = {"symbol": symbol, "15m": d15, "1h": d1h, "4h": d4h, "1d": d1d,
          "funding": funding, "metrics": metrics, "fng": fng,
          "built_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    pd.to_pickle(ds, cache)
    return ds


def load_dataset(symbol: str) -> dict:
    cache = CONFIG.data_dir / f"{symbol}_dataset.pkl"
    if not cache.exists():
        return build_dataset(symbol)
    return pd.read_pickle(cache)


def merge_market_context(df: pd.DataFrame, tf: str, funding: pd.DataFrame,
                         fng: pd.DataFrame, metrics: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    봉 DataFrame 에 펀딩/F&G/OI 를 '그 시점에 알 수 있는 값'으로 붙인다.
      - 펀딩: 정산시각(8h) 이후 첫 봉부터 반영, 직전 정산값(ffill)
      - F&G: 발표일 다음 UTC 00:00 봉부터 반영 (1일 지연)
      - OI: 5분 값을 봉 시작시각 이하 마지막 값으로 asof (지연 없음, 봉 시작 시 이미 공개)
    """
    out = df.copy()
    if funding is not None and len(funding):
        f = funding.copy()
        # 정산시각 봉부터 그 정산레이트를 안다 (봉 시작 = 정산 직후)
        out = pd.merge_asof(out.sort_values("ts"), f.sort_values("ts"),
                            on="ts", direction="backward")
        out["funding_rate"] = out["funding_rate"].fillna(0.0)
    else:
        out["funding_rate"] = 0.0

    if fng is not None and len(fng):
        g = fng.copy()
        _t = pd.to_datetime(g["ts"])
        _t = _t.dt.tz_convert("UTC") if _t.dt.tz is not None else _t.dt.tz_localize("UTC")
        g["ts"] = _t + pd.Timedelta(days=1)
        g = g.rename(columns={"fng": "fng"})
        out = pd.merge_asof(out.sort_values("ts"), g.sort_values("ts"),
                            on="ts", direction="backward")
        out["fng"] = out["fng"].ffill().fillna(50.0)
    else:
        out["fng"] = 50.0

    if metrics is not None and len(metrics):
        m = metrics.copy()
        m = m.rename(columns={"oi_contracts": "oi", "oi_value": "oi_value",
                              "ls_toptrader": "ls_top", "ls_accounts": "ls_acct",
                              "taker_ls": "taker_ls"})
        m = m[["ts", "oi", "oi_value", "ls_top", "ls_acct", "taker_ls"]]
        out = pd.merge_asof(out.sort_values("ts"), m.sort_values("ts"),
                            on="ts", direction="backward")
    else:
        for c in ["oi", "oi_value", "ls_top", "ls_acct", "taker_ls"]:
            out[c] = np.nan
    return out.reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(CONFIG.symbols))
    ap.add_argument("--skip-metrics", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for s in a.symbols:
        build_dataset(s, with_metrics=not a.skip_metrics, force=a.force)
    print("\n완료.")
