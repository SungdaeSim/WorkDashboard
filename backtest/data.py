"""Binance 공개 데이터(data.binance.vision)의 15분봉을 내려받아 캐시하고 상위 봉으로 변환한다."""
import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BASE = "https://s3.ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/monthly/klines"
CACHE = Path(__file__).parent / "data"
COLS = ["open", "high", "low", "close", "volume"]


def _get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None  # 상장 전 월
            if attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise


def _month(symbol, month):
    url = f"{BASE}/{symbol}/15m/{symbol}-15m-{month}.zip"
    raw = _get(url)
    if raw is None:
        return None
    checksum = _get(url + ".CHECKSUM")
    if checksum and hashlib.sha256(raw).hexdigest() != checksum.decode().split()[0]:
        raise ValueError(f"체크섬 불일치: {symbol} {month}")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6))
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
    # 2025년부터 타임스탬프가 밀리초에서 마이크로초로 바뀌었다
    ms = df[0].where(df[0] < 1e14, df[0] / 1000)
    df.index = pd.to_datetime(ms.astype("int64"), unit="ms")
    return df[[1, 2, 3, 4, 5]].set_axis(COLS, axis=1)


def load_15m(symbol, start="2019-01", end="2026-10"):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{symbol}_{start}_{end}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    months = [str(p) for p in pd.period_range(start, end, freq="M")]
    with ThreadPoolExecutor(8) as ex:
        parts = [d for d in ex.map(lambda m: _month(symbol, m), months) if d is not None]
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.to_pickle(path)
    return df


def resample(df, tf):
    if tf == "15m":
        return df
    rule = {"1h": "1h", "4h": "4h", "1d": "1D"}[tf]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df.resample(rule).agg(agg).dropna()
