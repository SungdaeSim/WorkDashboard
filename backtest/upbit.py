"""업비트 공개 시세 API(키 불필요)에서 4시간봉을 받아 캐시한다. 일봉은 UTC 0시(KST 9시) 기준이라 변환해도 업비트 일봉과 같다."""
import json
import time
import urllib.error
import urllib.request

import pandas as pd

from data import CACHE, COLS

URL = "https://api.upbit.com/v1/candles/minutes/240?market={}&count=200&to={}"
KEYS = ["opening_price", "high_price", "low_price", "trade_price", "candle_acc_trade_volume"]


def fetch(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(1 + attempt)


def load_4h(market, start="2019-01-01", end="2026-11-01", get=fetch, pause=0.12, cache=True):
    path = CACHE / f"upbit_{market}_{start}_{end}.pkl"
    if cache and path.exists():
        return pd.read_pickle(path)
    rows, to, first = [], pd.Timestamp(end), pd.Timestamp(start)
    while to > first:
        page = get(URL.format(market, to.strftime("%Y-%m-%dT%H:%M:%SZ")))  # to는 미포함, 최신순
        if not page:
            break  # 상장 이전
        rows += page
        oldest = pd.Timestamp(page[-1]["candle_date_time_utc"])
        if oldest >= to:
            raise RuntimeError(f"{market}: 페이지가 과거로 진행하지 않음")
        to = oldest
        time.sleep(pause)
    if not rows:
        raise ValueError(f"{market}: 데이터 없음")
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["candle_date_time_utc"])
    df = df[KEYS].astype(float).set_axis(COLS, axis=1).sort_index()
    df = df[~df.index.duplicated()]
    df = df[(df.index >= first) & (df.index < pd.Timestamp(end))]
    if cache:
        CACHE.mkdir(exist_ok=True)
        df.to_pickle(path)
    return df
