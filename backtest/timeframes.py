"""3전략 분할의 시간봉 비교(업비트 BTC+ETH): python timeframes.py → timeframes.csv

same   = 봉 개수 설정을 그대로 사용(짧은 봉일수록 단기 매매)
scaled = 일봉과 같은 실제 기간이 되도록 설정을 늘림(같은 추세를 더 자주 확인)
"""
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from data import CACHE, COLS
from engine import metrics, simulate
from strategies import bollinger, side, supertrend
from upbit import KEYS, fetch

START, END = "2019-01-01", "2026-12-25"
HOURS = [1, 2, 4, 6, 8, 12, 24]
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
SPANS = {"full": ("2019-11-01", END), "2020-22": ("2020-11-01", "2022-11-01"), "2022-24": ("2022-11-01", "2024-11-01"),
         "2024-26": ("2024-11-01", "2026-11-01"), "1y": ("2025-12-25", END), "9m": ("2026-03-25", END), "6m": ("2026-06-25", END)}
_lock, _next = threading.Lock(), [0.0]


def _limited(url):
    with _lock:  # 전체 스레드 합산 초당 8회 이하
        wait = _next[0] - time.monotonic()
        _next[0] = max(time.monotonic(), _next[0]) + 0.125
    time.sleep(max(wait, 0))
    return fetch(url)


def load_1h(market):
    path = CACHE / f"upbit1h_{market}_{START}_{END}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    # 200시간 간격으로 끝 시각을 고정해 병렬 요청(빠진 봉이 있으면 구간이 겹칠 뿐 누락되지 않음)
    ends = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta("200h"), freq="200h")[1:]
    ends = [min(e, pd.Timestamp(END)) for e in ends]
    url = "https://api.upbit.com/v1/candles/minutes/60?market={}&count=200&to={:%Y-%m-%dT%H:%M:%SZ}"
    with ThreadPoolExecutor(6) as ex:
        rows = [r for page in ex.map(lambda e: _limited(url.format(market, e)), ends) for r in page]
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["candle_date_time_utc"])
    df = df[KEYS].astype(float).set_axis(COLS, axis=1)
    df = df[~df.index.duplicated()].sort_index()[START:]
    CACHE.mkdir(exist_ok=True)
    df.to_pickle(path)
    return df


def signals(df, f):
    """f = 일봉 설정 대비 배수. f=1이면 strategies.py의 기본 설정과 같다."""
    def mid(n):
        return (df.high.rolling(n * f).max() + df.low.rolling(n * f).min()) / 2

    t, k, c = mid(9), mid(26), df.close
    a, b = ((t + k) / 2).shift(26 * f - 1), mid(52).shift(26 * f - 1)
    ichi = side((c > np.maximum(a, b)) & (t > k), (c < np.minimum(a, b)) & (t < k))
    st = sum(supertrend(df, n * f, m * f**0.5) for n, m in ((10, 1), (11, 2), (12, 3)))  # 변동폭은 √시간에 비례
    return [bollinger(df, 20 * f), ichi, side(st == 3, st == -3)]


def job(args):
    market, h, mode, q = args
    df = load_1h(market).resample(f"{h}h", offset=f"{q * h // 4}h").agg(AGG).dropna()
    out = {}
    for i, sig in enumerate(signals(df, 24 // h if mode == "scaled" else 1)):
        for span, cost in product(SPANS, (0.001, 0.002)):
            s, e = map(pd.Timestamp, SPANS[span])
            eq, tr = simulate(df, sig, s, e, cost, short=False)
            out[market, h, mode, q, i, span, cost] = eq.resample("1D").last(), len(tr), (tr > 0).sum(), eq
    return out


if __name__ == "__main__":
    M = ["KRW-BTC", "KRW-ETH"]
    for m in M:
        d = load_1h(m)
        print(m, d.index[0], d.index[-1], len(d), "빠진 봉", len(pd.date_range(d.index[0], d.index[-1], freq="1h")) - len(d), flush=True)
    res = {}
    todo = [(m, h, mode, q) for m, h, mode, q in product(M, HOURS, ("same", "scaled"), range(4))
            if (h >= 4 or q == 0) and not (h == 24 and mode == "scaled")]
    with ProcessPoolExecutor() as ex:
        for part in ex.map(job, todo):
            res |= part
    rows = []
    for h, mode, q in sorted({t[1:] for t in todo}):
        for span, cost in product(SPANS, (0.001, 0.002)):
            p = [res[m, h, mode, q, i, span, cost] for m in M for i in range(3)]
            eq = pd.concat([x[3] for x in p], axis=1, sort=True).ffill().fillna(1).mean(axis=1)
            n = sum(x[1] for x in p)
            r = metrics(eq, np.array([]))
            rows.append({"hours": h, "mode": mode, "offset_q": q, "span": span, "cost_bp": round(cost * 1e4),
                         "return_pct": r["return_pct"], "mdd_pct": r["mdd_pct"], "sharpe": r["sharpe"],
                         "trades": n, "win_pct": 100 * sum(x[2] for x in p) / max(n, 1)})
    pd.DataFrame(rows).round(3).to_csv("timeframes.csv", index=False)
