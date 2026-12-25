"""전체 백테스트 실행: python run.py → results.csv, sensitivity.csv"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd

from data import load_15m, resample
from engine import metrics, simulate
from strategies import STRATEGIES, bollinger, ma200

COINS = ["BTC", "ETH", "SOL", "XRP", "BNB"]
TFS = ["15m", "1h", "4h", "1d"]
COST = 0.0015  # 편도: 수수료 0.10% + 슬리피지 0.05%
WINDOWS = {  # main이 원표 기간, 나머지는 표본 외 검증
    "2020-22": ("2020-11-01", "2022-11-01"),
    "2022-24": ("2022-11-01", "2024-11-01"),
    "main": ("2024-11-01", "2026-11-01"),
}


def job(args):
    coin, tf = args
    df = resample(load_15m(coin + "USDT"), tf)
    rows, sens = [], []

    def add(out, sig, win, short, cost, **key):
        s, e = map(pd.Timestamp, WINDOWS[win])
        eq, tr = simulate(df, sig, s, e, cost, short)
        out.append({"coin": coin, "tf": tf, "window": win, "mode": "long_short" if short else "long_only",
                    "cost_bp": round(cost * 1e4), **key, **metrics(eq, tr)})

    hold = pd.Series(1.0, df.index)
    for win in WINDOWS:
        add(rows, hold, win, False, COST, strategy="Buy&Hold")
    for name, (*_, fn) in STRATEGIES.items():
        sig = fn(df)
        if sig is None:
            continue
        for win, short in product(WINDOWS, (True, False)):
            add(rows, sig, win, short, COST, strategy=name)
        for short in (True, False):
            add(rows, sig, "main", short, 0.0, strategy=name)
    if tf in ("4h", "1d"):
        grid = [("200 MA", f"n={n}", ma200(df, n)) for n in (50, 100, 150, 175, 200, 225, 250)]
        grid += [("Bollinger", f"n={n},k={k}", bollinger(df, n, k)) for n in (10, 15, 20, 25, 30, 50) for k in (1.5, 2.0, 2.5)]
        for (name, p, sig), win, short in product(grid, WINDOWS, (True, False)):
            add(sens, sig, win, short, COST, strategy=name, param=p)
    return rows, sens


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(job, product(COINS, TFS)))
    pd.DataFrame([r for x in res for r in x[0]]).round(3).to_csv("results.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).round(3).to_csv("sensitivity.csv", index=False)
