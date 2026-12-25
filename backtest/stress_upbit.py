"""유망 추세 전략의 내구성 시험: python stress_upbit.py → stress_upbit.csv"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from data import resample
from engine import metrics, simulate
from run import WINDOWS
from run_upbit import COST, MARKETS
from strategies import STRATEGIES, bollinger, ma200, trendline
from upbit import load_4h

CANDIDATES = ["200 MA", "Bollinger", "Trendline", "5/20 MA", "Ichimoku", "Triple ST", "TTM Squeeze"]


def job(market):
    rows, raw = [], load_4h(market)
    for tf in ("4h", "1d"):
        df = resample(raw, tf)
        cases = []
        for k in CANDIDATES:
            sig = STRATEGIES[k][3](df)
            cases += [(k, "기본", sig, COST), (k, "비용2배", sig, 2 * COST), (k, "1봉지연", sig.shift(1).fillna(0), COST)]
        cases += [("200 MA", f"n={n}", ma200(df, n), COST) for n in (100, 150, 250)]
        cases += [("Bollinger", f"n={n},k={x}", bollinger(df, n, x), COST) for n, x in ((10, 2), (15, 2), (30, 2), (50, 2), (20, 1.5), (20, 2.5))]
        cases += [("Trendline", f"n={n}", trendline(df, n), COST) for n in (7, 10, 20, 28)]
        for win, (s, e) in WINDOWS.items():
            if df.index[0] > pd.Timestamp(s):
                continue
            for k, case, sig, cost in cases:
                eq, tr = simulate(df, sig, pd.Timestamp(s), pd.Timestamp(e), cost, short=False)
                rows.append({"market": market, "tf": tf, "window": win, "strategy": k, "case": case, **metrics(eq, tr)})
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        rows = [r for x in ex.map(job, MARKETS) for r in x]
    pd.DataFrame(rows).round(3).to_csv("stress_upbit.csv", index=False)
