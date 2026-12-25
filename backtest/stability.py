"""BTC+ETH 50:50 안정성 비교: python stability.py → stability.csv

자금을 코인×전략 칸(sleeve)으로 균등 분할해 따로 굴린다. 순위 기준은 수익률이 아니라
전체 MDD, 최악의 12개월, 세 구간 중 최저 샤프, 그리고 Binance 시세에서 봉 시작 시각을
봉 길이의 1/4씩(4시간봉 1시간, 일봉 6시간) 옮긴 4가지 경우의 최저 샤프와 최악 MDD다. 다섯 순위의 평균이 낮을수록 안정적이다.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

import numpy as np
import pandas as pd

from data import load_15m, resample
from engine import metrics, simulate
from run import WINDOWS
from run_upbit import COST
from strategies import STRATEGIES
from upbit import load_4h

NAMES = ["200 MA", "Bollinger", "Trendline", "5/20 MA", "Ichimoku", "Triple ST", "TTM Squeeze"]
START, END = pd.Timestamp("2019-11-01"), pd.Timestamp("2026-11-01")
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
SPANS = {"full": (START, END)} | {k: tuple(map(pd.Timestamp, v)) for k, v in WINDOWS.items()}


def sleeves(args):
    """한 데이터셋의 모든 (전략, 기간) 일별 자산곡선과 거래 수."""
    coin, src, tf = args
    if src == "upbit":
        df = resample(load_4h(f"KRW-{coin}"), tf)
    else:
        hours = {"4h": 4, "1d": 24}[tf]
        df = load_15m(f"{coin}USDT").resample(f"{hours}h", offset=f"{src * hours // 4}h").agg(AGG).dropna()
    out = {}
    sigs = {"Buy&Hold": pd.Series(1.0, df.index)} | {k: STRATEGIES[k][3](df) for k in NAMES}
    for name, sig in sigs.items():
        for span, (s, e) in SPANS.items():
            eq, tr = simulate(df, sig, s, e, COST, short=False)
            out[coin, src, tf, name, span] = eq, len(tr)
    return out


def stats(eq):
    m = metrics(eq, np.array([]))
    d = eq.resample("1D").last().ffill()
    m["worst_12m"] = 100 * (d / d.shift(365) - 1).min()
    return m


if __name__ == "__main__":
    curves = {}
    with ProcessPoolExecutor() as ex:
        for part in ex.map(sleeves, product(["BTC", "ETH"], ["upbit", 0, 1, 2, 3], ["4h", "1d"])):
            curves |= part
    combos = [("Buy&Hold",)] + [c for n in (1, 2, 3) for c in combinations(NAMES, n)] + [tuple(NAMES)]
    rows = []
    for tf, combo in product(["4h", "1d"], combos):
        def port(src, span):
            parts = [curves[c, src, tf, s, span] for c in ("BTC", "ETH") for s in combo]
            return pd.concat([p[0] for p in parts], axis=1).ffill().fillna(1.0).mean(axis=1), sum(p[1] for p in parts)

        eq, n = port("upbit", "full")
        full = stats(eq)
        row = {"tf": tf, "strategy": " + ".join(combo) if len(combo) < 7 else "전체 7개", "n": len(combo),
               "cagr": 100 * ((1 + full["return_pct"] / 100) ** (1 / 7) - 1), "mdd": full["mdd_pct"],
               "sharpe": full["sharpe"], "worst_12m": full["worst_12m"], "trades_per_year": n / 7}
        for w in WINDOWS:
            m = stats(port("upbit", w)[0])
            row |= {f"ret_{w}": m["return_pct"], f"mdd_{w}": m["mdd_pct"], f"sh_{w}": m["sharpe"]}
        b = [stats(port(o, "full")[0]) for o in range(4)]
        row |= {"bin_min_sharpe": min(x["sharpe"] for x in b), "bin_worst_mdd": min(x["mdd_pct"] for x in b)}
        row["min_sharpe"] = min(row[f"sh_{w}"] for w in WINDOWS)
        rows.append(row)
    df = pd.DataFrame(rows)
    keys = ["mdd", "worst_12m", "min_sharpe", "bin_min_sharpe", "bin_worst_mdd"]
    df["rank_score"] = df[keys].rank(ascending=False).mean(axis=1)
    df.sort_values("rank_score").round(3).to_csv("stability.csv", index=False)
