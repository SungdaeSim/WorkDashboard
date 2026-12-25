"""업비트 원화 현물 조건 백테스트: python run_upbit.py → results_upbit.csv"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data import resample
from engine import metrics, simulate
from run import WINDOWS
from strategies import STRATEGIES
from upbit import load_4h

MARKETS = ["KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-ADA", "KRW-DOGE"]
COST = 0.0010  # 편도: 원화마켓 수수료 0.05% + 슬리피지 0.05%


def evaluate(market, raw):
    rows = []
    for tf in ("4h", "1d"):
        df = resample(raw, tf)
        signals = {"Buy&Hold": pd.Series(1.0, df.index)} | {k: v[3](df) for k, v in STRATEGIES.items()}
        for win, (s, e) in WINDOWS.items():
            if df.index[0] > pd.Timestamp(s):
                continue  # 구간 전체 데이터가 없는 코인은 제외
            for name, sig in signals.items():
                if sig is None:
                    continue
                eq, tr = simulate(df, sig, pd.Timestamp(s), pd.Timestamp(e), COST, short=False)
                rows.append({"market": market, "tf": tf, "window": win, "strategy": name, **metrics(eq, tr)})
    return rows


if __name__ == "__main__":
    rows = []
    with ThreadPoolExecutor(3) as ex:  # 3개 동시 × 0.35초 간격 → 초당 10회 한도 이내
        raws = list(ex.map(lambda m: load_4h(m, pause=0.35), MARKETS))
    for m, raw in zip(MARKETS, raws):
        print(m, raw.index[0], raw.index[-1], len(raw), flush=True)
        rows += evaluate(m, raw)
    pd.DataFrame(rows).round(3).to_csv("results_upbit.csv", index=False)
