"""python test_backtest.py : 미래참조·비용·체결 검증 (네트워크 불필요)"""
import numpy as np
import pandas as pd

from engine import metrics, simulate
from strategies import STRATEGIES


def fake(n=3000, seed=0):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0, 0.01, n)))
    o = np.r_[100, c[:-1]]
    hi = np.maximum(o, c) * (1 + g.random(n) * 0.005)
    lo = np.minimum(o, c) * (1 - g.random(n) * 0.005)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": g.random(n) * 1000},
                        pd.date_range("2024-01-01", periods=n, freq="1h"))


def test_no_lookahead():
    """뒤쪽 데이터를 잘라내도 과거 신호가 하나도 바뀌지 않아야 한다."""
    df = fake()
    for name, (*_, fn) in STRATEGIES.items():
        full = fn(df)
        assert set(np.unique(full)) >= {-1, 1}, name
        for cut in range(1500, 3000, 97):
            part = fn(df.iloc[:cut])
            assert (part.values == full.values[:cut]).all(), (name, cut)


def flat(prices):
    p = np.array(prices, float)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1.0},
                        pd.date_range("2024-01-01", periods=len(p), freq="1D"))


def run(prices, sig, **k):
    df = flat(prices)
    return simulate(df, pd.Series(sig, df.index, dtype=float), df.index[0], df.index[-1] + pd.Timedelta("1D"), **k)


def test_fills():
    eq, tr = run([100, 110, 121, 50], [1, 1, 0, 0], cost=0)  # 110 매수 → 50 매도
    assert np.isclose(eq.iloc[-1], 50 / 110) and len(tr) == 1
    eq, _ = run([100, 100, 100, 100], [1, 1, 0, 0], cost=0.001)
    assert np.isclose(eq.iloc[-1], (1 - 0.001) / (1 + 0.001))
    eq, _ = run([100, 100, 80, 80], [-1, -1, 0, 0], cost=0)
    assert np.isclose(eq.iloc[-1], 1.2)
    eq, _ = run([100, 100, 250, 90], [-1, -1, -1, -1], cost=0)  # 숏 청산 후 부활 금지
    assert eq.iloc[-1] == 0
    eq, tr = run([100, 100, 80, 80], [-1, -1, 0, 0], cost=0, short=False)
    assert eq.iloc[-1] == 1 and len(tr) == 0


def test_mdd():
    eq, tr = run([100, 100, 200, 100], [1, 1, 1, 1], cost=0)
    assert np.isclose(metrics(eq, tr)["mdd_pct"], -50)


def test_upbit_paging():
    """200개씩 최신순·to 미포함으로 주는 업비트 응답을 빠짐·중복 없이 이어 붙이는지."""
    from upbit import KEYS, load_4h

    idx = pd.date_range("2024-01-01", periods=950, freq="4h")

    def get(url):
        to = pd.Timestamp(url.split("to=")[1]).tz_localize(None)
        return [{"candle_date_time_utc": t.isoformat(), **dict.fromkeys(KEYS, float(idx.get_loc(t)))}
                for t in idx[idx < to][-200:][::-1]]

    end = str(idx[-1] + pd.Timedelta("4h"))
    df = load_4h("X", "2023-01-01", end, get=get, pause=0, cache=False)
    assert df.index.equals(idx) and (df.close.values == np.arange(950)).all()
    df = load_4h("X", "2024-02-01", end, get=get, pause=0, cache=False)
    assert df.index[0] == pd.Timestamp("2024-02-01")


def test_bot_matches_backtest():
    """봇을 하루씩 재생한 자산이 백테스트 엔진과 같고, 같은 날 재실행은 무시되는지."""
    import tempfile
    from pathlib import Path

    import bot
    from upbit import KEYS

    df = fake(700).set_axis(pd.date_range("2024-01-01", periods=700, freq="1D"))
    df["open"] = df.close.shift().fillna(100) * 1.001  # 시가와 전일 종가를 구분
    s, e = df.index[400], df.index[-1] + pd.Timedelta("1D")
    now = [None]

    def get(url):
        if "orderbook" in url:
            px = df.open[now[0].normalize()]
            unit = [{"ask_price": px, "bid_price": px, "ask_size": 1e9, "bid_size": 1e9}]
            return [{"market": m, "orderbook_units": unit} for m in bot.MARKETS]
        to = pd.Timestamp(url.split("to=")[1]).tz_localize(None)
        page = df[df.index < to].iloc[-200:][::-1]
        return [{"candle_date_time_utc": t.isoformat(), **dict(zip(KEYS, r))} for t, r in zip(page.index, page.values)]

    out, bot.print = [], lambda *a: None
    with tempfile.TemporaryDirectory() as d:
        bot.HOME = Path(d)
        for t in df[s:].index:
            now[0] = t + pd.Timedelta("2min")
            assert bot.run(now[0], get) and not bot.run(now[0], get)
            out.append(bot.equity(bot.load(), dict.fromkeys(bot.MARKETS, df.close[t])) / bot.CAPITAL)
    # 봇은 매수 비용을 현금에서, 매도 비용을 체결액에서 뗀다 = 엔진과 같은 식
    want = pd.concat([simulate(df, STRATEGIES[k][3](df), s, e, bot.FEE, False)[0] for k in bot.SLEEVES], axis=1).mean(axis=1)
    assert np.allclose(out[:-1], want[:-1], rtol=1e-9)  # 마지막 날은 엔진만 강제 청산


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
