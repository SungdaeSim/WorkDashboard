"""python test_stock.py : 미래 정보, 체결, 비용, 배당 보정, 연율화 검증 (네트워크 불필요).

실제 시세 캐시가 있으면(run_stock.py를 한 번 실행한 뒤) 실제 데이터로도 교차 검증한다.
"""
import numpy as np
import pandas as pd

import data_stock
from engine_stock import COSTS, combine, curve_metrics, simulate
from strategies_stock import BASE, VARIANTS, ichimoku_n, signals, triple_n

import engine  # 코인 엔진


def fake(n=1500, seed=0):
    """장 마감 뒤 갭이 있는 가짜 일봉(영업일)."""
    g = np.random.default_rng(seed)
    gap, intra = g.normal(0, 0.007, n), g.normal(0.0003, 0.01, n)
    c = 100 * np.exp(np.cumsum(gap + intra))
    o = c / np.exp(intra)
    hi, lo = np.maximum(o, c) * (1 + g.random(n) * 0.005), np.minimum(o, c) * (1 - g.random(n) * 0.005)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1e6}, pd.bdate_range("2015-01-01", periods=n))


def all_signal_fns():
    fns = {k: (lambda d, k=k: signals(d)[k]) for k in (*BASE, "MA200")}
    return fns | {f"{v} {k}": f for v, d in VARIANTS.items() for k, f in d.items()}


def slow(df, sig, start, end, buy, sell):
    """교차 검증용 다른 계산식: 날마다 현금과 주식 수를 갱신하는 장부."""
    cash, shares, out, prev = 1.0, 0.0, [], None
    for day, o, c, s in zip(df.index, df.open, df.close, sig):
        if start <= day < end:
            want = prev is not None and prev > 0
            if want and not shares:
                shares, cash = cash / (o * (1 + buy)), 0.0
            elif shares and not want:
                cash, shares = shares * o * (1 - sell), 0.0
            out.append(cash + shares * c)
        prev = s
    out[-1] = cash + shares * c * (1 - sell)
    return np.array(out)


def test_no_lookahead_signals():
    """뒤쪽 데이터를 잘라내도, 엉뚱한 값으로 바꿔도 과거 신호는 그대로여야 한다."""
    df = fake()
    for name, fn in all_signal_fns().items():
        full = fn(df)
        assert (full > 0).any() and (full <= 0).any(), name
        for cut in range(300, 1500, 83):
            assert np.array_equal(fn(df.iloc[:cut]).values, full.values[:cut]), (name, cut)
            bent = df.copy()
            bent.iloc[cut:] *= 3
            assert np.array_equal(fn(bent).values[:cut], full.values[:cut]), (name, cut)


def test_no_lookahead_engine():
    """D일 이후 가격을 바꿔도 D일까지의 자산은 같고, D일 종가 신호는 D+1 시가에야 체결된다."""
    df = fake()
    s, e = df.index[300], df.index[-1] + pd.Timedelta("1D")
    for name, fn in all_signal_fns().items():
        base, _ = simulate(df, fn(df), s, e, 0.001, 0.003)
        for cut in range(400, 1450, 131):
            bent = df.copy()
            bent.iloc[cut:, :4] *= np.random.default_rng(cut).uniform(0.5, 2, len(df) - cut)[:, None]
            eq, _ = simulate(bent, fn(bent), s, e, 0.001, 0.003)
            assert np.allclose(eq[:df.index[cut - 1]], base[:df.index[cut - 1]], rtol=1e-12), (name, cut)
    one = pd.Series(0.0, df.index)
    one.iloc[500] = 1
    _, tr = simulate(df, one, s, e, 0, 0)
    assert tr.entry[0] == df.index[501] and tr.exit[0] == df.index[502]
    assert np.isclose(tr.ret[0], df.open.iloc[502] / df.open.iloc[501] - 1)


def test_adjustment_no_lookahead():
    """나중에 나온 배당이 과거의 보정 가격과 신호를 바꾸지 않는다."""
    df = fake()
    divs = [(df.index[i], 1.0) for i in range(100, 1500, 130)]
    full = data_stock.clean(df, divs)
    for name, fn in all_signal_fns().items():
        want = fn(full).values
        for cut in (431, 702, 1203):
            assert np.array_equal(fn(data_stock.clean(df.iloc[:cut], divs)).values, want[:cut]), (name, cut)


def test_dividend_total_return():
    """보정 가격으로 보유 = 배당을 받아 배당락 전일 종가 기준으로 재투자. 네 가격의 비율은 변하지 않는다."""
    df = fake(400)
    divs = [(df.index[i], 1.5) for i in (60, 120, 300)]
    adj = data_stock.clean(df, divs)
    shares = 1.0
    for d, a in divs:
        shares /= 1 - a / df.close.shift()[d]
    assert np.isclose(adj.close.iloc[-1] / adj.close.iloc[0], shares * df.close.iloc[-1] / df.close.iloc[0])
    assert np.allclose(adj.open / adj.close, df.open / df.close) and np.allclose(adj.high / adj.low, df.high / df.low)


def test_clean_drops_bad_bars():
    df = fake(50)
    df.iloc[10, :4] = np.nan
    df.iloc[20, 4] = 0
    out = data_stock.clean(df, [(df.index[10], 1.0)])  # 결측일의 배당은 다음 유효 봉에 반영
    assert len(out) == 48 and out.index[-1] == df.index[-1]
    assert np.isclose(out.close.iloc[10] / df.close.iloc[11], 1 / (1 - 1 / df.close.iloc[9]))


def test_unfinished_bar():
    """장중에 받은 마지막 봉은 버리고, 장이 끝난 뒤에는 남긴다."""
    ts = [int(pd.Timestamp(x).timestamp()) for x in ("2026-12-22 14:30", "2026-12-23 14:30")]
    end = int(pd.Timestamp("2026-12-23 21:00").timestamp())
    res = {"meta": {"gmtoffset": -18000, "currentTradingPeriod": {"regular": {"end": end}}}, "timestamp": ts,
           "indicators": {"quote": [dict.fromkeys(["open", "high", "low", "close", "volume"], [1.0, 2.0])]}}
    assert len(data_stock.parse(res, pd.Timestamp("2026-12-23 18:00"))[0]) == 1
    assert len(data_stock.parse(res, pd.Timestamp("2026-12-23 21:01"))[0]) == 2


def test_costs():
    """매수·매도 비용이 따로 적용되고, 같게 두면 코인 엔진과 일치한다."""
    df = fake(10)
    for c in ("open", "high", "low", "close"):
        df[c] = 100.0
    sig = pd.Series([1.0] * 5 + [0.0] * 5, df.index)
    end = df.index[-1] + pd.Timedelta("1D")
    eq, _ = simulate(df, sig, df.index[0], end, 0.001, 0.003)
    assert np.isclose(eq.iloc[-1], 0.997 / 1.001)
    buy, sell = COSTS["한국 개별주"]
    assert np.isclose(sell - buy, 0.002) and COSTS["한국 ETF"][0] == COSTS["한국 ETF"][1]
    df = fake(seed=3)
    s, end = df.index[250], df.index[-1] + pd.Timedelta("1D")
    for k, sig in signals(df).items():
        a, tr = simulate(df, sig, s, end, 0.0015, 0.0015)
        b, tr2 = engine.simulate(df, sig, s, end, 0.0015, short=False)
        assert np.allclose(a, b) and np.allclose(tr.ret, tr2), k


def test_close_fill_isolates_gap():
    """갭이 없으면 종가 체결 가정과 시가 체결의 결과가 같다."""
    df = fake()
    df["open"] = df.close.shift().fillna(100)
    for k, sig in signals(df).items():
        a, b = (simulate(df, sig, df.index[250], df.index[-1], 0.001, 0.002, fill=f)[0] for f in ("open", "close"))
        assert np.allclose(a, b), k


def test_annualization():
    """252일 데이터의 샤프가 이론값과 맞는지, 코인 엔진(달력일 365)과 얼마나 다른지."""
    r = np.random.default_rng(1).normal(0.0004, 0.01, 252 * 60)
    eq = pd.Series(np.cumprod(1 + r), pd.bdate_range("1960-01-01", periods=len(r)))
    m = curve_metrics(eq)
    ppy = len(r) / m["years"]
    assert np.isclose(m["sharpe"], r.mean() / r.std(ddof=1) * ppy**0.5) and abs(ppy - 260.9) < 0.5
    coin = engine.metrics(eq, np.array([]))["sharpe"]
    assert abs(coin / m["sharpe"] - 1) < 0.01  # 달력일로 늘리면 0% 날이 끼어 √365와 상쇄된다


def test_params_match_original():
    df = fake()
    assert ichimoku_n(df).equals(BASE["Ichimoku"](df))
    assert triple_n(df, [(10, 1), (11, 2), (12, 3)]).equals(BASE["Triple ST"](df))


def test_combine():
    i = pd.bdate_range("2024-01-01", periods=3)
    eq = combine([pd.Series([1.0, 2, 4], i), pd.Series([1.0, 0.5], i[[0, 2]])])
    assert np.allclose(eq, [1, 1.5, 2.25])  # 재분배 없음, 쉬는 날은 직전 평가액


def test_real_data_cross_check():
    """실제 시세 전 종목×전략을 다른 계산식과 비교하고, 보정·신호의 미래 정보 여부도 확인한다."""
    from universe import GROUP

    if not all((data_stock.CACHE / f"{t}_{data_stock.LAST_DAY}.json").exists() for t in GROUP):
        print("  (시세 캐시가 없어 건너뜀)")
        return
    s, e = pd.Timestamp("2010-01-01"), pd.Timestamp("2027-01-01")
    for t, g in GROUP.items():
        raw, divs = data_stock.parse(data_stock.fetch(t))
        df = data_stock.clean(raw, divs, t)
        assert df.index.is_monotonic_increasing and (df[data_stock.PX] > 0).all().all() and (df.index.dayofweek < 5).all()
        early = raw[: "2022-06-30"]
        part = data_stock.clean(early, divs, t)
        for k, sig in signals(df).items():
            assert np.array_equal(signals(part)[k].values, sig.values[: len(part)]), (t, k)
            eq, _ = simulate(df, sig, s, e, *COSTS[g])
            assert np.allclose(eq.values, slow(df, sig, s, e, *COSTS[g]), rtol=1e-9), (t, k)


if __name__ == "__main__":
    import time

    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t0 = time.time()
            f()
            print("ok", k, f"{time.time() - t0:.1f}s")
