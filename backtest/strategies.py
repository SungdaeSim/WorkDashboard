"""15개 전략. 각 함수는 봉 마감 시점의 목표 포지션(+1 롱 / 0 현금 / -1 숏)을 돌려준다.

i번째 값은 i번째 봉 종가까지의 정보만 사용한다. 체결은 engine이 다음 봉 시가로 처리한다.
"""
import numpy as np
import pandas as pd

# ---------- 지표 ----------


def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s, n):
    d = s.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 * up / (up + dn).replace(0, np.nan)


def atr(df, n):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def cross_up(a, b):
    return (a > b) & (a.shift() <= b.shift())


def pivots(s, left, right, high):
    """확정된 피벗 값. right개 봉이 지난 뒤(확정 시점)에만 값이 나타난다."""
    w = s.rolling(left + right + 1)
    ext = w.max() if high else w.min()
    cand = s.shift(right)
    return cand.where(cand == ext)


def hold(index, long_in, short_in, long_out=None, short_out=None):
    """진입·청산 이벤트를 포지션 상태로 바꾼다. 청산 조건이 없으면 반대 신호까지 보유."""
    f = np.zeros(len(index), bool)
    li, si, lo, so = (f if x is None else np.asarray(x, bool) for x in (long_in, short_in, long_out, short_out))
    out, p = np.zeros(len(index)), 0
    for i in range(len(index)):
        if (p == 1 and lo[i]) or (p == -1 and so[i]):
            p = 0
        if li[i]:
            p = 1
        elif si[i]:
            p = -1
        out[i] = p
    return pd.Series(out, index)


def side(up, down):
    return up.astype(float) - down.astype(float)


# ---------- 전략 ----------


def ma200(df, n=200):
    m = sma(df.close, n)
    return side(df.close > m, df.close < m)


def bollinger(df, n=20, k=2.0):
    c, m, sd = df.close, sma(df.close, n), df.close.rolling(n).std(ddof=0)
    return hold(df.index, c > m + k * sd, c < m - k * sd, c < m, c > m)


def trendline(df, n=14):
    """최근 확정 피벗에서 ATR/n 기울기로 뻗은 추세선을 종가가 돌파하면 진입, 반대 돌파 시 반전."""
    ph, pl = pivots(df.high, n, n, True).values, pivots(df.low, n, n, False).values
    slope, c = (atr(df, n) / n).values, df.close.values
    out, p = np.zeros(len(c)), 0
    up = dn = np.nan
    su = sd = 0.0
    for i in range(len(c)):
        if ph[i] == ph[i]:
            su = slope[i]
            up = ph[i] - su * n  # 피벗은 n봉 전 → 현재 위치의 선 값
        else:
            up -= su
        if pl[i] == pl[i]:
            sd = slope[i]
            dn = pl[i] + sd * n
        else:
            dn += sd
        if c[i] > up:
            p, up = 1, np.nan  # 한 번 돌파된 선은 폐기
        elif c[i] < dn:
            p, dn = -1, np.nan
        out[i] = p
    return pd.Series(out, df.index)


def obv(df, n=20):
    o = (np.sign(df.close.diff()).fillna(0) * df.volume).cumsum()
    m = sma(o, n)
    return side(o > m, o < m)


def psar(df, step=0.02, cap=0.2):
    h, l = df.high.values, df.low.values
    out = np.zeros(len(h))
    p, af, ep, sar = 1, step, h[0], l[0]
    for i in range(1, len(h)):
        sar += af * (ep - sar)
        if p == 1:
            sar = min(sar, l[i - 1], l[max(i - 2, 0)])
            if l[i] < sar:
                p, sar, ep, af = -1, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, cap)
        else:
            sar = max(sar, h[i - 1], h[max(i - 2, 0)])
            if h[i] > sar:
                p, sar, ep, af = 1, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, cap)
        out[i] = p
    return pd.Series(out, df.index)


def ma5_20(df):
    a, b = sma(df.close, 5), sma(df.close, 20)
    return side(a > b, a < b)


def ttm(df, n=20):
    """스퀴즈 해제 시 모멘텀 방향으로 진입, 모멘텀 부호가 바뀌면 청산."""
    c, m = df.close, sma(df.close, n)
    sd, rng = c.rolling(n).std(ddof=0), atr(df, n)
    on = 2 * sd < 1.5 * rng
    fired = on.shift(fill_value=False) & ~on & sd.notna()
    mid = ((df.high.rolling(n).max() + df.low.rolling(n).min()) / 2 + m) / 2
    y = c - mid
    # 선형회귀 끝점 = 가중합
    x = np.arange(n)
    w = 1 / n + (n - 1 - x.mean()) * (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    mom = sum(y.shift(n - 1 - j) * w[j] for j in range(n))
    return hold(df.index, fired & (mom > 0), fired & (mom < 0), mom < 0, mom > 0)


def td_seq(df):
    """TD 셋업 9 완성 시 역방향 진입, 반대 셋업까지 보유."""
    c, c4 = df.close, df.close.shift(4)

    def nine(cond):
        return cond.astype(int).groupby((~cond).cumsum()).cumsum() == 9

    return hold(df.index, nine(c < c4), nine(c > c4))


def connors(df):
    c, d = df.close, np.sign(df.close.diff()).fillna(0)
    run = d.groupby((d != d.shift()).cumsum()).cumsum()
    r1 = c.pct_change()
    pr = (r1.rolling(101).rank(method="min") - 1)  # 직전 100개 중 현재보다 작은 개수 = %
    crsi = (rsi(c, 3) + rsi(run, 2) + pr) / 3
    return hold(df.index, crsi < 10, crsi > 90, crsi > 50, crsi < 50)


def rsi_div(df, n=14, k=5):
    """직전 피벗 대비 가격은 저점 갱신·RSI는 저점 상승이면 롱(반대는 숏), 반대 신호까지 보유."""
    r = rsi(df.close, n).shift(k).values
    ph, pl = pivots(df.high, k, k, True).values, pivots(df.low, k, k, False).values
    li, si = np.zeros(len(df), bool), np.zeros(len(df), bool)
    last_h = last_l = None
    for i in range(len(df)):
        if pl[i] == pl[i]:
            li[i] = last_l is not None and pl[i] < last_l[0] and r[i] > last_l[1]
            last_l = (pl[i], r[i])
        if ph[i] == ph[i]:
            si[i] = last_h is not None and ph[i] > last_h[0] and r[i] < last_h[1]
            last_h = (ph[i], r[i])
    return hold(df.index, li, si)


def ichimoku(df):
    def mid(n):
        return (df.high.rolling(n).max() + df.low.rolling(n).min()) / 2

    t, k = mid(9), mid(26)
    a, b = ((t + k) / 2).shift(25), mid(52).shift(25)
    top, bot = np.maximum(a, b), np.minimum(a, b)
    return side((df.close > top) & (t > k), (df.close < bot) & (t < k))


def stoch_rsi(df):
    r = rsi(df.close, 14)
    lo, hi = r.rolling(14).min(), r.rolling(14).max()
    k = sma(100 * (r - lo) / (hi - lo).replace(0, np.nan), 3)
    d = sma(k, 3)
    return hold(df.index, cross_up(k, d) & (d < 20), cross_up(d, k) & (d > 80))


def supertrend(df, n, mult):
    mid, a, c = ((df.high + df.low) / 2).values, atr(df, n).values * mult, df.close.values
    out, p, up, dn = np.zeros(len(c)), 0, np.nan, np.nan
    for i in range(len(c)):
        if a[i] != a[i]:
            continue
        lo, hi = mid[i] - a[i], mid[i] + a[i]
        nlo = max(lo, dn) if dn == dn and c[i - 1] > dn else lo
        nhi = min(hi, up) if up == up and c[i - 1] < up else hi
        if up == up and c[i] > up:
            p = 1
        elif dn == dn and c[i] < dn:
            p = -1
        dn, up = nlo, nhi
        out[i] = p
    return pd.Series(out, df.index)


def triple_st(df):
    s = supertrend(df, 10, 1) + supertrend(df, 11, 2) + supertrend(df, 12, 3)
    return side(s == 3, s == -3)


def macd_ema(df):
    c = df.close
    m = ema(c, 12) - ema(c, 26)
    sig, trend = ema(m, 9), ema(c, 200)
    up, dn = cross_up(m, sig), cross_up(sig, m)
    return hold(df.index, up & (m < 0) & (c > trend), dn & (m > 0) & (c < trend), dn, up)


def orb(df):
    """UTC 0시부터 1시간(4시간봉은 첫 봉)의 고저를 돌파하면 진입, 당일 마지막 봉에 청산. 일봉은 불가."""
    step = df.index.to_series().diff().median()
    if step >= pd.Timedelta("1D"):
        return None
    day = df.index.normalize()
    n = max(int(pd.Timedelta("1h") / step), 1)
    pos = pd.Series(np.arange(len(df)), df.index).groupby(day).cumcount()
    first = pos < n
    hi = df.high.where(first).groupby(day).transform("max")
    lo = df.low.where(first).groupby(day).transform("min")
    # 달력 기준(미래 정보 아님): 다음 봉이 새 날이면 청산
    last = pd.Series(df.index + step >= day + pd.Timedelta("1D"), df.index)
    ok = ~first & ~last
    return hold(df.index, ok & (df.close > hi), ok & (df.close < lo), last, last)


# 이름: (한국어, 원표 등급, 원표 수익률 %, 함수)
STRATEGIES = {
    "200 MA": ("200 이동평균선", "S", 541, ma200),
    "Bollinger": ("볼린저 밴드 돌파", "S", 461, bollinger),
    "Trendline": ("추세선 돌파", "A", 190, trendline),
    "OBV": ("OBV", "A", 161, obv),
    "PSAR": ("파라볼릭 SAR", "B", 53, psar),
    "5/20 MA": ("5/20 이평 교차", "B", 32, ma5_20),
    "TTM Squeeze": ("TTM 스퀴즈", "B", 26, ttm),
    "TD Seq": ("TD 시퀀셜", "C", -6, td_seq),
    "Connors RSI": ("코너스 RSI", "D", -28, connors),
    "RSI Div": ("RSI 다이버전스", "F", -55, rsi_div),
    "Ichimoku": ("일목균형표", "F", -75, ichimoku),
    "Stoch RSI": ("스토캐스틱 RSI", "F", -90, stoch_rsi),
    "Triple ST": ("트리플 슈퍼트렌드", "F", -96, triple_st),
    "MACD+200EMA": ("MACD+200EMA", "F", -100, macd_ema),
    "ORB": ("오프닝 레인지 돌파", "F", -100, orb),
}
