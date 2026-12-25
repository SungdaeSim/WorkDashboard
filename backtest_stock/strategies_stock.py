"""코인 strategies.py의 세 전략을 그대로 쓰고, ±25% 시험용으로 설정값만 바꿀 수 있게 한다."""
import engine_stock  # noqa: F401  (코인 폴더 경로 등록)
import numpy as np
from strategies import STRATEGIES, bollinger, ma200, side, supertrend

BASE = {k: STRATEGIES[k][3] for k in ("Bollinger", "Ichimoku", "Triple ST")}
KO = {"Bollinger": "볼린저 돌파", "Ichimoku": "일목균형표", "Triple ST": "트리플 슈퍼트렌드",
      "Split3": "3전략 분할", "MA200": "200일선", "Hold": "그냥 보유"}


def ichimoku_n(df, a=9, b=26, c=52):
    def mid(n):
        return (df.high.rolling(n).max() + df.low.rolling(n).min()) / 2

    t, k = mid(a), mid(b)
    s1, s2 = ((t + k) / 2).shift(b - 1), mid(c).shift(b - 1)
    top, bot = np.maximum(s1, s2), np.minimum(s1, s2)
    return side((df.close > top) & (t > k), (df.close < bot) & (t < k))


def triple_n(df, sets):
    s = sum(supertrend(df, n, m) for n, m in sets)
    return side(s == 3, s == -3)


VARIANTS = {
    "설정 -25%": {"Bollinger": lambda d: bollinger(d, 15, 1.5), "Ichimoku": lambda d: ichimoku_n(d, 7, 20, 39),
                "Triple ST": lambda d: triple_n(d, [(8, 0.75), (8, 1.5), (9, 2.25)])},
    "설정 +25%": {"Bollinger": lambda d: bollinger(d, 25, 2.5), "Ichimoku": lambda d: ichimoku_n(d, 11, 32, 65),
                "Triple ST": lambda d: triple_n(d, [(12, 1.25), (14, 2.5), (15, 3.75)])},
}


def signals(df):
    s = {k: f(df) for k, f in BASE.items()}
    s["MA200"] = ma200(df)
    s["Hold"] = df.close * 0 + 1.0
    return s
