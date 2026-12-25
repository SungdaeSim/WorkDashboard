"""Yahoo 차트 API 일봉 → 분할·배당을 시가·고가·저가·종가에 똑같이 반영한 가격. 점검 결과는 data_quality.csv."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from universe import GROUP, NAME

CACHE = Path(__file__).parent / "data"
PX = ["open", "high", "low", "close"]
FIRST = "2008-01-01"  # 2010년 시작 전에 지표를 준비할 여유
LAST_DAY = "2026-12-24"  # 마지막 완성 봉. 결과를 재현할 수 있도록 고정

# 인적분할: Yahoo는 두 건을 주식 수 비율로만 보정해 가격이 실제와 어긋난다.
# (거래정지 전 종가, 재상장 시초가, [(1주당 받은 주식 수, 시초가), ...])  첫 항목이 존속회사
# 떨어져 나온 회사 주식을 재상장 시초가에 팔아 존속회사를 샀다고 보고 이전 가격을 보정한다.
SPINOFFS = {
    # SK텔레콤 5:1 액면분할 + SK스퀘어 분할
    "017670.KS": ("2021-11-29", 309500, [(5 * 0.6073625, 53400), (5 * 0.3926375, 82000)]),
    # 현대중공업 → 로보틱스, 일렉트릭, 건설기계
    "009540.KS": ("2017-05-10", 165000, [(0.7455977, 157000), (0.158, 411500), (0.049, 306000), (0.047, 251000)]),
}


def fetch(ticker):
    """원본 JSON을 받아 캐시한다. 시세 요청 외의 정보는 보내지 않는다."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{ticker}_{LAST_DAY}.json"
    if not path.exists():
        p1, p2 = (int(pd.Timestamp(x).timestamp()) for x in (FIRST, pd.Timestamp(LAST_DAY) + pd.Timedelta("2D")))
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
               f"?period1={p1}&period2={p2}&interval=1d&events=div%7Csplit")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                    raw = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        path.write_bytes(raw)
    return json.loads(path.read_text())["chart"]["result"][0]


def parse(res, now=None):
    """현지 날짜 기준 원본 표와 (배당일, 금액) 목록. 장이 끝나지 않은 마지막 봉은 버린다."""
    meta, q = res["meta"], res["indicators"]["quote"][0]
    off = pd.Timedelta(seconds=meta["gmtoffset"])

    def day(ts):
        return (pd.to_datetime(ts, unit="s") + off).normalize()

    df = pd.DataFrame({k: q[k] for k in PX + ["volume"]}, day(res["timestamp"])).astype(float)
    df["yahoo_adj"] = np.array(res["indicators"].get("adjclose", [{"adjclose": q["close"]}])[0]["adjclose"], float)
    now = pd.Timestamp.now("UTC").tz_localize(None) if now is None else now
    close = meta.get("currentTradingPeriod", {}).get("regular", {}).get("end")
    if close and day(close) == df.index[-1] and now < pd.to_datetime(close, unit="s"):
        df = df.iloc[:-1]
    df = df[(df.index <= LAST_DAY) & ~df.index.duplicated(keep="last")]
    divs = sorted((day(int(k)), v["amount"]) for k, v in res.get("events", {}).get("dividends", {}).items())
    return df, divs


def clean(raw, divs, ticker=None):
    """체결할 수 없는 봉(결측, 거래량 0)을 빼고 배당·인적분할 계수를 네 가격에 똑같이 곱한다."""
    df = raw[raw[PX].notna().all(axis=1) & (raw.volume > 0)].copy()
    df["high"], df["low"] = df[PX].max(axis=1), df[PX].min(axis=1)
    step = np.ones(len(df))  # i번째 봉의 권리락 배수: 이후 가격을 이 값으로 나눈다
    for d, amt in divs:
        i = df.index.searchsorted(d)  # 배당락일이 결측이면 다음 유효 봉
        if 0 < i < len(df):
            step[i] *= 1 - amt / df.close.iloc[i - 1]
    if ticker in SPINOFFS:
        d, before, parts = SPINOFFS[ticker]
        i = df.index.get_loc(pd.Timestamp(d))
        total = sum(n * p for n, p in parts) / before  # 정지 전 대비 재상장 시초가 기준 실제 가치
        step[i] *= df.open.iloc[i] / df.close.iloc[i - 1] / total
    # 첫날을 기준으로 앞에서부터 누적하므로, 나중에 나온 배당이 과거 가격을 바꾸지 않는다(수익률은 통상의 수정주가와 같다)
    f = 1 / np.cumprod(step)
    for c in PX:
        df[c] *= f
    return df


def load(ticker):
    return clean(*parse(fetch(ticker)), ticker)[PX + ["volume"]]


def load_fx():
    """원/달러 종가. 일별 평가액 환산에만 쓴다."""
    return parse(fetch("KRW=X"))[0].close.dropna()


def quality(ticker):
    raw, divs = parse(fetch(ticker))
    df = clean(raw, divs, ticker)
    r10, d10 = raw["2010":], df["2010":]
    v = r10[r10[PX].notna().all(axis=1)]
    gap, ret = d10.open / d10.close.shift() - 1, d10.close.pct_change()
    adj = raw.yahoo_adj.reindex(df.index)
    diff = (ret - adj["2010":].pct_change()).abs()
    years = (d10.index[-1] - d10.index[0]).days / 365.25
    return {
        "ticker": ticker, "name": NAME[ticker], "group": GROUP[ticker], "first": d10.index[0].date(), "last": d10.index[-1].date(),
        "bars": len(d10), "bars_per_year": len(d10) / years, "dropped_nan": int(r10[PX].isna().any(axis=1).sum()),
        "dropped_zero_volume": int((v.volume == 0).sum()),
        "longest_break_days": int(d10.index.to_series().diff().dt.days.max()),
        "high_low_fixed": int(((v.high < v[PX].max(axis=1) - 1e-6 * v.close) | (v.low > v[PX].min(axis=1) + 1e-6 * v.close)).sum()),
        "open_eq_prev_close_pct": 100 * (gap.abs() < 1e-9).mean(),
        "max_up_pct": 100 * ret.max(), "max_up_day": ret.idxmax().date(), "max_down_pct": 100 * ret.min(), "max_down_day": ret.idxmin().date(),
        "moves_over_15pct": int((ret.abs() > 0.15).sum()), "dividends": sum(d >= d10.index[0] for d, _ in divs),
        "div_yield_pct_per_year": 100 * sum(a / raw.close.asof(d - pd.Timedelta("1D")) for d, a in divs if d >= d10.index[0]) / years,
        "days_differ_from_yahoo_adj": int((diff > 1e-3).sum()),
    }


if __name__ == "__main__":
    pd.DataFrame([quality(t) for t in NAME]).round(3).to_csv(Path(__file__).parent / "data_quality.csv", index=False)
