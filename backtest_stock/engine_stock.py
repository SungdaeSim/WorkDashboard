"""주식용 체결·성과 계산. 코인 engine.py와 체결 규칙은 같고, 매수·매도 비용과 연율화만 다르다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))  # 코인 코드를 그대로 불러 쓴다

SLIP = 0.0005
# (매수, 매도) 비용 = 수수료 + 슬리피지 + (매도 시) 세금·규제 수수료. 출처는 README
COSTS = {
    "미국 ETF": (0.0010 + SLIP, 0.0010 + 0.0000206 + SLIP),
    "미국 개별주": (0.0010 + SLIP, 0.0010 + 0.0000206 + SLIP),
    "한국 ETF": (0.00015 + SLIP, 0.00015 + SLIP),
    "한국 개별주": (0.00015 + SLIP, 0.00015 + 0.0020 + SLIP),
}


def simulate(df, signal, start, end, buy, sell, fill="open", cash_rate=0.0):
    """매수 전용. 신호는 종가에 확정, 다음 거래일 시가에 전액 체결.

    sell은 숫자 또는 날짜별 Series. fill="close"는 신호가 나온 날 종가에 체결됐다고 보는 가상의 경우(갭 효과 측정용).
    cash_rate는 현금일 때 하루 이자율(숫자 또는 Series). 마지막 날에는 종가로 청산한다.
    반환: (종가 기준 자산곡선[시작=1], 거래 표)
    """
    target = (signal.shift(1).fillna(0) > 0).values
    prev = df.close.shift()
    m = (df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))
    d, t, pc = df[m], target[m], prev[m].values
    n = len(d)
    o, c = d.open.values, d.close.values
    px = o if fill == "open" else np.where(np.isnan(pc), o, pc)
    sell_ = sell.reindex(d.index).values if isinstance(sell, pd.Series) else np.full(n, sell)
    grow = 1 + (cash_rate.reindex(d.index).fillna(0).values if isinstance(cash_rate, pd.Series) else np.full(n, cash_rate))
    eq, cash, rows = np.empty(n), 1.0, []
    edges = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    for a, b in zip(edges, np.r_[edges[1:], n]):
        if not t[a]:
            eq[a:b] = cash * np.cumprod(grow[a:b])
            cash = eq[b - 1]
            continue
        closed = b < n
        shares = cash / (px[a] * (1 + buy))
        eq[a:b] = shares * c[a:b]
        out = shares * (px[b] if closed else c[-1]) * (1 - (sell_[b] if closed else sell_[-1]))
        rows.append((d.index[a], d.index[b] if closed else d.index[-1], b - a, out / cash - 1,
                     o[a] / pc[a] - 1, o[b] / pc[b] - 1 if closed else np.nan, closed))
        cash = out
    eq[-1] = cash
    cols = ["entry", "exit", "bars", "ret", "entry_gap", "exit_gap", "closed"]
    return pd.Series(eq, d.index), pd.DataFrame(rows, columns=cols)


def combine(curves):
    """칸별 자산곡선의 단순 평균 = 처음에 똑같이 나누고 재분배하지 않은 장부의 합."""
    return pd.concat(curves, axis=1).sort_index().ffill().fillna(1.0).mean(axis=1)


def curve_metrics(eq):
    """연율화는 365가 아니라 그 자산곡선의 실제 연간 거래일 수(미국 약 252, 한국 약 245)로 한다."""
    v = np.r_[1.0, eq.values]
    r = v[1:] / v[:-1] - 1
    years = ((eq.index[-1] - eq.index[0]).days + 1) / 365.25
    ppy = len(r) / years
    sd = r.std(ddof=1)
    return {
        "return_pct": 100 * (v[-1] - 1), "cagr_pct": 100 * (v[-1] ** (1 / years) - 1),
        "mdd_pct": 100 * (v / np.maximum.accumulate(v) - 1).min(),
        "sharpe": r.mean() / sd * ppy**0.5 if sd > 0 else 0.0, "years": years,
    }


def trade_metrics(trades, years, sleeve_bars):
    """trades = 여러 칸의 거래를 이어 붙인 표, sleeve_bars = 모든 칸의 거래일 수 합."""
    r = trades.ret.values
    loss = -r[r < 0].sum()
    return {
        "trades": len(r), "trades_per_year": len(r) / years, "win_pct": 100 * (r > 0).mean() if len(r) else np.nan,
        "avg_hold_days": trades.bars.mean() if len(r) else np.nan, "exposure_pct": 100 * trades.bars.sum() / sleeve_bars,
        "profit_factor": r[r > 0].sum() / loss if loss > 0 else np.nan,
    }
