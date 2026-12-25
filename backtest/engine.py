"""체결·수수료·성과 계산. 신호는 봉 마감에 확정, 체결은 다음 봉 시가. 레버리지 1배, 전액 복리."""
import numpy as np
import pandas as pd


def simulate(df, signal, start, end, cost=0.0015, short=True):
    """cost = 편도 비용(수수료+슬리피지). 반환: (봉 종가 기준 자산곡선[시작=1], 거래별 수익률)"""
    target = signal.shift(1).fillna(0)  # 직전 봉 신호를 이번 봉 시가에 체결
    if not short:
        target = target.clip(lower=0)
    m = (df.index >= start) & (df.index < end)
    d, t = df[m], target[m].values
    o, h, c = d.open.values, d.high.values, d.close.values
    n = len(t)
    eq, trades, cash = np.empty(n), [], 1.0
    edges = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    for a, b in zip(edges, np.r_[edges[1:], n]):
        p = t[a]
        if p == 0 or cash <= 0:
            eq[a:b] = cash
            continue
        exit_px = o[b] if b < n else c[-1]
        base = cash / (1 + cost)  # 진입 비용을 뺀 명목금액
        path = base * (1 + p * (c[a:b] / o[a] - 1))
        end_val = base * (1 + p * (exit_px / o[a] - 1)) - base * exit_px / o[a] * cost
        if p < 0 and (h[a:b] >= 2 * o[a]).any():  # 1배 숏 청산
            k = np.argmax(h[a:b] >= 2 * o[a])
            path[k:], end_val = 0.0, 0.0
        eq[a:b] = np.maximum(path, 0)
        end_val = max(end_val, 0.0)
        trades.append(end_val / cash - 1)
        cash = end_val
    eq[-1] = cash
    return pd.Series(eq, d.index), np.array(trades)


def metrics(eq, trades):
    daily = eq.resample("1D").last().ffill()
    r = pd.Series(np.r_[1.0, daily.values]).pct_change().dropna()
    peak = np.maximum.accumulate(np.r_[1.0, eq.values])
    win, loss = trades[trades > 0].sum(), -trades[trades < 0].sum()
    return {
        "return_pct": 100 * (eq.iloc[-1] - 1),
        "mdd_pct": 100 * (np.r_[1.0, eq.values] / peak - 1).min(),
        "sharpe": r.mean() / r.std() * 365**0.5 if r.std() > 0 else 0.0,
        "trades": len(trades),
        "win_pct": 100 * (trades > 0).mean() if len(trades) else np.nan,
        "profit_factor": win / loss if loss > 0 else np.nan,
    }
