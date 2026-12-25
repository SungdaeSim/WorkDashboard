"""python checks_after.py → checks_after.csv. 결과를 본 뒤에 추가한 점검. 결론을 바꾸려는 용도가 아니라 결과가 무엇에 기댔는지 보는 용도다."""
import numpy as np
import pandas as pd

import data_stock
from engine_stock import COSTS, combine, curve_metrics, simulate
from run_stock import HERE, LATE, WINDOWS
from strategies_stock import BASE, signals
from universe import GROUPS

rows = []
for g, d in GROUPS.items():
    dfs = {t: data_stock.load(t) for t in d}
    sg = {t: signals(x) for t, x in dfs.items()}
    trades = []
    for name, s, e in [("2010~2024", "2010-01-01", "2025-01-01"), ("2016.8~2024", "2016-08-01", "2025-01-01"), ("2025~현재", "2025-01-01", WINDOWS["전체"][1])]:
        use = [t for t in d if LATE.get(t, s) <= s]
        a = curve_metrics(combine([simulate(dfs[t], sg[t][k], s, e, *COSTS[g])[0] for t in use for k in BASE]))
        h = curve_metrics(combine([simulate(dfs[t], sg[t]["Hold"], s, e, *COSTS[g])[0] for t in use]))
        rows.append({"group": g, "check": name, **{f"split3_{k}": a[k] for k in ("cagr_pct", "mdd_pct", "sharpe")},
                     **{f"hold_{k}": h[k] for k in ("cagr_pct", "mdd_pct", "sharpe")}})
    tr = pd.concat([simulate(dfs[t], sg[t][k], LATE.get(t, "2010-01-01"), WINDOWS["전체"][1], *COSTS[g])[1] for t in d for k in BASE])
    r = tr.ret.sort_values(ascending=False)
    top = r.head(max(1, round(len(r) * 0.1)))
    rows.append({"group": g, "check": "거래 분포", "trades": len(r), "avg_ret_pct": 100 * r.mean(), "avg_win_pct": 100 * r[r > 0].mean(),
                 "avg_loss_pct": 100 * r[r <= 0].mean(), "avg_ret_without_top10pct": 100 * r.drop(top.index).mean() if r.index.is_unique else 100 * np.mean(r.values[len(top):]),
                 "avg_days_win": tr.bars[tr.ret > 0].mean(), "avg_days_loss": tr.bars[tr.ret <= 0].mean()})
pd.DataFrame(rows).round(3).to_csv(HERE / "checks_after.csv", index=False)
