"""python run_stock.py → 결과 CSV 전부(약 1분). 종목·설정·비용은 결과를 보기 전에 정한 값이다."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data_stock
from engine_stock import COSTS, SLIP, combine, curve_metrics, simulate, trade_metrics
from strategies_stock import BASE, KO, VARIANTS, signals
from universe import GROUP, GROUPS, NAME

HERE = Path(__file__).parent
END = "2026-12-25"
WINDOWS = {
    "전체": ("2010-01-01", END), "2010~2014": ("2010-01-01", "2015-01-01"), "2015~2019": ("2015-01-01", "2020-01-01"),
    "2020~2022": ("2020-01-01", "2023-01-01"), "2023~현재": ("2023-01-01", END), "최근 1년": ("2025-12-25", END),
    "최근 9개월": ("2026-03-25", END), "최근 6개월": ("2026-06-25", END),
    "공통(2016.8~)": ("2016-08-01", END),  # 코스닥150까지 모두 있는 기간
}
LATE = {"229200.KS": "2016-08-01"}  # 2015-10 상장, 200일선 준비가 끝나는 때부터 평가
US = {"미국 ETF", "미국 개별주"}
# 과거 코스피 거래세(농특세 포함) 시행일과 세율
OLD_TAX = {"2000-01-01": 0.0030, "2019-06-03": 0.0025, "2021-01-01": 0.0023, "2023-01-01": 0.0020,
           "2024-01-01": 0.0018, "2025-01-01": 0.0015, "2026-01-01": 0.0020}


def irx():
    q = data_stock.parse(data_stock.fetch("^IRX"))[0].close.dropna()
    return q[~q.index.duplicated()] / 100


def cases(df, sigs, group, rate):
    """이름 → (신호 묶음, simulate 추가 인자). 비용 외 조건은 기본과 같다."""
    b, s = COSTS[group]
    out = {"기본": (sigs, dict(buy=b, sell=s)), "비용 2배": (sigs, dict(buy=2 * b, sell=2 * s)),
           "체결 하루 지연": ({k: v.shift(1).fillna(0) for k, v in sigs.items()}, dict(buy=b, sell=s))}
    for name, fns in VARIANTS.items():
        out[name] = ({k: f(df) for k, f in fns.items()}, dict(buy=b, sell=s))
    out["비용 0"] = (sigs, dict(buy=0.0, sell=0.0))
    out["갭 제외(신호일 종가 체결 가정)"] = (sigs, dict(buy=b, sell=s, fill="close"))
    if group in US:
        out["미국 수수료 0.25%"] = (sigs, dict(buy=0.0025 + SLIP, sell=0.0025 + 0.0000206 + SLIP))
        cash = rate.reindex(df.index, method="ffill").fillna(0) / 252
    else:
        cash = 0.02 / 245
    if group == "한국 개별주":
        tax = pd.Series(OLD_TAX.values(), pd.to_datetime(list(OLD_TAX))).reindex(df.index, method="ffill")
        out["과거 실제 세율"] = (sigs, dict(buy=b, sell=s - 0.0020 + tax))
    out["현금에 이자(미국 단기금리, 한국 2%)"] = (sigs, dict(buy=b, sell=s, cash_rate=cash))
    return out


def job(t):
    """한 종목의 모든 (경우, 기간, 전략) 자산곡선과 거래."""
    df, group, out = data_stock.load(t), GROUP[t], {}
    for case, (sg, kw) in cases(df, signals(df), group, irx()).items():
        for w, (s, e) in WINDOWS.items():
            if case != "기본" and w not in ("전체", "공통(2016.8~)"):
                continue
            s = max(s, LATE.get(t, s))
            if s >= e:
                continue
            for k, sig in sg.items():
                eq, tr = simulate(df, sig, s, e, **kw)
                out[t, case, w, k] = eq, tr
    return out


def full_cover(t, w):
    return t not in LATE or WINDOWS[w][0] >= LATE[t]


def summary(res, keys, fx=None):
    """여러 칸(keys)을 합친 장부의 성과. fx를 주면 원화로 환산(처음에 한 번 환전해 달러로 계속 보유)."""
    curves = [res[k][0] for k in keys]
    if fx is not None:
        curves = [to_krw(c, k[0], fx) for c, k in zip(curves, keys)]
    m = curve_metrics(combine(curves))
    trades = pd.concat([res[k][1] for k in keys], ignore_index=True)
    return m | trade_metrics(trades, m["years"], sum(len(c) for c in curves))


def to_krw(eq, t, fx):
    if GROUP[t] not in US:
        return eq
    x = fx.reindex(eq.index, method="ffill")
    return eq * x / x.iloc[0]


def sleeve_keys(ts, case, w, k):
    return [(t, case, w, s) for t in ts for s in (BASE if k == "Split3" else [k])]


PORTS = [(g, "USD" if g in US else "KRW", list(d)) for g, d in GROUPS.items()] + [
    ("미국 ETF", "KRW", list(GROUPS["미국 ETF"])), ("미국 개별주", "KRW", list(GROUPS["미국 개별주"])),
    ("지수 ETF 전체", "KRW", [*GROUPS["미국 ETF"], *GROUPS["한국 ETF"]]),
    ("개별주 전체", "KRW", [*GROUPS["미국 개별주"], *GROUPS["한국 개별주"]])]


def versus(rows, keys):
    """그냥 보유 대비 열을 붙인다."""
    df = pd.DataFrame(rows)
    h = df[df.strategy == KO["Hold"]].set_index(keys)
    ix = pd.MultiIndex.from_frame(df[keys])
    for c in ("cagr_pct", "return_pct", "mdd_pct", "sharpe"):
        df[f"{c}_vs_hold"] = df[c].values - h[c].reindex(ix).values
    return df.round(3)


def assets_table(res, fx):
    rows = []
    for t, g in GROUP.items():
        for w in WINDOWS:
            if (t, "기본", w, "Hold") not in res:
                continue
            for cur in (("USD", "KRW") if g in US else ("KRW",)):
                for k in KO:
                    ks = sleeve_keys([t], "기본", w, k)
                    rows.append({"ticker": t, "name": NAME[t], "group": g, "currency": cur, "window": w, "strategy": KO[k],
                                 "start": res[ks[0]][0].index[0].date(), "partial": not full_cover(t, w),
                                 **summary(res, ks, fx if cur == "KRW" and g in US else None)})
    return versus(rows, ["ticker", "currency", "window"])


def ports_table(res, fx):
    rows = []
    for g, cur, ts in PORTS:
        for w in WINDOWS:
            use = [t for t in ts if full_cover(t, w)]
            for k in KO:
                m = summary(res, sleeve_keys(use, "기본", w, k), fx if cur == "KRW" else None)
                rows.append({"group": g, "currency": cur, "window": w, "assets": len(use), "strategy": KO[k], **m})
    return versus(rows, ["group", "currency", "window"])


def stress_table(res, fx):
    rows = []
    for g, cur, ts in PORTS:
        if cur == "KRW" and g in US:
            continue
        for w in ("전체", "공통(2016.8~)"):
            use = [t for t in ts if full_cover(t, w)]
            hold = summary(res, sleeve_keys(use, "기본", w, "Hold"), fx if cur == "KRW" else None)
            for case in dict.fromkeys(k[1] for k in res):
                # 시장별로만 있는 경우(미국 수수료, 과거 세율)는 해당하는 묶음에만
                if any((t, case, w, "Bollinger") not in res for t in use):
                    continue
                for k in [*BASE, "Split3"]:
                    m = summary(res, sleeve_keys(use, case, w, k), fx if cur == "KRW" else None)
                    rows.append({"group": g, "currency": cur, "window": w, "case": case, "strategy": KO[k], **m,
                                 "hold_cagr_pct": hold["cagr_pct"], "hold_sharpe": hold["sharpe"]})
    return pd.DataFrame(rows).round(3)


def gaps_table(res):
    """갭: 신호가 나온 날 종가와 실제 체결된 다음 날 시가의 차이. 불리한 쪽을 양수로 표시."""
    rows = []
    for t in GROUP:
        for k in BASE:
            eq, tr = res[t, "기본", "전체", k]
            alt = res[t, "갭 제외(신호일 종가 체결 가정)", "전체", k][0]
            en, ex = 100 * tr.entry_gap.dropna(), -100 * tr.exit_gap.dropna()
            a, b = curve_metrics(eq)["cagr_pct"], curve_metrics(alt)["cagr_pct"]
            rows.append({"ticker": t, "name": NAME[t], "group": GROUP[t], "strategy": KO[k], "entries": len(en),
                         "avg_entry_loss_pct": en.mean(), "avg_exit_loss_pct": ex.mean(), "worst_entry_loss_pct": en.max(),
                         "worst_exit_loss_pct": ex.max(), "exits_losing_over_3pct": int((ex > 3).sum()),
                         "cagr_pct": a, "cagr_if_close_fill_pct": b, "gap_cost_cagr_pct": b - a})
    return pd.DataFrame(rows).round(3)


def timing_job(args):
    """신호를 통째로 k일 밀어(보유 비율과 매매 횟수는 유지) 우연한 타이밍과 비교하기 위한 포트폴리오 성과."""
    ts, w, shifts = args
    s, e = WINDOWS[w]
    sl = []
    for t in ts:
        df = data_stock.load(t)
        sig = {k: v for k, v in signals(df).items() if k in BASE}
        df = df[s:e]
        sl += [(df, (sig[k].reindex(df.index) > 0).astype(float).values, COSTS[GROUP[t]]) for k in BASE]
    out = []
    for f in shifts:
        eq = combine([simulate(d, pd.Series(np.roll(v, int(f * len(v))), d.index), s, e, *c)[0] for d, v, c in sl])
        m = curve_metrics(eq)
        out.append((m["cagr_pct"], m["sharpe"]))
    return out


def bootstrap(a, b, n=2000, block=60, seed=0):
    """두 자산곡선의 일수익률을 60일 덩어리로 함께 다시 뽑아 샤프·연수익률(로그) 차이의 90% 구간을 구한다."""
    x = np.column_stack([np.diff(np.log(np.r_[1, c.values])) for c in (a, b)])
    ppy, g = len(x) / ((a.index[-1] - a.index[0]).days / 365.25), np.random.default_rng(seed)
    st = g.integers(0, len(x), (n, len(x) // block + 1))
    ix = ((st[:, :, None] + np.arange(block)) % len(x)).reshape(n, -1)[:, : len(x)]
    y = x[ix]
    r = np.expm1(y)
    sh = r.mean(1) / r.std(1) * ppy**0.5
    d_sh, d_ret = sh[:, 0] - sh[:, 1], 100 * (y[:, :, 0] - y[:, :, 1]).mean(1) * ppy
    q = lambda v: np.quantile(v, [0.05, 0.95])  # noqa: E731
    return {"sharpe_diff_lo": q(d_sh)[0], "sharpe_diff_hi": q(d_sh)[1], "prob_sharpe_beats_hold": (d_sh > 0).mean(),
            "logret_diff_lo": q(d_ret)[0], "logret_diff_hi": q(d_ret)[1], "prob_return_beats_hold": (d_ret > 0).mean()}


def significance(res, ex, n=400):
    rows, shifts = [], np.random.default_rng(7).uniform(0.03, 0.97, n)
    todo = [(g, w, [t for t in d if full_cover(t, w)]) for g, d in GROUPS.items() for w in ("전체", "공통(2016.8~)")]
    jobs = [(ts, w, c) for _, w, ts in todo for c in np.array_split(shifts, 4)]
    done = list(ex.map(timing_job, jobs))
    for i, (g, w, ts) in enumerate(todo):
        rnd = np.array([r for part in done[4 * i:4 * i + 4] for r in part])
        eq = combine([res[k][0] for k in sleeve_keys(ts, "기본", w, "Split3")])
        hold = combine([res[k][0] for k in sleeve_keys(ts, "기본", w, "Hold")])
        m = curve_metrics(eq)
        rows.append({"group": g, "window": w, "cagr_pct": m["cagr_pct"], "random_timing_median_cagr": np.median(rnd[:, 0]),
                     "p_cagr": (rnd[:, 0] >= m["cagr_pct"]).mean(), "sharpe": m["sharpe"],
                     "random_timing_median_sharpe": np.median(rnd[:, 1]), "p_sharpe": (rnd[:, 1] >= m["sharpe"]).mean(),
                     **bootstrap(eq, hold)})
    return pd.DataFrame(rows).round(3)


def main():
    fx, res = data_stock.load_fx(), {}
    for t in (*GROUP, "^IRX"):
        data_stock.fetch(t)
    with ProcessPoolExecutor() as ex:
        for part in ex.map(job, GROUP):
            res |= part
        significance(res, ex).to_csv(HERE / "significance.csv", index=False)
    pd.DataFrame([data_stock.quality(t) for t in NAME]).round(3).to_csv(HERE / "data_quality.csv", index=False)
    a = assets_table(res, fx)
    a.to_csv(HERE / "results_assets.csv", index=False)
    med = a[~a.partial].groupby(["group", "currency", "window", "strategy"], sort=False)
    cols = ["cagr_pct", "mdd_pct", "sharpe", "trades_per_year", "win_pct", "avg_hold_days", "exposure_pct",
            "cagr_pct_vs_hold", "sharpe_vs_hold"]
    m = med[cols].median()
    m["assets"], m["beat_hold_return"] = med.size(), med.cagr_pct_vs_hold.apply(lambda x: (x > 0).sum())
    m["beat_hold_sharpe"] = med.sharpe_vs_hold.apply(lambda x: (x > 0).sum())
    m.round(3).reset_index().to_csv(HERE / "results_medians.csv", index=False)
    ports_table(res, fx).to_csv(HERE / "results_portfolios.csv", index=False)
    stress_table(res, fx).to_csv(HERE / "stress.csv", index=False)
    gaps_table(res).to_csv(HERE / "gaps.csv", index=False)
    pd.concat([res[t, "기본", "전체", k][1].assign(ticker=t, name=NAME[t], strategy=KO[k]) for t in GROUP for k in (*BASE, "MA200")]) \
        .to_csv(HERE / "trades.csv", index=False, float_format="%.5f", date_format="%Y-%m-%d")


if __name__ == "__main__":
    main()
