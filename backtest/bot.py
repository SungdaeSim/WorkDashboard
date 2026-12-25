"""BTC+ETH 일봉 모의매매 봇. 실제 주문 기능은 없으며 API 키도 쓰지 않는다.

  python bot.py          한 번 실행 (cron이 매시 호출, 하루 한 번만 실제로 처리)
  python bot.py status   현재 가상 잔고

가상 자금을 코인 2 × 전략 3 = 6칸으로 나눠 칸마다 전액 매수 또는 전액 현금으로 운용한다.
업비트 일봉은 KST 09:00에 마감되므로 그 직후 실행에서 신호를 계산하고, 실제 호가창으로 체결가를 추정한다.
"""
import csv
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data import COLS
from strategies import STRATEGIES
from upbit import KEYS, fetch

MARKETS = ["KRW-BTC", "KRW-ETH"]
SLEEVES = ["Bollinger", "Ichimoku", "Triple ST"]
FEE = 0.0005
CAPITAL = float(os.environ.get("PAPER_CAPITAL", 10_000_000))
HOME = Path(os.environ.get("PAPER_DIR", Path(__file__).parent / "paper"))
API = "https://api.upbit.com/v1"


def closed_candles(market, today, get=fetch, pages=3):
    """오늘(UTC) 이전에 마감된 일봉. 어제 봉이 없으면 오류."""
    rows, to = [], today
    for _ in range(pages):
        page = get(f"{API}/candles/days?market={market}&count=200&to={to:%Y-%m-%dT%H:%M:%SZ}")
        if not page:
            break
        rows += page
        to = pd.Timestamp(page[-1]["candle_date_time_utc"])
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["candle_date_time_utc"])
    df = df[KEYS].astype(float).set_axis(COLS, axis=1).sort_index()
    df = df[df.index < today]
    if len(df) < 200 or df.index[-1] != today - pd.Timedelta("1D") or df.index.duplicated().any():
        raise RuntimeError(f"{market}: 일봉이 불완전함 (마지막 {df.index[-1]}, {len(df)}개)")
    return df


def targets(df):
    return {s: bool(STRATEGIES[s][3](df).iloc[-1] > 0) for s in SLEEVES}


def buy(book, cash):
    """매도호가를 낮은 가격부터 소진. 반환: (수량, 평균가)"""
    left, qty = cash / (1 + FEE), 0.0
    spend = left
    for u in book:
        take = min(left, u["ask_price"] * u["ask_size"])
        qty += take / u["ask_price"]
        left -= take
        if left <= 1e-6:
            return qty, spend / qty
    raise RuntimeError("호가 잔량 부족")


def sell(book, qty):
    left, got = qty, 0.0
    for u in book:
        take = min(left, u["bid_size"])
        got += take * u["bid_price"]
        left -= take
        if left <= 1e-12:
            return got * (1 - FEE), got / qty
    raise RuntimeError("호가 잔량 부족")


def new_state(capital):
    n = len(MARKETS) * len(SLEEVES)
    return {"capital": capital, "last_day": None, "start_price": None,
            "sleeves": {f"{m}|{s}": {"cash": capital / n, "qty": 0.0} for m in MARKETS for s in SLEEVES}}


def step(state, want, books):
    """목표와 다른 칸만 매매한다. want[(market, strategy)] = 보유 여부. 반환: 거래 목록"""
    trades = []
    for key, sl in state["sleeves"].items():
        market, strat = key.split("|")
        hold = want[market, strat]
        if hold and sl["qty"] == 0 and sl["cash"] > 0:
            qty, px = buy(books[market], sl["cash"])
            trades.append((market, strat, "매수", px, qty, sl["cash"]))
            sl.update(cash=0.0, qty=qty)
        elif not hold and sl["qty"] > 0:
            cash, px = sell(books[market], sl["qty"])
            trades.append((market, strat, "매도", px, sl["qty"], cash))
            sl.update(cash=cash, qty=0.0)
    return trades


def equity(state, price):
    return sum(s["cash"] + s["qty"] * price[k.split("|")[0]] for k, s in state["sleeves"].items())


def append(path, header, rows):
    fresh = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as f:
        w = csv.writer(f)
        if fresh:
            w.writerow(header)
        w.writerows(rows)


def save(state):
    tmp = HOME / "state.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(HOME / "state.json")


def load():
    p = HOME / "state.json"
    return json.loads(p.read_text()) if p.exists() else new_state(CAPITAL)


def report(state, price):
    eq = equity(state, price)
    base = state["start_price"] or price
    bh = sum(price[m] / base[m] for m in MARKETS) / len(MARKETS)
    print(f"평가액 {eq:,.0f}원 ({100 * (eq / state['capital'] - 1):+.2f}%) | 단순 보유 {100 * (bh - 1):+.2f}%")
    for k, s in state["sleeves"].items():
        print(f"  {k.replace('|', ' '):22} {'보유' if s['qty'] else '현금'} {s['cash'] + s['qty'] * price[k.split('|')[0]]:>14,.0f}원")
    return eq, bh


def orderbooks(get=fetch):
    books = {b["market"]: b["orderbook_units"] for b in get(f"{API}/orderbook?markets={','.join(MARKETS)}")}
    return books, {m: (books[m][0]["bid_price"] + books[m][0]["ask_price"]) / 2 for m in MARKETS}


def run(now=None, get=fetch):
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    today = pd.Timestamp(now).normalize()
    state = load()
    if state["last_day"] == str(today.date()):
        return False  # 오늘 이미 처리
    want = {(m, s): v for m in MARKETS for s, v in targets(closed_candles(m, today, get)).items()}
    books, price = orderbooks(get)
    state["start_price"] = state["start_price"] or price
    trades = step(state, want, books)
    state["last_day"] = str(today.date())
    save(state)  # 상태를 먼저 확정해 재실행 시 중복 매매를 막는다
    stamp = f"{now:%Y-%m-%d %H:%M}"
    append(HOME / "trades.csv", ["시각(UTC)", "마켓", "전략", "구분", "평균가", "수량", "금액"],
           [(stamp, *t) for t in trades])
    print(f"[{stamp} UTC] 거래 {len(trades)}건")
    for m, s, kind, px, qty, amt in trades:
        print(f"  {kind} {m} {s} {qty:.8f} @ {px:,.0f}")
    eq, bh = report(state, price)
    append(HOME / "equity.csv", ["시각(UTC)", "평가액", "수익률%", "단순보유%", *MARKETS],
           [(stamp, round(eq), round(100 * (eq / state["capital"] - 1), 3), round(100 * (bh - 1), 3), *price.values())])
    return True


if __name__ == "__main__":
    HOME.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["status"]:
        report(load(), orderbooks()[1])
    else:
        with open(HOME / "lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit("이미 실행 중")
            run()
