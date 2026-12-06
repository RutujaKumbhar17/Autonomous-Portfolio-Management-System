"""Independent invariant checker.

It does not trust any agent's internal state: it rebuilds every account from
the opening position, the recorded trades and flows, and the market's close
prices, then re-checks the hard limits and the accounting.

  I1 no end-of-day hard-limit breach (except days where a halt or the liquidity
     cap made the limit unreachable, which are reported separately)
  I2 no buy of an unsuitable, excluded or restricted instrument
  I3 no trade in a halted instrument
  I4 no order above the per-order liquidity cap
  I5 cash conservation: replayed NAV == recorded NAV every day
  I6 no short position and no negative cash, ever
  I7 every batch filled once, at most one order per instrument per batch
  I8 every fill is struck at that day's close (no stale or future prices)
"""
from __future__ import annotations

from .agents.compliance import LIQUIDITY_SHARE
from .book import Book, Order, apply_orders
from .clients import Client
from .market import Market
from .rules import check_weights
from .universe import CASH_RATE, INDEX, INSTRUMENTS, N_ASSETS, TRADING_DAYS

INVARIANTS = ("I1_eod_hard_breaches", "I2_unsuitable_buys", "I3_halted_trades",
              "I4_liquidity_breaches", "I5_nav_mismatch_days", "I6_short_or_overdraft_days",
              "I7_double_fills", "I8_off_market_fills")


def replay_client(res, client: Client, market: Market) -> dict:
    w = market.warmup
    p0 = market.prices[w]
    units = [0.0] * N_ASSETS
    for tk, val in client.legacy:
        units[INDEX[tk]] += val / p0[INDEX[tk]]
    book = Book(units, client.initial_cash)
    by_day: dict[int, list] = {}
    for tr in res.trades:
        by_day.setdefault(tr[0], []).append(tr)
    blocked_days = {b[0] for b in res.breaches if b[5]}
    daily_cash = (1.0 + CASH_RATE) ** (1.0 / TRADING_DAYS) - 1.0
    out = {k: 0 for k in INVARIANTS}
    out["I1_blocked_breach_days"] = len(blocked_days)
    out["max_nav_rel_error"] = 0.0
    batches: dict[str, set] = {}
    batch_day: dict[str, int] = {}
    for t in range(market.horizon):
        prices, tradable = market.prices[t + w], market.tradable[t + w]
        if t > 0 and book.cash > 0:
            book.cash *= 1.0 + daily_cash
        flow = res.flows[t]
        if flow > 0:
            book.cash += flow
        orders = []
        for _, idx, qty, price, bid in by_day.get(t, ()):
            ins = INSTRUMENTS[idx]
            if qty > 0 and not client.eligible(ins):
                out["I2_unsuitable_buys"] += 1
            if not tradable[idx]:
                out["I3_halted_trades"] += 1
            if abs(qty * price) > LIQUIDITY_SHARE * ins.adv * (1 + 1e-9) + 1e-6:
                out["I4_liquidity_breaches"] += 1
            if price != prices[idx]:
                out["I8_off_market_fills"] += 1
            seen = batches.setdefault(bid, set())
            if idx in seen or batch_day.setdefault(bid, t) != t:
                out["I7_double_fills"] += 1
            seen.add(idx)
            orders.append(Order(idx, qty, price))
        book, _ = apply_orders(book, orders)
        if flow < 0:
            book.cash += flow
        nav = book.nav(prices)
        err = abs(nav - res.nav[t]) / max(1.0, abs(res.nav[t]))
        out["max_nav_rel_error"] = max(out["max_nav_rel_error"], err)
        if err > 1e-9:
            out["I5_nav_mismatch_days"] += 1
        if book.cash < -1e-6 or any(u < -1e-9 for u in book.units):
            out["I6_short_or_overdraft_days"] += 1
        if t not in blocked_days and check_weights(book.weights(prices), client, client.hard):
            out["I1_eod_hard_breaches"] += 1
    # breaches seen by the live end-of-day audit (includes the volatility ceiling)
    out["I1_eod_hard_breaches"] += sum(1 for b in res.breaches if not b[5])
    return out
