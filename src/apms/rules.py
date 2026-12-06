"""Compliance rules: book-level limits, order-level checks and the mandate tree.

`check_weights` is the single definition of "compliant" used by the monitor
(soft limits), the pre-trade check, the end-of-day audit (hard limits) and the
independent ledger replay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .allocator import Node
from .book import Order
from .clients import Client, Limits
from .universe import BOND, CASH_IDX, CASHLIKE, EQUITY, GOLD, INSTRUMENTS, N_ASSETS

TOL = 1e-9
CASH_BUFFER = 0.005      # ledger cash kept for transaction costs, so fills never overdraw


@dataclass(frozen=True)
class Violation:
    rule: str
    subject: str
    value: float
    limit: float


def portfolio_vol(w: list[float], cov: list[list[float]]) -> float:
    n = len(cov)
    s = 0.0
    for i in range(n):
        wi = w[i]
        if wi == 0.0:
            continue
        row = cov[i]
        s += wi * sum(row[j] * w[j] for j in range(n))
    return math.sqrt(max(0.0, s))


def exposures(w: list[float]) -> dict:
    eq = dfn = liq = gold = 0.0
    sectors: dict[str, float] = {}
    for i, ins in enumerate(INSTRUMENTS):
        x = w[i]
        if ins.asset_class == EQUITY:
            eq += x
            sectors[ins.sector] = sectors.get(ins.sector, 0.0) + x
        elif ins.asset_class == BOND:
            dfn += x
        elif ins.asset_class == CASHLIKE:
            dfn += x
            liq += x
        elif ins.asset_class == GOLD:
            gold += x
    dfn += w[CASH_IDX]
    liq += w[CASH_IDX]
    return {"equity": eq, "defensive": dfn, "liquidity": liq, "gold": gold, "sectors": sectors}


def check_weights(w: list[float], client: Client, lim: Limits,
                  cov: list[list[float]] | None = None) -> list[Violation]:
    out: list[Violation] = []
    if any(not math.isfinite(x) for x in w):
        return [Violation("NON_FINITE", "book", float("nan"), 0.0)]
    for i, ins in enumerate(INSTRUMENTS):
        if w[i] < -TOL:
            out.append(Violation("NO_SHORT", ins.ticker, w[i], 0.0))
        cap = lim.max_sovereign if ins.sovereign else lim.max_single
        if w[i] > cap + TOL:
            out.append(Violation("MAX_SINGLE", ins.ticker, w[i], cap))
        if w[i] > TOL and not client.eligible(ins):
            out.append(Violation("INELIGIBLE_HOLDING", ins.ticker, w[i], 0.0))
    if w[CASH_IDX] < -TOL:
        out.append(Violation("NO_LEVERAGE", "cash", w[CASH_IDX], 0.0))
    if abs(sum(w) - 1.0) > 1e-6:
        out.append(Violation("BUDGET", "book", sum(w), 1.0))
    e = exposures(w)
    if e["equity"] > lim.max_equity + TOL:
        out.append(Violation("MAX_EQUITY", "equity", e["equity"], lim.max_equity))
    if e["defensive"] < lim.min_defensive - TOL:
        out.append(Violation("MIN_DEFENSIVE", "defensive", e["defensive"], lim.min_defensive))
    if e["liquidity"] < lim.min_liquidity - TOL:
        out.append(Violation("MIN_LIQUIDITY", "liquidity", e["liquidity"], lim.min_liquidity))
    if e["gold"] > lim.max_gold + TOL:
        out.append(Violation("MAX_GOLD", "gold", e["gold"], lim.max_gold))
    for sec, x in sorted(e["sectors"].items()):
        if x > lim.max_sector + TOL:
            out.append(Violation("MAX_SECTOR", sec, x, lim.max_sector))
    if cov is not None:
        vol = portfolio_vol(w, cov)
        if vol > lim.max_vol + TOL:
            out.append(Violation("MAX_VOL", "ex-ante", vol, lim.max_vol))
    return out


def check_orders(orders: list[Order] | tuple[Order, ...], client: Client,
                 tradable: list[bool], max_trade: list[float]) -> list[Violation]:
    out: list[Violation] = []
    seen: set[int] = set()
    for o in orders:
        ins = INSTRUMENTS[o.idx]
        if o.idx in seen:
            out.append(Violation("DUPLICATE_ORDER", ins.ticker, o.value, 0.0))
        seen.add(o.idx)
        if not math.isfinite(o.qty) or not math.isfinite(o.price) or o.price <= 0:
            out.append(Violation("BAD_ORDER", ins.ticker, o.qty, 0.0))
            continue
        if o.qty > 0 and not client.eligible(ins):
            out.append(Violation("UNSUITABLE_BUY", ins.ticker, o.value, 0.0))
        if not tradable[o.idx]:
            out.append(Violation("HALTED", ins.ticker, o.value, 0.0))
        if abs(o.value) > max_trade[o.idx] * (1 + 1e-9) + 1e-6:
            out.append(Violation("LIQUIDITY", ins.ticker, abs(o.value), max_trade[o.idx]))
    return out


def mandate_tree(client: Client, lim: Limits, reach_lo: list[float],
                 reach_hi: list[float]) -> Node:
    """Laminar limit tree. Leaf bounds = mandate cap intersected with what can be
    reached today (halts and the per-order liquidity cap)."""
    leaves: dict[int, Node] = {}
    for i, ins in enumerate(INSTRUMENTS):
        cap = (lim.max_sovereign if ins.sovereign else lim.max_single) if client.eligible(ins) else 0.0
        lo, hi = max(0.0, reach_lo[i]), min(cap, reach_hi[i])
        node = Node(ins.ticker, lo, hi, leaf=i)
        if lo > hi:                       # cannot get inside the limit today: hold what we must
            node.lo = node.hi = lo
            node.relaxed = True
        leaves[i] = node
    sectors: dict[str, Node] = {}
    bonds = Node("BOND", 0.0, 1.0)
    gold = Node("GOLD", 0.0, lim.max_gold)
    cashlike = Node("CASHLIKE", lim.min_liquidity, 1.0)
    for i, ins in enumerate(INSTRUMENTS):
        if ins.asset_class == EQUITY:
            sectors.setdefault(ins.sector, Node(ins.sector, 0.0, lim.max_sector)).children.append(leaves[i])
        elif ins.asset_class == BOND:
            bonds.children.append(leaves[i])
        elif ins.asset_class == GOLD:
            gold.children.append(leaves[i])
        else:
            cashlike.children.append(leaves[i])
    cashlike.children.append(Node("CASH", CASH_BUFFER, 1.0, leaf=CASH_IDX, floor=0.0))
    equity = Node("EQUITY", 0.0, lim.max_equity, children=[sectors[s] for s in sorted(sectors)])
    risky = Node("RISKY", 0.0, max(0.0, 1.0 - lim.min_defensive), children=[equity, gold])
    defensive = Node("DEFENSIVE", lim.min_defensive, 1.0, children=[bonds, cashlike])
    return Node("PORTFOLIO", 1.0, 1.0, children=[risky, defensive])


assert CASH_IDX == N_ASSETS
