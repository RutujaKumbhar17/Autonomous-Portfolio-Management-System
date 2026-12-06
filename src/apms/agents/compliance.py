"""Compliance agent: the only agent that can approve orders.

Pre-trade, for every proposal (trusted or not) it:
  1. builds today's mandate tree (soft limits intersected with halts/liquidity),
  2. repairs the proposal into that tree (a no-op if it is already feasible),
  3. enforces the volatility ceiling,
  4. plans the orders and checks each one (suitability, halts, liquidity),
  5. simulates the post-trade book with the same function execution uses and
     checks it against the HARD limits,
  6. approves the batch under a content digest, or rejects it.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from ..allocator import allocate, any_relaxed
from ..book import Book, Order, apply_orders, plan_orders
from ..clients import Client
from ..rules import Violation, check_orders, check_weights, mandate_tree
from ..universe import INSTRUMENTS, N_ASSETS
from .pm import derisk

LIQUIDITY_SHARE = 0.10        # one order may take at most 10% of the instrument's ADV


@dataclass(frozen=True)
class ApprovedBatch:
    batch_id: str
    client_id: str
    t: int
    orders: tuple[Order, ...]
    withdrawal: float
    digest: str


@dataclass
class Review:
    batch: ApprovedBatch | None
    target: list[float]
    repaired: bool
    blocked: bool                      # a limit could not be reached today (halt/liquidity)
    violations: list[Violation] = field(default_factory=list)


def batch_digest(client_id: str, t: int, orders, withdrawal: float) -> str:
    payload = repr((client_id, t, [(o.idx, o.qty, o.price) for o in orders], withdrawal))
    return hashlib.sha256(payload.encode()).hexdigest()


def max_trade_values() -> list[float]:
    return [LIQUIDITY_SHARE * ins.adv for ins in INSTRUMENTS]


class ComplianceAgent:
    name = "compliance"

    def __init__(self) -> None:
        self._approved: dict[str, str] = {}
        self._max_trade = max_trade_values()
        self.reviews = self.repairs = self.rejections = 0

    def is_approved(self, batch: ApprovedBatch) -> bool:
        d = batch_digest(batch.client_id, batch.t, batch.orders, batch.withdrawal)
        return d == batch.digest and self._approved.get(batch.batch_id) == d

    def feasible_map(self, client: Client, book: Book, prices: list[float],
                     tradable: list[bool], nav_basis: float):
        """Today's mandate tree as a function: any vector -> feasible weights."""
        lo, hi = [0.0] * N_ASSETS, [0.0] * N_ASSETS
        for i, ins in enumerate(INSTRUMENTS):
            v = book.units[i] * prices[i]
            cap = self._max_trade[i] if tradable[i] else 0.0
            lo[i] = max(0.0, v - cap) / nav_basis
            hi[i] = (v + (cap if client.eligible(ins) else 0.0)) / nav_basis
        tree_holder = {}

        def fmap(desired: list[float]) -> list[float]:
            tree = mandate_tree(client, client.soft, lo, hi)
            tree_holder["tree"] = tree
            return allocate(tree, desired)

        fmap.holder = tree_holder  # type: ignore[attr-defined]
        return fmap

    @staticmethod
    def payable_withdrawal(book: Book, prices: list[float], tradable: list[bool],
                           requested: float) -> float:
        cap = LIQUIDITY_SHARE
        sellable = sum(min(book.units[i] * prices[i], cap * INSTRUMENTS[i].adv)
                       for i in range(N_ASSETS) if tradable[i])
        return max(0.0, min(requested, 0.98 * (book.cash + sellable)))

    def review(self, client: Client, book: Book, prices: list[float], tradable: list[bool],
               cov, proposal: list[float], t: int, seq: int, withdrawal: float = 0.0,
               min_trade: float = 0.0) -> Review:
        self.reviews += 1
        nav = book.nav(prices)
        withdrawal = self.payable_withdrawal(book, prices, tradable, withdrawal)
        nav_basis = nav - withdrawal
        fmap = self.feasible_map(client, book, prices, tradable, nav_basis)
        clean = [x if isinstance(x, (int, float)) and math.isfinite(x) else 0.0 for x in proposal]
        target = fmap(clean)
        blocked = any_relaxed(fmap.holder["tree"])
        repaired = max(abs(a - b) for a, b in zip(target, clean)) > 1e-7
        if repaired:
            self.repairs += 1
        target = derisk(target, cov, client.hard.max_vol * 0.97, fmap)
        orders = plan_orders(book, prices, target, nav_basis, tradable, min_trade)
        ov = check_orders(orders, client, tradable, self._max_trade)
        if ov:  # never expected: drop the offending orders rather than trade them
            bad = {o.idx for o in orders for v in ov if v.subject == o.ticker}
            orders = [o for o in orders if o.idx not in bad]
        post, _ = apply_orders(book, orders)
        post.cash -= withdrawal
        violations = check_weights(post.weights(prices), client, client.hard, cov)
        if post.cash < 0:
            violations.append(Violation("NO_LEVERAGE", "cash", post.cash, 0.0))
        if violations and not blocked:
            self.rejections += 1
            return Review(None, target, repaired, blocked, ov + violations)
        batch_id = f"{client.client_id}:{t}:{seq}"
        digest = batch_digest(client.client_id, t, tuple(orders), withdrawal)
        self._approved[batch_id] = digest
        batch = ApprovedBatch(batch_id, client.client_id, t, tuple(orders), withdrawal, digest)
        return Review(batch, target, repaired, blocked, ov + violations)
