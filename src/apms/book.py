"""Positions, orders and the one pure function that applies orders to a book.

Compliance simulates a batch with `apply_orders` before approving it, and
execution applies the approved batch with the same function, so the book that
was checked is exactly the book that results.
"""
from __future__ import annotations

from dataclasses import dataclass

from .universe import CASH_IDX, INSTRUMENTS, N_ASSETS


@dataclass
class Book:
    units: list[float]
    cash: float

    def copy(self) -> "Book":
        return Book(list(self.units), self.cash)

    def values(self, prices: list[float]) -> list[float]:
        return [self.units[i] * prices[i] for i in range(N_ASSETS)]

    def nav(self, prices: list[float]) -> float:
        return sum(self.values(prices)) + self.cash

    def weights(self, prices: list[float]) -> list[float]:
        vals = self.values(prices)
        nav = sum(vals) + self.cash
        if nav <= 0:
            return [0.0] * N_ASSETS + [1.0]
        return [v / nav for v in vals] + [self.cash / nav]


@dataclass(frozen=True)
class Order:
    idx: int
    qty: float          # signed units: + buy, - sell
    price: float        # close price the order is struck at

    @property
    def value(self) -> float:
        return self.qty * self.price

    @property
    def ticker(self) -> str:
        return INSTRUMENTS[self.idx].ticker

    def cost(self) -> float:
        return abs(self.value) * INSTRUMENTS[self.idx].cost_bps / 1e4


def apply_orders(book: Book, orders: tuple[Order, ...] | list[Order]) -> tuple[Book, float]:
    new = book.copy()
    cost = 0.0
    for o in orders:
        new.units[o.idx] += o.qty
        if abs(new.units[o.idx]) < 1e-12:
            new.units[o.idx] = 0.0
        c = o.cost()
        new.cash -= o.value + c
        cost += c
    return new, cost


def plan_orders(book: Book, prices: list[float], target: list[float], nav_basis: float,
                tradable: list[bool], min_trade: float) -> list[Order]:
    """Orders that move `book` to `target` weights of `nav_basis` (cash is the residual)."""
    orders = []
    for i in range(N_ASSETS):
        if not tradable[i]:
            continue
        cur_units = book.units[i]
        if target[i] <= 1e-12:
            if cur_units > 0:
                orders.append(Order(i, -cur_units, prices[i]))     # full exit, exact zero
            continue
        delta = target[i] * nav_basis - cur_units * prices[i]
        if abs(delta) < min_trade:
            continue
        orders.append(Order(i, delta / prices[i], prices[i]))
    return orders


assert CASH_IDX == N_ASSETS
