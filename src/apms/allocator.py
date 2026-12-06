"""Feasible-by-construction allocation over a laminar (tree) family of limits.

Every mandate limit is a bound on the sum of weights over a group, and the
groups nest: portfolio -> risky/defensive -> asset class -> sector -> instrument.
`allocate` maps ANY real vector (even NaN or wildly levered) to a weight vector
that satisfies every bound in the tree, by solving one exact capped-simplex
projection per internal node, top down. A feasible input is returned unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EPS = 1e-12


class InfeasibleError(ValueError):
    pass


@dataclass
class Node:
    name: str
    lo: float = 0.0
    hi: float = 1.0
    children: list["Node"] = field(default_factory=list)
    leaf: int | None = None
    relaxed: bool = False          # set when forced positions overrode this bound
    floor: float | None = None     # physical minimum of a leaf (defaults to lo); policy minima can yield, floors cannot


def project_capped_simplex(v: list[float], lo: list[float], hi: list[float],
                           total: float) -> list[float]:
    """argmin ||x - v||  s.t.  lo <= x <= hi,  sum(x) = total  (exact, O(n log n))."""
    n = len(v)
    slo, shi = sum(lo), sum(hi)
    if total < slo - 1e-9 or total > shi + 1e-9:
        raise InfeasibleError(f"total {total} outside [{slo}, {shi}]")
    if total <= slo + EPS:
        return list(lo)
    if total >= shi - EPS:
        return list(hi)

    def f(lam: float) -> float:
        return sum(min(hi[i], max(lo[i], v[i] - lam)) for i in range(n))

    bps = sorted({v[i] - lo[i] for i in range(n)} | {v[i] - hi[i] for i in range(n)})
    # f is non-increasing and piecewise linear between consecutive breakpoints
    lam = None
    prev_b, prev_f = bps[0], f(bps[0])
    if prev_f <= total:
        lam = prev_b
    else:
        for b in bps[1:]:
            fb = f(b)
            if fb <= total:
                lam = b if fb == prev_f else prev_b + (prev_f - total) * (b - prev_b) / (prev_f - fb)
                break
            prev_b, prev_f = b, fb
        if lam is None:
            lam = bps[-1]
    x = [min(hi[i], max(lo[i], v[i] - lam)) for i in range(n)]
    # remove floating residue without leaving the box
    res = total - sum(x)
    if abs(res) > 0:
        for i in range(n):
            room = (hi[i] - x[i]) if res > 0 else (x[i] - lo[i])
            step = min(abs(res), room)
            if step > 0:
                x[i] += step if res > 0 else -step
                res -= step if res > 0 else -step
            if abs(res) <= 0:
                break
    return x


def _leaves(node: Node) -> list[int]:
    if node.leaf is not None:
        return [node.leaf]
    out: list[int] = []
    for c in node.children:
        out.extend(_leaves(c))
    return out


def effective_bounds(node: Node, eff: dict[int, tuple[float, float, float]]) -> tuple[float, float, float]:
    """(lo, hi, floor) of each node given what its subtree can actually hold.
    Where forced leaf positions (halts, liquidity) contradict a node bound, the
    node bound yields and the node is marked `relaxed`."""
    if node.leaf is not None:
        lo, hi = node.lo, node.hi
        fl = node.lo if node.floor is None else node.floor
    else:
        kids = [effective_bounds(c, eff) for c in node.children]
        klo, khi, fl = sum(k[0] for k in kids), sum(k[1] for k in kids), sum(k[2] for k in kids)
        lo, hi = max(node.lo, klo), min(node.hi, khi)
        if lo > hi + 1e-12:
            node.relaxed = True
            lo = hi = khi if node.lo > khi else klo
    eff[id(node)] = (lo, hi, fl)
    return lo, hi, fl


def allocate(root: Node, desired: list[float]) -> list[float]:
    """Map `desired` (any reals) to a vector satisfying every bound in the tree."""
    d = [x if isinstance(x, (int, float)) and math.isfinite(x) else 0.0 for x in desired]
    eff: dict[int, tuple[float, float, float]] = {}
    effective_bounds(root, eff)
    out = [0.0] * len(d)

    def subtotal(node: Node) -> float:
        return sum(d[i] for i in _leaves(node))

    def rec(node: Node, amount: float) -> None:
        if node.leaf is not None:
            out[node.leaf] = amount
            return
        kids = node.children
        lo = [eff[id(c)][0] for c in kids]
        hi = [eff[id(c)][1] for c in kids]
        need = sum(lo) - amount
        if need > 1e-12:
            # sibling minima over-subscribe this node (e.g. forced risky holdings plus
            # the defensive minimum): policy minima yield pro rata, physical floors never
            slack = [l - eff[id(c)][2] for l, c in zip(lo, kids)]
            if sum(slack) < need - 1e-12:
                raise InfeasibleError(f"{node.name}: forced positions exceed {amount}")
            node.relaxed = True
            lo = [l - s_ * need / sum(slack) for l, s_ in zip(lo, slack)]
        if sum(hi) < amount - 1e-12:
            raise InfeasibleError(f"{node.name}: cannot place {amount}, capacity {sum(hi)}")
        x = project_capped_simplex([subtotal(c) for c in kids], lo, hi, amount)
        for c, a in zip(kids, x):
            rec(c, a)

    rec(root, 1.0)
    return out


def any_relaxed(node: Node) -> bool:
    return node.relaxed or any(any_relaxed(c) for c in node.children)
