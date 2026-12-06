"""Portfolio-manager agents. A PM only *proposes* target weights; it is untrusted.

`MeanVariancePM`: closed-form Markowitz target, mapped into the client's soft
mandate, refined by monotone projected-gradient steps, then de-risked along a
straight line toward the minimum-risk feasible portfolio until the volatility
ceiling holds. All limits are linear, so every point on that line is feasible.

`EqualWeightPM`: the benchmark, equal weight over everything the client may hold.
"""
from __future__ import annotations

from typing import Callable

from ..clients import Client
from ..rules import portfolio_vol
from ..universe import CASH_IDX, CASH_RATE, INSTRUMENTS, N_ASSETS, RISK_FREE
from .research import Estimates

FeasibleMap = Callable[[list[float]], list[float]]

GAMMA = {1: 14.0, 2: 9.0, 3: 6.0, 4: 4.0, 5: 3.0}


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small dense SPD systems)."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        if abs(piv) < 1e-15:
            continue
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f:
                mr, mc = m[r], m[c]
                for k in range(c, n + 1):
                    mr[k] -= f * mc[k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        piv = m[r][r]
        x[r] = 0.0 if abs(piv) < 1e-15 else (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / piv
    return x


def min_risk_desired() -> list[float]:
    d = [-1.0] * (N_ASSETS + 1)
    for i, ins in enumerate(INSTRUMENTS):
        if ins.ticker in ("LIQUID_FUND", "GSEC_3Y"):
            d[i] = 1.0
    d[CASH_IDX] = 1.0
    return d


def derisk(w: list[float], cov, cap: float, fmap: FeasibleMap) -> list[float]:
    """Smallest move toward the min-risk portfolio that brings vol under `cap`."""
    if portfolio_vol(w, cov) <= cap:
        return w
    safe = fmap(min_risk_desired())
    if portfolio_vol(safe, cov) > cap:
        return safe
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if portfolio_vol([(1 - mid) * a + mid * b for a, b in zip(w, safe)], cov) <= cap:
            hi = mid
        else:
            lo = mid
    return [(1 - hi) * a + hi * b for a, b in zip(w, safe)]


class MeanVariancePM:
    name = "pm.mean_variance"

    def __init__(self, refine_steps: int = 8, ridge: float = 9e-4, speed: float = 0.5):
        self.refine_steps, self.ridge, self.speed = refine_steps, ridge, speed

    def propose(self, client: Client, est: Estimates, risk_off: bool, current: list[float],
                fmap: FeasibleMap) -> list[float]:
        gamma = GAMMA[client.risk_score] * (1.8 if risk_off else 1.0)
        cov = est.cov
        excess = [m - RISK_FREE for m in est.mu] + [CASH_RATE - RISK_FREE]
        a = [[cov[i][j] + (self.ridge if i == j else 0.0) for j in range(N_ASSETS)]
             for i in range(N_ASSETS)]
        star = [x / gamma for x in solve(a, excess[:N_ASSETS])]
        w = fmap(star + [1.0 - sum(star)])

        def obj(x: list[float]) -> float:
            return sum(e * xi for e, xi in zip(excess, x)) - 0.5 * gamma * portfolio_vol(x, cov) ** 2

        best = obj(w)
        eta = 0.5
        for _ in range(self.refine_steps):
            sig = [sum(cov[i][j] * w[j] for j in range(N_ASSETS + 1)) for i in range(N_ASSETS + 1)]
            cand = fmap([w[i] + eta * (excess[i] - gamma * sig[i]) for i in range(N_ASSETS + 1)])
            val = obj(cand)
            if val > best + 1e-12:
                w, best = cand, val
            else:
                eta *= 0.5
        # partial rebalance: go `speed` of the way from the (repaired) current book.
        # Both end points are feasible and every limit is linear, so the blend is too.
        here = fmap(list(current))
        w = [h + self.speed * (x - h) for h, x in zip(here, w)]
        cap = client.soft.max_vol * (0.85 if risk_off else 1.0)
        return derisk(w, cov, cap, fmap)


class EqualWeightPM:
    name = "pm.equal_weight"

    def propose(self, client: Client, est: Estimates, risk_off: bool, current: list[float],
                fmap: FeasibleMap) -> list[float]:
        d = [1.0 if client.eligible(ins) else 0.0 for ins in INSTRUMENTS] + [0.0]
        return derisk(fmap(d), est.cov, client.soft.max_vol, fmap)
