"""Research agent: incremental EWMA estimates of risk and expected return.

It only ever sees realised returns delivered one day at a time from a
`MarketView`, so it cannot use future data.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..market import MarketView
from ..universe import INSTRUMENTS, N_ASSETS, TRADING_DAYS


@dataclass(frozen=True)
class Estimates:
    mu: tuple[float, ...]                 # annual expected return per instrument
    cov: tuple[tuple[float, ...], ...]    # annual covariance, (N+1)x(N+1), cash row/col = 0


class ResearchAgent:
    name = "research"

    def __init__(self, lam_cov: float = 0.97, lam_mom: float = 0.995, shrink: float = 0.2):
        self.lam_cov, self.lam_mom, self.shrink = lam_cov, lam_mom, shrink
        self._s = [[0.0] * N_ASSETS for _ in range(N_ASSETS)]
        self._m = [0.0] * N_ASSETS
        self._n = 0
        self._cache: Estimates | None = None

    def warm_start(self, view: MarketView) -> None:
        for t in range(view.first_day + 1, view.t + 1):
            self.observe(view.returns(t))

    def observe(self, r: list[float]) -> None:
        lc, lm = self.lam_cov, self.lam_mom
        s = self._s
        for i in range(N_ASSETS):
            ri = r[i]
            row = s[i]
            for j in range(i, N_ASSETS):
                row[j] = lc * row[j] + (1 - lc) * ri * r[j]
            self._m[i] = lm * self._m[i] + (1 - lm) * ri
        self._n += 1
        self._cache = None

    def estimates(self) -> Estimates:
        if self._cache is not None:
            return self._cache
        n = N_ASSETS
        cov = [[0.0] * (n + 1) for _ in range(n + 1)]
        for i in range(n):
            for j in range(i, n):
                v = self._s[i][j] * TRADING_DAYS
                if i != j:
                    v *= 1.0 - self.shrink          # shrink correlations toward zero
                cov[i][j] = cov[j][i] = v
        mu = []
        for i, ins in enumerate(INSTRUMENTS):
            mom = max(-0.2, min(0.2, self._m[i] * TRADING_DAYS))
            mu.append(0.75 * ins.cma + 0.25 * mom)
        self._cache = Estimates(tuple(mu), tuple(tuple(r) for r in cov))
        return self._cache
