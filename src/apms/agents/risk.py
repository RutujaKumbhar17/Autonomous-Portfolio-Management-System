"""Risk agent: market-wide regime detection (risk-on / risk-off)."""
from __future__ import annotations

import math
from collections import deque

from ..market import MarketView
from ..universe import EQUITY, INSTRUMENTS

_EQ = [i for i, ins in enumerate(INSTRUMENTS) if ins.asset_class == EQUITY]


class RiskAgent:
    name = "risk"

    def __init__(self, fast: float = 0.94, slow: float = 0.995, dd_window: int = 120,
                 vol_ratio: float = 1.6, max_dd: float = 0.12):
        self.fast, self.slow = fast, slow
        self.vol_ratio, self.max_dd = vol_ratio, max_dd
        self._vf = self._vs = 0.0
        self._level = 1.0
        self._hist: deque[float] = deque(maxlen=dd_window)
        self.risk_off = False

    def warm_start(self, view: MarketView) -> None:
        for t in range(view.first_day + 1, view.t + 1):
            self.observe(view.returns(t))

    def observe(self, r: list[float]) -> bool:
        x = sum(r[i] for i in _EQ) / len(_EQ)
        self._vf = self.fast * self._vf + (1 - self.fast) * x * x
        self._vs = self.slow * self._vs + (1 - self.slow) * x * x
        self._level *= 1.0 + x
        self._hist.append(self._level)
        dd = 1.0 - self._level / max(self._hist)
        self.risk_off = (math.sqrt(self._vf) > self.vol_ratio * math.sqrt(self._vs)) or dd > self.max_dd
        return self.risk_off
