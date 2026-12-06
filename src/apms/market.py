"""Regime-switching, fat-tailed market simulator with injectable stress events.

The whole path is generated up front from one seed (deterministic). Agents
never touch `Market` directly: they get a `MarketView` pinned to day t, which
raises `LookaheadError` on any read of a later day.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .universe import INDEX, N_ASSETS, SIM_PARAMS, TICKERS

REGIMES = ("calm", "normal", "stress")
_TRANSITION = {
    "calm": (0.990, 0.009, 0.001),
    "normal": (0.006, 0.988, 0.006),
    "stress": (0.000, 0.030, 0.970),
}
_VOL_MULT = {"calm": 0.75, "normal": 1.0, "stress": 2.0}
_EQ_DRIFT = {"calm": 0.08, "normal": 0.0, "stress": -0.35}   # annual add-on to the equity factor
_FACTOR_VOL = {"eq": 0.011, "rate": 0.0035, "gold": 0.009}   # daily, normal regime
_NU = 5.0                                                     # Student-t degrees of freedom

SCENARIOS = ("base", "crash", "rate_shock", "halt", "credit_event", "flash_crash",
             "stagflation", "combined")


class LookaheadError(RuntimeError):
    """An agent asked for data from the future."""


@dataclass
class Market:
    seed: int
    scenario: str
    horizon: int
    warmup: int
    prices: list[list[float]]          # [warmup + horizon][N_ASSETS]
    tradable: list[list[bool]]
    regimes: list[str]
    events: list[dict] = field(default_factory=list)

    def view(self, t: int) -> "MarketView":
        return MarketView(self, t)


class MarketView:
    """Read-only window on the market as of the close of day t (t >= -warmup)."""

    __slots__ = ("_m", "t")

    def __init__(self, market: Market, t: int):
        self._m = market
        self.t = t

    def _k(self, t: int) -> int:
        if t > self.t:
            raise LookaheadError(f"day {t} requested at day {self.t}")
        k = t + self._m.warmup
        if k < 0:
            raise IndexError(f"day {t} is before the start of history")
        return k

    def prices(self, t: int | None = None) -> list[float]:
        return list(self._m.prices[self._k(self.t if t is None else t)])

    def tradable(self, t: int | None = None) -> list[bool]:
        return list(self._m.tradable[self._k(self.t if t is None else t)])

    def returns(self, t: int | None = None) -> list[float]:
        t = self.t if t is None else t
        p1, p0 = self._m.prices[self._k(t)], self._m.prices[self._k(t - 1)]
        return [p1[i] / p0[i] - 1.0 for i in range(N_ASSETS)]

    @property
    def first_day(self) -> int:
        return -self._m.warmup


def _t_shock(rng: random.Random) -> float:
    """Unit-variance Student-t draw."""
    z = rng.gauss(0.0, 1.0)
    g = rng.gammavariate(_NU / 2.0, 2.0)
    return z / math.sqrt(g / _NU) * math.sqrt((_NU - 2.0) / _NU)


def _plan_events(scenario: str, horizon: int, rng: random.Random) -> list[dict]:
    """Stress events at seed-dependent days, so no fixed date can be overfitted."""
    def day(lo: float, hi: float) -> int:
        return rng.randint(int(lo * horizon), max(int(lo * horizon), int(hi * horizon) - 1))

    kinds = {
        "crash": [{"kind": "crash", "day": day(0.25, 0.6)}],
        "rate_shock": [{"kind": "rate_shock", "day": day(0.2, 0.7)}],
        "halt": [{"kind": "halt", "day": day(0.2, 0.7), "ticker": rng.choice(
            ["EQ_BANK_A", "EQ_IT_B", "EQ_SMALLCAP_F", "CORP_AAA"]), "length": 6}],
        "credit_event": [{"kind": "credit_event", "day": day(0.2, 0.7)}],
        "flash_crash": [{"kind": "flash_crash", "day": day(0.2, 0.8)}],
        "stagflation": [{"kind": "stagflation", "day": day(0.15, 0.4), "length": 160}],
    }
    if scenario == "base":
        return []
    if scenario == "combined":
        out = []
        for k in ("stagflation", "crash", "halt", "credit_event", "flash_crash", "rate_shock"):
            out.extend(kinds[k])
        return out
    if scenario not in kinds:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    return kinds[scenario]


def generate_market(seed: int, horizon: int = 504, scenario: str = "base",
                    warmup: int = 250) -> Market:
    rng = random.Random(f"market:{seed}:{scenario}")
    events = _plan_events(scenario, horizon, random.Random(f"events:{seed}:{scenario}"))
    by_day: dict[int, list[dict]] = {}
    for ev in events:
        by_day.setdefault(ev["day"], []).append(ev)

    params = [SIM_PARAMS[t] for t in TICKERS]
    total = warmup + horizon
    prices = [[100.0] * N_ASSETS]
    tradable = [[True] * N_ASSETS]
    regimes = ["normal"]
    regime = "normal"
    forced_stress_until = -10**9
    halted_until: dict[int, int] = {}
    pending_gap: dict[int, float] = {}
    flash_rebound: dict[int, float] = {}
    sqrt252 = math.sqrt(252.0)

    for k in range(1, total):
        t = k - warmup
        # regime chain
        u, acc = rng.random(), 0.0
        for nxt, p in zip(REGIMES, _TRANSITION[regime]):
            acc += p
            if u <= acc:
                regime = nxt
                break
        shock_eq = shock_rate = shock_gold = 0.0
        idio_jump = [0.0] * N_ASSETS
        for ev in by_day.get(t, ()):
            kind = ev["kind"]
            if kind == "crash":
                shock_eq -= 0.12
                forced_stress_until = t + 40
            elif kind == "rate_shock":
                shock_rate -= 0.05
            elif kind == "halt":
                i = INDEX[ev["ticker"]]
                halted_until[i] = t + ev["length"]
                pending_gap[i] = -0.18
            elif kind == "credit_event":
                i = INDEX["CORP_CREDIT"]
                idio_jump[i] -= 0.30
                halted_until[i] = t + 4
            elif kind == "flash_crash":
                shock_eq -= 0.08
                flash_rebound[t + 1] = 0.07
            elif kind == "stagflation":
                forced_stress_until = max(forced_stress_until, t + ev["length"])
                shock_rate -= 0.03
                shock_gold += 0.04
        shock_eq += flash_rebound.pop(t, 0.0)
        if t <= forced_stress_until:
            regime = "stress"
        m = _VOL_MULT[regime]
        f_eq = m * _FACTOR_VOL["eq"] * _t_shock(rng) + _EQ_DRIFT[regime] / 252.0 + shock_eq
        f_rate = m * _FACTOR_VOL["rate"] * _t_shock(rng) + shock_rate
        f_gold = m * _FACTOR_VOL["gold"] * _t_shock(rng) + shock_gold
        prev = prices[-1]
        row, trow = [0.0] * N_ASSETS, [True] * N_ASSETS
        for i, sp in enumerate(params):
            idio = _t_shock(rng)
            jump_u = rng.random()
            halted = halted_until.get(i, -10**9) >= t
            if halted:
                row[i] = prev[i]                 # stale price while halted
                trow[i] = False
                continue
            r = (sp.drift / 252.0 + sp.beta_eq * f_eq + sp.beta_rate * f_rate
                 + sp.beta_gold * f_gold + m * sp.idio_vol / sqrt252 * idio + idio_jump[i])
            if i in pending_gap and halted_until.get(i, -10**9) < t:
                r += pending_gap.pop(i)           # gap on the first day after a halt
            if regime == "stress" and sp.jump_prob and jump_u < sp.jump_prob:
                r -= 0.15
            row[i] = prev[i] * max(0.02, 1.0 + r)
        prices.append(row)
        tradable.append(trow)
        regimes.append(regime)
    return Market(seed, scenario, horizon, warmup, prices, tradable, regimes, events)
