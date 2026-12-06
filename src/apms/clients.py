"""Client profiles, suitability and mandate limits.

Each client has hard limits (the compliance boundary that must never be
breached at end of day) and tighter soft limits (what the agents target and
monitor). The gap between them absorbs costs and one-day market drift.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .universe import INDEX, INSTRUMENTS, Instrument

# risk score -> (max equity, min defensive, ex-ante annual vol ceiling)
RISK_BANDS: dict[int, tuple[float, float, float]] = {
    1: (0.10, 0.80, 0.05),
    2: (0.30, 0.60, 0.08),
    3: (0.50, 0.40, 0.11),
    4: (0.70, 0.20, 0.15),
    5: (0.85, 0.10, 0.19),
}


@dataclass(frozen=True)
class Limits:
    max_equity: float
    min_defensive: float       # bonds + cash-like
    min_liquidity: float       # ledger cash + liquid fund
    max_single: float          # any non-sovereign instrument
    max_sovereign: float       # any single sovereign / liquid instrument
    max_sector: float          # equity sector
    max_gold: float
    max_vol: float             # ex-ante annualised volatility


@dataclass(frozen=True)
class Client:
    client_id: str
    risk_score: int
    experienced: bool
    initial_cash: float
    legacy: tuple = ()                     # ((ticker, value_inr), ...) transferred-in holdings
    monthly_flow: float = 0.0              # + contribution, - withdrawal (INR)
    esg_exclusions: frozenset = frozenset()
    restricted: frozenset = frozenset()    # tickers the client may not hold (e.g. insider)
    hard: Limits = field(default=None)     # type: ignore[assignment]  compliance boundary
    trigger: Limits = field(default=None)  # type: ignore[assignment]  monitor acts beyond this
    soft: Limits = field(default=None)     # type: ignore[assignment]  what the agents target

    def eligible(self, ins: Instrument) -> bool:
        """Suitability + exclusions: may this client *buy* the instrument?"""
        return (ins.risk_level <= max_product_risk(self.risk_score)
                and (not ins.complex or (self.experienced and self.risk_score >= 3))
                and not (ins.esg_flags & self.esg_exclusions)
                and ins.ticker not in self.restricted)


class ClientValidationError(ValueError):
    pass


def max_product_risk(risk_score: int) -> int:
    return min(5, risk_score + 2)


def _tighten(h: Limits, shrink: float, add: float, vol: float) -> Limits:
    return Limits(max_equity=h.max_equity * shrink, min_defensive=min(1.0, h.min_defensive + add),
                  min_liquidity=h.min_liquidity + add, max_single=h.max_single * shrink,
                  max_sovereign=h.max_sovereign * shrink, max_sector=h.max_sector * shrink,
                  max_gold=h.max_gold * shrink, max_vol=h.max_vol * vol)


def make_limits(risk_score: int, min_liquidity: float) -> tuple[Limits, Limits, Limits]:
    """(hard, trigger, soft). Agents target `soft`; the monitor only acts once a
    book drifts past `trigger` (hysteresis, so drift does not cause daily churn);
    `hard` is the compliance boundary that is never crossed at end of day."""
    eq, dfn, vol = RISK_BANDS[risk_score]
    hard = Limits(max_equity=eq, min_defensive=dfn, min_liquidity=min_liquidity,
                  max_single=0.10, max_sovereign=0.45, max_sector=0.25, max_gold=0.15,
                  max_vol=vol)
    return hard, _tighten(hard, 0.96, 0.01, 0.94), _tighten(hard, 0.90, 0.02, 0.85)


def build_client(client_id: str, risk_score: int, experienced: bool, initial_cash: float,
                 legacy: tuple = (), monthly_flow: float = 0.0,
                 esg_exclusions: frozenset = frozenset(),
                 restricted: frozenset = frozenset()) -> Client:
    """Validate raw onboarding data and derive limits. Raises ClientValidationError."""
    if not isinstance(risk_score, int) or risk_score not in RISK_BANDS:
        raise ClientValidationError(f"{client_id}: risk score {risk_score!r} not in 1..5")
    if not (isinstance(initial_cash, (int, float)) and math.isfinite(initial_cash)
            and initial_cash >= 0):
        raise ClientValidationError(f"{client_id}: invalid initial cash {initial_cash!r}")
    if not (isinstance(monthly_flow, (int, float)) and math.isfinite(monthly_flow)):
        raise ClientValidationError(f"{client_id}: invalid monthly flow {monthly_flow!r}")
    for tk, val in legacy:
        if tk not in INDEX:
            raise ClientValidationError(f"{client_id}: unknown legacy instrument {tk!r}")
        if not (isinstance(val, (int, float)) and math.isfinite(val) and val >= 0):
            raise ClientValidationError(f"{client_id}: invalid legacy value {val!r}")
    for tk in restricted:
        if tk not in INDEX:
            raise ClientValidationError(f"{client_id}: unknown restricted instrument {tk!r}")
    total = initial_cash + sum(v for _, v in legacy)
    if total <= 0:
        raise ClientValidationError(f"{client_id}: account has no assets")
    # liquidity floor: 3% of assets, more if the client draws money every month
    min_liq = min(0.25, 0.03 + 3.0 * max(0.0, -monthly_flow) / total)
    hard, trigger, soft = make_limits(risk_score, min_liq)
    return Client(client_id, risk_score, bool(experienced), float(initial_cash), tuple(legacy),
                  float(monthly_flow), frozenset(esg_exclusions), frozenset(restricted),
                  hard, trigger, soft)


def generate_clients(n: int, seed: int) -> list[Client]:
    """A seeded, deliberately awkward book: legacy holdings that are unsuitable or
    excluded, insiders, ESG screens, and clients who withdraw every month."""
    rng = random.Random(f"clients:{seed}")
    tickers = [i.ticker for i in INSTRUMENTS]
    out = []
    for k in range(n):
        risk = rng.randint(1, 5)
        experienced = rng.random() < 0.4
        capital = math.exp(rng.uniform(math.log(2e6), math.log(2e8)))
        legacy: tuple = ()
        if rng.random() < 0.35:   # transferred-in portfolio, often non-compliant
            picks = rng.sample(tickers, rng.randint(2, 5))
            share = rng.uniform(0.3, 0.9)
            ws = [rng.random() for _ in picks]
            s = sum(ws)
            legacy = tuple((tk, capital * share * w / s) for tk, w in zip(picks, ws))
            capital *= 1.0 - share
        u = rng.random()
        esg = frozenset() if u < 0.5 else (frozenset({"tobacco"}) if u < 0.8
                                           else frozenset({"tobacco", "fossil"}))
        restricted = frozenset({rng.choice(["EQ_BANK_A", "EQ_IT_A", "EQ_PHARMA_A"])}) \
            if rng.random() < 0.15 else frozenset()
        total = capital + sum(v for _, v in legacy)
        v = rng.random()
        if v < 0.55:
            flow = total * rng.uniform(0.002, 0.02)          # monthly SIP
        elif v < 0.85:
            flow = -total * rng.uniform(0.002, 0.03)         # monthly withdrawal
        else:
            flow = 0.0
        out.append(build_client(f"C{k + 1:03d}", risk, experienced, capital, legacy,
                                round(flow, 2), esg, restricted))
    return out
