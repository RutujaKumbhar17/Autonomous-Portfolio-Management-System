"""Performance and latency statistics (time-weighted, flow-adjusted)."""
from __future__ import annotations

import math

from .universe import RISK_FREE, TRADING_DAYS


def twr_returns(nav: list[float], flows: list[float], initial: float) -> list[float]:
    """Daily time-weighted returns. flows[t] is the external flow booked on day t
    (+ contribution, - withdrawal); nav[t] is after that flow."""
    out, prev = [], initial
    for v, f in zip(nav, flows):
        out.append((v - f) / prev - 1.0 if prev > 0 else 0.0)
        prev = v
    return out


def performance(nav: list[float], flows: list[float], initial: float) -> dict:
    r = twr_returns(nav, flows, initial)
    n = len(r)
    growth, level, peak, mdd = 1.0, 1.0, 1.0, 0.0
    for x in r:
        growth *= 1.0 + x
        level *= 1.0 + x
        peak = max(peak, level)
        mdd = max(mdd, 1.0 - level / peak)
    ann = growth ** (TRADING_DAYS / n) - 1.0 if n else 0.0
    mean = sum(r) / n if n else 0.0
    var = sum((x - mean) ** 2 for x in r) / (n - 1) if n > 1 else 0.0
    vol = math.sqrt(var * TRADING_DAYS)
    sharpe = (ann - RISK_FREE) / vol if vol > 1e-12 else 0.0
    return {"ann_return": ann, "ann_vol": vol, "sharpe": sharpe, "max_drawdown": mdd}


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def sign_test_p(wins: int, n: int) -> float:
    """One-sided exact binomial p-value for P(win) > 0.5."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n
