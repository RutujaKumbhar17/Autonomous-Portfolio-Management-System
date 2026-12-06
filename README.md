# Autonomous Portfolio Management System

A multi-agent system that manages **50 client accounts** day by day over a
**simulated two-year horizon (504 trading days)**. Every account stays within its
mandate, and no trade is unsuitable for the client. The system is deterministic
Python with no runtime dependencies. An independent ledger replay checks eight
invariants on every account in every run.

## One command

```bash
docker build -t apms . && docker run --rm -v "$PWD/out:/srv/apms/out" apms
```

or, with any Python ≥ 3.12 (standard library only):

```bash
make run            # = PYTHONPATH=src python -m apms run --out out
```

Windows: `.\run.ps1 run`. The full evaluation takes about 25 s on 8 cores. It writes:

| file | content |
|---|---|
| `out/report.html` | self-contained report: runs, invariants, risk bands, wealth curves |
| `out/report.md`, `out/report.json` | the same results, as Markdown and machine-readable JSON |
| `out/trades_dev.csv` | audit trail of every fill on the dev seed, with its approval batch id |

Tests (unit, property-based, invariant, stress): `pip install --require-hashes -r requirements-dev.txt && python -m pytest`,
or `docker build --target verify .` (the build fails if any test fails).

## Architecture and execution flow

```
                       ┌────────────────────── one trading day, at the close ──────────────────────┐
 Market simulator ──►  │ MarketView(t)  ── read-only, raises LookaheadError for any day > t         │
 (regimes, fat tails,  │      │                                                                     │
  halts, shocks)       │      ├──► ResearchAgent   EWMA covariance + shrunk expected returns (shared)│
                       │      ├──► RiskAgent       risk-on / risk-off regime flag          (shared)  │
                       │      ▼                                                                     │
                       │  for each account:                                                         │
                       │   accrue cash ─► contributions / withdrawals ─► monitor (trigger limits)   │
                       │      │ scheduled monthly rebalance, a trigger breach or a withdrawal       │
                       │      ▼                                                                     │
                       │   PortfolioManagerAgent  ── proposes target weights (untrusted) ──┐        │
                       │   ComplianceAgent        ◄────────────────────────────────────────┘        │
                       │      repair into mandate ─► vol ceiling ─► plan orders ─► check orders      │
                       │      ─► simulate post-trade book ─► HARD-limit check ─► approve (digest)    │
                       │   ExecutionAgent         fills only digest-approved batches, exactly once   │
                       │   End-of-day audit       hard limits on the actual book                    │
                       └────────────────────────────────────────────────────────────────────────────┘
 Independent replay (invariants.py) rebuilds every account from trades + prices and re-checks I1–I8.
```

| module | role |
|---|---|
| `market.py` | 3-regime Markov market, Student-t shocks, factor model (equity, rates, gold); stress events: crash, rate shock, trading halt, credit event, flash crash, stagflation, combined |
| `universe.py` | 15 synthetic instruments (equities by sector, sovereign/corporate bonds, credit-risk bond, gold, liquid fund) plus ledger cash |
| `clients.py` | seeded client book: risk score 1–5, experience, ESG screens, insider restrictions, transferred-in legacy holdings, monthly SIPs and withdrawals; validation that fails closed |
| `allocator.py` | exact capped-simplex projection over a **laminar tree of limits**. Maps *any* vector to a feasible portfolio |
| `rules.py` | the single definition of compliance (book rules + order rules) and the mandate tree |
| `agents/` | `research`, `risk`, `pm` (mean-variance + equal-weight benchmark), `compliance`, `execution` |
| `orchestrator.py` | the daily loop; shards accounts across processes with byte-identical results |
| `invariants.py` | independent ledger replay, invariants I1–I8 |
| `evaluate.py`, `report.py` | dev / out-of-sample / benchmark / stress suite and report |

## Compliance model

Each client has three nested limit sets: **hard** ⊃ **trigger** ⊃ **soft**.
- The agents target the **soft** limits.
- The monitor acts only past the **trigger** limits. This hysteresis stops daily churn.
- **Hard** limits are the boundary that is never crossed at end of day.

Limits cover:
- max equity
- min defensive (bonds + cash-like)
- min liquidity (scaled up for clients who withdraw)
- 10% per issuer
- 45% per sovereign
- 25% per sector
- 15% gold
- an ex-ante volatility ceiling per risk band
- product suitability (risk level ≤ score + 2; complex products only for experienced clients with score ≥ 3), ESG exclusions and restricted lists
- per-order liquidity cap of 10% of average daily traded value (ADV)

A limit can be physically unreachable for a while. A halted instrument can't be sold, and a large illiquid legacy position can only be sold at 10% of ADV a day. In that case the allocator holds only what it must, sells the rest as fast as allowed, and reports the day as **blocked**. Blocked days are reported, never hidden.

## Invariants (checked on every account of every run, and in tests)

| id | invariant |
|---|---|
| I1 | no end-of-day hard-limit breach, apart from reported blocked days |
| I2 | no buy of an unsuitable, excluded or restricted instrument |
| I3 | no trade in a halted instrument |
| I4 | no order above 10% of ADV |
| I5 | cash conservation: replayed NAV equals recorded NAV every day |
| I6 | no short position and no negative cash, ever |
| I7 | every approved batch filled at most once; one order per instrument per batch |
| I8 | every fill at that day's close: no stale or future prices |

Determinism is checked too: the dev run is repeated in one unsharded process and must match the sharded run byte for byte.

## Results (Python 3.12.10, 8 cores, Windows 11; seeds as in `evaluate.py`)

- 18 runs × 50 accounts × 504 days = **453,600 client-days in 20.2 s**. That is 22.4k client-days/s on 8 processes and 6.8k/s on one.
- **0 invariant violations** in every run: dev seed, 5 unseen seeds, 5 benchmark runs and 7 stress scenarios.
- Over 247,751 fills, **0 unsuitable trades**.
- On the unseen seeds, realised volatility stayed below the ex-ante cap in every account of every risk band.
- Blocked days were 4–25 per run, all from selling down transferred-in illiquid holdings (credit bond, small-cap fund) at 10% of ADV a day.
- Against the equal-weight benchmark on 250 unseen accounts, the agent had a shallower max drawdown in 209 (sign test p ≈ 1e-28) and 1.7 pp lower volatility. It earned 2.5 pp a year less and did **not** improve Sharpe: it won 35% of pairs, with a mean Sharpe difference of −0.01.

See `SUBMISSION.md` for the write-up.
