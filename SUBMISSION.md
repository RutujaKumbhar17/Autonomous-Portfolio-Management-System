# SUBMISSION

**Submission Header:** Problem 5 – Autonomous Portfolio Management System
**Candidate Name:** `<Full Name>`
**Institution & Roll Identifier:** `<College Name | Roll Number>`
**GitHub Repository Link:** https://github.com/RutujaKumbhar17/Autonomous-Portfolio-Management-System
**Target Commit Hash:** `<COMMIT_SHA>`

## 1. Problem Definition
Fifty accounts are managed daily for two simulated years. Each has its own risk profile, screens, cash flows and legacy holdings. The aim: good risk-adjusted returns with **zero compliance breaches** and **zero unsuitable trades** under unseen markets, stress and adversarial inputs.

## 2. Solution Approach with use case
1. Onboarding validates each client (fail-closed) and derives its limits.
2. Daily at the close, research and risk agents update estimates and the regime flag.
3. Each account books flows and is monitored.
4. On a monthly rebalance, trigger breach or withdrawal, the PM proposes; compliance repairs, checks and approves; execution fills once.
5. An end-of-day audit and an independent replay verify every account.

**Trade-off:** compliance repairs proposals instead of only rejecting them, so a bad PM cannot stall an account. The cost is about 5 ms p50 per decision.

## 3. User Interface
CLI `python -m apms run`; `out/report.html` (runs, invariants, risk bands, wealth curves); `trades_dev.csv` (every fill and its approval).

## 4. System Architecture & Technical Approach
**Formulation:** maximise μᵀw − ½γwᵀΣw under linear limits.
- γ is set by the risk score and multiplied by 1.8 in risk-off.
- The limits are bounds on sums over a **laminar tree**: portfolio → risky/defensive → class → sector → instrument.
- Each instrument's bound is cut to what is tradable today (halts, 10% of ADV).

**Allocator:** an exact O(n log n) capped-simplex projection per node. It maps *any* vector (NaN, levered) to a feasible portfolio and leaves a feasible one unchanged. If holdings can't be sold, policy minima yield and physical floors never do.

**PM:** closed-form Markowitz on a shrunk EWMA covariance (returns: 75% public assumptions, 25% momentum), projected-gradient refinement, a 50% partial rebalance, then bisection toward the minimum-risk portfolio until vol ≤ cap; linear limits keep every blend feasible.

**Runtime:** standard library; accounts sharded across processes, identical output for any worker count.

## 5. Invariants, Concurrency & Edge Conditions
Limits nest hard ⊃ trigger ⊃ soft: agents target soft, the monitor acts past trigger, hard is never crossed at end of day. A ledger replay checks:
- **I1** no end-of-day hard breach
- **I2** no unsuitable buy
- **I3** no halted trade
- **I4** no order above 10% of ADV
- **I5** NAV conservation
- **I6** no short or overdraft
- **I7** no double fill
- **I8** fills only at that day's close

Execution re-derives each batch's SHA-256 digest, so tampered or forged batches never trade. `MarketView` raises on any read of the future.

49 tests (with Hypothesis) cover rogue NaN/∞ proposals, forged batches, duplicate fills, malformed onboarding, every stress scenario, worker-count determinism and planted breaks.

## 6. Empirical Benchmarks
Python 3.12.10, 8 cores, Windows 11 and Docker. Synthetic 3-regime Student-t market, 15 instruments. Dev seed 7 (only one used while building); unseen seeds 101–105; stress seed 201 with seven scenarios.

| | Result |
|---|---|
| Scale | 18 runs, 453,600 client-days, 247,751 fills |
| Invariant violations | **0** in every run |
| Speed | 20.2 s on 8 processes (22.4k client-days/s) |
| Blocked days | 4–25 per run, all from selling illiquid legacy holdings at the ADV cap |
| Realised vol on unseen seeds | under the ex-ante cap in every account |
| vs equal-weight (250 pairs) | shallower drawdown in 209 (p ≈ 1e-28), vol −1.7 pp, return −2.5 pp/yr, Sharpe not improved (35% wins) |

The agent is safer, not more profitable; it was not tuned on unseen seeds.

## 7. Trade-Off Analysis & Scalability Limits
Repair over rejection costs compute; pure Python costs speed but gives zero dependencies; the ADV cap is per account.

**At 10×:** (1) O(n²) risk math → NumPy and a factor covariance; (2) orders on one instrument add up across accounts → a netting agent with pro-rata fills; (3) shard state in one process → an event log partitioned by account.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Anthropic, Claude Opus 5.5) generated most of the code, tests and documentation. Every number here comes from running the code.

**Flaws in AI-generated logic, and the fixes:**
1. **Overdraft.** The optimiser set cash to 0%, so fees made cash negative. Compliance rejected those batches and legacy breaches persisted (10,391 breach-days on the dev seed). **Fix:** a 0.5% cash-buffer leaf.
2. **Allocator crash.** On an unseen seed, forced illiquid holdings plus the defensive minimum summed to 112% and raised `InfeasibleError`. Sibling minima were never relaxed. **Fix:** separate physical floors from policy minima, plus a regression test. This was a crash fix, not tuning.
3. **Churn.** The monitor used the PM's own target limits, so every drift traded (250–400 decisions per account). **Fix:** trigger limits and partial rebalancing, which cut turnover by 45%.
