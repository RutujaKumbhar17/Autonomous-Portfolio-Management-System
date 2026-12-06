"""Daily multi-agent loop for a set of client accounts.

Each trading day, at the close:
  market -> research + risk (shared, once per day)
  for each client: accrue cash -> cash flows -> monitor -> [PM proposes ->
  compliance approves/repairs/rejects -> execution fills] -> end-of-day audit.

Accounts are independent, so the book of 50 clients is sharded across
processes. Every worker regenerates the same market from the seed, so results
are byte-identical for any worker count.
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field

from .agents import (ComplianceAgent, EqualWeightPM, ExecutionAgent, MeanVariancePM,
                     ResearchAgent, RiskAgent)
from .book import Book
from .clients import Client, generate_clients
from .market import Market, generate_market
from .metrics import performance
from .rules import check_weights
from .universe import CASH_RATE, INDEX, N_ASSETS, TRADING_DAYS

REBALANCE_EVERY = 21          # monthly
MIN_TURNOVER = 0.03           # skip a scheduled rebalance that moves < 3% of the book


@dataclass(frozen=True)
class RunConfig:
    seed: int = 7
    scenario: str = "base"
    n_clients: int = 50
    horizon: int = 504        # two years of trading days
    strategy: str = "agent"   # "agent" (mean-variance) or "naive" (equal-weight benchmark)


@dataclass
class ClientResult:
    client_id: str
    risk_score: int
    initial_value: float
    nav: list[float]
    flows: list[float]
    trades: list[tuple] = field(default_factory=list)     # (t, idx, qty, price, batch_id)
    costs: float = 0.0
    traded_value: float = 0.0
    decisions: int = 0
    repairs: int = 0
    rejections: int = 0
    blocked_days: int = 0
    breaches: list[tuple] = field(default_factory=list)   # (t, rule, subject, value, limit, blocked)
    decision_us: list[float] = field(default_factory=list)
    perf: dict = field(default_factory=dict)


def _initial_book(client: Client, prices: list[float]) -> Book:
    units = [0.0] * N_ASSETS
    for tk, val in client.legacy:
        units[INDEX[tk]] += val / prices[INDEX[tk]]
    return Book(units, client.initial_cash)


def run_clients(cfg: RunConfig, client_ids: list[str] | None = None,
                market: Market | None = None,
                clients: list[Client] | None = None) -> list[ClientResult]:
    market = market or generate_market(cfg.seed, cfg.horizon, cfg.scenario)
    clients = clients if clients is not None else generate_clients(cfg.n_clients, cfg.seed)
    if client_ids is not None:
        wanted = set(client_ids)
        clients = [c for c in clients if c.client_id in wanted]
    pm = MeanVariancePM() if cfg.strategy == "agent" else EqualWeightPM()
    research, risk = ResearchAgent(), RiskAgent()
    compliance = ComplianceAgent()
    execution = ExecutionAgent(compliance)
    view0 = market.view(0)
    research.warm_start(view0)
    risk.warm_start(view0)

    p0 = view0.prices()
    books = {c.client_id: _initial_book(c, p0) for c in clients}
    results = {c.client_id: ClientResult(c.client_id, c.risk_score, books[c.client_id].nav(p0),
                                         [0.0] * market.horizon, [0.0] * market.horizon)
               for c in clients}
    daily_cash = (1.0 + CASH_RATE) ** (1.0 / TRADING_DAYS) - 1.0

    for t in range(market.horizon):
        view = market.view(t)
        if t > 0:
            r = view.returns()
            research.observe(r)
            risk.observe(r)
        est = research.estimates()
        prices, tradable = view.prices(), view.tradable()
        scheduled = t % REBALANCE_EVERY == 0
        for c in clients:
            res, book = results[c.client_id], books[c.client_id]
            if t > 0 and book.cash > 0:
                book.cash *= 1.0 + daily_cash
            withdrawal = 0.0
            if scheduled and t > 0 and c.monthly_flow:
                if c.monthly_flow > 0:
                    book.cash += c.monthly_flow
                    res.flows[t] += c.monthly_flow
                else:
                    withdrawal = -c.monthly_flow
            w = book.weights(prices)
            soft_breach = bool(check_weights(w, c, c.trigger, est.cov))
            blocked = False
            if scheduled or soft_breach or withdrawal:
                t0 = time.perf_counter()
                nav = book.nav(prices)
                basis = nav - compliance.payable_withdrawal(book, prices, tradable, withdrawal)
                fmap = compliance.feasible_map(c, book, prices, tradable, basis)
                proposal = pm.propose(c, est, risk.risk_off, w, fmap)
                move = 0.5 * sum(abs(a - b) for a, b in zip(proposal, w))
                if soft_breach or withdrawal or move >= MIN_TURNOVER or t == 0:
                    rev = compliance.review(c, book, prices, tradable, est.cov, proposal, t,
                                            res.decisions, withdrawal,
                                            min_trade=max(1000.0, 5e-4 * nav))
                    res.decisions += 1
                    res.repairs += rev.repaired
                    blocked = rev.blocked
                    if rev.batch is None:
                        res.rejections += 1
                    else:
                        book, cost, _ = execution.execute(book, rev.batch)
                        books[c.client_id] = book
                        res.costs += cost
                        res.flows[t] -= rev.batch.withdrawal
                        for o in rev.batch.orders:
                            res.trades.append((t, o.idx, o.qty, o.price, rev.batch.batch_id))
                            res.traded_value += abs(o.value)
                res.decision_us.append((time.perf_counter() - t0) * 1e6)
            res.blocked_days += blocked
            for v in check_weights(book.weights(prices), c, c.hard, est.cov):
                res.breaches.append((t, v.rule, v.subject, v.value, v.limit, blocked))
            res.nav[t] = book.nav(prices)

    out = []
    for c in clients:
        res = results[c.client_id]
        res.perf = performance(res.nav, res.flows, res.initial_value)
        res.perf["turnover_pa"] = res.traded_value / max(1e-9, sum(res.nav) / len(res.nav)) \
            * TRADING_DAYS / market.horizon
        out.append(res)
    return out


def _job(args: tuple[RunConfig, list[str]]) -> list[dict]:
    cfg, ids = args
    from .invariants import replay_client   # local import keeps workers light
    market = generate_market(cfg.seed, cfg.horizon, cfg.scenario)
    clients = {c.client_id: c for c in generate_clients(cfg.n_clients, cfg.seed)}
    out = []
    for res in run_clients(cfg, ids, market, list(clients[i] for i in ids)):
        d = asdict(res)
        d["invariants"] = replay_client(res, clients[res.client_id], market)
        d["digest"] = client_digest(res)
        out.append(d)
    return out


def client_digest(res: ClientResult) -> str:
    payload = repr(([round(x, 6) for x in res.nav],
                    [(t, i, round(q, 9), round(p, 9)) for t, i, q, p, _ in res.trades]))
    return hashlib.sha256(payload.encode()).hexdigest()


def run_many(cfgs: list[RunConfig], workers: int = 1, shards: int = 4) -> dict[RunConfig, list[dict]]:
    """Run several configurations, each sharded by client, on a process pool."""
    jobs = []
    for cfg in cfgs:
        ids = [f"C{k + 1:03d}" for k in range(cfg.n_clients)]
        size = max(1, -(-len(ids) // shards))
        jobs.extend((cfg, ids[i:i + size]) for i in range(0, len(ids), size))
    if workers <= 1:
        parts = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_job, jobs))
    merged: dict[RunConfig, list[dict]] = {cfg: [] for cfg in cfgs}
    for (cfg, _), part in zip(jobs, parts):
        merged[cfg].extend(part)
    for cfg in cfgs:
        merged[cfg].sort(key=lambda d: d["client_id"])
    return merged


def run_digest(results: list[dict]) -> str:
    h = hashlib.sha256()
    for d in results:
        h.update(d["digest"].encode())
    return h.hexdigest()
