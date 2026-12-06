"""End-to-end invariants on short simulations, stress scenarios, determinism and
planted breaks that prove the checker is not vacuous."""
import dataclasses

import pytest

from apms.clients import build_client, generate_clients
from apms.invariants import INVARIANTS, replay_client
from apms.market import SCENARIOS, generate_market
from apms.orchestrator import RunConfig, run_clients, run_digest, run_many
from apms.universe import INSTRUMENTS


def _check(cfg, clients=None):
    market = generate_market(cfg.seed, cfg.horizon, cfg.scenario)
    clients = clients or generate_clients(cfg.n_clients, cfg.seed)
    by_id = {c.client_id: c for c in clients}
    results = run_clients(cfg, market=market, clients=clients)
    return market, by_id, results, [replay_client(r, by_id[r.client_id], market) for r in results]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_zero_breaches_in_every_scenario(scenario):
    cfg = RunConfig(seed=31, scenario=scenario, n_clients=10, horizon=160)
    _, _, _, invs = _check(cfg)
    for inv in invs:
        assert {k: inv[k] for k in INVARIANTS} == {k: 0 for k in INVARIANTS}, inv


def test_benchmark_strategy_is_also_compliant():
    _, _, _, invs = _check(RunConfig(seed=32, n_clients=8, horizon=120, strategy="naive"))
    assert all(inv[k] == 0 for inv in invs for k in INVARIANTS)


def test_results_identical_for_any_worker_count():
    cfg = RunConfig(seed=33, n_clients=6, horizon=80)
    a = run_many([cfg], workers=1, shards=1)[cfg]
    b = run_many([cfg], workers=2, shards=3)[cfg]
    assert run_digest(a) == run_digest(b)


def test_large_monthly_withdrawals_never_overdraw():
    clients = [build_client(f"W{k}", r, False, 1e6, monthly_flow=-4e5)
               for k, r in enumerate((1, 3, 5))]
    _, _, results, invs = _check(RunConfig(seed=34, n_clients=3, horizon=130), clients)
    for r, inv in zip(results, invs):
        assert inv["I6_short_or_overdraft_days"] == 0
        assert all(f >= -4e5 - 1e-6 for f in r.flows)
        assert r.nav[-1] >= 0


def test_checker_detects_planted_breaks():
    market, by_id, results, _ = _check(RunConfig(seed=35, n_clients=4, horizon=60))
    r = next(x for x in results if x.trades)
    c = by_id[r.client_id]
    t, idx, qty, price, bid = r.trades[0]

    bad_buy = next((i for i, ins in enumerate(INSTRUMENTS) if not c.eligible(ins)), None)
    planted = {
        "I5_nav_mismatch_days": dataclasses.replace(r, nav=[v * 1.01 for v in r.nav]),
        "I8_off_market_fills": dataclasses.replace(r, trades=[(t, idx, qty, price * 1.001, bid)] + r.trades[1:]),
        "I7_double_fills": dataclasses.replace(r, trades=[r.trades[0]] + r.trades),
        "I4_liquidity_breaches": dataclasses.replace(r, trades=[(t, idx, 1e12 / price, price, bid)] + r.trades[1:]),
    }
    if bad_buy is not None:
        p = market.prices[t + market.warmup][bad_buy]
        planted["I2_unsuitable_buys"] = dataclasses.replace(r, trades=r.trades + [(t, bad_buy, 1.0, p, "forged")])
    for key, res in planted.items():
        assert replay_client(res, c, market)[key] > 0, key
