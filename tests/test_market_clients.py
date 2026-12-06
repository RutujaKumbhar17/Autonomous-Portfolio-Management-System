import math

import pytest

from apms.clients import ClientValidationError, build_client, generate_clients
from apms.market import SCENARIOS, LookaheadError, generate_market
from apms.universe import INDEX, INSTRUMENTS


def test_view_refuses_future_data():
    m = generate_market(3, horizon=30)
    v = m.view(10)
    v.prices(10)
    v.returns(10)
    with pytest.raises(LookaheadError):
        v.prices(11)
    with pytest.raises(LookaheadError):
        v.returns(11)
    with pytest.raises(LookaheadError):
        v.tradable(29)


def test_market_is_deterministic_and_seed_dependent():
    a, b = generate_market(5, 100), generate_market(5, 100)
    assert a.prices == b.prices and a.regimes == b.regimes
    assert generate_market(6, 100).prices != a.prices


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_generates_finite_positive_prices(scenario):
    m = generate_market(9, 200, scenario)
    assert all(p > 0 and math.isfinite(p) for row in m.prices for p in row)


def test_halted_instrument_has_stale_price_and_is_untradable():
    m = generate_market(4, 200, "halt")
    ev = m.events[0]
    k, i = ev["day"] + m.warmup, INDEX[ev["ticker"]]
    assert not m.tradable[k][i]
    assert m.prices[k][i] == m.prices[k - 1][i]


@pytest.mark.parametrize("kwargs", [
    dict(risk_score=0), dict(risk_score=6), dict(initial_cash=float("nan")),
    dict(initial_cash=-1.0), dict(legacy=(("NOT_A_TICKER", 1.0),)),
    dict(legacy=(("GSEC_3Y", float("inf")),)), dict(monthly_flow=float("nan")),
    dict(restricted=frozenset({"NOPE"})), dict(initial_cash=0.0),
])
def test_malformed_onboarding_is_rejected(kwargs):
    base = dict(client_id="BAD", risk_score=3, experienced=False, initial_cash=1e6)
    base.update(kwargs)
    with pytest.raises(ClientValidationError):
        build_client(**base)


def test_suitability_rules():
    novice = build_client("A", 5, False, 1e6)
    expert = build_client("B", 3, True, 1e6, esg_exclusions=frozenset({"fossil"}),
                          restricted=frozenset({"EQ_BANK_A"}))
    cautious = build_client("C", 1, True, 1e6)
    ins = {i.ticker: i for i in INSTRUMENTS}
    assert not novice.eligible(ins["CORP_CREDIT"])        # complex product, no experience
    assert expert.eligible(ins["CORP_CREDIT"])
    assert not expert.eligible(ins["EQ_ENERGY_A"])        # ESG screen
    assert not expert.eligible(ins["EQ_BANK_A"])          # insider restriction
    assert not cautious.eligible(ins["EQ_BANK_B"])        # product risk 4 > 1 + 2
    assert cautious.eligible(ins["GOLD_ETF"])


def test_limits_are_nested_soft_inside_trigger_inside_hard():
    for c in generate_clients(50, 1):
        h, t, s = c.hard, c.trigger, c.soft
        for f in ("max_equity", "max_single", "max_sector", "max_gold", "max_vol", "max_sovereign"):
            assert getattr(s, f) < getattr(t, f) < getattr(h, f)
        for f in ("min_defensive", "min_liquidity"):
            assert getattr(s, f) > getattr(t, f) > getattr(h, f) or getattr(h, f) >= 0.98
