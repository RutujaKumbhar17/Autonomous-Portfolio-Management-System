"""Compliance and execution under adversarial ("rogue PM") proposals."""
import dataclasses

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apms.agents import (ComplianceAgent, ExecutionAgent, MeanVariancePM, ResearchAgent,
                         UnapprovedBatchError)
from apms.book import Book, Order
from apms.clients import build_client
from apms.market import generate_market
from apms.rules import check_weights, portfolio_vol
from apms.universe import INDEX, INSTRUMENTS, N_ASSETS, TICKERS

MARKET = generate_market(11, horizon=60, scenario="crash")
VIEW = MARKET.view(0)
PRICES, TRADABLE = VIEW.prices(), VIEW.tradable()
_R = ResearchAgent()
_R.warm_start(VIEW)
EST = _R.estimates()

wild = st.floats(allow_nan=True, allow_infinity=True, width=64)


def _client(risk, exp=False, esg=frozenset(), restricted=frozenset(), legacy=(), cash=5e6):
    return build_client("X", risk, exp, cash, legacy=legacy, esg_exclusions=esg,
                        restricted=restricted)


def _book(client):
    units = [0.0] * N_ASSETS
    for tk, v in client.legacy:
        units[INDEX[tk]] += v / PRICES[INDEX[tk]]
    return Book(units, client.initial_cash)


legacy_st = st.lists(st.tuples(st.sampled_from(TICKERS), st.floats(0, 5e6)), max_size=5).map(tuple)


@settings(max_examples=120, deadline=None)
@given(st.integers(1, 5), st.booleans(), legacy_st,
       st.lists(wild, min_size=N_ASSETS + 1, max_size=N_ASSETS + 1),
       st.sampled_from([frozenset(), frozenset({"tobacco", "fossil"})]),
       st.floats(0, 3e6))
def test_rogue_proposal_never_produces_a_non_compliant_book(risk, exp, legacy, proposal, esg, wd):
    c = _client(risk, exp, esg, frozenset({"EQ_IT_A"}), legacy, cash=2e6)
    book = _book(c)
    comp = ComplianceAgent()
    rev = comp.review(c, book, PRICES, TRADABLE, EST.cov, proposal, 0, 0, withdrawal=wd)
    if rev.batch is None:
        return                                  # rejected: nothing trades
    new, _, status = ExecutionAgent(comp).execute(book, rev.batch)
    assert status == "FILLED"
    assert new.cash >= -1e-6
    assert all(u >= -1e-9 for u in new.units)
    for o in rev.batch.orders:
        assert not (o.qty > 0 and not c.eligible(INSTRUMENTS[o.idx])), "unsuitable buy"
    if not rev.blocked:
        assert check_weights(new.weights(PRICES), c, c.hard, EST.cov) == []


def test_unsuitable_and_excluded_buys_are_never_planned():
    c = _client(1, esg=frozenset({"tobacco"}))
    prop = [0.0] * (N_ASSETS + 1)
    prop[INDEX["EQ_SMALLCAP_F"]] = 0.6
    prop[INDEX["EQ_TOBACCO_A"]] = 0.4
    rev = ComplianceAgent().review(c, _book(c), PRICES, TRADABLE, EST.cov, prop, 0, 0)
    assert rev.repaired and rev.batch is not None
    bought = {o.ticker for o in rev.batch.orders if o.qty > 0}
    assert not bought & {"EQ_SMALLCAP_F", "EQ_TOBACCO_A"}


def test_ineligible_legacy_holding_is_sold():
    c = _client(1, legacy=(("EQ_SMALLCAP_F", 1e5),))
    book = _book(c)
    comp = ComplianceAgent()
    rev = comp.review(c, book, PRICES, TRADABLE, EST.cov, [0.0] * (N_ASSETS + 1), 0, 0)
    new, _, _ = ExecutionAgent(comp).execute(book, rev.batch)
    assert new.units[INDEX["EQ_SMALLCAP_F"]] == 0.0


def test_volatility_ceiling_holds_for_an_all_equity_proposal():
    c = _client(5, exp=True)
    prop = [1.0 if ins.asset_class == "EQUITY" else 0.0 for ins in INSTRUMENTS] + [0.0]
    rev = ComplianceAgent().review(c, _book(c), PRICES, TRADABLE, EST.cov, prop, 0, 0)
    assert portfolio_vol(rev.target, EST.cov) <= c.hard.max_vol


def test_execution_refuses_unapproved_and_tampered_batches_and_never_double_fills():
    c = _client(3)
    book = _book(c)
    comp = ComplianceAgent()
    ex = ExecutionAgent(comp)
    rev = comp.review(c, book, PRICES, TRADABLE, EST.cov, [0.1] * (N_ASSETS + 1), 0, 0)
    batch = rev.batch
    tampered = dataclasses.replace(batch, orders=batch.orders + (Order(INDEX["EQ_SMALLCAP_F"], 1e3, PRICES[INDEX["EQ_SMALLCAP_F"]]),))
    with pytest.raises(UnapprovedBatchError):
        ex.execute(book, tampered)
    forged = dataclasses.replace(batch, batch_id="X:0:99")
    with pytest.raises(UnapprovedBatchError):
        ex.execute(book, forged)
    once, _, s1 = ex.execute(book, batch)
    twice, cost, s2 = ex.execute(once, batch)
    assert (s1, s2) == ("FILLED", "DUPLICATE")
    assert twice is once and cost == 0.0 and ex.duplicates == 1


def test_withdrawal_is_capped_by_what_can_be_sold():
    c = _client(2, cash=1e5)
    comp = ComplianceAgent()
    rev = comp.review(c, _book(c), PRICES, TRADABLE, EST.cov, [0.0] * (N_ASSETS + 1), 0, 0,
                      withdrawal=1e9)
    assert rev.batch is not None and rev.batch.withdrawal < 1e5


def test_mean_variance_pm_stays_inside_soft_limits():
    pm = MeanVariancePM()
    for risk in range(1, 6):
        c = _client(risk, exp=True)
        book = _book(c)
        comp = ComplianceAgent()
        fmap = comp.feasible_map(c, book, PRICES, TRADABLE, book.nav(PRICES))
        w = pm.propose(c, EST, False, book.weights(PRICES), fmap)
        assert check_weights(w, c, c.soft, EST.cov) == []
