import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apms.allocator import InfeasibleError, Node, allocate, project_capped_simplex
from apms.clients import build_client
from apms.rules import check_weights, mandate_tree
from apms.universe import N_ASSETS, TICKERS

wild = st.floats(allow_nan=True, allow_infinity=True, width=64)


@given(st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=12), st.data())
def test_capped_simplex_is_feasible(v, data):
    n = len(v)
    lo = [data.draw(st.floats(0, 0.2)) for _ in range(n)]
    hi = [l + data.draw(st.floats(0, 1)) for l in lo]
    total = data.draw(st.floats(sum(lo), sum(hi))) if sum(hi) > sum(lo) else sum(lo)
    x = project_capped_simplex(v, lo, hi, total)
    assert abs(sum(x) - total) < 1e-9
    assert all(l - 1e-12 <= xi <= h + 1e-12 for xi, l, h in zip(x, lo, hi))


def test_capped_simplex_is_the_euclidean_projection():
    # interior solution is a uniform shift of v
    x = project_capped_simplex([0.5, 0.3, 0.1], [0, 0, 0], [1, 1, 1], 0.6)
    assert x == pytest.approx([0.4, 0.2, 0.0], abs=1e-12)


def test_capped_simplex_rejects_infeasible_total():
    with pytest.raises(InfeasibleError):
        project_capped_simplex([1, 1], [0, 0], [0.2, 0.2], 1.0)


def _client(risk=3, experienced=True, esg=frozenset(), restricted=frozenset()):
    return build_client("T", risk, experienced, 1e7, esg_exclusions=esg, restricted=restricted)


@settings(max_examples=150, deadline=None)
@given(st.integers(1, 5), st.booleans(), st.lists(wild, min_size=N_ASSETS + 1, max_size=N_ASSETS + 1),
       st.sampled_from([frozenset(), frozenset({"tobacco"}), frozenset({"tobacco", "fossil"})]),
       st.sampled_from([frozenset(), frozenset({"EQ_BANK_A"})]))
def test_any_vector_maps_into_the_mandate(risk, exp, desired, esg, restricted):
    c = _client(risk, exp, esg, restricted)
    tree = mandate_tree(c, c.soft, [0.0] * N_ASSETS, [10.0] * N_ASSETS)
    w = allocate(tree, desired)
    assert all(math.isfinite(x) for x in w)
    assert check_weights(w, c, c.soft) == []
    assert check_weights(w, c, c.hard) == []


def test_feasible_input_is_returned_unchanged():
    c = _client(4)
    tree = mandate_tree(c, c.soft, [0.0] * N_ASSETS, [10.0] * N_ASSETS)
    w = allocate(tree, [0.3] * (N_ASSETS + 1))
    assert allocate(mandate_tree(c, c.soft, [0.0] * N_ASSETS, [10.0] * N_ASSETS), w) == \
        pytest.approx(w, abs=1e-12)


def test_forced_position_relaxes_only_its_own_bounds():
    c = _client(2)
    lo = [0.0] * N_ASSETS
    hi = [10.0] * N_ASSETS
    k = TICKERS.index("EQ_SMALLCAP_F")      # unsuitable for risk 2 and halted at 4%
    lo[k] = hi[k] = 0.04
    tree = mandate_tree(c, c.soft, lo, hi)
    w = allocate(tree, [1.0] * (N_ASSETS + 1))
    assert w[k] == pytest.approx(0.04)
    rules = {v.rule for v in check_weights(w, c, c.hard)}
    assert rules == {"INELIGIBLE_HOLDING"}


def test_root_infeasible_raises():
    root = Node("P", 1, 1, children=[Node("a", 0, 0.3, leaf=0), Node("b", 0, 0.3, leaf=1)])
    with pytest.raises(InfeasibleError):
        allocate(root, [1, 1])


def test_policy_minimum_yields_to_forced_holdings():
    # forced risky holding of 70% (halted) and a 50% defensive minimum cannot both hold
    risky = Node("R", 0, 0.5, children=[Node("eq", 0.7, 0.7, leaf=0)])
    dfn = Node("D", 0.5, 1, children=[Node("bond", 0, 1, leaf=1), Node("cash", 0.0, 1, leaf=2)])
    root = Node("P", 1, 1, children=[risky, dfn])
    w = allocate(root, [0, 1, 0])
    assert w[0] == pytest.approx(0.7) and sum(w) == pytest.approx(1.0)
    assert root.relaxed or risky.relaxed
