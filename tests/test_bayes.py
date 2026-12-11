"""Bayesian network tests.

The central test is :func:`test_variable_elimination_matches_enumeration`.
Variable elimination is fiddly -- factor alignment, elimination order,
normalisation -- and a subtly wrong implementation produces plausible numbers
rather than an exception. The only defence is a slow, obviously-correct
reference implementation to check it against.
"""

from __future__ import annotations

import numpy as np
import pytest

from counterpoint.bayes import BayesNetwork, Factor, Node, build_network, load_priors
from counterpoint.bayes.build import demand_node, ordered_logit, stockout_node
from counterpoint.bayes.sensitivity import decision_threshold, sweep, tornado


@pytest.fixture
def sprinkler() -> BayesNetwork:
    """The textbook network, small enough to enumerate exhaustively."""
    network = BayesNetwork()
    network.add(Node("Cloudy", ("no", "yes"), (), np.array([0.5, 0.5])))
    network.add(
        Node("Sprinkler", ("no", "yes"), ("Cloudy",), np.array([[0.5, 0.5], [0.9, 0.1]]))
    )
    network.add(
        Node("Rain", ("no", "yes"), ("Cloudy",), np.array([[0.8, 0.2], [0.2, 0.8]]))
    )
    network.add(
        Node(
            "WetGrass",
            ("no", "yes"),
            ("Sprinkler", "Rain"),
            np.array([[[1.0, 0.0], [0.1, 0.9]], [[0.1, 0.9], [0.01, 0.99]]]),
        )
    )
    network.validate()
    return network


# -- factor algebra ---------------------------------------------------------

def test_factor_multiply_aligns_shared_variables() -> None:
    cardinality = {"A": 2, "B": 3}
    a = Factor(("A",), np.array([0.3, 0.7]), cardinality)
    b = Factor(("A", "B"), np.arange(6, dtype=float).reshape(2, 3), cardinality)
    product = a.multiply(b)
    assert product.variables == ("A", "B")
    np.testing.assert_allclose(product.table[0], 0.3 * np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(product.table[1], 0.7 * np.array([3.0, 4.0, 5.0]))


def test_factor_multiply_is_commutative() -> None:
    cardinality = {"A": 2, "B": 2, "C": 2}
    a = Factor(("A", "B"), np.random.default_rng(0).random((2, 2)), cardinality)
    b = Factor(("B", "C"), np.random.default_rng(1).random((2, 2)), cardinality)
    left = a.multiply(b)
    right = b.multiply(a)
    shared = sorted(left.variables)
    np.testing.assert_allclose(
        left._aligned(shared, cardinality), right._aligned(shared, cardinality)
    )


def test_marginalising_every_variable_recovers_the_total() -> None:
    cardinality = {"A": 2, "B": 3}
    factor = Factor(("A", "B"), np.arange(6, dtype=float).reshape(2, 3), cardinality)
    reduced = factor.marginalize("A").marginalize("B")
    assert reduced.table.sum() == pytest.approx(15.0)


def test_normalising_zero_factor_raises() -> None:
    factor = Factor(("A",), np.zeros(2), {"A": 2})
    with pytest.raises(ZeroDivisionError):
        factor.normalize()


# -- exact inference --------------------------------------------------------

@pytest.mark.parametrize(
    "target,evidence",
    [
        ("Rain", {}),
        ("Rain", {"WetGrass": "yes"}),
        ("Rain", {"WetGrass": "yes", "Sprinkler": "yes"}),
        ("Cloudy", {"WetGrass": "yes"}),
        ("WetGrass", {"Cloudy": "yes"}),
        ("Sprinkler", {"Rain": "no", "WetGrass": "yes"}),
    ],
)
def test_variable_elimination_matches_enumeration(
    sprinkler: BayesNetwork, target: str, evidence: dict
) -> None:
    fast = sprinkler.query(target, evidence).distribution
    slow = sprinkler.enumerate_exact(target, evidence).distribution
    for state in fast:
        assert fast[state] == pytest.approx(slow[state], abs=1e-9)


def test_explaining_away(sprinkler: BayesNetwork) -> None:
    """A known qualitative behaviour: learning the sprinkler was on should
    *lower* the probability of rain given wet grass."""
    without = sprinkler.query("Rain", {"WetGrass": "yes"})["yes"]
    with_sprinkler = sprinkler.query("Rain", {"WetGrass": "yes", "Sprinkler": "yes"})["yes"]
    assert with_sprinkler < without


def test_elimination_order_does_not_change_the_answer(sprinkler: BayesNetwork) -> None:
    default = sprinkler.query("Rain", {"WetGrass": "yes"}).distribution
    forced = sprinkler.query(
        "Rain", {"WetGrass": "yes"}, elimination_order=("Sprinkler", "Cloudy")
    ).distribution
    for state in default:
        assert default[state] == pytest.approx(forced[state], abs=1e-9)


def test_querying_an_evidence_variable_is_an_error(sprinkler: BayesNetwork) -> None:
    with pytest.raises(ValueError, match="both the query variable and evidence"):
        sprinkler.query("Rain", {"Rain": "yes"})


# -- approximate inference --------------------------------------------------

def test_likelihood_weighting_converges_to_exact(sprinkler: BayesNetwork) -> None:
    evidence = {"WetGrass": "yes"}
    exact = sprinkler.query("Rain", evidence)["yes"]
    approximate = sprinkler.likelihood_weighting(
        "Rain", evidence, samples=40_000, rng=np.random.default_rng(7)
    )
    assert approximate["yes"] == pytest.approx(exact, abs=0.02)
    assert 0 < approximate.effective_sample_size <= 40_000


# -- validation -------------------------------------------------------------

def test_unnormalised_cpt_is_rejected() -> None:
    network = BayesNetwork([Node("A", ("x", "y"), (), np.array([0.7, 0.7]))])
    with pytest.raises(ValueError, match="must sum to 1"):
        network.validate()


def test_cycle_is_rejected() -> None:
    network = BayesNetwork()
    network.add(Node("A", ("x", "y"), ("B",), np.array([[0.5, 0.5], [0.5, 0.5]])))
    network.add(Node("B", ("x", "y"), ("A",), np.array([[0.5, 0.5], [0.5, 0.5]])))
    with pytest.raises(ValueError, match="cycle"):
        network.validate()


def test_ordered_logit_is_a_distribution() -> None:
    for score in (-5.0, -0.3, 0.0, 1.2, 8.0):
        row = ordered_logit(score, [-0.7, 0.9])
        assert row.sum() == pytest.approx(1.0)
        assert (row >= 0).all()


def test_higher_score_shifts_mass_upward() -> None:
    low = ordered_logit(-2.0, [-0.7, 0.9])
    high = ordered_logit(2.0, [-0.7, 0.9])
    assert high[-1] > low[-1]
    assert high[0] < low[0]


# -- the built front-desk network -------------------------------------------

def test_front_desk_network_is_valid(system) -> None:
    system.network.validate()
    summary = system.network.summary()
    assert summary["nodes"] >= 6, "brief requires at least 6 nodes"
    assert summary["edges"] > 0


def test_evidence_moves_the_posterior(system, scenario) -> None:
    from counterpoint.contracts import Weather

    cold = system.estimator.report(scenario)
    warm = system.estimator.report(
        type(scenario)(
            day_type=scenario.day_type,
            weather=Weather.WARM_SUNNY,
            local_event=scenario.local_event,
            minute=scenario.minute,
            queue_depth=scenario.queue_depth,
            staff_available=scenario.staff_available,
            stock=scenario.stock,
        )
    )
    # Hot chocolate is weather-sensitive; cold weather must raise its demand.
    assert (
        cold["hot_chocolate"].demand_distribution["high"]
        > warm["hot_chocolate"].demand_distribution["high"]
    )


def test_posteriors_are_valid_distributions(system, scenario) -> None:
    report = system.estimator.report(scenario)
    for posterior in report.posteriors.values():
        assert sum(posterior.demand_distribution.values()) == pytest.approx(1.0)
        assert 0.0 <= posterior.p_stockout <= 1.0


# -- sensitivity ------------------------------------------------------------

def test_sweep_is_monotone_in_the_perturbed_cell(system) -> None:
    node = stockout_node("croissant")
    index = (2, 0, 1)  # demand=high, cover=tight, state=yes
    points = sweep(
        system.network,
        node=node,
        index=index,
        values=np.linspace(0.1, 0.95, 6),
        target=node,
        target_state="yes",
        evidence={demand_node("croissant"): "high"},
    )
    posteriors = [p.posterior for p in points]
    assert posteriors == sorted(posteriors), "raising P(stockout) must not lower it"


def test_tornado_orders_by_swing(system) -> None:
    swings = tornado(
        system.network,
        parameters={
            "stockout|high,tight": (stockout_node("croissant"), (2, 0, 1)),
            "stockout|low,ample": (stockout_node("croissant"), (0, 2, 1)),
        },
        delta=0.1,
        target=stockout_node("croissant"),
        target_state="yes",
        evidence={demand_node("croissant"): "high"},
    )
    values = list(swings.values())
    assert values == sorted(values, reverse=True)


def test_decision_threshold_returns_none_when_robust(system) -> None:
    """A decision that never flips across the whole range must report None."""
    node = stockout_node("croissant")
    result = decision_threshold(
        system.network,
        node=node,
        index=(2, 0, 1),
        target=node,
        target_state="yes",
        decides=lambda p: p > -1.0,  # always true
        evidence={demand_node("croissant"): "high"},
    )
    assert result is None
