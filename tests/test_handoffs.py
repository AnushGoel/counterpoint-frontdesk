"""One test per hand-off -- the brief's explicit requirement.

A hand-off test has to prove two things, and the second is the one that is
usually skipped:

1. the data **crosses** the boundary in the agreed contract, and
2. the data **changes what the consumer does**.

A test that only checks (1) passes just as happily when the consumer ignores
the payload, which is exactly the failure mode the rubric calls "components
running side by side".

======  ==========================  ======================  ====================
ID      Producer                    Payload                 Consumer
======  ==========================  ======================  ====================
H1      Knowledge representation    ``ItemProfile``         Bayesian network
H2      Knowledge representation    ``PlanningDomain``      Planner
H3      Bayesian network            ``DemandReport``        Planner
H4      Planner                     ``CommittedWork``       A* sequencer
H5      A* sequencer                ``ScheduleResult``      Planner (feedback)
H6      A* sequencer                quoted wait             Bayesian network
======  ==========================  ======================  ====================
"""

from __future__ import annotations

import dataclasses

import pytest

from counterpoint.bayes import build_network
from counterpoint.bayes.build import demand_node
from counterpoint.contracts import (
    DayType,
    ItemProfile,
    LocalEvent,
    QueuedOrder,
    Scenario,
    Weather,
)
from counterpoint.integration import PipelineOptions
from counterpoint.planning import build_domain, committed_work, plan, reweight_goals


# ===========================================================================
# H1 :: knowledge representation -> Bayesian network
# ===========================================================================

def test_h1_contract_shape(system) -> None:
    """The KB emits ItemProfile objects carrying rule-derived BN parents."""
    profiles = system.kb.profiles()
    assert profiles, "the knowledge base produced no item profiles"
    for profile in profiles.values():
        assert isinstance(profile, ItemProfile)
        assert set(profile.bn_parents) <= {"DayType", "Weather", "LocalEvent"}


def test_h1_parents_are_derived_from_rules_not_hardcoded(system) -> None:
    """Rules R10-R12 must map each demand tag onto the matching parent."""
    expected = {
        "weather_sensitive": "Weather",
        "commute_driven": "DayType",
        "treat_driven": "LocalEvent",
    }
    for item_id, profile in system.kb.profiles().items():
        for tag, parent in expected.items():
            if tag in profile.tags:
                assert parent in profile.bn_parents, (
                    f"{item_id} is tagged {tag} but the KB did not derive {parent}"
                )


def test_h1_retagging_changes_the_network_structure(system) -> None:
    """The consumer must *act* on the payload: different tags, different graph.

    This is what separates a real hand-off from a copied constant. Strip an
    item's derived parents and the network it produces has a smaller CPT for
    that item -- no Python changed, only the knowledge base's conclusion.
    """
    profiles = dict(system.kb.profiles())
    item_id = "latte"
    original = profiles[item_id]
    assert original.bn_parents, "pick an item that has derived parents"

    before = build_network(profiles, system.priors)[demand_node(item_id)]

    profiles[item_id] = dataclasses.replace(original, bn_parents=())
    after = build_network(profiles, system.priors)[demand_node(item_id)]

    assert before.parents != after.parents
    assert before.cpt.size > after.cpt.size, "fewer parents must mean a smaller CPT"
    assert after.parents == ("FootTraffic",)


# ===========================================================================
# H2 :: knowledge representation -> planner
# ===========================================================================

def test_h2_contract_shape(system, scenario, queue) -> None:
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    assert domain.actions and domain.goals and domain.resources
    for action in domain.actions:
        assert isinstance(action.preconditions, frozenset)
        for resource_id in action.consumes:
            domain.resource(resource_id)  # raises if the pool is undeclared


def test_h2_kb_tags_decide_which_restock_goals_exist(system, scenario, queue) -> None:
    """Only items the KB *derived* as restockable may have a restock goal."""
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    restockable = set(system.kb.restockable())
    restock_goals = {
        g.item_id for g in domain.goals if g.goal_id.startswith("restock::")
    }
    assert restock_goals, "no restock goals were produced at all"
    assert restock_goals <= restockable

    # And the derivation is non-trivial: some items are deliberately excluded.
    assert set(system.profiles) - restockable


def test_h2_recipes_become_resource_draws(system, scenario, queue) -> None:
    """Serving an order must cost the staff time its items actually take."""
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    order = queue[0]
    action = next(a for a in domain.actions if a.name == f"serve::{order.order_id}")
    expected = sum(system.profiles[i].service_seconds for i in order.item_ids)
    assert action.consumes["staff_seconds"] >= expected


# ===========================================================================
# H3 :: Bayesian network -> planner
# ===========================================================================

def test_h3_contract_shape(system, scenario) -> None:
    report = system.estimator.report(scenario)
    assert report.posteriors
    for posterior in report.posteriors.values():
        assert 0.0 <= posterior.p_stockout <= 1.0
        assert sum(posterior.demand_distribution.values()) == pytest.approx(1.0)


def test_h3_posterior_sets_restock_utility(system, scenario, queue) -> None:
    """Utility must move monotonically with the stockout posterior."""
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    report = system.estimator.report(scenario)

    def utility_at(p: float, item_id: str) -> float:
        posteriors = {
            k: dataclasses.replace(v, p_stockout=p)
            for k, v in report.posteriors.items()
        }
        forced = dataclasses.replace(report, posteriors=posteriors)
        reweighted = reweight_goals(domain, forced, system.profiles, system.operations)
        return next(
            g.utility for g in reweighted.goals if g.item_id == item_id
        )

    target = next(g.item_id for g in domain.goals if g.goal_id.startswith("restock::"))
    assert utility_at(0.9, target) > utility_at(0.1, target), (
        "a higher stockout probability must make restocking more valuable"
    )


def test_h3_posterior_changes_which_goals_the_planner_commits_to(system, queue) -> None:
    """The decisive test: the same situation, with and without the hand-off,
    must produce different commitments for at least one scenario."""
    # A FLAT stock level across items, not a flat *fraction*: par levels differ
    # (8 to 24), so the same count lands in different cover bands and the
    # posteriors actually discriminate between items. Setting every item to the
    # same fraction of par gives every item the same stockout probability, and
    # then the Bayesian utilities collapse back onto a price ordering -- the
    # placeholder ordering -- and nothing changes. That is a real property of
    # the system worth knowing: the hand-off only earns its place when stock
    # cover varies across the menu, which in a working cafe it always does.
    differed = False
    for weather in (Weather.COLD_WET, Weather.MILD, Weather.WARM_SUNNY):
        for event in (LocalEvent.NONE, LocalEvent.MARKET, LocalEvent.CONFERENCE):
            scenario = Scenario(
                day_type=DayType.WEEKDAY,
                weather=weather,
                local_event=event,
                minute=95,
                queue_depth=6,
                staff_available=2,
                stock={i: 3 for i in system.profiles},
            )
            domain = build_domain(
                system.profiles, queue, scenario, system.kb.spec, system.operations
            )
            report = system.estimator.report(scenario)
            without = plan(domain, staff_count=2).achieved_ids
            with_bn = plan(
                reweight_goals(domain, report, system.profiles, system.operations),
                staff_count=2,
            ).achieved_ids
            if without != with_bn:
                differed = True
                break
        if differed:
            break

    assert differed, (
        "the Bayesian posteriors never changed a single planning commitment, "
        "which means H3 is decorative"
    )


# ===========================================================================
# H4 :: planner -> A* sequencer
# ===========================================================================

def test_h4_contract_shape(system, scenario, queue) -> None:
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    result = plan(domain, staff_count=scenario.staff_available)
    committed = committed_work(result, queue, system.profiles, system.kb.spec)

    for item in committed.work:
        assert item.station in committed.station_parallelism
        assert item.service_seconds > 0
    assert committed.service_level_seconds > 0


def test_h4_uncommitted_orders_never_enter_the_search_space(
    system, scenario, queue
) -> None:
    """An order the planner declined must be absent from the work set."""
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    result = plan(domain, staff_count=scenario.staff_available)
    committed = committed_work(result, queue, system.profiles, system.kb.spec)

    served = {
        g.goal_id.split("::", 1)[1]
        for g in result.achieved
        if g.goal_id.startswith("serve::")
    }
    scheduled = {item.order_id for item in committed.work}
    assert scheduled <= served, "the sequencer was handed an order nobody committed to"

    # Dropping a commitment must shrink the search space.
    reduced = dataclasses.replace(
        result, achieved=tuple(g for g in result.achieved if g.goal_id != f"serve::{queue[0].order_id}")
    )
    smaller = committed_work(reduced, queue, system.profiles, system.kb.spec)
    assert len(smaller.work) < len(committed.work)


# ===========================================================================
# H5 :: A* sequencer -> planner  (the feedback edge)
# ===========================================================================

def _overloaded(system):
    """A burst of steam-station drinks with one staff member: guaranteed breach."""
    scenario = Scenario(
        day_type=DayType.WEEKDAY,
        weather=Weather.COLD_WET,
        local_event=LocalEvent.NONE,
        minute=95,
        queue_depth=9,
        staff_available=1,
        stock={i: 0 for i in system.profiles},
    )
    queue = [
        QueuedOrder("o1", ("latte",), 0),
        QueuedOrder("o2", ("cappuccino",), 0),
        QueuedOrder("o3", ("matcha_latte",), 0),
        QueuedOrder("o4", ("hot_chocolate",), 0),
        QueuedOrder("o5", ("chai_latte",), 0),
    ]
    return scenario, queue


def test_h5_infeasible_schedule_triggers_a_replan(system) -> None:
    scenario, queue = _overloaded(system)
    decision = system.decide(scenario, queue, None, PipelineOptions(use_feedback=True))
    assert decision.replans > 0, (
        "an over-committed queue must push feasibility back to the planner"
    )


def test_h5_feedback_improves_the_schedule(system) -> None:
    """The loop must do more than count: the second schedule must be better."""
    scenario, queue = _overloaded(system)
    with_feedback = system.decide(
        scenario, queue, None, PipelineOptions(use_feedback=True)
    )
    without = system.decide(scenario, queue, None, PipelineOptions(use_feedback=False))
    assert with_feedback.schedule.max_wait_seconds <= without.schedule.max_wait_seconds
    assert with_feedback.schedule.max_wait_seconds < without.schedule.max_wait_seconds, (
        "feedback replanned but changed nothing -- the loop is cosmetic"
    )


def test_h5_never_sacrifices_a_waiting_customer(system) -> None:
    """The loop drops back-of-house goals, never a queued order."""
    scenario, queue = _overloaded(system)
    decision = system.decide(scenario, queue, None, PipelineOptions(use_feedback=True))
    scheduled_orders = {s.work_id.split("#", 1)[0] for s in decision.schedule.schedule}
    assert scheduled_orders == {o.order_id for o in queue}


# ===========================================================================
# H6 :: A* sequencer -> Bayesian network
# ===========================================================================

def test_h6_quoted_wait_becomes_evidence(system, scenario) -> None:
    """A longer quoted wait must raise the modelled abandonment risk."""
    short = system.estimator.abandon_risk(scenario, 30)
    long = system.estimator.abandon_risk(scenario, 600)
    assert 0.0 <= short < long <= 1.0


def test_h6_uses_the_schedule_the_search_produced(system, scenario, queue) -> None:
    decision = system.decide(scenario, queue)
    assert decision.quoted_wait_seconds == decision.schedule.max_wait_seconds
    risk = system.estimator.abandon_risk(scenario, decision.quoted_wait_seconds)
    assert 0.0 <= risk <= 1.0


# ===========================================================================
# End to end
# ===========================================================================

def test_pipeline_runs_end_to_end_in_one_call(system, scenario, queue) -> None:
    decision = system.decide(scenario, queue)
    assert decision.recommendations
    assert decision.demand.posteriors
    assert decision.narrative
    assert decision.schedule.schedule


def test_no_unsafe_recommendation_is_ever_returned(system, scenario, queue) -> None:
    """The one metric with no acceptable trade-off."""
    from counterpoint.contracts import CustomerRequest, SafetyVerdict

    for allergen in ("nut", "dairy", "gluten", "sesame", "soy", "egg"):
        decision = system.decide(
            scenario, queue, CustomerRequest(exclude_allergens=(allergen,))
        )
        for recommendation in decision.recommendations:
            assert recommendation.verdict is not SafetyVerdict.UNSAFE
            answer = system.kb.safety(recommendation.item_id, (allergen,))
            assert answer.servable
