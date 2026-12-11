"""Planner tests: STRIPS semantics, resource limits, and branch-and-bound optimality."""

from __future__ import annotations

import pytest

from counterpoint.contracts import (
    ActionSchema,
    PlanningDomain,
    PlanningGoal,
    ResourcePool,
)
from counterpoint.planning import (
    applicable,
    apply_action,
    build_domain,
    greedy_plan,
    initial_state,
    plan,
)


def toy_domain(capacity: float = 100.0) -> PlanningDomain:
    """Three goals, two of which fit. A knapsack with a known answer."""
    return PlanningDomain(
        actions=(
            ActionSchema("a", frozenset({"p"}), frozenset({"ga"}), {"staff_seconds": 40}, achieves="A"),
            ActionSchema("b", frozenset({"p"}), frozenset({"gb"}), {"staff_seconds": 50}, achieves="B"),
            ActionSchema("c", frozenset({"p"}), frozenset({"gc"}), {"staff_seconds": 60}, achieves="C"),
        ),
        resources=(ResourcePool("staff_seconds", capacity, "seconds"),),
        initial_state=frozenset({"p"}),
        goals=(
            PlanningGoal("A", "goal a", 30.0, 999),
            PlanningGoal("B", "goal b", 45.0, 999),
            PlanningGoal("C", "goal c", 40.0, 999),
        ),
    )


# -- STRIPS semantics -------------------------------------------------------

def test_preconditions_gate_applicability() -> None:
    domain = toy_domain()
    state = initial_state(domain)
    blocked = ActionSchema("x", frozenset({"absent"}), frozenset(), {})
    assert applicable(domain.actions[0], state, domain.resources)
    assert not applicable(blocked, state, domain.resources)


def test_delete_effects_remove_facts() -> None:
    domain = toy_domain()
    state = initial_state(domain)
    action = ActionSchema("x", frozenset({"p"}), frozenset({"q", "-p"}), {})
    successor = apply_action(action, state, domain.resources)
    assert "q" in successor.facts and "p" not in successor.facts


def test_insufficient_resource_blocks_an_action() -> None:
    domain = toy_domain(capacity=10.0)
    state = initial_state(domain)
    assert not applicable(domain.actions[0], state, domain.resources)


def test_unknown_resource_is_an_error() -> None:
    domain = toy_domain()
    state = initial_state(domain)
    bad = ActionSchema("x", frozenset({"p"}), frozenset(), {"nonexistent": 1.0})
    with pytest.raises(KeyError, match="nonexistent"):
        applicable(bad, state, domain.resources)


# -- optimality -------------------------------------------------------------

def test_branch_and_bound_finds_the_optimal_subset() -> None:
    """Capacity 100: {B,A} costs 90 for 75 utility; {C,A} costs 100 for 70."""
    result = plan(toy_domain(capacity=100.0))
    assert result.optimal
    assert result.total_utility == pytest.approx(75.0)
    assert result.achieved_ids == {"A", "B"}


def test_branch_and_bound_is_never_worse_than_greedy() -> None:
    for capacity in (60.0, 90.0, 100.0, 140.0, 150.0):
        domain = toy_domain(capacity)
        assert (
            plan(domain).total_utility >= greedy_plan(domain).total_utility - 1e-9
        ), f"branch and bound lost to greedy at capacity {capacity}"


def test_plan_never_overdraws_a_resource() -> None:
    domain = toy_domain(capacity=95.0)
    result = plan(domain)
    assert all(level >= -1e-9 for level in result.final_state.resources)
    spent = sum(a.consumes.get("staff_seconds", 0.0) for a in result.actions)
    assert spent <= 95.0 + 1e-9


def test_deadline_blocks_an_unreachable_goal() -> None:
    domain = PlanningDomain(
        actions=(
            ActionSchema(
                "slow", frozenset({"p"}), frozenset({"g"}), {"staff_seconds": 7200}, achieves="G"
            ),
        ),
        resources=(ResourcePool("staff_seconds", 10_000.0, "seconds"),),
        initial_state=frozenset({"p"}),
        goals=(PlanningGoal("G", "needs an hour", 500.0, deadline_minute=10),),
    )
    # 7200 staff-seconds across 2 staff is 60 minutes of elapsed time, well past
    # a 10-minute deadline, so the goal must be dropped despite its high utility.
    result = plan(domain, staff_count=2)
    assert result.total_utility == 0.0
    assert [g.goal_id for g in result.unachieved] == ["G"]


def test_node_limit_marks_the_plan_suboptimal() -> None:
    result = plan(toy_domain(), node_limit=2)
    assert not result.optimal


# -- the built cafe domain --------------------------------------------------

def test_build_domain_produces_competing_goals(system, scenario, queue) -> None:
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    assert len(domain.goals) >= 3, "brief requires at least 3 competing goals"
    assert any(g.goal_id.startswith("serve::") for g in domain.goals)
    assert any(g.goal_id.startswith("restock::") for g in domain.goals)
    assert any(g.goal_id == "catering" for g in domain.goals)


def test_resources_actually_bind(system, scenario, queue) -> None:
    """If every goal is affordable, the planner is not planning anything."""
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    total_cost = sum(a.consumes.get("staff_seconds", 0.0) for a in domain.actions)
    capacity = domain.resource("staff_seconds").capacity
    assert total_cost > capacity, (
        "the staff budget covers every action, so the resource constraint is "
        "vacuous and the planner has no trade-off to make"
    )


def test_restock_goals_only_exist_for_kb_derived_restockable_items(
    system, scenario, queue
) -> None:
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    restockable = set(system.kb.restockable())
    for goal in domain.goals:
        if goal.goal_id.startswith("restock::"):
            assert goal.item_id in restockable
