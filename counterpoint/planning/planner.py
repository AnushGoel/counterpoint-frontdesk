"""Utility-maximising, resource-constrained planner (branch and bound).

What is being decided
---------------------
Not "how do we reach the goal" -- the front desk cannot reach all its goals.
Serving the queue, restocking the case before the peak and prepping the 10am
catering order all draw on the same two pairs of hands. The planner chooses
**which goals to commit to**, and that choice is what the Bayesian network's
posteriors change (hand-off H3) and what an infeasible schedule overturns
(hand-off H5).

Algorithm
---------
Depth-first branch and bound over sets of applicable actions.

* The search space is *sets*, not sequences: a visited map keyed by the set of
  applied actions collapses the n! orderings of n independent actions into
  2^n subsets, and pruning removes most of those.
* The bound is a **fractional-knapsack relaxation** on staff time: sort the
  unachieved goals by utility per staff-second, fill the remaining staff
  seconds greedily, allow the last goal to be taken fractionally. Relaxing
  integrality and ignoring every non-staff constraint can only *raise* the
  achievable utility, so the bound is a valid upper bound and pruning against
  it preserves optimality.
* ``node_limit`` caps the search. On hitting it the planner returns the best
  plan found so far with ``optimal=False`` rather than pretending.

Known simplification, stated rather than hidden
-----------------------------------------------
Deadlines are checked against *pooled* staff time divided by head count, i.e.
elapsed time is approximated as ``staff_seconds_used / staff_count``. That is
exact when work is perfectly divisible among staff and optimistic when it is
not. A full temporal planner with per-agent timelines would remove the
approximation; doing so is listed in docs/ethics_and_limitations.md as future
work rather than claimed here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from ..contracts import ActionSchema, PlanningDomain, PlanningGoal
from .strips import PlanState, applicable, apply_action, initial_state, utilisation

__all__ = ["Plan", "plan", "greedy_plan"]

DEFAULT_NODE_LIMIT = 200_000


@dataclass
class Plan:
    """The planner's output, plus everything the report's plan-quality table needs."""

    actions: tuple[ActionSchema, ...]
    achieved: tuple[PlanningGoal, ...]
    unachieved: tuple[PlanningGoal, ...]
    total_utility: float
    final_state: PlanState
    utilisation: Mapping[str, float]
    nodes_expanded: int
    runtime_seconds: float
    optimal: bool
    strategy: str = "branch_and_bound"

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.actions)

    @property
    def achieved_ids(self) -> frozenset[str]:
        return frozenset(g.goal_id for g in self.achieved)

    def summary(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "actions": len(self.actions),
            "goals_achieved": len(self.achieved),
            "goals_dropped": len(self.unachieved),
            "total_utility": round(self.total_utility, 3),
            "optimal": self.optimal,
            "nodes_expanded": self.nodes_expanded,
            "utilisation": {k: round(v, 3) for k, v in self.utilisation.items()},
        }


def _goal_index(domain: PlanningDomain) -> dict[str, PlanningGoal]:
    return {g.goal_id: g for g in domain.goals}


def _staff_cost(action: ActionSchema) -> float:
    return float(action.consumes.get("staff_seconds", 0.0))


def _deadline_ok(
    action: ActionSchema,
    state: PlanState,
    goal: PlanningGoal | None,
    staff_count: int,
) -> bool:
    """Would committing this action still land its goal before the deadline?"""
    if goal is None:
        return True
    elapsed = (state.staff_seconds_used + _staff_cost(action)) / max(1, staff_count)
    return elapsed <= goal.deadline_minute * 60.0


def _upper_bound(
    remaining_goals: Sequence[PlanningGoal],
    costs: Mapping[str, float],
    staff_left: float,
) -> float:
    """Fractional-knapsack bound on utility still achievable (see module docs)."""
    if staff_left <= 0:
        return 0.0
    priced = []
    for goal in remaining_goals:
        cost = costs.get(goal.goal_id, 0.0)
        if cost <= 0:
            priced.append((float("inf"), goal.utility, 0.0))
        else:
            priced.append((goal.utility / cost, goal.utility, cost))
    priced.sort(key=lambda t: t[0], reverse=True)

    total = 0.0
    budget = staff_left
    for density, utility, cost in priced:
        if cost <= 0:
            total += utility
            continue
        if budget <= 0:
            break
        if cost <= budget:
            total += utility
            budget -= cost
        else:
            total += utility * (budget / cost)
            budget = 0.0
    return total


def plan(
    domain: PlanningDomain,
    *,
    staff_count: int = 2,
    node_limit: int = DEFAULT_NODE_LIMIT,
) -> Plan:
    """Choose the utility-maximising achievable subset of goals."""
    start_time = time.perf_counter()
    goals = _goal_index(domain)
    costs = {
        action.achieves: _staff_cost(action)
        for action in domain.actions
        if action.achieves
    }
    staff_capacity = next(
        (p.capacity for p in domain.resources if p.resource_id == "staff_seconds"),
        0.0,
    )

    root = initial_state(domain)
    best_utility = -1.0
    best: tuple[tuple[ActionSchema, ...], PlanState, frozenset[str]] = ((), root, frozenset())
    visited: dict[frozenset[str], float] = {}
    expanded = 0
    exhausted = True

    # (state, actions taken in order, their names, goals achieved, utility)
    Frame = tuple[PlanState, tuple[ActionSchema, ...], frozenset[str], frozenset[str], float]
    stack: list[Frame] = [(root, (), frozenset(), frozenset(), 0.0)]

    while stack:
        state, taken, applied, achieved, utility = stack.pop()
        expanded += 1
        if expanded > node_limit:
            exhausted = False
            break

        if utility > best_utility:
            best_utility = utility
            best = (taken, state, achieved)

        remaining = [g for gid, g in goals.items() if gid not in achieved]
        staff_left = max(
            0.0,
            staff_capacity - state.staff_seconds_used,
        )
        if utility + _upper_bound(remaining, costs, staff_left) <= best_utility + 1e-9:
            continue

        for action in domain.actions:
            if action.name in applied:
                continue
            goal = goals.get(action.achieves) if action.achieves else None
            if goal is not None and goal.goal_id in achieved:
                continue
            if not applicable(action, state, domain.resources):
                continue
            if not _deadline_ok(action, state, goal, staff_count):
                continue

            successor = apply_action(action, state, domain.resources)
            next_applied = applied | {action.name}
            next_utility = utility + (goal.utility if goal else 0.0)
            # Visiting the same action SET by a different order cannot do
            # better: resource draws are additive and order-independent here.
            if visited.get(next_applied, -1.0) >= next_utility - 1e-9:
                continue
            visited[next_applied] = next_utility
            next_achieved = achieved | ({goal.goal_id} if goal else frozenset())
            stack.append(
                (successor, taken + (action,), next_applied, next_achieved, next_utility)
            )

    actions, final_state, achieved_ids = best
    achieved_goals = tuple(goals[g] for g in sorted(achieved_ids))
    unachieved = tuple(
        g for gid, g in sorted(goals.items()) if gid not in achieved_ids
    )
    return Plan(
        actions=actions,
        achieved=achieved_goals,
        unachieved=unachieved,
        total_utility=max(best_utility, 0.0),
        final_state=final_state,
        utilisation=utilisation(final_state, domain.resources),
        nodes_expanded=expanded,
        runtime_seconds=time.perf_counter() - start_time,
        optimal=exhausted,
    )


def greedy_plan(domain: PlanningDomain, *, staff_count: int = 2) -> Plan:
    """Take goals in descending utility-per-staff-second until nothing fits.

    This is the planning **baseline**: it is what a sensible person does with a
    clipboard, and the evaluation asks whether branch and bound is worth the
    extra machinery over it. Often it is not, and the report says so.
    """
    start_time = time.perf_counter()
    goals = _goal_index(domain)
    state = initial_state(domain)
    chosen: list[ActionSchema] = []
    achieved: set[str] = set()
    utility = 0.0

    def density(action: ActionSchema) -> float:
        goal = goals.get(action.achieves) if action.achieves else None
        if goal is None:
            return 0.0
        cost = _staff_cost(action)
        return goal.utility / cost if cost > 0 else float("inf")

    for action in sorted(domain.actions, key=density, reverse=True):
        goal = goals.get(action.achieves) if action.achieves else None
        if goal is not None and goal.goal_id in achieved:
            continue
        if not applicable(action, state, domain.resources):
            continue
        if not _deadline_ok(action, state, goal, staff_count):
            continue
        state = apply_action(action, state, domain.resources)
        chosen.append(action)
        if goal is not None:
            achieved.add(goal.goal_id)
            utility += goal.utility

    return Plan(
        actions=tuple(chosen),
        achieved=tuple(goals[g] for g in sorted(achieved)),
        unachieved=tuple(g for gid, g in sorted(goals.items()) if gid not in achieved),
        total_utility=utility,
        final_state=state,
        utilisation=utilisation(state, domain.resources),
        nodes_expanded=0,
        runtime_seconds=time.perf_counter() - start_time,
        optimal=False,
        strategy="greedy_density",
    )
