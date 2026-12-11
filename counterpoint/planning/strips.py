"""STRIPS-style states and action application, extended with numeric resources.

Classical STRIPS has no notion of "this action costs 180 seconds of one
person's time, and there are only two people". Resource-constrained planning
is what the front desk actually faces -- the question is never *can* we
restock the case, it is *what do we give up* to restock the case -- so actions
here carry a numeric ``consumes`` map alongside their symbolic preconditions
and effects, and applicability is checked against both.

The symbolic part is exactly STRIPS: a state is a set of true ground literals,
an action is applicable when its preconditions are a subset of the state, and
applying it adds its add-effects and removes its delete-effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..contracts import ActionSchema, PlanningDomain, ResourcePool

__all__ = ["PlanState", "applicable", "apply_action", "initial_state", "ResourceVector"]

ResourceVector = tuple[float, ...]


@dataclass(frozen=True)
class PlanState:
    """A symbolic state plus the remaining level of every resource."""

    facts: frozenset[str]
    resources: ResourceVector
    staff_seconds_used: float = 0.0

    def __hash__(self) -> int:
        return hash((self.facts, self.resources, self.staff_seconds_used))


def initial_state(domain: PlanningDomain) -> PlanState:
    return PlanState(
        facts=frozenset(domain.initial_state),
        resources=tuple(pool.capacity for pool in domain.resources),
    )


def applicable(
    action: ActionSchema,
    state: PlanState,
    resources: Sequence[ResourcePool],
) -> bool:
    """Preconditions hold symbolically *and* every consumed resource suffices."""
    if not action.preconditions <= state.facts:
        return False
    index = {pool.resource_id: position for position, pool in enumerate(resources)}
    for resource_id, amount in action.consumes.items():
        position = index.get(resource_id)
        if position is None:
            raise KeyError(
                f"action '{action.name}' consumes unknown resource '{resource_id}'"
            )
        if state.resources[position] < amount - 1e-9:
            return False
    return True


def apply_action(
    action: ActionSchema,
    state: PlanState,
    resources: Sequence[ResourcePool],
) -> PlanState:
    """Return the successor state. Caller must have checked :func:`applicable`."""
    facts = (state.facts - action.delete_effects) | action.add_effects

    index = {pool.resource_id: position for position, pool in enumerate(resources)}
    levels = list(state.resources)
    for resource_id, amount in action.consumes.items():
        position = index[resource_id]
        levels[position] -= amount
        if levels[position] < -1e-9:
            raise ValueError(
                f"action '{action.name}' overdrew resource '{resource_id}'"
            )

    staff_used = state.staff_seconds_used + float(
        action.consumes.get("staff_seconds", 0.0)
    )
    return PlanState(
        facts=frozenset(facts),
        resources=tuple(levels),
        staff_seconds_used=staff_used,
    )


def resource_levels(
    state: PlanState, resources: Sequence[ResourcePool]
) -> dict[str, float]:
    return {pool.resource_id: state.resources[i] for i, pool in enumerate(resources)}


def utilisation(
    state: PlanState, resources: Sequence[ResourcePool]
) -> dict[str, float]:
    """Fraction of each resource consumed -- the plan-quality table in the report."""
    report: dict[str, float] = {}
    for position, pool in enumerate(resources):
        if pool.capacity <= 0:
            report[pool.resource_id] = 0.0
        else:
            report[pool.resource_id] = 1.0 - state.resources[position] / pool.capacity
    return report
