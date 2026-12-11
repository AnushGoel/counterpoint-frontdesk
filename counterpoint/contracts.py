"""Typed data contracts for every inter-component hand-off.

This module is deliberately dependency-free (stdlib only). It is the single
source of truth for *what crosses the boundary* between the four AI
components, which is the thing the AAI6600 rubric calls "real data flow".

Design rule enforced here
-------------------------
No component imports another component. Each one imports *this* module and
speaks only in these frozen dataclasses. That is what makes the hand-offs
independently testable (``tests/test_handoffs.py``) and what stops the system
degenerating into four scripts that share globals.

The five hand-offs
------------------
==== =========================== ===================== ====================
ID   Producer                    Payload               Consumer
==== =========================== ===================== ====================
H1   Knowledge representation    ``ItemProfile``       Bayesian network
H2   Knowledge representation    ``PlanningDomain``    Planner
H3   Bayesian network            ``DemandPosterior``   Planner
H4   Planner                     ``CommittedWork``     A* sequencer
H5   A* sequencer                ``ScheduleResult``    Planner (feedback)
==== =========================== ===================== ====================

H5 closes the loop: an infeasible schedule flows *backwards* and causes the
planner to drop or defer a goal and replan. See
``counterpoint.integration.pipeline``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Mapping, Sequence

__all__ = [
    "DayType",
    "Weather",
    "LocalEvent",
    "DemandLevel",
    "Scenario",
    "ItemProfile",
    "ResourcePool",
    "PlanningGoal",
    "ActionSchema",
    "PlanningDomain",
    "DemandPosterior",
    "DemandReport",
    "QueuedOrder",
    "WorkItem",
    "CommittedWork",
    "ScheduledItem",
    "ScheduleResult",
    "CustomerRequest",
    "SafetyVerdict",
    "Recommendation",
    "FrontDeskDecision",
]


# ---------------------------------------------------------------------------
# Scenario vocabulary (the agent's percepts)
# ---------------------------------------------------------------------------

class DayType(str, Enum):
    WEEKDAY = "weekday"
    WEEKEND = "weekend"
    HOLIDAY = "holiday"


class Weather(str, Enum):
    COLD_WET = "cold_wet"
    MILD = "mild"
    WARM_SUNNY = "warm_sunny"


class LocalEvent(str, Enum):
    NONE = "none"
    MARKET = "market"
    CONFERENCE = "conference"


class DemandLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class Scenario:
    """One observable situation at the counter -- the agent's percept vector.

    ``minute`` is minutes elapsed since opening, so the system is time-aware
    without needing a wall clock (which makes every experiment reproducible).
    """

    day_type: DayType = DayType.WEEKDAY
    weather: Weather = Weather.MILD
    local_event: LocalEvent = LocalEvent.NONE
    minute: int = 90
    queue_depth: int = 4
    staff_available: int = 2
    stock: Mapping[str, int] = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.minute < 0:
            raise ValueError("minute must be non-negative")
        if self.queue_depth < 0:
            raise ValueError("queue_depth must be non-negative")
        if self.staff_available < 1:
            raise ValueError("at least one staff member must be present")

    def evidence(self) -> dict[str, str]:
        """The subset of the scenario that is Bayesian-network evidence."""
        return {
            "DayType": self.day_type.value,
            "Weather": self.weather.value,
            "LocalEvent": self.local_event.value,
        }


# ---------------------------------------------------------------------------
# HAND-OFF 1 :: knowledge representation  ->  Bayesian network
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ItemProfile:
    """What the knowledge base tells the Bayesian network about one item.

    ``bn_parents`` is the critical field: it is *derived by forward chaining*
    over rules R10-R12 in the domain YAML, not hand-written. Change an item's
    ``demand_tags`` in the KB and the network's edge set changes with it.

    ``substitutes`` is derived from rule R06 and is what lets the network model
    demand coupling: when an item stocks out, demand displaces onto its
    substitutes rather than vanishing.
    """

    item_id: str
    name: str
    category: str
    price: float
    station: str
    service_seconds: int
    shelf_life_hours: int
    par_level: int
    bn_parents: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    substitutes: tuple[str, ...] = ()
    unsafe_for: tuple[str, ...] = ()
    conditionally_safe_for: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.service_seconds <= 0:
            raise ValueError(f"{self.item_id}: service_seconds must be positive")
        if self.price < 0:
            raise ValueError(f"{self.item_id}: price must be non-negative")

    @property
    def is_restockable(self) -> bool:
        return "restockable" in self.tags

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# HAND-OFF 2 :: knowledge representation  ->  planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResourcePool:
    """A consumable or reusable resource the planner must allocate."""

    resource_id: str
    capacity: float
    unit: str = "units"
    renewable: bool = False

    def __post_init__(self) -> None:
        if self.capacity < 0:
            raise ValueError(f"{self.resource_id}: capacity must be non-negative")


@dataclass(frozen=True)
class PlanningGoal:
    """A goal competing for scarce resources.

    ``utility`` starts as a KB-derived base value and is *overwritten* by the
    Bayesian network's posterior in hand-off H3. ``deadline_minute`` makes the
    goal time-sensitive, which is what creates genuine competition.
    """

    goal_id: str
    description: str
    utility: float
    deadline_minute: int
    required: tuple[str, ...] = ()
    item_id: str | None = None

    def with_utility(self, utility: float) -> "PlanningGoal":
        """Return a copy carrying a revised utility (used by H3)."""
        return PlanningGoal(
            goal_id=self.goal_id,
            description=self.description,
            utility=utility,
            deadline_minute=self.deadline_minute,
            required=self.required,
            item_id=self.item_id,
        )


@dataclass(frozen=True)
class ActionSchema:
    """A STRIPS-style action with preconditions, effects and resource costs.

    Preconditions and effects are sets of ground literals (strings). A literal
    prefixed with ``-`` in ``effects`` is a delete effect; everything else is
    an add effect. Resource consumption is numeric and checked separately,
    which is what lifts this above pure STRIPS into a resource-constrained
    planning model.
    """

    name: str
    preconditions: frozenset[str] = frozenset()
    effects: frozenset[str] = frozenset()
    consumes: Mapping[str, float] = field(default_factory=dict)
    duration_minutes: float = 0.0
    achieves: str | None = None

    @property
    def add_effects(self) -> frozenset[str]:
        return frozenset(e for e in self.effects if not e.startswith("-"))

    @property
    def delete_effects(self) -> frozenset[str]:
        return frozenset(e[1:] for e in self.effects if e.startswith("-"))


@dataclass(frozen=True)
class PlanningDomain:
    """Everything the planner needs, assembled from the knowledge base."""

    actions: tuple[ActionSchema, ...]
    resources: tuple[ResourcePool, ...]
    initial_state: frozenset[str]
    goals: tuple[PlanningGoal, ...]

    def resource(self, resource_id: str) -> ResourcePool:
        for pool in self.resources:
            if pool.resource_id == resource_id:
                return pool
        raise KeyError(resource_id)

    def with_goals(self, goals: Sequence[PlanningGoal]) -> "PlanningDomain":
        return PlanningDomain(
            actions=self.actions,
            resources=self.resources,
            initial_state=self.initial_state,
            goals=tuple(goals),
        )


# ---------------------------------------------------------------------------
# HAND-OFF 3 :: Bayesian network  ->  planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemandPosterior:
    """Posterior beliefs about one item, given the current scenario.

    ``p_stockout`` is the number that actually changes the planner's mind: it
    scales the utility of that item's restock goal. ``expected_units`` is used
    for the waste side of the trade-off.
    """

    item_id: str
    demand_distribution: Mapping[str, float]
    p_stockout: float
    expected_units: float

    def __post_init__(self) -> None:
        total = sum(self.demand_distribution.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"{self.item_id}: demand distribution sums to {total:.6f}, not 1.0"
            )
        if not 0.0 <= self.p_stockout <= 1.0:
            raise ValueError(f"{self.item_id}: p_stockout out of range")

    @property
    def modal_level(self) -> str:
        return max(self.demand_distribution.items(), key=lambda kv: kv[1])[0]


@dataclass(frozen=True)
class DemandReport:
    """The full H3 payload: one posterior per item, plus queue-level beliefs."""

    posteriors: Mapping[str, DemandPosterior]
    p_abandon: float
    foot_traffic: Mapping[str, float]
    inference_method: str = "variable_elimination"

    def __getitem__(self, item_id: str) -> DemandPosterior:
        return self.posteriors[item_id]

    def riskiest(self, n: int = 5) -> list[DemandPosterior]:
        return sorted(
            self.posteriors.values(), key=lambda p: p.p_stockout, reverse=True
        )[:n]


# ---------------------------------------------------------------------------
# HAND-OFF 4 :: planner  ->  A* sequencer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueuedOrder:
    """One customer's order waiting at the counter.

    An order may contain several items on different stations, which is what
    makes per-order wait (rather than per-item completion) the right thing to
    optimise: the customer leaves when the *last* item of their order is ready.
    """

    order_id: str
    item_ids: tuple[str, ...]
    released_at: int = 0

    def __post_init__(self) -> None:
        if not self.item_ids:
            raise ValueError(f"{self.order_id}: an order needs at least one item")


@dataclass(frozen=True)
class WorkItem:
    """One unit of work the sequencer must schedule."""

    work_id: str
    item_id: str
    station: str
    service_seconds: int
    order_id: str
    released_at: int = 0
    config: str = "default"

    def __post_init__(self) -> None:
        if self.service_seconds <= 0:
            raise ValueError(f"{self.work_id}: service_seconds must be positive")


@dataclass(frozen=True)
class CommittedWork:
    """The item set the planner has committed to, handed to the sequencer.

    This is the hand-off that makes the planner's decision *bite*: items the
    planner declined to commit never enter the search space at all.
    """

    work: tuple[WorkItem, ...]
    station_parallelism: Mapping[str, int]
    station_changeover: Mapping[str, int]
    service_level_seconds: int

    def stations(self) -> set[str]:
        return {w.station for w in self.work}


@dataclass(frozen=True)
class ScheduledItem:
    work_id: str
    station: str
    start_second: int
    end_second: int


# ---------------------------------------------------------------------------
# HAND-OFF 5 :: A* sequencer  ->  planner  (the feedback edge)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScheduleResult:
    """What the sequencer found, including whether the plan is servable.

    ``feasible`` is the feedback signal. When ``False``, the pipeline returns
    control to the planner, which drops its lowest-utility goal and replans.
    """

    schedule: tuple[ScheduledItem, ...]
    makespan_seconds: int
    max_wait_seconds: int
    mean_wait_seconds: float
    feasible: bool
    algorithm: str
    nodes_expanded: int
    nodes_generated: int
    runtime_seconds: float
    optimal: bool = True

    @property
    def breach(self) -> bool:
        return not self.feasible


# ---------------------------------------------------------------------------
# Front-desk I/O (the agent's actuators)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CustomerRequest:
    """A structured counter request.

    Natural-language parsing, if any, happens strictly *outside* the reasoning
    components and produces one of these. See docs/ethics_and_limitations.md on
    why a language model is never permitted to answer the allergen question.
    """

    exclude_allergens: tuple[str, ...] = ()
    category: str | None = None
    max_price: float | None = None
    in_a_hurry: bool = False
    note: str = ""


class SafetyVerdict(str, Enum):
    """Three-valued, because two-valued safety is how people get hurt."""

    SAFE = "safe"
    SAFE_WITH_SUBSTITUTION = "safe_with_substitution"
    UNSAFE = "unsafe"
    UNKNOWN = "unknown"  # KB cannot prove safety -> escalate to a human


@dataclass(frozen=True)
class Recommendation:
    item_id: str
    name: str
    verdict: SafetyVerdict
    reason: str
    price: float
    p_stockout: float
    units_in_case: int
    substitution: str | None = None
    pairs_with: tuple[str, ...] = ()
    #: True for items built to order (a latte), as opposed to stock held in
    #: the display case (a croissant). Such items have par_level 0, so a naive
    #: reading of `units_in_case` reports "0 in the case" for a drink that is
    #: always available.
    made_to_order: bool = False


@dataclass(frozen=True)
class FrontDeskDecision:
    """The single object the UI renders -- the end of the pipeline."""

    scenario: Scenario
    recommendations: tuple[Recommendation, ...]
    demand: DemandReport
    plan: Any                      # planning.planner.Plan (avoids a circular import)
    schedule: ScheduleResult
    quoted_wait_seconds: int
    restock_actions: tuple[str, ...]
    replans: int
    narrative: str
    #: Elapsed milliseconds per stage. Carried on the decision rather than
    #: measured by the caller so the interface can report real latency instead
    #: of asserting a figure from the design document.
    timings: Mapping[str, float] = field(default_factory=dict)

    @property
    def degraded(self) -> bool:
        """True when the sequencer fell back to FIFO instead of searching.

        The fallback is deliberate (a slow answer mid-rush is worse than a
        good-enough one) but it must never be silent, so the interface has a
        property to check rather than a string to parse.
        """
        return self.schedule.algorithm == "fifo"
