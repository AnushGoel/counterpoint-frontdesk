"""**HAND-OFF 2 (KR -> planner)**, **H3 (BN -> planner)** and **H4 (planner -> search)**.

Three boundaries meet in this module, so each gets its own function:

``build_domain``
    Turns knowledge-base item profiles into STRIPS actions, resource pools and
    goals. Recipes become preconditions and resource draws; the KB's
    ``restockable`` tag decides which items can even *have* a restock goal.

``reweight_goals``
    Replaces every restock goal's placeholder utility with an expected-value
    calculation driven by the Bayesian network's stockout posterior. This is
    the hand-off that makes probabilistic reasoning change a decision: a high
    ``p_stockout`` buys a restock run the staff time it needs, and a low one
    loses it to the queue.

``committed_work``
    Projects the chosen plan onto the work items the A* sequencer schedules.
    Orders the planner declined never enter the search space.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import yaml

from ..contracts import (
    ActionSchema,
    CommittedWork,
    DemandReport,
    ItemProfile,
    PlanningDomain,
    PlanningGoal,
    QueuedOrder,
    ResourcePool,
    Scenario,
    WorkItem,
)
from ..kr.ontology import DomainSpec
from .planner import Plan

__all__ = [
    "load_operations",
    "build_domain",
    "reweight_goals",
    "committed_work",
    "restock_goal_id",
    "serve_goal_id",
    "CATERING_GOAL",
]

DEFAULT_OPERATIONS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "operations.yaml"
)
CATERING_GOAL = "catering"


def load_operations(path: str | Path | None = None) -> dict:
    with Path(path or DEFAULT_OPERATIONS_PATH).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def serve_goal_id(order_id: str) -> str:
    return f"serve::{order_id}"


def restock_goal_id(item_id: str) -> str:
    return f"restock::{item_id}"


# ---------------------------------------------------------------------------
# HAND-OFF 2
# ---------------------------------------------------------------------------

def build_domain(
    profiles: Mapping[str, ItemProfile],
    queue: Sequence[QueuedOrder],
    scenario: Scenario,
    spec: DomainSpec,
    operations: Mapping | None = None,
    *,
    include_catering: bool = True,
) -> PlanningDomain:
    """Assemble the planning model from the knowledge base and the situation."""
    operations = operations or load_operations()
    labour = operations["labour"]
    goals_cfg = operations["goals"]

    # Planning horizon. Restocking the case is worth doing only if it lands
    # BEFORE the peak, so the binding budget is the staff time available
    # between now and the peak -- not the whole service window. Budgeting the
    # whole window makes every goal affordable, the resource constraint
    # vacuous, and the planner a rubber stamp.
    peak_start = int(spec.meta.get("peak_start_minute", 120))
    window_minutes = max(1, peak_start * 2)
    deadline_minute = peak_start if scenario.minute < peak_start else window_minutes
    horizon_minutes = max(
        int(labour["planning_horizon_floor_minutes"]),
        deadline_minute - scenario.minute,
    )
    staff_seconds = (
        horizon_minutes
        * 60.0
        * scenario.staff_available
        * float(labour["productive_fraction"])
    )

    resources: list[ResourcePool] = [
        ResourcePool("staff_seconds", staff_seconds, "seconds", renewable=False)
    ]
    facts: set[str] = set()
    actions: list[ActionSchema] = []
    goals: list[PlanningGoal] = []

    # ---- serve goals, one per waiting order --------------------------------
    for order in queue:
        known = [i for i in order.item_ids if i in profiles]
        if not known:
            continue
        value = sum(profiles[i].price for i in known)
        service = sum(profiles[i].service_seconds for i in known) + float(
            labour["serve_overhead_seconds"]
        )
        goal_id = serve_goal_id(order.order_id)
        fact = f"pending::{order.order_id}"
        facts.add(fact)
        goals.append(
            PlanningGoal(
                goal_id=goal_id,
                description=f"Serve order {order.order_id} ({len(known)} items)",
                utility=float(goals_cfg["serve_base_utility"])
                + float(goals_cfg["serve_value_weight"]) * value,
                deadline_minute=scenario.minute + 10,
                item_id=None,
            )
        )
        actions.append(
            ActionSchema(
                name=f"serve::{order.order_id}",
                preconditions=frozenset({fact}),
                effects=frozenset({f"served::{order.order_id}", f"-{fact}"}),
                consumes={"staff_seconds": service},
                duration_minutes=service / 60.0,
                achieves=goal_id,
            )
        )

    # ---- restock goals, only for items the KB derived as restockable -------
    restock_units = int(goals_cfg["restock_units"])
    for item_id, profile in sorted(profiles.items()):
        if not profile.is_restockable:
            continue
        on_hand = int(scenario.stock.get(item_id, profile.par_level))
        headroom = max(0, profile.par_level - on_hand)
        if headroom <= 0:
            continue  # the case is already full; nothing to achieve

        back_stock = f"back_stock::{item_id}"
        resources.append(
            ResourcePool(back_stock, float(min(restock_units, headroom)), "units")
        )
        goal_id = restock_goal_id(item_id)
        facts.add(f"case_low::{item_id}")
        goals.append(
            PlanningGoal(
                # Placeholder. Overwritten by reweight_goals from the BN (H3);
                # if that hand-off is skipped the baseline uses this value, and
                # the evaluation measures exactly that difference.
                goal_id=goal_id,
                description=f"Restock {profile.name} before the peak",
                utility=profile.price * float(min(restock_units, headroom)) * 0.25,
                deadline_minute=int(spec.meta.get("peak_start_minute", 120)),
                item_id=item_id,
            )
        )
        actions.append(
            ActionSchema(
                name=f"restock::{item_id}",
                preconditions=frozenset({f"case_low::{item_id}"}),
                effects=frozenset({f"restocked::{item_id}", f"-case_low::{item_id}"}),
                consumes={
                    "staff_seconds": float(labour["restock_seconds"]),
                    back_stock: float(min(restock_units, headroom)),
                },
                duration_minutes=float(labour["restock_seconds"]) / 60.0,
                achieves=goal_id,
            )
        )

    # ---- the standing catering commitment ----------------------------------
    if include_catering:
        facts.add("catering_pending")
        goals.append(
            PlanningGoal(
                goal_id=CATERING_GOAL,
                description="Prep the pre-booked catering order",
                utility=float(goals_cfg["catering_utility"]),
                deadline_minute=int(goals_cfg["catering_deadline_minute"]),
            )
        )
        actions.append(
            ActionSchema(
                name="prep::catering",
                preconditions=frozenset({"catering_pending"}),
                effects=frozenset({"catering_ready", "-catering_pending"}),
                consumes={"staff_seconds": float(labour["catering_prep_seconds"])},
                duration_minutes=float(labour["catering_prep_seconds"]) / 60.0,
                achieves=CATERING_GOAL,
            )
        )

    return PlanningDomain(
        actions=tuple(actions),
        resources=tuple(resources),
        initial_state=frozenset(facts),
        goals=tuple(goals),
    )


# ---------------------------------------------------------------------------
# HAND-OFF 3
# ---------------------------------------------------------------------------

def reweight_goals(
    domain: PlanningDomain,
    demand: DemandReport,
    profiles: Mapping[str, ItemProfile],
    operations: Mapping | None = None,
) -> PlanningDomain:
    """Set restock-goal utilities from the Bayesian network's posteriors.

    The expected-value calculation::

        gain  = P(stockout) * units * price * margin
        waste = (1 - P(stockout)) * units * price * (1 - margin) * waste_fraction
        U     = gain - waste

    Reading it in words: restocking pays off exactly when the item was going
    to run out, and costs the cost-of-goods on whatever is left over when it
    was not. A high stockout probability therefore buys the restock run its
    staff time, and a low one loses it to the queue -- which is the whole
    reason the Bayesian network is wired into the planner rather than printed
    on a dashboard.

    Serve and catering goals are left alone: their value does not depend on a
    demand forecast.
    """
    operations = operations or load_operations()
    economics = operations["economics"]
    margin = float(economics["gross_margin"])
    waste_fraction = float(economics["waste_fraction"])
    units = float(operations["goals"]["restock_units"])

    updated: list[PlanningGoal] = []
    for goal in domain.goals:
        if goal.item_id is None or goal.item_id not in profiles:
            updated.append(goal)
            continue
        posterior = demand.posteriors.get(goal.item_id)
        if posterior is None:
            updated.append(goal)
            continue

        price = profiles[goal.item_id].price
        gain = posterior.p_stockout * units * price * margin
        waste = (
            (1.0 - posterior.p_stockout)
            * units
            * price
            * (1.0 - margin)
            * waste_fraction
        )
        updated.append(goal.with_utility(gain - waste))

    return domain.with_goals(updated)


# ---------------------------------------------------------------------------
# HAND-OFF 4
# ---------------------------------------------------------------------------

def committed_work(
    plan: Plan,
    queue: Sequence[QueuedOrder],
    profiles: Mapping[str, ItemProfile],
    spec: DomainSpec,
) -> CommittedWork:
    """Project the plan's serve commitments onto schedulable work items.

    Orders the planner did not commit to are absent from the result, so the
    sequencer never schedules them. That absence is the hand-off doing its job.
    """
    committed_ids = {
        goal.goal_id.split("::", 1)[1]
        for goal in plan.achieved
        if goal.goal_id.startswith("serve::")
    }

    work: list[WorkItem] = []
    for order in queue:
        if order.order_id not in committed_ids:
            continue
        for position, item_id in enumerate(order.item_ids):
            profile = profiles.get(item_id)
            if profile is None:
                continue
            work.append(
                WorkItem(
                    work_id=f"{order.order_id}#{position}",
                    item_id=item_id,
                    station=profile.station,
                    service_seconds=profile.service_seconds,
                    order_id=order.order_id,
                    released_at=order.released_at,
                    config=_configuration(profile),
                )
            )

    return CommittedWork(
        work=tuple(work),
        station_parallelism={s.station_id: s.parallel for s in spec.stations},
        station_changeover={
            s.station_id: s.changeover_seconds for s in spec.stations
        },
        service_level_seconds=int(spec.meta.get("service_level_seconds", 300)),
    )


def _configuration(profile: ItemProfile) -> str:
    """What the station must be set up for -- drives changeover penalties.

    Milk type on the steam wand and item class in the oven are the two real
    changeovers in a cafe; using the item's category as a proxy keeps the
    model honest without inventing a configuration ontology the KB does not
    have.
    """
    return profile.category
