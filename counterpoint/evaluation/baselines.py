"""Baselines, including the one that matters: what the cafe already does.

``NaiveBaseline`` uses no planner and no search. It restocks anything below par
in a fixed order until the staff budget runs out, and serves the queue first
come, first served. That is not a straw man -- it is an accurate description of
counter service everywhere, and it is cheap, explainable and robust.

The integrated system has to beat *this*, not just beat uninformed search.
Beating uniform-cost search only proves the heuristic works.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from ..contracts import (
    CustomerRequest,
    FrontDeskDecision,
    ItemProfile,
    QueuedOrder,
    Scenario,
    WorkItem,
    CommittedWork,
)
from ..kr.ontology import DomainSpec
from ..planning.planner import Plan
from ..planning.strips import PlanState
from ..sequencing.astar import fifo_schedule

__all__ = ["NaiveBaseline"]


class NaiveBaseline:
    """Par-level restocking plus FIFO service. No planner, no search, no BN."""

    name = "naive_par_fifo"

    def __init__(self, system) -> None:
        self.system = system
        self.profiles: Mapping[str, ItemProfile] = system.profiles
        self.spec: DomainSpec = system.kb.spec
        self.operations = system.operations

    def decide(
        self,
        scenario: Scenario,
        queue: Sequence[QueuedOrder],
        request: CustomerRequest | None = None,
        options=None,
    ) -> FrontDeskDecision:
        labour = self.operations["labour"]
        peak_start = int(self.spec.meta.get("peak_start_minute", 120))
        window = max(1, peak_start * 2)
        deadline = peak_start if scenario.minute < peak_start else window
        horizon = max(
            int(labour["planning_horizon_floor_minutes"]), deadline - scenario.minute
        )
        budget = (
            horizon * 60.0
            * scenario.staff_available
            * float(labour["productive_fraction"])
        )

        # Serving the queue comes first, as it does in a real cafe.
        for order in queue:
            budget -= sum(
                self.profiles[i].service_seconds
                for i in order.item_ids
                if i in self.profiles
            ) + float(labour["serve_overhead_seconds"])

        # Then restock anything below par, in a fixed order, until time runs out.
        restock_seconds = float(labour["restock_seconds"])
        restocked: list[str] = []
        for item_id, profile in sorted(self.profiles.items()):
            if not profile.is_restockable:
                continue
            on_hand = int(scenario.stock.get(item_id, profile.par_level))
            if on_hand >= profile.par_level:
                continue
            if budget < restock_seconds:
                break
            budget -= restock_seconds
            restocked.append(item_id)

        work: list[WorkItem] = []
        for order in queue:
            for position, item_id in enumerate(order.item_ids):
                profile = self.profiles.get(item_id)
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
                        config=profile.category,
                    )
                )

        committed = CommittedWork(
            work=tuple(work),
            station_parallelism={s.station_id: s.parallel for s in self.spec.stations},
            station_changeover={
                s.station_id: s.changeover_seconds for s in self.spec.stations
            },
            service_level_seconds=int(self.spec.meta.get("service_level_seconds", 300)),
        )
        schedule = (
            fifo_schedule(committed)
            if work
            else _empty()
        )

        # The baseline still needs demand numbers for the UI and for the
        # recommender's stockout column; it simply does not ACT on them.
        demand = self.system.estimator.report(scenario)
        recommendations = self.system.recommend(request, demand, scenario)

        empty_plan = Plan(
            actions=(),
            achieved=(),
            unachieved=(),
            total_utility=0.0,
            final_state=PlanState(frozenset(), ()),
            utilisation={},
            nodes_expanded=0,
            runtime_seconds=0.0,
            optimal=False,
            strategy="par_level",
        )
        return FrontDeskDecision(
            scenario=scenario,
            recommendations=recommendations,
            demand=demand,
            plan=empty_plan,
            schedule=schedule,
            quoted_wait_seconds=schedule.max_wait_seconds,
            restock_actions=tuple(f"restock::{i}" for i in restocked),
            replans=0,
            narrative="Par-level restocking, first come first served.",
        )


def _empty():
    from ..contracts import ScheduleResult

    return ScheduleResult(
        schedule=(),
        makespan_seconds=0,
        max_wait_seconds=0,
        mean_wait_seconds=0.0,
        feasible=True,
        algorithm="none",
        nodes_expanded=0,
        nodes_generated=0,
        runtime_seconds=0.0,
    )
