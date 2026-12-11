"""The orchestrator: all four components, six hand-offs, one decision.

Flow
----
::

    scenario ──> [KR] ──H1──> [Bayesian network] ──H3──> [Planner] ──H4──> [A*]
                  │                                          ^              │
                  └────────────H2──────────────────────────> │              │
                                                             └─────H5───────┘
                                                      (infeasible -> replan)
                       [A*] ──H6──> [Bayesian network]   (quoted wait -> P(abandon))

The feedback edge, H5, is the part worth reading closely. When A* reports that
the best achievable schedule breaches the service level, the pipeline does not
shrug and ship it. It returns to the planner, **drops the lowest-utility
non-serving goal** (a restock run, or the catering prep), and re-runs. Dropping
that goal frees a staff member, who opens a second slot at the bottleneck
station -- so the next schedule is genuinely better, not merely re-sorted.

That is a closed loop between a planner and a search: the search's output
changes the planner's commitments, and the planner's commitments change the
search's state space. Queue orders are never dropped. A cafe that turns away
the customer in front of it to protect an average has misunderstood the
average.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..bayes.build import build_network, load_priors
from ..bayes.network import BayesNetwork
from ..bayes.service import DemandEstimator
from ..contracts import (
    CommittedWork,
    CustomerRequest,
    DemandReport,
    FrontDeskDecision,
    ItemProfile,
    PlanningDomain,
    QueuedOrder,
    Recommendation,
    SafetyVerdict,
    ScheduleResult,
    Scenario,
)
from ..kr.queries import KnowledgeBase
from ..planning.domain import (
    build_domain,
    committed_work,
    load_operations,
    reweight_goals,
)
from ..planning.planner import Plan, greedy_plan, plan
from ..sequencing.astar import fifo_schedule, sequence

__all__ = ["FrontDeskSystem", "PipelineOptions"]


@dataclass(frozen=True)
class PipelineOptions:
    """Switches the evaluation uses to ablate one hand-off at a time."""

    use_bayes_utilities: bool = True   # H3 on/off
    use_search: bool = True            # A* vs FIFO
    use_feedback: bool = True          # H5 on/off
    planner: str = "branch_and_bound"  # or "greedy"
    search_strategy: str = "astar"
    objective: str = "order_wait"
    inference_samples: int = 0         # >0 switches the BN to likelihood weighting

    @property
    def label(self) -> str:
        parts = [
            "BN" if self.use_bayes_utilities else "avg",
            "A*" if self.use_search else "FIFO",
            "fb" if self.use_feedback else "nofb",
            self.planner[:3],
        ]
        return "+".join(parts)


class FrontDeskSystem:
    """Loads a domain once, then answers scenarios."""

    def __init__(
        self,
        domain_path: str | Path = "domains/cafe.yaml",
        *,
        priors_path: str | Path | None = None,
        operations_path: str | Path | None = None,
        estimates: Mapping | None = None,
    ) -> None:
        self.kb = KnowledgeBase.from_yaml(domain_path)
        self.profiles: dict[str, ItemProfile] = self.kb.profiles()   # HAND-OFF 1
        self.priors = load_priors(priors_path)
        self.operations = load_operations(operations_path)
        self.network: BayesNetwork = build_network(
            self.profiles, self.priors, estimates=estimates
        )
        self.estimator = DemandEstimator(self.network, self.profiles, self.priors)

    # -- the whole pipeline -------------------------------------------------
    def decide(
        self,
        scenario: Scenario,
        queue: Sequence[QueuedOrder],
        request: CustomerRequest | None = None,
        options: PipelineOptions | None = None,
    ) -> FrontDeskDecision:
        options = options or PipelineOptions()
        service = self.operations["service"]
        timings: dict[str, float] = {}
        started = time.perf_counter()

        def lap(stage: str) -> None:
            nonlocal started
            now = time.perf_counter()
            timings[stage] = (now - started) * 1000.0
            started = now

        # H3: posteriors for every item.
        demand = self.estimator.report(
            scenario, samples=options.inference_samples
        )
        lap("bayesian inference")

        # H2: planning model from the knowledge base.
        domain = build_domain(
            self.profiles, queue, scenario, self.kb.spec, self.operations
        )
        if options.use_bayes_utilities:
            domain = reweight_goals(domain, demand, self.profiles, self.operations)
        lap("domain build (H2+H3)")

        current_plan, schedule, replans, extra_slots = self._plan_and_schedule(
            domain, queue, scenario, options, int(service["max_replans"])
        )
        lap("planning + search")

        quoted_wait = schedule.max_wait_seconds if schedule.schedule else 0
        recommendations = self.recommend(request, demand, scenario)
        lap("knowledge base queries")

        restock_actions = tuple(
            a.name for a in current_plan.actions if a.name.startswith("restock::")
        )
        narrative = self._narrate(
            scenario, current_plan, schedule, demand, replans, extra_slots
        )

        return FrontDeskDecision(
            scenario=scenario,
            recommendations=recommendations,
            demand=demand,
            plan=current_plan,
            schedule=schedule,
            quoted_wait_seconds=quoted_wait,
            restock_actions=restock_actions,
            replans=replans,
            narrative=narrative,
            timings=timings,
        )

    # -- planner <-> sequencer loop (H4 out, H5 back) -----------------------
    def _plan_and_schedule(
        self,
        domain: PlanningDomain,
        queue: Sequence[QueuedOrder],
        scenario: Scenario,
        options: PipelineOptions,
        max_replans: int,
    ) -> tuple[Plan, ScheduleResult, int, int]:
        service = self.operations["service"]
        max_items = int(service["max_work_items_for_search"])
        extra_slots = 0
        replans = 0

        while True:
            current_plan = (
                greedy_plan(domain, staff_count=scenario.staff_available)
                if options.planner == "greedy"
                else plan(domain, staff_count=scenario.staff_available)
            )

            # H4: the committed item set becomes the search space.
            committed = committed_work(
                current_plan, queue, self.profiles, self.kb.spec
            )
            if not committed.work:
                return current_plan, _empty_schedule(), replans, extra_slots

            committed = _with_extra_slots(committed, extra_slots)
            schedule = self._schedule(committed, options, max_items)

            # H5: feasibility flows back to the planner.
            if (
                schedule.feasible
                or not options.use_feedback
                or replans >= max_replans
            ):
                return current_plan, schedule, replans, extra_slots

            reduced = _drop_lowest_non_serving_goal(domain, current_plan)
            if reduced is None:
                # Nothing left to sacrifice: the queue alone breaches the
                # service level. Report it honestly rather than looping.
                return current_plan, schedule, replans, extra_slots

            domain = reduced
            extra_slots += 1
            replans += 1

    def _schedule(
        self, committed: CommittedWork, options: PipelineOptions, max_items: int
    ) -> ScheduleResult:
        if not options.use_search or len(committed.work) > max_items:
            return fifo_schedule(committed, objective=options.objective)
        try:
            return sequence(
                committed,
                strategy=options.search_strategy,
                objective=options.objective,
            )
        except RuntimeError:
            # Node limit hit mid-rush. Degrade to FIFO rather than hang; the
            # result records algorithm="fifo", so the degradation is visible.
            return fifo_schedule(committed, objective=options.objective)

    # -- the counter's answer to a customer ---------------------------------
    def recommend(
        self,
        request: CustomerRequest | None,
        demand: DemandReport,
        scenario: Scenario,
        limit: int = 6,
    ) -> tuple[Recommendation, ...]:
        """Rank items that are *provably* servable under the restriction.

        Ranking prefers items unlikely to run out, then cheaper ones, so the
        counter is not steered into recommending the thing about to vanish.
        Items whose safety cannot be proved appear only as UNKNOWN, and never
        above a proved-safe item.

        One wrinkle worth stating. Made-to-order items (par_level 0) can never
        stock out of the case, so their stockout probability is near zero and a
        pure risk ordering floats every drink above every pastry -- a bakery
        recommender that never mentions a croissant. When the customer has not
        named a category, items actually in the case are therefore ranked
        first: those are the ones they are looking at.
        """
        if request is None:
            request = CustomerRequest()

        results: list[Recommendation] = []
        for item_id, profile in self.profiles.items():
            if request.category and profile.category != request.category:
                continue
            if request.max_price is not None and profile.price > request.max_price:
                continue

            answer = self.kb.safety(item_id, request.exclude_allergens)
            if answer.verdict is SafetyVerdict.UNSAFE:
                continue

            posterior = demand.posteriors.get(item_id)
            p_stockout = posterior.p_stockout if posterior else 0.0
            units = int(scenario.stock.get(item_id, profile.par_level))
            if profile.par_level > 0 and units <= 0:
                continue  # nothing in the case; do not offer it

            substitution = (
                f"{answer.substitutions[0][0]} -> {answer.substitutions[0][1]}"
                if answer.substitutions
                else None
            )
            results.append(
                Recommendation(
                    made_to_order=profile.par_level <= 0,
                    item_id=item_id,
                    name=profile.name,
                    verdict=answer.verdict,
                    reason=answer.reason,
                    price=profile.price,
                    p_stockout=p_stockout,
                    units_in_case=units,
                    substitution=substitution,
                    pairs_with=self.kb.pairs(item_id),
                )
            )

        rank = {
            SafetyVerdict.SAFE: 0,
            SafetyVerdict.SAFE_WITH_SUBSTITUTION: 1,
            SafetyVerdict.UNKNOWN: 2,
        }
        results.sort(
            key=lambda r: (
                rank.get(r.verdict, 3),
                # Without a stated category, what is in the case comes first.
                0 if (request.category or not r.made_to_order) else 1,
                r.p_stockout if not request.in_a_hurry else 0.0,
                r.price,
            )
        )
        return tuple(results[:limit])

    # -- narration ----------------------------------------------------------
    def _narrate(
        self,
        scenario: Scenario,
        current_plan: Plan,
        schedule: ScheduleResult,
        demand: DemandReport,
        replans: int,
        extra_slots: int,
    ) -> str:
        riskiest = demand.riskiest(1)
        lines = [
            f"Foot traffic is most likely {max(demand.foot_traffic, key=demand.foot_traffic.get)}"
            f" ({max(demand.foot_traffic.values()):.0%} confidence)."
        ]
        if riskiest:
            top = riskiest[0]
            lines.append(
                f"Highest stockout risk: {self.profiles[top.item_id].name} "
                f"at {top.p_stockout:.0%}."
            )
        restocks = [a for a in current_plan.actions if a.name.startswith("restock::")]
        if restocks:
            names = ", ".join(
                self.profiles[a.name.split('::', 1)[1]].name for a in restocks
            )
            lines.append(f"Plan commits to restocking: {names}.")
        else:
            lines.append("No restock run fits; the queue takes priority.")
        if schedule.schedule:
            lines.append(
                f"{schedule.algorithm} schedules {len(schedule.schedule)} items, "
                f"longest wait {schedule.max_wait_seconds}s "
                f"({'within' if schedule.feasible else 'OVER'} the service level)."
            )
        if replans:
            lines.append(
                f"Replanned {replans}x after the schedule breached the service "
                f"level; {extra_slots} extra station slot(s) freed by dropping "
                "lower-value goals."
            )
        return " ".join(lines)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _empty_schedule() -> ScheduleResult:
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


def _with_extra_slots(committed: CommittedWork, extra: int) -> CommittedWork:
    """Give the busiest station the slots freed by dropping a non-serving goal."""
    if extra <= 0:
        return committed
    load: dict[str, int] = {}
    for item in committed.work:
        load[item.station] = load.get(item.station, 0) + item.service_seconds
    if not load:
        return committed
    bottleneck = max(load, key=load.get)
    parallelism = dict(committed.station_parallelism)
    parallelism[bottleneck] = parallelism.get(bottleneck, 1) + extra
    return CommittedWork(
        work=committed.work,
        station_parallelism=parallelism,
        station_changeover=committed.station_changeover,
        service_level_seconds=committed.service_level_seconds,
    )


def _drop_lowest_non_serving_goal(
    domain: PlanningDomain, current_plan: Plan
) -> PlanningDomain | None:
    """Remove the cheapest-to-lose goal the plan committed to.

    Serve goals are never candidates: the feedback loop sacrifices back-of-house
    work to protect the queue, not the other way round.
    """
    candidates = [
        g
        for g in current_plan.achieved
        if not g.goal_id.startswith("serve::")
    ]
    if not candidates:
        return None
    victim = min(candidates, key=lambda g: g.utility)
    return domain.with_goals(
        [g for g in domain.goals if g.goal_id != victim.goal_id]
    )
