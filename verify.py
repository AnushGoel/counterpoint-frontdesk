#!/usr/bin/env python3
"""Counterpoint — verification script.

ONE COMMAND TO CHECK THE WHOLE SUBMISSION.

    python verify.py

It checks, from a cold start, that every claim this project makes is true of
the code as submitted: that each component meets the brief's stated minimums,
that all six hand-offs genuinely pass data AND change the consumer's
behaviour, that the algorithms are correct against independent references,
that the safety invariant holds, that the test suite passes, and that the
pipeline runs end to end.

Results are written to ``results/`` and reused on the next run, so a second
verification takes seconds rather than minutes:

    python verify.py                 # fast: reuse a cached evaluation sweep
    python verify.py --refresh       # re-run the sweep from scratch
    python verify.py --days 50       # shorter sweep (wider intervals)
    python verify.py --skip-eval     # structural checks only, ~20 seconds
    python verify.py --quick         # skip the sweep and the pytest subprocess

Exit code is 0 if everything passed and 1 otherwise, so it can be used in CI.

Nothing here is cosmetic. Each check is a claim made in README.md, the report
or the notebooks, restated as something that can fail.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CAFE = REPO_ROOT / "domains" / "cafe.yaml"
DELI = REPO_ROOT / "domains" / "deli.yaml"

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
RULE = "=" * 78
THIN = "-" * 78


# ---------------------------------------------------------------------------
# Result plumbing
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Check:
    section: str
    name: str
    status: str
    detail: str
    evidence: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status != FAIL


class Report:
    def __init__(self) -> None:
        self.checks: list[Check] = []
        self.started = time.perf_counter()
        self.meta: dict = {}
        self._section: str | None = None

    def section(self, title: str) -> None:
        self._section = title
        print(f"\n{RULE}\n{title}\n{RULE}")

    def run(self, name: str, fn: Callable[[], tuple[bool, str, str]]) -> Check:
        """Run one check. ``fn`` returns (passed, detail, evidence)."""
        start = time.perf_counter()
        try:
            passed, detail, evidence = fn()
            status = PASS if passed else FAIL
        except Exception as error:  # a check that explodes is a failed check
            status = FAIL
            detail = f"{type(error).__name__}: {error}"
            evidence = ""
        elapsed = time.perf_counter() - start

        check = Check(self._section or "", name, status, detail, evidence, elapsed)
        self.checks.append(check)
        marker = {PASS: "  ok  ", FAIL: " FAIL ", SKIP: " skip "}[status]
        print(f"[{marker}] {name}")
        print(f"          {detail}")
        if evidence:
            for line in evidence.splitlines():
                print(f"          | {line}")
        return check

    def skip(self, name: str, reason: str) -> None:
        self.checks.append(Check(self._section or "", name, SKIP, reason))
        print(f"[ skip ] {name}\n          {reason}")

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == PASS)

    @property
    def skipped(self) -> int:
        return sum(1 for c in self.checks if c.status == SKIP)


# ---------------------------------------------------------------------------
# Section A — environment
# ---------------------------------------------------------------------------

def check_environment(report: Report) -> None:
    report.section("A. ENVIRONMENT")

    def python_version():
        major, minor = sys.version_info[:2]
        ok = (major, minor) >= (3, 10)
        return ok, f"Python {platform.python_version()} (requires >= 3.10)", ""

    def dependencies():
        missing, found = [], []
        for module in ("numpy", "pandas", "yaml"):
            try:
                imported = __import__(module)
                found.append(f"{module} {getattr(imported, '__version__', 'n/a')}")
            except ImportError:
                missing.append(module)
        detail = ", ".join(found) if found else "none found"
        if missing:
            return False, f"missing required: {', '.join(missing)}", detail
        return True, f"core dependencies present ({detail})", ""

    def package_imports():
        import counterpoint
        from counterpoint import bayes, contracts, evaluation, integration, kr, planning, sequencing  # noqa: F401
        return True, f"counterpoint {counterpoint.__version__} imports cleanly", ""

    report.run("Python version", python_version)
    report.run("Required dependencies", dependencies)
    report.run("Package imports", package_imports)


# ---------------------------------------------------------------------------
# Section B — the brief's component minimums
# ---------------------------------------------------------------------------

def check_minimums(report: Report, state: dict) -> None:
    report.section("B. COMPONENT MINIMUMS REQUIRED BY THE BRIEF")

    from counterpoint.contracts import DayType, LocalEvent, QueuedOrder, Scenario, Weather
    from counterpoint.integration import FrontDeskSystem

    system = FrontDeskSystem(CAFE)
    state["system"] = system
    state["scenario"] = Scenario(
        day_type=DayType.WEEKDAY, weather=Weather.COLD_WET, local_event=LocalEvent.NONE,
        minute=95, queue_depth=6, staff_available=2,
        stock={item: 3 for item in system.profiles},
    )
    state["queue"] = [
        QueuedOrder("o1", ("latte", "croissant"), 0),
        QueuedOrder("o2", ("americano", "ham_cheese_croissant"), 0),
        QueuedOrder("o3", ("cappuccino",), 20),
        QueuedOrder("o4", ("matcha_latte", "lemon_tart"), 35),
    ]

    def kr_scale():
        scale = system.kb.scale()
        state["kb_scale"] = scale
        ok = scale["entities"] >= 30 and scale["rules"] >= 10
        evidence = (
            f"entities {scale['entities']} (>= 30 required)\n"
            f"rules {scale['rules']} (>= 10 required)\n"
            f"triples {scale['triples_total']} "
            f"({scale['triples_derived']} derived by forward chaining)"
        )
        return ok, "Knowledge representation meets the stated minimums", evidence

    def kr_inference_is_real():
        derived = system.kb.scale()["triples_derived"]
        ok = derived > 0 and system.kb.store.holds("almond_croissant", "unsafe_for", "nut")
        chain = system.kb.explain_safety("almond_croissant", "nut")
        return ok, "KB performs multi-hop inference, not lookup", "\n".join(chain)

    def bn_scale():
        summary = system.network.summary()
        state["bn_summary"] = summary
        ok = summary["nodes"] >= 6
        evidence = (
            f"nodes {summary['nodes']} (>= 6 required), edges {summary['edges']}, "
            f"max parents {summary['max_parents']}, CPT entries {summary['cpt_entries']}"
        )
        return ok, "Bayesian network meets the stated minimums", evidence

    def bn_cpt_provenance():
        sources = system.network.cpt_sources()
        kinds: dict[str, int] = {}
        for value in sources.values():
            kinds[value.split(":")[0]] = kinds.get(value.split(":")[0], 0) + 1
        ok = bool(sources) and all(v for v in sources.values())
        evidence = "\n".join(f"{k}: {v} nodes" for k, v in sorted(kinds.items()))
        return ok, "Every CPT records its provenance", evidence

    def planning_goals():
        from counterpoint.planning import build_domain
        domain = build_domain(
            system.profiles, state["queue"], state["scenario"],
            system.kb.spec, system.operations,
        )
        state["domain"] = domain
        kinds = {g.goal_id.split("::")[0] for g in domain.goals}
        ok = len(domain.goals) >= 3 and len(kinds) >= 2
        evidence = (
            f"{len(domain.goals)} goals (>= 3 required) of {len(kinds)} kinds: "
            f"{', '.join(sorted(kinds))}\n"
            f"{len(domain.actions)} actions, {len(domain.resources)} resource pools"
        )
        return ok, "Planner has at least three competing goals", evidence

    def resources_bind():
        domain = state["domain"]
        demanded = sum(a.consumes.get("staff_seconds", 0.0) for a in domain.actions)
        capacity = domain.resource("staff_seconds").capacity
        ok = demanded > capacity
        evidence = (
            f"staff-seconds demanded {demanded:,.0f} vs available {capacity:,.0f} "
            f"({demanded / capacity:.2f}x oversubscribed)"
        )
        detail = (
            "Resource constraint genuinely binds"
            if ok else
            "Every goal is affordable - the planner is not planning anything"
        )
        return ok, detail, evidence

    def search_informed_and_uninformed():
        from counterpoint.planning import committed_work, plan
        from counterpoint.sequencing import sequence
        result = plan(state["domain"], staff_count=2)
        committed = committed_work(result, state["queue"], system.profiles, system.kb.spec)
        state["committed"] = committed
        informed = sequence(committed, strategy="astar")
        uninformed = sequence(committed, strategy="ucs")
        state["informed"], state["uninformed"] = informed, uninformed
        ok = informed.optimal and uninformed.optimal
        evidence = (
            f"informed   {informed.algorithm}: {informed.nodes_expanded} nodes, "
            f"cost {informed.mean_wait_seconds:.1f}s, {informed.runtime_seconds*1000:.0f} ms\n"
            f"uninformed {uninformed.algorithm}: {uninformed.nodes_expanded} nodes, "
            f"cost {uninformed.mean_wait_seconds:.1f}s, {uninformed.runtime_seconds*1000:.0f} ms"
        )
        return ok, "Both an informed and an uninformed search are implemented", evidence

    report.run("KR: >= 30 entities and >= 10 rules", kr_scale)
    report.run("KR: inference, not lookup", kr_inference_is_real)
    report.run("BN: >= 6 nodes with justified structure", bn_scale)
    report.run("BN: CPT sources documented", bn_cpt_provenance)
    report.run("Planning: >= 3 competing goals", planning_goals)
    report.run("Planning: resource constraint binds", resources_bind)
    report.run("Search: informed + uninformed implemented", search_informed_and_uninformed)


# ---------------------------------------------------------------------------
# Section C — the six hand-offs
# ---------------------------------------------------------------------------

def check_handoffs(report: Report, state: dict) -> None:
    report.section("C. HAND-OFFS  (payload crosses AND changes the consumer)")

    from counterpoint.bayes import build_network
    from counterpoint.bayes.build import demand_node
    from counterpoint.contracts import DayType, LocalEvent, QueuedOrder, Scenario, Weather
    from counterpoint.integration import PipelineOptions
    from counterpoint.planning import build_domain, committed_work, plan, reweight_goals

    system, scenario, queue = state["system"], state["scenario"], state["queue"]

    def h1():
        profiles = dict(system.kb.profiles())
        before = build_network(profiles, system.priors)[demand_node("latte")]
        profiles["latte"] = dataclasses.replace(profiles["latte"], bn_parents=())
        after = build_network(profiles, system.priors)[demand_node("latte")]
        ok = before.parents != after.parents and before.cpt.size > after.cpt.size
        evidence = (
            f"with KB tags   : parents {before.parents}, {before.cpt.size} CPT entries\n"
            f"tags removed   : parents {after.parents}, {after.cpt.size} CPT entries"
        )
        return ok, "H1 KR -> BN: KB tags determine the network's edges", evidence

    def h2():
        domain = state["domain"]
        restockable = set(system.kb.restockable())
        goals = {g.item_id for g in domain.goals if g.goal_id.startswith("restock::")}
        excluded = set(system.profiles) - restockable
        ok = bool(goals) and goals <= restockable and bool(excluded)
        evidence = (
            f"{len(goals)} restock goals, all from the KB's {len(restockable)} "
            f"derived restockable items\n"
            f"{len(excluded)} items deliberately excluded by rules R07/R08"
        )
        return ok, "H2 KR -> planner: derived tags decide which goals exist", evidence

    def h3():
        differed = None
        for weather in (Weather.COLD_WET, Weather.MILD, Weather.WARM_SUNNY):
            for event in (LocalEvent.NONE, LocalEvent.MARKET, LocalEvent.CONFERENCE):
                sc = Scenario(
                    day_type=DayType.WEEKDAY, weather=weather, local_event=event,
                    minute=95, queue_depth=6, staff_available=2,
                    stock={i: 3 for i in system.profiles},
                )
                domain = build_domain(
                    system.profiles, queue, sc, system.kb.spec, system.operations
                )
                flat = plan(domain, staff_count=2).achieved_ids
                weighted = plan(
                    reweight_goals(
                        domain, system.estimator.report(sc),
                        system.profiles, system.operations,
                    ),
                    staff_count=2,
                ).achieved_ids
                if flat != weighted:
                    differed = (weather.value, event.value, flat, weighted)
                    break
            if differed:
                break
        ok = differed is not None
        if ok:
            weather, event, flat, weighted = differed
            def restocks(ids):
                return sorted(i.split("::")[1] for i in ids if i.startswith("restock::"))
            evidence = (
                f"scenario: {weather}, event={event}\n"
                f"flat KB utilities  -> restock {restocks(flat)}\n"
                f"BN posteriors      -> restock {restocks(weighted)}"
            )
        else:
            evidence = "posteriors never changed a commitment - H3 would be decorative"
        return ok, "H3 BN -> planner: posteriors change what is committed", evidence

    def h4():
        result = plan(state["domain"], staff_count=2)
        committed = committed_work(result, queue, system.profiles, system.kb.spec)
        served = {
            g.goal_id.split("::", 1)[1] for g in result.achieved
            if g.goal_id.startswith("serve::")
        }
        scheduled = {w.order_id for w in committed.work}
        reduced = dataclasses.replace(
            result,
            achieved=tuple(
                g for g in result.achieved if g.goal_id != f"serve::{queue[0].order_id}"
            ),
        )
        smaller = committed_work(reduced, queue, system.profiles, system.kb.spec)
        ok = scheduled <= served and len(smaller.work) < len(committed.work)
        evidence = (
            f"planner committed {len(served)} orders -> {len(committed.work)} work items\n"
            f"dropping one commitment -> {len(smaller.work)} work items "
            f"(the search space shrinks)"
        )
        return ok, "H4 planner -> search: commitments define the search space", evidence

    def h5():
        overload = Scenario(
            day_type=DayType.WEEKDAY, weather=Weather.COLD_WET, local_event=LocalEvent.NONE,
            minute=95, queue_depth=9, staff_available=1,
            stock={i: 0 for i in system.profiles},
        )
        heavy = [
            QueuedOrder(f"o{i}", (item,), 0)
            for i, item in enumerate(
                ["latte", "cappuccino", "matcha_latte", "hot_chocolate", "chai_latte"], 1
            )
        ]
        with_fb = system.decide(overload, heavy, None, PipelineOptions(use_feedback=True))
        without = system.decide(overload, heavy, None, PipelineOptions(use_feedback=False))
        served = {s.work_id.split("#", 1)[0] for s in with_fb.schedule.schedule}
        ok = (
            with_fb.replans > 0
            and with_fb.schedule.max_wait_seconds < without.schedule.max_wait_seconds
            and served == {o.order_id for o in heavy}
        )
        evidence = (
            f"feedback ON : {with_fb.replans} replans, longest wait "
            f"{with_fb.schedule.max_wait_seconds}s, feasible={with_fb.schedule.feasible}\n"
            f"feedback OFF: {without.replans} replans, longest wait "
            f"{without.schedule.max_wait_seconds}s, feasible={without.schedule.feasible}\n"
            f"all {len(served)} queued orders still served (no customer sacrificed)"
        )
        return ok, "H5 search -> planner: infeasibility forces a better plan", evidence

    def h6():
        short = system.estimator.abandon_risk(scenario, 30)
        long = system.estimator.abandon_risk(scenario, 600)
        decision = system.decide(scenario, queue)
        ok = short < long and decision.quoted_wait_seconds == decision.schedule.max_wait_seconds
        evidence = (
            f"P(abandon | 30s quoted)  = {short:.3f}\n"
            f"P(abandon | 600s quoted) = {long:.3f}\n"
            f"quoted wait is the schedule's longest wait "
            f"({decision.quoted_wait_seconds}s)"
        )
        return ok, "H6 search -> BN: quoted wait becomes evidence", evidence

    for name, fn in [
        ("H1  KR -> Bayesian network", h1),
        ("H2  KR -> planner", h2),
        ("H3  Bayesian network -> planner", h3),
        ("H4  planner -> A* sequencer", h4),
        ("H5  A* sequencer -> planner  (FEEDBACK)", h5),
        ("H6  A* sequencer -> Bayesian network", h6),
    ]:
        report.run(name, fn)


# ---------------------------------------------------------------------------
# Section D — algorithmic correctness against independent references
# ---------------------------------------------------------------------------

def check_algorithms(report: Report, state: dict) -> None:
    report.section("D. ALGORITHMIC CORRECTNESS (checked against references)")

    import numpy as np

    from counterpoint.bayes import BayesNetwork, Node
    from counterpoint.planning import greedy_plan, plan, reweight_goals
    from counterpoint.sequencing import SequencingProblem, fifo_schedule, sequence
    from counterpoint.sequencing.heuristics import order_wait_lower_bound

    system = state["system"]

    def ve_matches_enumeration():
        network = BayesNetwork([
            Node("Cloudy", ("no", "yes"), (), np.array([0.5, 0.5])),
            Node("Sprinkler", ("no", "yes"), ("Cloudy",), np.array([[0.5, 0.5], [0.9, 0.1]])),
            Node("Rain", ("no", "yes"), ("Cloudy",), np.array([[0.8, 0.2], [0.2, 0.8]])),
            Node("WetGrass", ("no", "yes"), ("Sprinkler", "Rain"),
                 np.array([[[1.0, 0.0], [0.1, 0.9]], [[0.1, 0.9], [0.01, 0.99]]])),
        ])
        network.validate()
        worst, lines = 0.0, []
        for target, evidence in [
            ("Rain", {}), ("Rain", {"WetGrass": "yes"}),
            ("Rain", {"WetGrass": "yes", "Sprinkler": "yes"}),
            ("Cloudy", {"WetGrass": "yes"}),
        ]:
            fast = network.query(target, evidence).distribution["yes"]
            slow = network.enumerate_exact(target, evidence).distribution["yes"]
            worst = max(worst, abs(fast - slow))
            lines.append(
                f"P({target}|{evidence or '-'}) VE {fast:.6f} vs enumeration {slow:.6f}"
            )
        return worst < 1e-9, (
            f"Variable elimination matches exhaustive enumeration "
            f"(worst difference {worst:.2e})"
        ), "\n".join(lines)

    def explaining_away():
        network = BayesNetwork([
            Node("Cloudy", ("no", "yes"), (), np.array([0.5, 0.5])),
            Node("Sprinkler", ("no", "yes"), ("Cloudy",), np.array([[0.5, 0.5], [0.9, 0.1]])),
            Node("Rain", ("no", "yes"), ("Cloudy",), np.array([[0.8, 0.2], [0.2, 0.8]])),
            Node("WetGrass", ("no", "yes"), ("Sprinkler", "Rain"),
                 np.array([[[1.0, 0.0], [0.1, 0.9]], [[0.1, 0.9], [0.01, 0.99]]])),
        ])
        a = network.query("Rain", {"WetGrass": "yes"})["yes"]
        b = network.query("Rain", {"WetGrass": "yes", "Sprinkler": "yes"})["yes"]
        return b < a, (
            "Network reproduces explaining-away (a known qualitative behaviour)"
        ), f"P(rain|wet) = {a:.4f} -> P(rain|wet, sprinkler) = {b:.4f}"

    def astar_optimal():
        informed, uninformed = state["informed"], state["uninformed"]
        ok = abs(informed.mean_wait_seconds - uninformed.mean_wait_seconds) < 1e-6
        ratio = uninformed.nodes_expanded / max(1, informed.nodes_expanded)
        return ok, (
            f"A* reaches the same optimal cost as uninformed search, "
            f"expanding {ratio:.1f}x fewer nodes"
        ), (
            f"A*  cost {informed.mean_wait_seconds:.2f}s, "
            f"{informed.nodes_expanded} nodes\n"
            f"UCS cost {uninformed.mean_wait_seconds:.2f}s, "
            f"{uninformed.nodes_expanded} nodes"
        )

    def heuristic_admissible():
        import random
        from counterpoint.contracts import CommittedWork, WorkItem
        menu = [
            ("latte", "steam", 95, "hot_drink"), ("americano", "bar", 50, "hot_drink"),
            ("croissant", "counter", 25, "pastry"), ("hamcheese", "oven", 150, "savoury"),
            ("espresso", "bar", 45, "hot_drink"), ("tart", "counter", 30, "cake"),
        ]
        worst_ratio, violations, tested = 0.0, 0, 0
        for seed in range(8):
            rng = random.Random(seed)
            work, index = [], 0
            for order in range(4):
                for _ in range(rng.choice([1, 1, 2])):
                    item, station, seconds, config = rng.choice(menu)
                    work.append(WorkItem(f"w{index}", item, station, seconds,
                                         f"o{order}", 0, config))
                    index += 1
            committed = CommittedWork(
                tuple(work), {"steam": 1, "bar": 1, "counter": 1, "oven": 2},
                {"steam": 15, "bar": 20, "counter": 0, "oven": 45}, 300,
            )
            problem = SequencingProblem(committed, objective="order_wait")
            estimate = order_wait_lower_bound(problem, problem.initial())
            optimal = sequence(committed, strategy="ucs")
            true_cost = optimal.mean_wait_seconds * len(problem.order_ids)
            tested += 1
            if estimate > true_cost + 1e-6:
                violations += 1
            if true_cost > 0:
                worst_ratio = max(worst_ratio, estimate / true_cost)
        return violations == 0, (
            f"Heuristic never exceeded the true optimal cost on {tested} instances"
        ), (
            f"admissibility violations: {violations}\n"
            f"tightest observed h/optimal ratio: {worst_ratio:.3f} "
            f"(1.0 would be a perfect heuristic)"
        )

    def astar_beats_fifo():
        import random
        from counterpoint.contracts import CommittedWork, WorkItem
        menu = [
            ("latte", "steam", 95, "hot_drink"), ("cappuccino", "steam", 95, "hot_drink"),
            ("americano", "bar", 50, "hot_drink"), ("croissant", "counter", 25, "pastry"),
            ("drip", "counter", 20, "hot_drink"), ("hamcheese", "oven", 150, "savoury"),
        ]
        losses, wins, ties = 0, 0, 0
        for seed in range(20):
            rng = random.Random(seed)
            work, index = [], 0
            for order in range(5):
                for _ in range(rng.choice([1, 1, 2])):
                    item, station, seconds, config = rng.choice(menu)
                    work.append(WorkItem(f"w{index}", item, station, seconds,
                                         f"o{order}", 0, config))
                    index += 1
            if len(work) > 12:
                continue
            committed = CommittedWork(
                tuple(work), {"steam": 1, "bar": 1, "counter": 1, "oven": 2},
                {"steam": 15, "bar": 20, "counter": 0, "oven": 45}, 300,
            )
            a = sequence(committed, strategy="astar").mean_wait_seconds
            f = fifo_schedule(committed).mean_wait_seconds
            if a > f + 1e-9:
                losses += 1
            elif a < f - 1e-9:
                wins += 1
            else:
                ties += 1
        return losses == 0, (
            "A* never loses to FIFO on the metric it optimises"
        ), f"wins {wins}, ties {ties}, losses {losses} (losses must be 0)"

    def branch_and_bound_dominates_greedy():
        weighted = reweight_goals(
            state["domain"], system.estimator.report(state["scenario"]),
            system.profiles, system.operations,
        )
        exact = plan(weighted, staff_count=2)
        approx = greedy_plan(weighted, staff_count=2)
        ok = exact.total_utility >= approx.total_utility - 1e-9
        return ok, "Branch and bound never scores below greedy", (
            f"branch and bound {exact.total_utility:.2f} "
            f"({len(exact.achieved)} goals, optimal={exact.optimal})\n"
            f"greedy density   {approx.total_utility:.2f} "
            f"({len(approx.achieved)} goals)"
        )

    def domain_portability():
        from counterpoint.integration import FrontDeskSystem
        deli = FrontDeskSystem(DELI)
        same_rules = [r.rule_id for r in deli.kb.engine.rules] == [
            r.rule_id for r in system.kb.engine.rules
        ]
        ok = same_rules and deli.kb.scale()["triples_derived"] > 0
        return ok, "A second business runs on the same rules, no code change", (
            f"cafe: {system.kb.scale()['items']} items, "
            f"{system.kb.scale()['triples_derived']} derived facts\n"
            f"deli: {deli.kb.scale()['items']} items, "
            f"{deli.kb.scale()['triples_derived']} derived facts\n"
            f"identical rule set: {same_rules}"
        )

    report.run("BN: variable elimination vs exhaustive enumeration", ve_matches_enumeration)
    report.run("BN: explaining-away behaviour", explaining_away)
    report.run("Search: A* optimal (agrees with uninformed search)", astar_optimal)
    report.run("Search: heuristic admissible on sampled instances", heuristic_admissible)
    report.run("Search: A* never loses to the FIFO baseline", astar_beats_fifo)
    report.run("Planning: branch and bound >= greedy", branch_and_bound_dominates_greedy)
    report.run("Portability: same rules, different domain", domain_portability)


# ---------------------------------------------------------------------------
# Section E — the safety invariant
# ---------------------------------------------------------------------------

def check_safety(report: Report, state: dict) -> None:
    report.section("E. SAFETY INVARIANT  (no acceptable trade-off)")

    from counterpoint.contracts import CustomerRequest, SafetyVerdict
    from counterpoint.kr import KnowledgeBase

    system, scenario, queue = state["system"], state["scenario"], state["queue"]

    def never_recommends_unsafe():
        checked, allergens = 0, ("nut", "dairy", "gluten", "sesame", "soy", "egg")
        for allergen in allergens:
            decision = system.decide(
                scenario, queue, CustomerRequest(exclude_allergens=(allergen,))
            )
            for recommendation in decision.recommendations:
                checked += 1
                if recommendation.verdict is SafetyVerdict.UNSAFE:
                    return False, f"UNSAFE item recommended for {allergen}", ""
                if not system.kb.safety(recommendation.item_id, (allergen,)).servable:
                    return False, (
                        f"recommended {recommendation.item_id} that the KB "
                        f"cannot prove servable for {allergen}"
                    ), ""
        return True, (
            f"No unsafe recommendation across {len(allergens)} allergens "
            f"({checked} recommendations checked)"
        ), ""

    def conditional_safety_is_universal():
        latte = system.kb.safety("latte", ("dairy",))
        croissant = system.kb.safety("croissant", ("dairy",))
        ok = (
            latte.verdict is SafetyVerdict.SAFE_WITH_SUBSTITUTION
            and croissant.verdict is SafetyVerdict.UNSAFE
        )
        return ok, (
            "Substitution relief requires EVERY allergen source to be swappable"
        ), (
            f"latte     (milk only, substitutable) -> {latte.verdict.value}\n"
            f"croissant (milk + butter, butter not) -> {croissant.verdict.value}"
        )

    def fails_closed_on_unknown():
        kb = KnowledgeBase.from_yaml(CAFE)
        kb.store.add("mystery_bun", "is_a", "menu_item")
        kb.store.add("mystery_bun", "contains", "unlisted_syrup")
        kb.engine.run(kb.store)
        answer = kb.safety("mystery_bun", ("nut",))
        ok = answer.verdict is SafetyVerdict.UNKNOWN and not answer.servable
        return ok, "An uncharacterised ingredient yields UNKNOWN, never SAFE", (
            f"verdict {answer.verdict.value}, servable={answer.servable}\n{answer.reason}"
        )

    def verdict_is_auditable():
        chain = system.kb.explain_safety("almond_croissant", "nut")
        ok = len(chain) >= 3 and any("R0" in line for line in chain)
        return ok, "Every verdict exposes its derivation chain", "\n".join(chain)

    report.run("No unsafe recommendation is ever returned", never_recommends_unsafe)
    report.run("Conditional safety is universal, not existential", conditional_safety_is_universal)
    report.run("Fails closed on an uncharacterised ingredient", fails_closed_on_unknown)
    report.run("Allergen verdicts are auditable", verdict_is_auditable)


# ---------------------------------------------------------------------------
# Section F — the test suite
# ---------------------------------------------------------------------------

def check_tests(report: Report, quick: bool) -> None:
    report.section("F. AUTOMATED TEST SUITE")
    if quick:
        report.skip("pytest suite", "--quick given; run `pytest -q` separately")
        return

    def run_pytest():
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", "tests"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
        )
        tail = [ln for ln in completed.stdout.strip().splitlines() if ln.strip()][-3:]
        return completed.returncode == 0, (
            "All tests pass" if completed.returncode == 0 else "Test failures present"
        ), "\n".join(tail)

    report.run("pytest tests/ (includes one test per hand-off)", run_pytest)


# ---------------------------------------------------------------------------
# Section G — end-to-end execution
# ---------------------------------------------------------------------------

def check_end_to_end(report: Report, state: dict) -> None:
    report.section("G. END-TO-END EXECUTION  (the brief's one-command requirement)")

    from counterpoint.contracts import CustomerRequest

    system, scenario, queue = state["system"], state["scenario"], state["queue"]

    def single_call():
        start = time.perf_counter()
        decision = system.decide(
            scenario, queue, CustomerRequest(exclude_allergens=("nut",))
        )
        elapsed = time.perf_counter() - start
        state["decision"] = decision
        ok = bool(
            decision.recommendations and decision.demand.posteriors
            and decision.schedule.schedule and decision.narrative
        )
        return ok, f"Full pipeline runs in a single call ({elapsed*1000:.0f} ms)", (
            f"{len(decision.recommendations)} recommendations, "
            f"{len(decision.demand.posteriors)} posteriors, "
            f"{len(decision.plan.achieved)} goals committed, "
            f"{len(decision.schedule.schedule)} items scheduled\n"
            f"{decision.narrative}"
        )

    def cli_runs():
        completed = subprocess.run(
            [sys.executable, "run_pipeline.py"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
        )
        ok = completed.returncode == 0 and "DECISION" in completed.stdout
        return ok, "`python run_pipeline.py` completes successfully", (
            f"{len(completed.stdout.splitlines())} lines of output, exit code "
            f"{completed.returncode}"
        )

    report.run("Pipeline in one call", single_call)
    report.run("Command-line entry point", cli_runs)


# ---------------------------------------------------------------------------
# Section H — evaluation against a baseline (cached)
# ---------------------------------------------------------------------------

def check_evaluation(report: Report, state: dict, days: int, refresh: bool,
                     skip: bool) -> None:
    report.section("H. EVALUATION vs A SIMPLER BASELINE")
    if skip:
        report.skip("paired ablation sweep", "--skip-eval given")
        return

    import pandas as pd

    from counterpoint.evaluation import paired_deltas, run_experiment, summarise

    raw_path = RESULTS_DIR / "evaluation_raw.csv"
    meta_path = RESULTS_DIR / "evaluation_meta.json"

    cached = None
    if raw_path.exists() and meta_path.exists() and not refresh:
        try:
            meta = json.loads(meta_path.read_text())
            if int(meta.get("days", 0)) >= days:
                cached = pd.read_csv(raw_path)
                print(f"  (reusing cached sweep: {meta['days']} days/regime, "
                      f"generated {meta.get('generated_at', 'unknown')})")
                print(f"  (use --refresh to re-run it)")
        except Exception:
            cached = None

    if cached is None:
        print(f"  running {days} paired days x 3 regimes x 6 configurations ...")
        start = time.perf_counter()
        frame = run_experiment(state["system"], days=days, seed=20260408)
        elapsed = time.perf_counter() - start
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(raw_path, index=False)
        meta_path.write_text(json.dumps({
            "days": days, "seed": 20260408, "rows": len(frame),
            "seconds": round(elapsed, 1),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, indent=2))
        print(f"  done in {elapsed:.0f}s -> {raw_path.relative_to(REPO_ROOT)}")
    else:
        frame = cached

    state["evaluation"] = frame
    summary = summarise(frame)
    summary.to_csv(RESULTS_DIR / "evaluation_summary.csv")

    def search_beats_fifo():
        lines, significant = [], 0
        for regime in ("quiet", "normal", "rush"):
            deltas = paired_deltas(frame, metric="mean_wait", regime=regime)
            row = deltas[deltas.config == "no_search_fifo"].iloc[0]
            faster = row["ci95_high"] < 0
            significant += int(faster)
            lines.append(
                f"{regime:7s} full - FIFO = {row['mean_mean_wait_gain']:+7.2f}s  "
                f"CI({row['ci95_low']:+.2f}, {row['ci95_high']:+.2f})  "
                f"{'A* significantly faster' if faster else 'not distinguishable'}"
            )
        return significant >= 1, (
            f"A* significantly reduces customer wait in {significant}/3 regimes"
        ), "\n".join(lines)

    def feedback_reduces_breaches():
        pivot = frame.pivot_table(
            index="config", columns="regime", values="breach", aggfunc="mean"
        )
        full_rush = pivot.loc["full", "rush"]
        no_fb_rush = pivot.loc["no_feedback", "rush"]
        ok = full_rush <= no_fb_rush
        lines = [
            f"{regime:7s} full {pivot.loc['full', regime]:.4f}   "
            f"no_feedback {pivot.loc['no_feedback', regime]:.4f}   "
            f"naive {pivot.loc['naive_par_fifo', regime]:.4f}"
            for regime in ("quiet", "normal", "rush")
        ]
        return ok, (
            f"Feedback loop lowers the rush breach rate "
            f"({no_fb_rush:.4f} -> {full_rush:.4f})"
        ), "\n".join(lines)

    def zero_unsafe_in_sweep():
        total = int(frame["unsafe"].sum())
        return total == 0, (
            f"Zero allergen-unsafe recommendations across {len(frame)} runs"
        ), ""

    def baseline_comparison_reported():
        """The brief asks for an honest comparison -- including unfavourable results."""
        lines = []
        for regime in ("quiet", "normal", "rush"):
            deltas = paired_deltas(frame, metric="contribution", regime=regime)
            row = deltas[deltas.config == "naive_par_fifo"].iloc[0]
            if row["ci95_low"] > 0:
                verdict = "integrated system significantly BETTER"
            elif row["ci95_high"] < 0:
                verdict = "naive baseline significantly BETTER"
            else:
                verdict = "not distinguishable"
            lines.append(
                f"{regime:7s} full - naive = {row['mean_contribution_gain']:+8.2f}  "
                f"CI({row['ci95_low']:+7.2f}, {row['ci95_high']:+7.2f})  {verdict}"
            )
        # This check passes as long as the comparison EXISTS and is reported.
        # It does not require the integrated system to win -- the project's
        # stated finding is that on contribution it does not, and a verification
        # script that failed on an honest negative result would be worthless.
        return True, (
            "Baseline comparison present and reported (see README 'Headline results')"
        ), "\n".join(lines)

    report.run("A* reduces customer wait vs FIFO", search_beats_fifo)
    report.run("H5 feedback reduces service-level breaches", feedback_reduces_breaches)
    report.run("Zero unsafe recommendations across the sweep", zero_unsafe_in_sweep)
    report.run("Honest baseline comparison reported", baseline_comparison_reported)

    print(f"\n{THIN}\nMean outcome per configuration and regime\n{THIN}")
    columns = ["contribution", "lost_sales", "waste", "mean_wait",
               "max_wait", "breach_rate", "restocks", "replans", "unsafe"]
    with pd.option_context("display.width", 200):
        print(summary[columns].to_string())


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_report(report: Report, state: dict, args: argparse.Namespace) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    elapsed = time.perf_counter() - report.started
    ok = not report.failures

    payload = {
        "verdict": "PASS" if ok else "FAIL",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seconds": round(elapsed, 1),
        "counts": {
            "passed": report.passed,
            "failed": len(report.failures),
            "skipped": report.skipped,
            "total": len(report.checks),
        },
        "arguments": vars(args),
        "knowledge_base": state.get("kb_scale", {}),
        "bayesian_network": state.get("bn_summary", {}),
        "checks": [dataclasses.asdict(c) for c in report.checks],
    }
    (RESULTS_DIR / "verification.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# Counterpoint — verification report",
        "",
        f"**Verdict: {'PASS' if ok else 'FAIL'}** — "
        f"{report.passed} passed, {len(report.failures)} failed, "
        f"{report.skipped} skipped, in {elapsed:.1f}s.",
        "",
        f"Generated {payload['generated_at']} · Python {payload['python']} · "
        f"{payload['platform']}",
        "",
        "Reproduce with `python verify.py`.",
        "",
    ]
    current = None
    for check in report.checks:
        if check.section != current:
            current = check.section
            lines += ["", f"## {current}", "",
                      "| Check | Result | Detail |", "|---|---|---|"]
        mark = {PASS: "PASS", FAIL: "**FAIL**", SKIP: "skip"}[check.status]
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.name} | {mark} | {detail} |")

    if report.failures:
        lines += ["", "## Failures", ""]
        for check in report.failures:
            lines += [f"### {check.name}", "", f"- Section: {check.section}",
                      f"- Detail: {check.detail}", ""]
            if check.evidence:
                lines += ["```", check.evidence, "```", ""]

    (RESULTS_DIR / "verification_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the Counterpoint submission end to end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--days", type=int, default=150,
                        help="paired days per regime in the evaluation sweep")
    parser.add_argument("--refresh", action="store_true",
                        help="re-run the evaluation sweep instead of reusing the cache")
    parser.add_argument("--skip-eval", action="store_true",
                        help="skip the evaluation sweep entirely")
    parser.add_argument("--quick", action="store_true",
                        help="skip the sweep and the pytest subprocess (~20s)")
    args = parser.parse_args()

    print(RULE)
    print("COUNTERPOINT — VERIFICATION")
    print("Integrated AI Decision System · AAI6600 final group project")
    print(RULE)
    print(f"repository : {REPO_ROOT}")
    print(f"python     : {platform.python_version()} on {platform.system()}")
    print(f"started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    report = Report()
    state: dict = {}

    check_environment(report)
    if report.failures:
        print("\nEnvironment checks failed; cannot continue.")
        write_report(report, state, args)
        return 1

    check_minimums(report, state)
    check_handoffs(report, state)
    check_algorithms(report, state)
    check_safety(report, state)
    check_tests(report, quick=args.quick)
    check_end_to_end(report, state)
    check_evaluation(
        report, state,
        days=args.days,
        refresh=args.refresh,
        skip=args.skip_eval or args.quick,
    )

    write_report(report, state, args)
    elapsed = time.perf_counter() - report.started
    ok = not report.failures

    print(f"\n{RULE}")
    print("VERDICT")
    print(RULE)
    for check in report.failures:
        print(f"  FAILED: [{check.section}] {check.name}")
        print(f"          {check.detail}")
    print(
        f"  {report.passed} passed · {len(report.failures)} failed · "
        f"{report.skipped} skipped · {elapsed:.1f}s"
    )
    print(f"  {'ALL CHECKS PASSED' if ok else 'VERIFICATION FAILED'}")
    print()
    print(f"  results/verification_report.md    human-readable report")
    print(f"  results/verification.json         machine-readable results")
    if not (args.skip_eval or args.quick):
        print(f"  results/evaluation_summary.csv    mean outcome per configuration")
        print(f"  results/evaluation_raw.csv        per-day raw results (cached)")
        print()
        print("  Re-running `python verify.py` reuses the cached sweep and takes seconds.")
    print(RULE)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
