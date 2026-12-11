#!/usr/bin/env python3
"""Counterpoint -- one-command entry point.

Satisfies the brief's end-to-end execution requirement: a single command takes
a scenario from input to final recommendation through all four components.

    python run_pipeline.py                      # one worked scenario
    python run_pipeline.py --domain domains/deli.yaml   # portability proof
    python run_pipeline.py --generate-data      # synthetic POS history
    python run_pipeline.py --learn              # re-estimate CPTs from it
    python run_pipeline.py --evaluate --days 80 # the full ablation sweep
    python run_pipeline.py --compare-search     # A* vs UCS vs BFS vs FIFO
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from counterpoint.contracts import (  # noqa: E402
    CustomerRequest,
    DayType,
    LocalEvent,
    QueuedOrder,
    Scenario,
    Weather,
)
from counterpoint.integration import FrontDeskSystem, PipelineOptions  # noqa: E402

RULE = "-" * 78


def heading(text: str) -> None:
    print(f"\n{text}\n{RULE}")


def demo_queue(domain: str) -> list[QueuedOrder]:
    if "deli" in domain:
        return [
            QueuedOrder("o1", ("turkey_swiss", "tomato_soup"), 0),
            QueuedOrder("o2", ("pastrami_rye",), 0),
            QueuedOrder("o3", ("hummus_wrap", "sesame_slaw"), 20),
            QueuedOrder("o4", ("veg_ciabatta",), 35),
        ]
    return [
        QueuedOrder("o1", ("latte", "croissant"), 0),
        QueuedOrder("o2", ("americano", "ham_cheese_croissant"), 0),
        QueuedOrder("o3", ("cappuccino",), 20),
        QueuedOrder("o4", ("matcha_latte", "lemon_tart"), 35),
    ]


def run_scenario(args: argparse.Namespace) -> None:
    system = FrontDeskSystem(args.domain)
    scenario = Scenario(
        day_type=DayType(args.day_type),
        weather=Weather(args.weather),
        local_event=LocalEvent(args.event),
        minute=args.minute,
        queue_depth=args.queue_depth,
        staff_available=args.staff,
        stock={item: args.stock for item in system.profiles},
    )
    queue = demo_queue(args.domain)
    request = CustomerRequest(
        exclude_allergens=tuple(args.exclude) if args.exclude else (),
        in_a_hurry=args.hurry,
    )

    heading(f"COUNTERPOINT :: {system.kb.spec.display_name}")
    scale = system.kb.scale()
    print(
        f"knowledge base : {scale['items']} items, {scale['triples_total']} triples "
        f"({scale['triples_derived']} derived by {scale['rules']} rules)"
    )
    summary = system.network.summary()
    print(
        f"bayesian net   : {summary['nodes']} nodes, {summary['edges']} edges, "
        f"{summary['cpt_entries']} CPT entries"
    )
    print(
        f"scenario       : {scenario.day_type.value}, {scenario.weather.value}, "
        f"event={scenario.local_event.value}, minute {scenario.minute}, "
        f"{scenario.staff_available} staff, {scenario.queue_depth} waiting"
    )

    decision = system.decide(scenario, queue, request)

    heading("1. KNOWLEDGE REPRESENTATION -> what can we safely offer?")
    if request.exclude_allergens:
        print(f"   restriction: no {', '.join(request.exclude_allergens)}")
    for recommendation in decision.recommendations:
        marker = {"safe": "OK ", "safe_with_substitution": "SUB", "unknown": "ASK"}[
            recommendation.verdict.value
        ]
        print(
            f"   [{marker}] {recommendation.name:<28} "
            f"{recommendation.price:6.2f}  "
            f"stockout {recommendation.p_stockout:4.0%}  "
            f"case {recommendation.units_in_case:2d}"
        )
        if recommendation.substitution:
            print(f"         swap: {recommendation.substitution}")

    heading("2. BAYESIAN NETWORK -> what is likely to run out?")
    traffic = decision.demand.foot_traffic
    print(
        "   foot traffic : "
        + ", ".join(f"{k} {v:.0%}" for k, v in traffic.items())
    )
    print(f"   inference    : {decision.demand.inference_method}")
    for posterior in decision.demand.riskiest(5):
        print(
            f"   {system.profiles[posterior.item_id].name:<28} "
            f"P(stockout) {posterior.p_stockout:5.1%}  "
            f"expected {posterior.expected_units:4.1f} units"
        )

    heading("3. PLANNER -> what do we commit to, and what do we give up?")
    plan_summary = decision.plan.summary()
    print(
        f"   {plan_summary['goals_achieved']} goals committed, "
        f"{plan_summary['goals_dropped']} dropped "
        f"(utility {plan_summary['total_utility']}, "
        f"optimal={plan_summary['optimal']}, "
        f"{plan_summary['nodes_expanded']} nodes)"
    )
    staff_use = decision.plan.utilisation.get("staff_seconds", 0.0)
    print(f"   staff time used: {staff_use:.0%}")
    for goal in decision.plan.achieved:
        print(f"   + {goal.description}  (utility {goal.utility:.1f})")
    for goal in decision.plan.unachieved:
        print(f"   - DROPPED {goal.description}  (utility {goal.utility:.1f})")

    heading("4. A* SEQUENCER -> in what order, and how long will they wait?")
    print(
        f"   algorithm {decision.schedule.algorithm}, "
        f"{decision.schedule.nodes_expanded} nodes expanded in "
        f"{decision.schedule.runtime_seconds * 1000:.0f} ms"
    )
    for item in sorted(decision.schedule.schedule, key=lambda s: s.start_second):
        print(
            f"   {item.start_second:4d}s -> {item.end_second:4d}s  "
            f"{item.station:<8} {item.work_id}"
        )
    print(
        f"   makespan {decision.schedule.makespan_seconds}s, "
        f"longest wait {decision.schedule.max_wait_seconds}s, "
        f"mean {decision.schedule.mean_wait_seconds:.0f}s "
        f"({'within' if decision.schedule.feasible else 'OVER'} service level)"
    )
    if decision.replans:
        print(f"   replanned {decision.replans}x via the H5 feedback edge")

    heading("5. DECISION")
    print(f"   {decision.narrative}")
    risk = system.estimator.abandon_risk(scenario, decision.quoted_wait_seconds)
    print(f"   quote {decision.quoted_wait_seconds}s; P(walk out) {risk:.0%}  [H6]")
    print()


def compare_search(args: argparse.Namespace) -> None:
    from counterpoint.planning import build_domain, committed_work, plan
    from counterpoint.sequencing import fifo_schedule, sequence

    system = FrontDeskSystem(args.domain)
    scenario = Scenario(
        day_type=DayType(args.day_type),
        weather=Weather(args.weather),
        local_event=LocalEvent(args.event),
        minute=args.minute,
        queue_depth=args.queue_depth,
        staff_available=args.staff,
        stock={item: args.stock for item in system.profiles},
    )
    queue = demo_queue(args.domain)
    domain = build_domain(
        system.profiles, queue, scenario, system.kb.spec, system.operations
    )
    result = plan(domain, staff_count=scenario.staff_available)
    committed = committed_work(result, queue, system.profiles, system.kb.spec)

    heading(f"SEARCH COMPARISON :: {len(committed.work)} work items")
    print(
        f"{'algorithm':<18}{'expanded':>10}{'generated':>11}"
        f"{'makespan':>10}{'max wait':>10}{'mean wait':>11}{'ms':>8}  optimal"
    )
    rows = []
    for strategy in ("astar", "ucs", "bfs", "greedy"):
        try:
            rows.append(sequence(committed, strategy=strategy))
        except RuntimeError as error:
            print(f"{strategy:<18} failed: {error}")
    rows.append(fifo_schedule(committed))

    for row in rows:
        print(
            f"{row.algorithm:<18}{row.nodes_expanded:>10}{row.nodes_generated:>11}"
            f"{row.makespan_seconds:>10}{row.max_wait_seconds:>10}"
            f"{row.mean_wait_seconds:>11.1f}{row.runtime_seconds * 1000:>8.0f}"
            f"  {row.optimal}"
        )
    print()


def generate_data(args: argparse.Namespace) -> None:
    from counterpoint.data import GeneratorConfig, generate_history, write_history
    from counterpoint.kr import KnowledgeBase

    kb = KnowledgeBase.from_yaml(args.domain)
    heading(f"GENERATING {args.days} DAYS OF SYNTHETIC POS HISTORY")
    frame = generate_history(kb.profiles(), GeneratorConfig(days=args.days))
    path = write_history(frame, args.out)
    print(f"   {len(frame)} rows -> {path}")
    print(f"   days {frame['day'].nunique()}, items {frame['item_id'].nunique()}")
    print("   no personal data: every row is generated, nothing is observed.\n")


def learn_cpts(args: argparse.Namespace) -> None:
    import pandas as pd

    from counterpoint.bayes.learn import coverage_report, learn_demand_cpts
    from counterpoint.kr import KnowledgeBase

    path = Path(args.out)
    if not path.exists():
        print(f"no history at {path}; run --generate-data first", file=sys.stderr)
        raise SystemExit(1)

    kb = KnowledgeBase.from_yaml(args.domain)
    profiles = kb.profiles()
    frame = pd.read_csv(path)

    heading("LEARNING ITEM-DEMAND CPTs FROM THE POS HISTORY")
    estimates = learn_demand_cpts(frame, profiles)
    coverage = coverage_report(frame, profiles)
    print(f"   learned {len(estimates)} CPTs from {frame['day'].nunique()} days")
    print(f"   mean parent-row coverage {coverage['coverage'].mean():.1%}")
    print(coverage[["name", "parents", "cpt_rows", "rows_observed", "coverage"]]
          .to_string(index=False))
    print("\n   Pass these to FrontDeskSystem(estimates=...) to use them.\n")


def evaluate(args: argparse.Namespace) -> None:
    import pandas as pd

    from counterpoint.evaluation import paired_deltas, run_experiment, summarise

    pd.set_option("display.width", 200)
    system = FrontDeskSystem(args.domain)
    heading(f"ABLATION SWEEP :: {args.days} paired days x 3 load regimes")
    frame = run_experiment(system, days=args.days, seed=args.seed)

    print(
        summarise(frame)[
            ["contribution", "lost_sales", "waste", "mean_wait", "max_wait",
             "breach_rate", "restocks", "replans", "unsafe"]
        ].to_string()
    )
    for regime in ("quiet", "normal", "rush"):
        heading(f"paired vs full, contribution, regime={regime}")
        print(paired_deltas(frame, regime=regime).to_string(index=False))
    heading("paired vs full, mean wait, regime=rush (negative = full is faster)")
    print(paired_deltas(frame, metric="mean_wait", regime="rush").to_string(index=False))

    out = Path("data/evaluation_raw.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"\n   raw results -> {out}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Counterpoint: an integrated AI decision system for a counter-service front desk",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--domain", default="domains/cafe.yaml")
    parser.add_argument("--day-type", default="weekday", choices=[d.value for d in DayType])
    parser.add_argument("--weather", default="cold_wet", choices=[w.value for w in Weather])
    parser.add_argument("--event", default="none", choices=[e.value for e in LocalEvent])
    parser.add_argument("--minute", type=int, default=95, help="minutes since opening")
    parser.add_argument("--queue-depth", type=int, default=6)
    parser.add_argument("--staff", type=int, default=2)
    parser.add_argument("--stock", type=int, default=3, help="units per item in the case")
    parser.add_argument("--exclude", nargs="*", default=["nut"], help="allergens to exclude")
    parser.add_argument("--hurry", action="store_true")

    parser.add_argument("--compare-search", action="store_true")
    parser.add_argument("--generate-data", action="store_true")
    parser.add_argument("--learn", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--days", type=int, default=540)
    parser.add_argument("--seed", type=int, default=20260408)
    parser.add_argument("--out", default="data/pos_history.csv")

    args = parser.parse_args()

    if args.generate_data:
        generate_data(args)
    elif args.learn:
        learn_cpts(args)
    elif args.evaluate:
        args.days = min(args.days, 400)
        evaluate(args)
    elif args.compare_search:
        compare_search(args)
    else:
        run_scenario(args)


if __name__ == "__main__":
    main()
