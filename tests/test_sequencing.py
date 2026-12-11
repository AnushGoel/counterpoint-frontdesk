"""Search tests, including the optimality and admissibility claims.

``test_astar_matches_ucs`` is the one that catches heuristic bugs: an
inadmissible heuristic still returns a schedule, and the schedule still looks
reasonable, so the only reliable detector is disagreement with an uninformed
search that cannot be wrong.
"""

from __future__ import annotations

import random

import pytest

from counterpoint.contracts import CommittedWork, WorkItem
from counterpoint.sequencing import (
    HEURISTICS,
    SequencingProblem,
    check_consistency,
    fifo_schedule,
    sequence,
)
from counterpoint.sequencing.heuristics import order_wait_lower_bound

MENU = [
    ("latte", "steam", 95, "hot_drink"),
    ("cappuccino", "steam", 95, "hot_drink"),
    ("matcha_latte", "steam", 100, "hot_drink"),
    ("americano", "bar", 50, "hot_drink"),
    ("espresso", "bar", 45, "hot_drink"),
    ("croissant", "counter", 25, "pastry"),
    ("drip_coffee", "counter", 20, "hot_drink"),
    ("lemon_tart", "counter", 30, "cake"),
    ("ham_cheese_croissant", "oven", 150, "savoury"),
]


def random_work(seed: int, orders: int = 5, burst: bool = True) -> CommittedWork:
    rng = random.Random(seed)
    work = []
    index = 0
    for order in range(orders):
        released = 0 if burst else order * 20
        for _ in range(rng.choice([1, 1, 2])):
            item, station, seconds, config = rng.choice(MENU)
            work.append(
                WorkItem(f"w{index}", item, station, seconds, f"o{order}", released, config)
            )
            index += 1
    return CommittedWork(
        work=tuple(work),
        station_parallelism={"steam": 1, "bar": 1, "counter": 1, "oven": 2},
        station_changeover={"steam": 15, "bar": 20, "counter": 0, "oven": 45},
        service_level_seconds=300,
    )


# -- optimality -------------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("burst", [True, False])
def test_astar_matches_ucs(seed: int, burst: bool) -> None:
    """A* with an admissible heuristic must find the same cost as UCS."""
    work = random_work(seed, orders=4, burst=burst)
    informed = sequence(work, strategy="astar")
    uninformed = sequence(work, strategy="ucs")
    assert informed.mean_wait_seconds == pytest.approx(uninformed.mean_wait_seconds)
    assert informed.optimal and uninformed.optimal


@pytest.mark.parametrize("seed", range(6))
def test_astar_never_loses_to_fifo(seed: int) -> None:
    """The optimiser must dominate the baseline on the metric it optimises.

    This failed in an earlier version: the search minimised the sum of *item*
    completion times while the report showed per-*order* wait, so A* could and
    did come out behind plain FIFO. The objective and the metric are now the
    same quantity, and this test keeps them that way.
    """
    work = random_work(seed, orders=5)
    assert (
        sequence(work, strategy="astar").mean_wait_seconds
        <= fifo_schedule(work).mean_wait_seconds + 1e-9
    )


@pytest.mark.parametrize("seed", range(4))
def test_astar_expands_fewer_nodes_than_ucs(seed: int) -> None:
    work = random_work(seed, orders=5)
    assert (
        sequence(work, strategy="astar").nodes_expanded
        < sequence(work, strategy="ucs").nodes_expanded
    )


def test_bfs_is_complete_but_not_optimal() -> None:
    """BFS must return a valid schedule, and is allowed to be worse."""
    work = random_work(3, orders=5)
    breadth = sequence(work, strategy="bfs")
    optimal = sequence(work, strategy="astar")
    assert len(breadth.schedule) == len(work.work)
    assert not breadth.optimal
    assert breadth.mean_wait_seconds >= optimal.mean_wait_seconds - 1e-9


def test_greedy_is_fast_and_flagged_suboptimal() -> None:
    work = random_work(1, orders=5)
    greedy = sequence(work, strategy="greedy")
    assert not greedy.optimal
    assert greedy.nodes_expanded <= sequence(work, strategy="astar").nodes_expanded


# -- heuristic properties ---------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_heuristic_is_admissible_at_the_root(seed: int) -> None:
    """h(root) must not exceed the true optimal cost, found by UCS."""
    work = random_work(seed, orders=4)
    problem = SequencingProblem(work, objective="order_wait")
    estimate = order_wait_lower_bound(problem, problem.initial())
    optimal = sequence(work, strategy="ucs")
    true_cost = optimal.mean_wait_seconds * len(problem.order_ids)
    assert estimate <= true_cost + 1e-6


@pytest.mark.parametrize("seed", range(4))
def test_heuristic_consistency_on_samples(seed: int) -> None:
    """Sampled check of h(n) <= c(n,n') + h(n').

    Consistency is not claimed analytically for this heuristic (see
    heuristics.py), so it is measured instead of asserted in prose. A*
    remains optimal under admissibility alone, which the test above covers.
    """
    work = random_work(seed, orders=4)
    problem = SequencingProblem(work, objective="order_wait")

    states = [problem.initial()]
    state = problem.initial()
    for _ in range(6):
        successors = problem.successors(state)
        if not successors:
            break
        state = successors[len(states) % len(successors)][0]
        states.append(state)

    violations = check_consistency(problem, HEURISTICS["order_wait"], states)
    assert not violations, f"consistency violated: {violations[:3]}"


def test_zero_heuristic_is_admissible_everywhere() -> None:
    work = random_work(0, orders=3)
    problem = SequencingProblem(work)
    assert HEURISTICS["zero"](problem, problem.initial()) == 0.0


# -- guard rails ------------------------------------------------------------

def test_mismatched_heuristic_and_objective_is_rejected() -> None:
    """Pairing the SPT bound with the order-wait objective breaks optimality."""
    work = random_work(0, orders=3)
    with pytest.raises(ValueError, match="not admissible"):
        sequence(work, strategy="astar", heuristic="spt", objective="order_wait")


def test_empty_work_set_is_rejected() -> None:
    empty = CommittedWork((), {}, {}, 300)
    with pytest.raises(ValueError, match="empty work set"):
        SequencingProblem(empty)


def test_node_limit_raises_rather_than_degrading_silently() -> None:
    work = random_work(0, orders=6)
    with pytest.raises(RuntimeError, match="node limit"):
        sequence(work, strategy="ucs", node_limit=5)


def test_schedule_respects_station_capacity() -> None:
    """No two items may occupy the same single-slot station at once."""
    work = random_work(2, orders=5)
    result = sequence(work, strategy="astar")
    by_station: dict[str, list[tuple[int, int]]] = {}
    for item in result.schedule:
        by_station.setdefault(item.station, []).append(
            (item.start_second, item.end_second)
        )

    for station, spans in by_station.items():
        capacity = work.station_parallelism.get(station, 1)
        edges = [(s, +1) for s, _ in spans] + [(e, -1) for _, e in spans]
        edges.sort(key=lambda t: (t[0], t[1]))
        concurrent = peak = 0
        for _time, delta in edges:
            concurrent += delta
            peak = max(peak, concurrent)
        assert peak <= capacity, f"{station}: {peak} concurrent, capacity {capacity}"


def test_every_committed_item_is_scheduled_exactly_once() -> None:
    work = random_work(4, orders=5)
    result = sequence(work, strategy="astar")
    scheduled = [item.work_id for item in result.schedule]
    assert sorted(scheduled) == sorted(w.work_id for w in work.work)
