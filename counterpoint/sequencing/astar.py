"""Search algorithms for queue sequencing, plus the FIFO baseline.

Four strategies share one problem definition so the comparison is apples to
apples:

``astar``   A* with the SPT lower bound. Optimal (the heuristic is admissible).
``ucs``     Uniform-cost search -- A* with h = 0. Optimal, uninformed. This is
            the required "uninformed search" comparator.
``bfs``     Breadth-first over the number of items scheduled. Finds *a*
            schedule quickly and is **not** optimal under this cost function,
            which is the point of including it.
``greedy``  Greedy best-first on h alone. Fast, not optimal.

``fifo`` is not a search at all: it schedules in arrival order, which is what
a real counter does. It is the baseline the evaluation measures against,
because beating UCS proves the heuristic works, while beating FIFO is the only
thing that would change anyone's morning.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Mapping

from ..contracts import CommittedWork, ScheduledItem, ScheduleResult
from .heuristics import ADMISSIBLE_FOR, HEURISTICS
from .state import SequencerState, SequencingProblem

#: Default heuristic per objective. Pairing them by hand is the kind of thing
#: that silently breaks optimality six months later.
DEFAULT_HEURISTIC: dict[str, str] = {
    "order_wait": "order_wait",
    "item_completion": "spt",
}

__all__ = ["sequence", "fifo_schedule", "SEARCH_STRATEGIES", "DEFAULT_NODE_LIMIT"]

DEFAULT_NODE_LIMIT = 300_000
SEARCH_STRATEGIES = ("astar", "ucs", "bfs", "greedy")


@dataclass
class _SearchNode:
    state: SequencerState
    cost: float
    parent: "_SearchNode | None"
    action: tuple[str, int, int] | None  # (work_id, start, end)
    depth: int


def _reconstruct(node: _SearchNode) -> list[tuple[str, int, int]]:
    path: list[tuple[str, int, int]] = []
    while node.parent is not None:
        assert node.action is not None
        path.append(node.action)
        node = node.parent
    path.reverse()
    return path


def _summarise(
    problem: SequencingProblem,
    actions: list[tuple[str, int, int]],
    *,
    algorithm: str,
    expanded: int,
    generated: int,
    runtime: float,
    optimal: bool,
) -> ScheduleResult:
    """Turn a schedule into the H5 payload the planner consumes."""
    schedule = tuple(
        ScheduledItem(
            work_id=work_id,
            station=problem.station_of(work_id),
            start_second=start,
            end_second=end,
        )
        for work_id, start, end in actions
    )
    makespan = max((s.end_second for s in schedule), default=0)

    # Customer wait is measured per ORDER: a customer is served when the last
    # item of their order is ready, not when the first one is.
    per_order_end: dict[str, int] = {}
    per_order_release: dict[str, int] = {}
    for work_id, _start, end in actions:
        order = problem.order_of(work_id)
        per_order_end[order] = max(per_order_end.get(order, 0), end)
        released = problem.work[work_id].released_at
        per_order_release[order] = min(
            per_order_release.get(order, released), released
        )
    waits = [
        per_order_end[o] - per_order_release[o] for o in per_order_end
    ] or [0]

    max_wait = max(waits)
    return ScheduleResult(
        schedule=schedule,
        makespan_seconds=int(makespan),
        max_wait_seconds=int(max_wait),
        mean_wait_seconds=float(sum(waits) / len(waits)),
        feasible=max_wait <= problem.committed.service_level_seconds,
        algorithm=algorithm,
        nodes_expanded=expanded,
        nodes_generated=generated,
        runtime_seconds=runtime,
        optimal=optimal,
    )


def sequence(
    committed: CommittedWork,
    *,
    strategy: str = "astar",
    heuristic: str | None = None,
    objective: str = "order_wait",
    node_limit: int = DEFAULT_NODE_LIMIT,
) -> ScheduleResult:
    """Find a processing order for ``committed``. **Produces hand-off H5.**

    Raises
    ------
    ValueError
        If the heuristic is not admissible for the objective. A* with an
        inadmissible heuristic still returns *a* schedule, just not an optimal
        one, and it does so without complaining -- so the pairing is checked
        here rather than trusted.
    RuntimeError
        If the node limit is hit. Failing loudly beats silently returning a
        worse schedule labelled optimal -- the caller (the pipeline) catches
        this and falls back to FIFO with the degradation recorded.
    """
    if strategy not in SEARCH_STRATEGIES:
        raise ValueError(f"unknown strategy '{strategy}'; expected {SEARCH_STRATEGIES}")
    problem = SequencingProblem(committed, objective=objective)

    if strategy == "bfs":
        return _bfs(problem, node_limit)

    heuristic = heuristic or DEFAULT_HEURISTIC[objective]
    h: Callable[[SequencingProblem, SequencerState], float]
    if strategy == "ucs":
        h = HEURISTICS["zero"]
        label = "ucs"
    else:
        if heuristic not in HEURISTICS:
            raise ValueError(f"unknown heuristic '{heuristic}'")
        if heuristic not in ADMISSIBLE_FOR[objective]:
            raise ValueError(
                f"heuristic '{heuristic}' is not admissible for objective "
                f"'{objective}' -- A* would lose its optimality guarantee. "
                f"Admissible choices: {sorted(ADMISSIBLE_FOR[objective])}"
            )
        h = HEURISTICS[heuristic]
        label = f"{strategy}:{heuristic}"

    greedy = strategy == "greedy"
    start_time = time.perf_counter()

    root = _SearchNode(problem.initial(), 0.0, None, None, 0)
    counter = itertools.count()
    priority = h(problem, root.state) if greedy else h(problem, root.state)
    frontier: list[tuple[float, int, _SearchNode]] = [(priority, next(counter), root)]
    best_cost: dict[SequencerState, float] = {root.state: 0.0}
    expanded = 0
    generated = 1

    while frontier:
        _priority, _tie, node = heapq.heappop(frontier)
        if node.cost > best_cost.get(node.state, float("inf")) + 1e-9:
            continue  # a cheaper route to this state was found after queueing

        if problem.is_goal(node.state):
            runtime = time.perf_counter() - start_time
            return _summarise(
                problem,
                _reconstruct(node),
                algorithm=label,
                expanded=expanded,
                generated=generated,
                runtime=runtime,
                optimal=not greedy,
            )

        expanded += 1
        if expanded > node_limit:
            raise RuntimeError(
                f"{label} exceeded the node limit ({node_limit}) on "
                f"{len(problem.all_ids)} work items"
            )

        for successor, step_cost, work_id, start, end in problem.successors(node.state):
            new_cost = node.cost + step_cost
            if new_cost >= best_cost.get(successor, float("inf")) - 1e-9:
                continue
            best_cost[successor] = new_cost
            child = _SearchNode(successor, new_cost, node, (work_id, start, end), node.depth + 1)
            generated += 1
            estimate = h(problem, successor)
            heapq.heappush(
                frontier,
                (estimate if greedy else new_cost + estimate, next(counter), child),
            )

    raise RuntimeError("search space exhausted without reaching a goal state")


def _bfs(problem: SequencingProblem, node_limit: int) -> ScheduleResult:
    """Breadth-first search over scheduling depth. Complete, not optimal."""
    start_time = time.perf_counter()
    root = _SearchNode(problem.initial(), 0.0, None, None, 0)
    frontier: deque[_SearchNode] = deque([root])
    seen: set[SequencerState] = {root.state}
    expanded = 0
    generated = 1

    while frontier:
        node = frontier.popleft()
        if problem.is_goal(node.state):
            return _summarise(
                problem,
                _reconstruct(node),
                algorithm="bfs",
                expanded=expanded,
                generated=generated,
                runtime=time.perf_counter() - start_time,
                optimal=False,
            )
        expanded += 1
        if expanded > node_limit:
            raise RuntimeError(f"bfs exceeded the node limit ({node_limit})")
        for successor, step_cost, work_id, start, end in problem.successors(node.state):
            if successor in seen:
                continue
            seen.add(successor)
            generated += 1
            frontier.append(
                _SearchNode(successor, node.cost + step_cost, node, (work_id, start, end), node.depth + 1)
            )
    raise RuntimeError("bfs exhausted the space without reaching a goal")


def fifo_schedule(
    committed: CommittedWork, *, objective: str = "order_wait"
) -> ScheduleResult:
    """Serve in arrival order. The real-world baseline -- no search involved.

    Ties on ``released_at`` are broken by the order the items were committed,
    which mirrors a queue: whoever asked first gets made first.
    """
    problem = SequencingProblem(committed, objective=objective)
    start_time = time.perf_counter()

    arrival = sorted(
        committed.work, key=lambda w: (w.released_at, w.order_id, w.work_id)
    )
    state = problem.initial()
    actions: list[tuple[str, int, int]] = []
    for item in arrival:
        slot_ids = problem.slots_for(item.station)
        chosen = min(slot_ids, key=lambda s: (state.slot_free[s], s))
        setup = 0
        previous = state.slot_config[chosen]
        if previous and previous != item.config:
            setup = int(committed.station_changeover.get(item.station, 0))
        begin = max(state.slot_free[chosen], item.released_at) + setup
        end = begin + item.service_seconds

        free = list(state.slot_free)
        config = list(state.slot_config)
        free[chosen] = end
        config[chosen] = item.config
        state = SequencerState(state.completed | {item.work_id}, tuple(free), tuple(config))
        actions.append((item.work_id, begin, end))

    return _summarise(
        problem,
        actions,
        algorithm="fifo",
        expanded=0,
        generated=len(actions),
        runtime=time.perf_counter() - start_time,
        optimal=False,
    )
