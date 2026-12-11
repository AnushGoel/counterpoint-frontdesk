"""Heuristics for queue sequencing, with the admissibility argument.

The heuristic below is domain-specific in exactly the way the assignment asks
for: it exploits the fact that the remaining work is a set of jobs that must
pass through a small number of identical parallel slots, and it uses a known
optimality result for that relaxation to bound the remaining cost.

ADMISSIBILITY ARGUMENT
======================

Objective. Path cost is the **sum of completion times** of the scheduled work
items, ``sum_j C_j``. ``h`` must therefore lower-bound the sum of completion
times of the items not yet scheduled.

Relaxation. From state ``n``, construct a relaxed instance by:

  (R1) dropping all changeover penalties,
  (R2) dropping all release times, and
  (R3) letting every slot of a station become free at
       ``t_s = min over slots of that station of slot_free``.

Each of R1-R3 removes a constraint, so every schedule feasible in the real
instance remains feasible in the relaxed one at no greater cost. Hence

    optimal cost of relaxed instance  <=  optimal cost of real instance.           (1)

Decomposition. In the relaxed instance the stations are independent -- no job
can move between stations and there are no cross-station constraints -- so the
relaxed optimum is the sum over stations of each station's own optimum.

Single station with m identical slots. Minimising the sum of completion times
on identical parallel machines, all available at time ``t_s``, is solved
exactly by **shortest-processing-time-first assigned round robin**: sort the
durations ascending and deal them to the m slots in turn. For the k-th job on
a given slot, its completion time is ``t_s`` plus the sum of the durations of
the jobs at or before it on that slot. This is Smith's rule (Conway, Maxwell &
Miller, 1967) extended to P||sum C_j; the exchange argument is that swapping
any adjacent out-of-order pair never increases the objective.

So ``spt_lower_bound`` computes, exactly, the optimal cost of the relaxation.
With (1), it never exceeds the true remaining cost: **h is admissible**, and
A* with it returns an optimal schedule.

CONSISTENCY
===========
Consistency (``h(n) <= c(n,n') + h(n')``) is *not* claimed analytically here.
The relaxation's optimum can fall by more than the step cost when scheduling a
long job frees a slot the bound was pessimistic about, and we did not find a
clean exchange argument covering changeovers. Rather than assert it, the test
suite samples transitions and checks the inequality empirically
(``tests/test_sequencing.py::test_heuristic_consistency_on_samples``), and A*
is run with a closed set plus reopening, which stays optimal under mere
admissibility.

A weaker but obviously-consistent alternative (``max`` over stations of the
remaining load) is provided for comparison; it expands far more nodes, which
Part 3 shows.
"""

from __future__ import annotations

from typing import Callable, Sequence

from .state import SequencerState, SequencingProblem

__all__ = ["spt_lower_bound", "max_load_lower_bound", "zero_heuristic", "HEURISTICS"]


def spt_lower_bound(problem: SequencingProblem, state: SequencerState) -> float:
    """Exact optimum of the relaxed instance (see module docstring)."""
    remaining = problem.remaining(state)
    if not remaining:
        return 0.0

    total = 0.0
    for station, durations in problem.durations_by_station(remaining).items():
        slot_ids = problem.slots_for(station)
        machines = len(slot_ids)
        start = min(state.slot_free[s] for s in slot_ids)

        # SPT round robin: deal ascending durations across the m slots.
        loads = [0] * machines
        for position, duration in enumerate(sorted(durations)):
            machine = position % machines
            loads[machine] += duration
            total += start + loads[machine]
    return total


def max_load_lower_bound(problem: SequencingProblem, state: SequencerState) -> float:
    """A weaker bound: every remaining job finishes no sooner than its station's
    earliest free time plus its own duration.

    Obviously admissible and obviously consistent, and obviously bad -- it
    ignores contention entirely. Kept so the notebook can quantify what a
    well-informed heuristic buys.
    """
    remaining = problem.remaining(state)
    total = 0.0
    for work_id in remaining:
        item = problem.work[work_id]
        slot_ids = problem.slots_for(item.station)
        start = min(state.slot_free[s] for s in slot_ids)
        total += start + item.service_seconds
    return total


def order_wait_lower_bound(
    problem: SequencingProblem, state: SequencerState
) -> float:
    """Admissible bound for the ``order_wait`` objective.

    ADMISSIBILITY. An order completes when its *last* item completes, so for
    any incomplete order ``o``

        C_o  >=  max over remaining items i in o of C_i.

    Item ``i`` runs on station ``s(i)``, cannot start before that station's
    earliest-free slot or before its own release, and once started occupies a
    slot for its full duration. Hence

        C_i  >=  max(earliest_free(s(i)), released_at_i) + p_i  =:  EC_i,

    and ``C_o >= max_i EC_i``. The cost still to be charged for order ``o`` is
    the increment to its running maximum, ``max(0, C_o - order_end[o])``, so

        remaining cost of o  >=  max(0, max_i EC_i - order_end[o]),

    and summing that over incomplete orders never exceeds the true remaining
    cost.

    WEAKNESS, STATED PLAINLY. The bound ignores station contention: two items
    needing the same slot cannot both start at that slot's earliest free time,
    but the bound prices them as if they could. That omission only lowers the
    estimate, so admissibility holds -- but it makes this heuristic weaker than
    :func:`spt_lower_bound` is for its objective, and A* consequently expands
    more nodes. Part 3 quantifies that cost. It is the right trade:
    a weaker bound on the correct objective beats a sharp bound on the wrong
    one, which is how the earlier version of this system managed to lose to
    FIFO on the metric it was reporting.
    """
    remaining = problem.remaining(state)
    if not remaining:
        return 0.0

    by_order: dict[str, list[str]] = {}
    for work_id in remaining:
        by_order.setdefault(problem.work[work_id].order_id, []).append(work_id)

    total = 0.0
    for order_id, work_ids in by_order.items():
        running_max = state.order_end[problem.order_index[order_id]]
        earliest_completion = 0
        for work_id in work_ids:
            item = problem.work[work_id]
            slot_ids = problem.slots_for(item.station)
            start = max(
                min(state.slot_free[s] for s in slot_ids), item.released_at
            )
            earliest_completion = max(
                earliest_completion, start + item.service_seconds
            )
        total += max(0.0, earliest_completion - running_max)
    return total


def zero_heuristic(problem: SequencingProblem, state: SequencerState) -> float:
    """h = 0. Turns A* into uniform-cost search; used as the uninformed baseline."""
    return 0.0


Heuristic = Callable[[SequencingProblem, SequencerState], float]

HEURISTICS: dict[str, Heuristic] = {
    "order_wait": order_wait_lower_bound,
    "spt": spt_lower_bound,
    "max_load": max_load_lower_bound,
    "zero": zero_heuristic,
}

#: Which heuristics are admissible for which objective. Pairing a heuristic
#: with the wrong objective breaks the optimality guarantee silently, so
#: :func:`~.astar.sequence` checks against this table.
ADMISSIBLE_FOR: dict[str, frozenset[str]] = {
    "order_wait": frozenset({"order_wait", "zero"}),
    "item_completion": frozenset({"spt", "max_load", "zero"}),
}


def check_consistency(
    problem: SequencingProblem,
    heuristic: Heuristic,
    states: Sequence[SequencerState],
) -> list[tuple[str, float]]:
    """Return violations of ``h(n) <= c(n,n') + h(n')`` over sampled transitions."""
    violations: list[tuple[str, float]] = []
    for state in states:
        h_here = heuristic(problem, state)
        for successor, step_cost, work_id, _start, _end in problem.successors(state):
            h_there = heuristic(problem, successor)
            slack = step_cost + h_there - h_here
            if slack < -1e-9:
                violations.append((work_id, float(slack)))
    return violations
