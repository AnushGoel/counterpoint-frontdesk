"""The search state space for queue sequencing.

Problem
-------
Given a set of committed work items (drinks, reheats, counter service), each
needing a particular station, find the order to process them that minimises
total customer waiting time -- subject to each station having a fixed number of
parallel slots and paying a changeover penalty when consecutive items on a
station need different configurations (decaf vs regular grind, a different
oven temperature).

This is a parallel-machine scheduling problem with sequence-dependent setup
times. It is NP-hard in general, which is precisely why it is a *search*
problem and not an arithmetic one.

State encoding
--------------
``(completed, slot_free, slot_config)`` where

* ``completed`` is the frozenset of work ids already scheduled,
* ``slot_free[i]`` is the second at which slot *i* becomes available,
* ``slot_config[i]`` is the configuration last run on slot *i*.

Encoding ``completed`` as a **set** rather than a sequence is the single most
important decision here: two different orderings that have finished the same
items and left the stations in the same condition are the *same* state, so the
search explores O(2^n) states instead of O(n!). With 10 items that is the
difference between about a thousand states and about three million orderings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..contracts import CommittedWork, WorkItem

__all__ = ["Slot", "SequencingProblem", "SequencerState"]


@dataclass(frozen=True)
class Slot:
    """One concurrently usable position at a station (e.g. oven rack 2)."""

    slot_id: int
    station: str


@dataclass(frozen=True)
class SequencerState:
    """``order_end[i]`` is the latest completion so far among order *i*'s
    scheduled items, floored at that order's release time.

    Carrying it is unavoidable for the ``order_wait`` objective. An order
    finishes when its last item *finishes*, which is not generally the last
    item *scheduled*: an oven item queued first can still be baking when a
    counter item queued later is handed over. Charging the final scheduled
    item's completion time -- the obvious implementation -- therefore
    understates the wait, and A* optimising that understatement can and does
    lose to FIFO on the real metric.
    """

    completed: frozenset[str]
    slot_free: tuple[int, ...]
    slot_config: tuple[str, ...]
    order_end: tuple[int, ...] = ()

    def __hash__(self) -> int:  # explicit: this is the search's inner loop
        return hash((self.completed, self.slot_free, self.slot_config, self.order_end))


OBJECTIVES = ("order_wait", "item_completion")


class SequencingProblem:
    """Successor function, goal test and cost model for one committed queue.

    Objective
    ---------
    ``order_wait`` (default)
        Path cost is the **sum of per-order waits**, where an order's wait runs
        from its release to the completion of its *last* item. This is the
        metric the evaluation reports, and the metric a customer experiences.
        The cost of an order is charged in one lump at the moment its final
        item is scheduled, which keeps the cost additive along a path.

    ``item_completion``
        Path cost is the sum of *item* completion times. Admits a much stronger
        heuristic (see :func:`~.heuristics.spt_lower_bound`) and so expands far
        fewer nodes -- but it is the wrong objective: optimising it can produce
        a schedule that is *worse* on per-order wait than plain FIFO, because
        it will happily finish nine quick items of nine different orders before
        completing anyone. Retained so Part 3 can demonstrate exactly that
        failure, which is a more useful result than hiding it.
    """

    def __init__(
        self, committed: CommittedWork, *, objective: str = "order_wait"
    ) -> None:
        if not committed.work:
            raise ValueError("cannot sequence an empty work set")
        if objective not in OBJECTIVES:
            raise ValueError(f"unknown objective '{objective}'; expected {OBJECTIVES}")
        self.committed = committed
        self.objective = objective
        self.work: dict[str, WorkItem] = {w.work_id: w for w in committed.work}

        self.order_items: dict[str, frozenset[str]] = {}
        self.order_release: dict[str, int] = {}
        for item in committed.work:
            self.order_items.setdefault(item.order_id, frozenset())
            self.order_items[item.order_id] |= {item.work_id}
            self.order_release[item.order_id] = min(
                self.order_release.get(item.order_id, item.released_at),
                item.released_at,
            )

        self.slots: list[Slot] = []
        for station in sorted(committed.stations()):
            parallelism = max(1, int(committed.station_parallelism.get(station, 1)))
            for _ in range(parallelism):
                self.slots.append(Slot(len(self.slots), station))

        self._slots_by_station: dict[str, tuple[int, ...]] = {}
        for slot in self.slots:
            self._slots_by_station.setdefault(slot.station, ())
            self._slots_by_station[slot.station] += (slot.slot_id,)

        self.changeover: Mapping[str, int] = committed.station_changeover
        self.all_ids = frozenset(self.work)
        self.order_ids: tuple[str, ...] = tuple(sorted(self.order_items))
        self.order_index: dict[str, int] = {
            o: i for i, o in enumerate(self.order_ids)
        }

    # -- problem interface --------------------------------------------------
    def initial(self) -> SequencerState:
        return SequencerState(
            completed=frozenset(),
            slot_free=tuple(0 for _ in self.slots),
            slot_config=tuple("" for _ in self.slots),
            order_end=tuple(
                self.order_release[o] for o in self.order_ids
            ),
        )

    def is_goal(self, state: SequencerState) -> bool:
        return state.completed == self.all_ids

    def remaining(self, state: SequencerState) -> tuple[str, ...]:
        return tuple(sorted(self.all_ids - state.completed))

    def successors(
        self, state: SequencerState
    ) -> list[tuple[SequencerState, float, str, int, int]]:
        """Every (next_state, step_cost, work_id, start, end).

        Step cost depends on ``self.objective`` -- see the class docstring. For
        ``order_wait`` the cost is zero until an item *completes* its order, at
        which point the order's whole wait is charged. Summed along a path that
        reaches the goal, this is exactly the sum of per-order waits.

        Only the *earliest-free slot* of a station is considered. Scheduling
        onto a later-free slot of an identical station can never beat it, so
        pruning those successors preserves optimality while cutting the
        branching factor from (items x slots) to (items).
        """
        results: list[tuple[SequencerState, float, str, int, int]] = []
        for work_id in self.remaining(state):
            item = self.work[work_id]
            slot_ids = self._slots_by_station[item.station]
            chosen = min(slot_ids, key=lambda s: (state.slot_free[s], s))

            setup = 0
            previous = state.slot_config[chosen]
            if previous and previous != item.config:
                setup = int(self.changeover.get(item.station, 0))

            start = max(state.slot_free[chosen], item.released_at) + setup
            end = start + item.service_seconds

            free = list(state.slot_free)
            config = list(state.slot_config)
            free[chosen] = end
            config[chosen] = item.config
            completed = state.completed | {work_id}
            order_end = list(state.order_end)

            if self.objective == "item_completion":
                step_cost = float(end)
            else:
                # Charge the increment to the order's running maximum. Summed
                # over a complete path this telescopes to
                #   max_i C_i - release_o  =  the order's wait,
                # and every increment is non-negative, which A* requires.
                position = self.order_index[item.order_id]
                previous_max = order_end[position]
                step_cost = float(max(0, end - previous_max))
                order_end[position] = max(previous_max, end)

            results.append(
                (
                    SequencerState(
                        completed=completed,
                        slot_free=tuple(free),
                        slot_config=tuple(config),
                        order_end=tuple(order_end),
                    ),
                    step_cost,
                    work_id,
                    start,
                    end,
                )
            )
        return results

    # -- reporting helpers --------------------------------------------------
    def station_of(self, work_id: str) -> str:
        return self.work[work_id].station

    def order_of(self, work_id: str) -> str:
        return self.work[work_id].order_id

    def durations_by_station(self, remaining: Sequence[str]) -> dict[str, list[int]]:
        by_station: dict[str, list[int]] = {}
        for work_id in remaining:
            item = self.work[work_id]
            by_station.setdefault(item.station, []).append(item.service_seconds)
        return by_station

    def slots_for(self, station: str) -> tuple[int, ...]:
        return self._slots_by_station[station]
