"""Sensitivity analysis -- how much does the answer depend on numbers we guessed?

The assignment asks for "one sensitivity analysis on a key probability". The
reason it matters here is specific: most of the CPTs in this network are
elicited priors, not learned counts. If the planner's restock decision flips
when ``P(stockout | high demand, tight cover)`` moves from 0.92 to 0.85, the
system is reporting the authors' guess with extra steps, and the report should
say so.

Two analyses are provided:

* :func:`sweep` -- vary one CPT entry and trace a target posterior. Answers
  "how sensitive is the *belief*?"
* :func:`decision_threshold` -- find the parameter value at which a downstream
  *decision* changes. Answers the question that actually matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .network import BayesNetwork

__all__ = ["SensitivityPoint", "sweep", "tornado", "decision_threshold"]


@dataclass(frozen=True)
class SensitivityPoint:
    value: float
    posterior: float


def _perturbed(
    network: BayesNetwork, node: str, index: tuple[int, ...], value: float
) -> BayesNetwork:
    """Copy the network with one CPT cell set, renormalising its row.

    Renormalisation matters: setting ``P(yes)`` without adjusting ``P(no)``
    silently produces an invalid CPT, and ``validate`` would reject it. Here
    the complementary mass is redistributed across the row's other states in
    proportion to their current values.
    """
    cpt = np.array(network[node].cpt, dtype=float, copy=True)
    row_index = index[:-1]
    state_index = index[-1]
    row = cpt[row_index]
    remainder = 1.0 - value
    others = np.delete(np.arange(row.size), state_index)
    current_other_mass = float(row[others].sum())

    new_row = np.zeros_like(row)
    new_row[state_index] = value
    if current_other_mass > 0:
        new_row[others] = row[others] * (remainder / current_other_mass)
    else:  # degenerate row: spread the remainder evenly
        new_row[others] = remainder / len(others)
    cpt[row_index] = new_row
    return network.set_cpt(node, cpt, source=f"perturbed: {node}{index}={value:.3f}")


def sweep(
    network: BayesNetwork,
    *,
    node: str,
    index: tuple[int, ...],
    values: Sequence[float],
    target: str,
    target_state: str,
    evidence: Mapping[str, str] | None = None,
) -> list[SensitivityPoint]:
    """Trace ``P(target = target_state | evidence)`` as one CPT cell varies."""
    points: list[SensitivityPoint] = []
    for value in values:
        perturbed = _perturbed(network, node, index, float(value))
        posterior = perturbed.query(target, evidence).distribution[target_state]
        points.append(SensitivityPoint(float(value), float(posterior)))
    return points


def tornado(
    network: BayesNetwork,
    *,
    parameters: Mapping[str, tuple[str, tuple[int, ...]]],
    delta: float,
    target: str,
    target_state: str,
    evidence: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """One-at-a-time sensitivity: the posterior swing from +/- ``delta`` on each.

    Returns ``{label: swing}`` sorted descending, which is the ordering a
    tornado chart needs. One-at-a-time analysis cannot see interactions between
    parameters -- a limitation worth stating in the report rather than
    discovering in the viva.
    """
    swings: dict[str, float] = {}
    for label, (node, index) in parameters.items():
        base = float(network[node].cpt[index])
        low = max(0.0, base - delta)
        high = min(1.0, base + delta)
        points = sweep(
            network,
            node=node,
            index=index,
            values=(low, high),
            target=target,
            target_state=target_state,
            evidence=evidence,
        )
        swings[label] = abs(points[1].posterior - points[0].posterior)
    return dict(sorted(swings.items(), key=lambda kv: kv[1], reverse=True))


def decision_threshold(
    network: BayesNetwork,
    *,
    node: str,
    index: tuple[int, ...],
    target: str,
    target_state: str,
    decides: Callable[[float], bool],
    evidence: Mapping[str, str] | None = None,
    bounds: tuple[float, float] = (0.0, 1.0),
    tolerance: float = 1e-3,
    max_iterations: int = 40,
) -> float | None:
    """Bisect for the CPT value at which ``decides(posterior)`` flips.

    Returns ``None`` when the decision is the same at both ends of the range,
    which is the *good* outcome: it means the decision is robust to that
    parameter across its whole plausible range.
    """
    low, high = bounds

    def decision_at(value: float) -> bool:
        perturbed = _perturbed(network, node, index, value)
        posterior = perturbed.query(target, evidence).distribution[target_state]
        return decides(float(posterior))

    low_decision, high_decision = decision_at(low), decision_at(high)
    if low_decision == high_decision:
        return None

    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        if decision_at(mid) == low_decision:
            low = mid
        else:
            high = mid
        if high - low < tolerance:
            break
    return (low + high) / 2.0
