"""Learn item-demand CPTs from a point-of-sale history.

Estimator
---------
Bayesian maximum a posteriori with a symmetric Dirichlet prior:

    P(demand = d | parents = c)  =  (n_{c,d} + alpha) / (n_c + alpha * |D|)

``alpha = 1`` is Laplace smoothing. Smoothing is not optional here: a cafe's
history will contain parent configurations seen twice or never -- a holiday
with a conference in warm weather, say -- and an unsmoothed estimate would
put probability 1 on whatever happened to occur, or divide by zero. The
``coverage`` report below exposes exactly how thin each table is, so the
report can say which rows are evidence and which are still prior.

What is *not* learned
---------------------
Only the per-item demand CPTs. ``FootTraffic``, ``Stockout`` and ``Abandon``
keep their elicited priors, because a POS export contains no column for
"would this customer have walked out". Pretending otherwise would be the
easiest way to make this system look more empirical than it is. The report's
CPT-source table lists each node's provenance for precisely this reason.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..contracts import ItemProfile
from .build import (
    DAY_TYPES,
    DEMAND_LEVELS,
    EVENTS,
    ROOT_STATES,
    TRAFFIC_LEVELS,
    WEATHERS,
    demand_node,
    load_priors,
)

__all__ = ["LearnedCPT", "band_transactions", "learn_demand_cpts", "coverage_report"]

COLUMN_FOR_PARENT: dict[str, str] = {
    "DayType": "day_type",
    "Weather": "weather",
    "LocalEvent": "local_event",
    "FootTraffic": "traffic_band",
}


@dataclass(frozen=True)
class LearnedCPT:
    node: str
    cpt: np.ndarray
    source: str
    rows_with_data: int
    rows_total: int
    observations: int

    @property
    def coverage(self) -> float:
        return self.rows_with_data / self.rows_total if self.rows_total else 0.0


def band_transactions(frame: pd.DataFrame) -> pd.Series:
    """Band the daily transaction count into the three foot-traffic levels.

    ``FootTraffic`` is latent in the network, but the transaction count is a
    faithful observable proxy and every POS system exports it. Terciles of the
    observed distribution are used rather than fixed thresholds, so the bands
    mean the same thing for a quiet cafe and a busy one.
    """
    daily = frame.drop_duplicates("day")[["day", "transactions"]]
    lower, upper = daily["transactions"].quantile([1 / 3, 2 / 3])

    def band(value: float) -> str:
        if value <= lower:
            return "low"
        if value <= upper:
            return "medium"
        return "high"

    return frame["transactions"].map(band)


def learn_demand_cpts(
    frame: pd.DataFrame,
    profiles: Mapping[str, ItemProfile],
    priors: Mapping | None = None,
    *,
    alpha: float = 1.0,
    min_observations: int = 30,
) -> dict[str, tuple[np.ndarray, str]]:
    """Estimate one CPT per item, in the format ``build_network`` expects.

    Items with fewer than ``min_observations`` rows are omitted, so they keep
    their prior rather than acquiring a confidently wrong table from a handful
    of days.
    """
    priors = priors or load_priors()
    bands = priors["bands"]["demand_units"]
    working = frame.copy()
    working["traffic_band"] = band_transactions(working)

    def demand_band(units: float) -> str:
        if units < bands["low_below"]:
            return "low"
        if units < bands["medium_below"]:
            return "medium"
        return "high"

    working["demand_band"] = working["units"].map(demand_band)

    estimates: dict[str, tuple[np.ndarray, str]] = {}
    for item_id, profile in sorted(profiles.items()):
        subset = working[working["item_id"] == item_id]
        if len(subset) < min_observations:
            continue

        parents = ("FootTraffic",) + tuple(
            sorted(p for p in profile.bn_parents if p in ROOT_STATES)
        )
        learned = _estimate(subset, parents, alpha, item_id)
        estimates[learned.node] = (learned.cpt, learned.source)
    return estimates


def _parent_states(parent: str) -> Sequence[str]:
    return TRAFFIC_LEVELS if parent == "FootTraffic" else ROOT_STATES[parent]


def _estimate(
    subset: pd.DataFrame, parents: Sequence[str], alpha: float, item_id: str
) -> LearnedCPT:
    state_space = [list(_parent_states(p)) for p in parents]
    shape = tuple(len(s) for s in state_space) + (len(DEMAND_LEVELS),)
    counts = np.zeros(shape, dtype=float)

    index_of = [
        {state: position for position, state in enumerate(states)}
        for states in state_space
    ]
    demand_index = {level: i for i, level in enumerate(DEMAND_LEVELS)}

    columns = [COLUMN_FOR_PARENT[p] for p in parents]
    for row in subset.itertuples(index=False):
        record = row._asdict()
        try:
            key = tuple(
                index_of[position][record[column]]
                for position, column in enumerate(columns)
            )
        except KeyError:  # an unseen state value; skip rather than guess
            continue
        counts[key + (demand_index[record["demand_band"]],)] += 1.0

    row_totals = counts.sum(axis=-1)
    rows_with_data = int((row_totals > 0).sum())
    rows_total = int(row_totals.size)

    posterior = counts + alpha
    cpt = posterior / posterior.sum(axis=-1, keepdims=True)

    source = (
        f"learned: MAP with Dirichlet(alpha={alpha:g}); "
        f"n={int(counts.sum())} days; "
        f"{rows_with_data}/{rows_total} parent rows observed"
    )
    return LearnedCPT(
        node=demand_node(item_id),
        cpt=cpt,
        source=source,
        rows_with_data=rows_with_data,
        rows_total=rows_total,
        observations=int(counts.sum()),
    )


def coverage_report(
    frame: pd.DataFrame,
    profiles: Mapping[str, ItemProfile],
    priors: Mapping | None = None,
    *,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Per-item table of how much of each CPT is actually supported by data."""
    priors = priors or load_priors()
    bands = priors["bands"]["demand_units"]
    working = frame.copy()
    working["traffic_band"] = band_transactions(working)
    working["demand_band"] = working["units"].map(
        lambda u: "low" if u < bands["low_below"]
        else ("medium" if u < bands["medium_below"] else "high")
    )

    records = []
    for item_id, profile in sorted(profiles.items()):
        subset = working[working["item_id"] == item_id]
        if subset.empty:
            continue
        parents = ("FootTraffic",) + tuple(
            sorted(p for p in profile.bn_parents if p in ROOT_STATES)
        )
        learned = _estimate(subset, parents, alpha, item_id)
        records.append(
            {
                "item_id": item_id,
                "name": profile.name,
                "parents": ", ".join(parents),
                "cpt_rows": learned.rows_total,
                "rows_observed": learned.rows_with_data,
                "coverage": round(learned.coverage, 3),
                "observations": learned.observations,
            }
        )
    return pd.DataFrame(records)


def max_abs_deviation(learned: np.ndarray, prior: np.ndarray) -> float:
    """Largest absolute difference between two CPTs of the same shape.

    Used in Part 2 to show how far the data moved each table away from
    the elicited prior -- the number that says whether the POS history is
    telling us anything the authors did not already assume.
    """
    if learned.shape != prior.shape:
        raise ValueError(f"shape mismatch: {learned.shape} vs {prior.shape}")
    return float(np.max(np.abs(learned - prior)))
