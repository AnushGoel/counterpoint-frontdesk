"""Scenario sweeps: run every configuration over the same days and compare.

Paired design
-------------
Every configuration sees the **same** scenario, the same queue and the same
realised demand on each simulated day, because the day's seed drives all
three. Differences between configurations are therefore attributable to the
configuration and not to luck, and a paired comparison needs far fewer days to
detect a real effect than an unpaired one would.

Configurations are ablations: each turns off exactly one thing, so the table
reads as "what does this hand-off buy us".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..contracts import (
    CustomerRequest,
    DayType,
    LocalEvent,
    QueuedOrder,
    Scenario,
    Weather,
)
from ..integration.pipeline import FrontDeskSystem, PipelineOptions
from .baselines import NaiveBaseline
from .metrics import score_day, simulate_realised_demand

__all__ = ["CONFIGURATIONS", "run_experiment", "summarise", "paired_deltas"]

#: Ablations. ``full`` is the integrated system; each other entry disables one
#: hand-off or swaps one algorithm, holding everything else fixed.
CONFIGURATIONS: dict[str, PipelineOptions] = {
    "full": PipelineOptions(),
    "no_bayes_utilities": PipelineOptions(use_bayes_utilities=False),
    "no_search_fifo": PipelineOptions(use_search=False),
    "no_feedback": PipelineOptions(use_feedback=False),
    "greedy_planner": PipelineOptions(planner="greedy"),
}

_ALLERGEN_REQUESTS = (
    CustomerRequest(),
    CustomerRequest(exclude_allergens=("nut",)),
    CustomerRequest(exclude_allergens=("dairy",)),
    CustomerRequest(exclude_allergens=("gluten",)),
    CustomerRequest(exclude_allergens=("nut", "dairy"), in_a_hurry=True),
)


@dataclass(frozen=True)
class LoadRegime:
    """How hard the morning is.

    Separating the regimes is the difference between a report that says "the
    integrated system is 0.3% better, within noise" and one that says where
    the machinery earns its keep. Under ``quiet`` conditions a planner and a
    search have nothing to decide; under ``rush`` they do. Averaging the two
    together hides both results.
    """

    name: str
    orders: tuple[int, int]        # inclusive range
    staff: tuple[int, ...]         # sampled uniformly
    stock_fraction: tuple[float, float]
    burst_probability: float


REGIMES: dict[str, LoadRegime] = {
    "quiet": LoadRegime("quiet", (2, 3), (2, 3), (0.60, 1.00), 0.15),
    "normal": LoadRegime("normal", (3, 5), (2, 2, 3), (0.25, 0.80), 0.45),
    # Order count is capped so the committed work stays within the A* node
    # budget (see config/operations.yaml:max_work_items_for_search); beyond it
    # the pipeline degrades to FIFO and the comparison stops being about search.
    "rush": LoadRegime("rush", (5, 6), (1, 2, 2), (0.00, 0.35), 0.90),
}


@dataclass(frozen=True)
class DaySetup:
    scenario: Scenario
    queue: tuple[QueuedOrder, ...]
    request: CustomerRequest
    realised: Mapping[str, int]
    regime: str


def _sample_day(
    system: FrontDeskSystem, day: int, seed: int, regime: LoadRegime
) -> DaySetup:
    rng = np.random.default_rng((seed, day))
    profiles = system.profiles
    priors = system.priors

    day_type = DayType(
        str(rng.choice(["weekday", "weekend", "holiday"], p=[0.70, 0.26, 0.04]))
    )
    weather = Weather(
        str(rng.choice(["cold_wet", "mild", "warm_sunny"], p=[0.40, 0.40, 0.20]))
    )
    event = LocalEvent(
        str(rng.choice(["none", "market", "conference"], p=[0.80, 0.12, 0.08]))
    )

    low, high = regime.stock_fraction
    stock = {}
    for item_id, profile in profiles.items():
        if profile.par_level <= 0:
            continue
        fraction = float(rng.uniform(low, high))
        stock[item_id] = int(round(fraction * profile.par_level))

    n_orders = int(rng.integers(regime.orders[0], regime.orders[1] + 1))
    sellable = [i for i, p in profiles.items() if p.par_level >= 0]
    orders = []
    burst = bool(rng.random() < regime.burst_probability)
    for index in range(n_orders):
        size = int(rng.choice([1, 1, 2]))
        items = tuple(str(x) for x in rng.choice(sellable, size=size, replace=False))
        released = 0 if burst else index * int(rng.integers(10, 30))
        orders.append(QueuedOrder(f"o{index}", items, released))

    scenario = Scenario(
        day_type=day_type,
        weather=weather,
        local_event=event,
        minute=int(rng.integers(60, 150)),
        queue_depth=n_orders,
        staff_available=int(rng.choice(regime.staff)),
        stock=stock,
        seed=day,
    )
    request = _ALLERGEN_REQUESTS[day % len(_ALLERGEN_REQUESTS)]
    realised = simulate_realised_demand(profiles, priors, scenario, rng)
    return DaySetup(scenario, tuple(orders), request, realised, regime.name)


def run_experiment(
    system: FrontDeskSystem,
    *,
    days: int = 120,
    seed: int = 20260408,
    regimes: Sequence[str] = ("quiet", "normal", "rush"),
    configurations: Mapping[str, PipelineOptions] | None = None,
    include_naive: bool = True,
) -> pd.DataFrame:
    """Run every configuration over ``days`` paired simulated days per regime."""
    configurations = dict(configurations or CONFIGURATIONS)
    naive = NaiveBaseline(system) if include_naive else None
    restock_units = int(system.operations["goals"]["restock_units"])
    service_level = int(system.kb.spec.meta.get("service_level_seconds", 300))

    records: list[dict] = []
    for regime_name in regimes:
        regime = REGIMES[regime_name]
        for day in range(days):
            setup = _sample_day(system, day, seed, regime)

            runners: list[tuple[str, object]] = [
                (name, options) for name, options in configurations.items()
            ]
            if naive is not None:
                runners.append((naive.name, None))

            for name, options in runners:
                if options is None:
                    decision = naive.decide(setup.scenario, setup.queue, setup.request)
                else:
                    decision = system.decide(
                        setup.scenario, setup.queue, setup.request, options
                    )
                outcome = score_day(
                    decision,
                    system.profiles,
                    setup.scenario,
                    setup.realised,
                    system.operations,
                    restock_units,
                    service_level,
                )
                records.append(
                    {
                        "day": day,
                        "regime": regime_name,
                        "config": name,
                        "staff": setup.scenario.staff_available,
                        "orders": len(setup.queue),
                        "day_type": setup.scenario.day_type.value,
                        "weather": setup.scenario.weather.value,
                        "event": setup.scenario.local_event.value,
                        "search_algorithm": decision.schedule.algorithm,
                        "nodes_expanded": decision.schedule.nodes_expanded,
                        **outcome.to_dict(),
                    }
                )
    return pd.DataFrame(records)


def summarise(frame: pd.DataFrame, *, by_regime: bool = True) -> pd.DataFrame:
    """Mean outcome per configuration, split by load regime by default."""
    keys = ["regime", "config"] if (by_regime and "regime" in frame) else ["config"]
    aggregated = (
        frame.groupby(keys)
        .agg(
            days=("day", "nunique"),
            contribution=("contribution", "mean"),
            lost_sales=("lost_sales", "mean"),
            waste=("waste", "mean"),
            mean_wait=("mean_wait", "mean"),
            max_wait=("max_wait", "mean"),
            breach_rate=("breach", "mean"),
            abandoned=("abandoned", "mean"),
            restocks=("restocks", "mean"),
            replans=("replans", "mean"),
            unsafe=("unsafe", "sum"),
            nodes=("nodes_expanded", "mean"),
        )
        .round(3)
        .sort_values(keys[:-1] + ["contribution"], ascending=[True] * len(keys[:-1]) + [False])
    )
    return aggregated


def paired_deltas(
    frame: pd.DataFrame,
    *,
    reference: str = "full",
    metric: str = "contribution",
    regime: str | None = None,
) -> pd.DataFrame:
    """Per-day paired differences against ``reference``, with a t-like summary.

    Reports mean difference, its standard error and a 95% interval using the
    normal approximation. With a few hundred paired days the approximation is
    adequate; it is not a substitute for a proper test and the report does not
    claim it is.
    """
    if regime is not None:
        frame = frame[frame["regime"] == regime]
        if frame.empty:
            raise KeyError(f"no rows for regime '{regime}'")
    index = ["regime", "day"] if "regime" in frame else ["day"]
    pivot = frame.pivot_table(index=index, columns="config", values=metric)
    if reference not in pivot.columns:
        raise KeyError(f"reference config '{reference}' not present")

    rows = []
    for config in pivot.columns:
        if config == reference:
            continue
        difference = (pivot[reference] - pivot[config]).dropna()
        n = len(difference)
        mean = float(difference.mean())
        standard_error = float(difference.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append(
            {
                "config": config,
                "n_days": n,
                f"mean_{metric}_gain": round(mean, 3),
                "std_error": round(standard_error, 3),
                "ci95_low": round(mean - 1.96 * standard_error, 3),
                "ci95_high": round(mean + 1.96 * standard_error, 3),
                "wins": int((difference > 0).sum()),
                "losses": int((difference < 0).sum()),
                "ties": int((difference == 0).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(f"mean_{metric}_gain", ascending=False)
