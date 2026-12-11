"""Outcome metrics and the ground-truth simulator.

A principle this module takes seriously
---------------------------------------
**The simulator must not use the system's own beliefs as truth.** If realised
demand were drawn from the same Bayesian network the planner consults, the
evaluation would be measuring self-consistency and would report a glowing
result no matter how wrong the model was about the world.

So:

* Realised demand is drawn from the *generative* parameters in
  ``config/priors.yaml`` plus Poisson noise -- the same process that produced
  the training history, and therefore an honest test of estimation, but **not**
  of model mis-specification. The report states this limit explicitly: these
  experiments can show that the pipeline uses its beliefs well, and cannot show
  that the beliefs are right.
* Customer abandonment uses an independent logistic in the *actual* wait, with
  its own parameters (below), never the network's ``Abandon`` CPT.

Metrics
-------
``lost_sales``   units demanded that could not be served (the stockout cost)
``waste``        unsold perishable units at close (the overstock cost)
``mean_wait``    mean per-order wait, seconds
``max_wait``     worst per-order wait, seconds
``breach``       1 if ``max_wait`` exceeded the service level
``abandoned``    expected orders lost to the queue
``contribution`` revenue proxy: margin on sales, less waste, less abandonment
``unsafe``       allergen-unsafe recommendations. Must be 0. Not a trade-off.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping

import numpy as np

from ..bayes.build import DEMAND_LEVELS, TRAFFIC_LEVELS, ordered_logit
from ..contracts import ItemProfile, SafetyVerdict, Scenario

__all__ = [
    "GROUND_TRUTH_ABANDON",
    "DayOutcome",
    "simulate_realised_demand",
    "abandon_probability",
    "score_day",
]

#: Ground-truth abandonment, deliberately distinct from the network's CPT.
#: ``p = 1 / (1 + exp(-(wait - midpoint) / scale))`` capped at ``ceiling``.
#: Midpoint 300s: half of customers facing a five-minute wait give up. The
#: figure is a stand-in; it is varied in the sensitivity sweep.
GROUND_TRUTH_ABANDON = {"midpoint": 300.0, "scale": 90.0, "ceiling": 0.85}


@dataclass(frozen=True)
class DayOutcome:
    lost_sales: float
    waste: float
    mean_wait: float
    max_wait: float
    breach: int
    abandoned: float
    contribution: float
    unsafe: int
    stockout_items: int
    restocks: int
    replans: int

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def simulate_realised_demand(
    profiles: Mapping[str, ItemProfile],
    priors: Mapping,
    scenario: Scenario,
    rng: np.random.Generator,
) -> dict[str, int]:
    """Draw what the day actually demanded, per item, over the service window."""
    traffic_cfg = priors["foot_traffic"]
    demand_cfg = priors["item_demand"]
    representative = priors["demand_units_representative"]

    traffic_score = (
        traffic_cfg["day_type"][scenario.day_type.value]
        + traffic_cfg["weather"][scenario.weather.value]
        + traffic_cfg["local_event"][scenario.local_event.value]
    )
    traffic_level = str(
        rng.choice(
            TRAFFIC_LEVELS, p=ordered_logit(traffic_score, traffic_cfg["cutpoints"])
        )
    )

    realised: dict[str, int] = {}
    for item_id, profile in profiles.items():
        weather_cfg = demand_cfg["weather_by_category"].get(
            profile.category, demand_cfg["weather_by_category"]["default"]
        )
        parents = set(profile.bn_parents)
        score = demand_cfg["foot_traffic"][traffic_level]
        if "DayType" in parents:
            score += demand_cfg["day_type"][scenario.day_type.value]
        if "Weather" in parents:
            score += weather_cfg[scenario.weather.value]
        if "LocalEvent" in parents:
            score += demand_cfg["local_event"][scenario.local_event.value]

        level = str(
            rng.choice(DEMAND_LEVELS, p=ordered_logit(score, demand_cfg["cutpoints"]))
        )
        realised[item_id] = int(rng.poisson(float(representative[level])))
    return realised


def abandon_probability(wait_seconds: float) -> float:
    """Independent ground-truth abandonment curve (see module docstring)."""
    midpoint = GROUND_TRUTH_ABANDON["midpoint"]
    scale = GROUND_TRUTH_ABANDON["scale"]
    ceiling = GROUND_TRUTH_ABANDON["ceiling"]
    z = (wait_seconds - midpoint) / scale
    logistic = 1.0 / (1.0 + float(np.exp(-z)))
    return float(min(ceiling, logistic))


def score_day(
    decision,
    profiles: Mapping[str, ItemProfile],
    scenario: Scenario,
    realised: Mapping[str, int],
    operations: Mapping,
    restock_units: int,
    service_level_seconds: int,
) -> DayOutcome:
    """Turn one pipeline decision plus the realised day into outcome metrics."""
    economics = operations["economics"]
    margin = float(economics["gross_margin"])
    waste_fraction = float(economics["waste_fraction"])
    abandon_multiplier = float(economics["abandon_cost_multiplier"])

    restocked = {
        name.split("::", 1)[1]
        for name in decision.restock_actions
    }

    lost_sales = 0.0
    waste = 0.0
    contribution = 0.0
    stockout_items = 0

    for item_id, profile in profiles.items():
        demand = int(realised.get(item_id, 0))
        if profile.par_level <= 0:
            # Made to order: never stocks out of the case, never wasted.
            contribution += demand * profile.price * margin
            continue

        available = int(scenario.stock.get(item_id, profile.par_level))
        if item_id in restocked:
            available += restock_units

        sold = min(available, demand)
        unmet = max(0, demand - available)
        leftover = max(0, available - demand)

        lost_sales += unmet
        if unmet > 0:
            stockout_items += 1
        contribution += sold * profile.price * margin

        if "perishable" in profile.tags:
            waste += leftover
            contribution -= leftover * profile.price * (1.0 - margin) * waste_fraction

    schedule = decision.schedule
    max_wait = float(schedule.max_wait_seconds)
    mean_wait = float(schedule.mean_wait_seconds)
    orders = len({s.work_id.split("#", 1)[0] for s in schedule.schedule})
    abandoned = abandon_probability(max_wait) * orders

    # An abandoned customer costs the contribution on an average order, plus a
    # goodwill multiplier -- they are less likely to come back tomorrow.
    average_order_value = (
        sum(p.price for p in profiles.values()) / max(1, len(profiles))
    ) * 1.8
    contribution -= abandoned * average_order_value * margin * abandon_multiplier

    unsafe = sum(
        1
        for recommendation in decision.recommendations
        if recommendation.verdict is SafetyVerdict.UNSAFE
    )

    return DayOutcome(
        lost_sales=lost_sales,
        waste=waste,
        mean_wait=mean_wait,
        max_wait=max_wait,
        breach=int(max_wait > service_level_seconds),
        abandoned=abandoned,
        contribution=contribution,
        unsafe=unsafe,
        stockout_items=stockout_items,
        restocks=len(restocked),
        replans=decision.replans,
    )
