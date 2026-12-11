"""Synthetic point-of-sale history.

Why synthetic
-------------
The assignment requires public, synthetic or properly licensed data, and bars
identifiable personal data. A real POS export contains loyalty identifiers and
card fragments, so even a cooperative cafe's data would need scrubbing before
it could go in a public repository. Generating the history instead has a
second advantage that matters more academically: the ground-truth parameters
are **known**, so ``counterpoint.bayes.learn`` can be checked for whether it
recovers them, which a real dataset can never do.

The generative model deliberately matches the structure of the Bayesian
network (ordered logit over additive weights, then Poisson counts). That makes
learning a fair test of the estimator, not of the model class. Where the model
is *wrong* about the world -- and it is, in all the ways noted in
docs/ethics_and_limitations.md -- this dataset will not reveal it. A real POS
export would. Section 6 of the report says so plainly.

Observability
-------------
``FootTraffic`` is latent in the network but a POS export does record the
**transaction count** per day, which is a direct proxy. The generator emits it,
and the learner bands it into the three traffic levels. This is the one place
where a modelling convenience and a real-world affordance happen to coincide.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..bayes.build import (
    DAY_TYPES,
    DEMAND_LEVELS,
    EVENTS,
    TRAFFIC_LEVELS,
    WEATHERS,
    load_priors,
    ordered_logit,
)
from ..contracts import ItemProfile

__all__ = ["GeneratorConfig", "generate_history", "write_history"]


@dataclass(frozen=True)
class GeneratorConfig:
    days: int = 540                 # about 18 months of trading
    seed: int = 20260408
    base_transactions: float = 210.0
    traffic_multiplier: Mapping[str, float] = None  # type: ignore[assignment]
    transaction_noise: float = 0.12

    def multipliers(self) -> Mapping[str, float]:
        return self.traffic_multiplier or {"low": 0.62, "medium": 1.0, "high": 1.45}


def _sample_categorical(
    rng: np.random.Generator, options: Sequence[str], weights: Mapping[str, float]
) -> str:
    probabilities = np.asarray([weights[o] for o in options], dtype=float)
    probabilities = probabilities / probabilities.sum()
    return str(rng.choice(options, p=probabilities))


def generate_history(
    profiles: Mapping[str, ItemProfile],
    config: GeneratorConfig | None = None,
    priors: Mapping | None = None,
) -> pd.DataFrame:
    """Produce a long-format sales table, one row per item per day.

    Columns: ``day, date, day_type, weather, local_event, transactions,
    item_id, units, demand_level, traffic_level``.

    ``demand_level`` and ``traffic_level`` are the ground-truth latent states;
    they are written out so experiments can measure how much accuracy is lost
    by banding observed counts instead. A real export would not have them, and
    ``learn.py`` never reads them.
    """
    config = config or GeneratorConfig()
    priors = priors or load_priors()
    rng = np.random.default_rng(config.seed)

    traffic_cfg = priors["foot_traffic"]
    demand_cfg = priors["item_demand"]
    root = priors["root_priors"]
    representative = priors["demand_units_representative"]
    multipliers = config.multipliers()

    rows: list[dict] = []
    start = pd.Timestamp("2025-01-06")  # a Monday

    for day in range(config.days):
        date = start + pd.Timedelta(days=day)
        weekday = date.dayofweek
        # Day type follows the calendar, with the occasional holiday.
        if weekday >= 5:
            day_type = "weekend"
        elif rng.random() < 0.035:
            day_type = "holiday"
        else:
            day_type = "weekday"

        weather = _sample_categorical(rng, WEATHERS, root["weather"])
        local_event = _sample_categorical(rng, EVENTS, root["local_event"])

        traffic_score = (
            traffic_cfg["day_type"][day_type]
            + traffic_cfg["weather"][weather]
            + traffic_cfg["local_event"][local_event]
        )
        traffic_level = str(
            rng.choice(
                TRAFFIC_LEVELS,
                p=ordered_logit(traffic_score, traffic_cfg["cutpoints"]),
            )
        )
        transactions = max(
            1,
            int(
                round(
                    config.base_transactions
                    * multipliers[traffic_level]
                    * rng.normal(1.0, config.transaction_noise)
                )
            ),
        )

        for item_id, profile in profiles.items():
            parents = ("FootTraffic",) + tuple(
                sorted(p for p in profile.bn_parents if p in {"DayType", "Weather", "LocalEvent"})
            )
            weather_cfg = demand_cfg["weather_by_category"].get(
                profile.category, demand_cfg["weather_by_category"]["default"]
            )
            score = demand_cfg["foot_traffic"][traffic_level]
            if "DayType" in parents:
                score += demand_cfg["day_type"][day_type]
            if "Weather" in parents:
                score += weather_cfg[weather]
            if "LocalEvent" in parents:
                score += demand_cfg["local_event"][local_event]

            level = str(
                rng.choice(
                    DEMAND_LEVELS, p=ordered_logit(score, demand_cfg["cutpoints"])
                )
            )
            units = int(rng.poisson(float(representative[level])))

            rows.append(
                {
                    "day": day,
                    "date": date.date().isoformat(),
                    "day_type": day_type,
                    "weather": weather,
                    "local_event": local_event,
                    "transactions": transactions,
                    "item_id": item_id,
                    "units": units,
                    "demand_level": level,
                    "traffic_level": traffic_level,
                }
            )

    return pd.DataFrame(rows)


def write_history(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
