"""**HAND-OFF 1 (KR -> Bayesian network): build the network from the knowledge base.**

The structural claim this module makes good on
-----------------------------------------------
The network is not drawn by hand. Each item's demand node takes
``FootTraffic`` as a parent plus *whatever parents the knowledge base derived*
via rules R10-R12 from that item's ``demand_tags``. Retag ``latte`` in
``domains/cafe.yaml`` and this module produces a different graph, with a
different CPT shape, without a line of Python changing.

That is the difference between "the KB feeds the BN" and "we copied some
numbers across".

Network shape
-------------
Shared core (6 nodes)::

    DayType ---+
    Weather ---+--> FootTraffic --> QueueDepth --> Abandon <-- QuotedWait
    LocalEvent-+

Per item (3 nodes each)::

    FootTraffic (+ KB-derived parents) --> Demand_<item> --+
                                                           +--> Stockout_<item>
                                           Cover_<item> ---+
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from ..contracts import ItemProfile
from .network import BayesNetwork, Node

__all__ = [
    "DEMAND_LEVELS",
    "load_priors",
    "build_network",
    "ordered_logit",
    "demand_node",
    "cover_node",
    "stockout_node",
    "cover_band",
    "wait_band",
    "demand_band",
]

DEMAND_LEVELS: tuple[str, ...] = ("low", "medium", "high")
TRAFFIC_LEVELS: tuple[str, ...] = ("low", "medium", "high")
QUEUE_LEVELS: tuple[str, ...] = ("short", "medium", "long")
WAIT_LEVELS: tuple[str, ...] = ("short", "medium", "long")
COVER_LEVELS: tuple[str, ...] = ("tight", "adequate", "ample")
BOOLEAN: tuple[str, ...] = ("no", "yes")

DAY_TYPES: tuple[str, ...] = ("weekday", "weekend", "holiday")
WEATHERS: tuple[str, ...] = ("cold_wet", "mild", "warm_sunny")
EVENTS: tuple[str, ...] = ("none", "market", "conference")

# Parent name -> the states that parent ranges over. Used when the KB tells us
# an item's demand depends on a root we would otherwise not have wired in.
ROOT_STATES: dict[str, tuple[str, ...]] = {
    "DayType": DAY_TYPES,
    "Weather": WEATHERS,
    "LocalEvent": EVENTS,
}

DEFAULT_PRIORS_PATH = Path(__file__).resolve().parents[2] / "config" / "priors.yaml"


def load_priors(path: str | Path | None = None) -> dict:
    with Path(path or DEFAULT_PRIORS_PATH).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Ordinal CPT generation
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    # Numerically stable: avoids overflow for large negative x.
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    z = np.exp(x)
    return float(z / (1.0 + z))


def ordered_logit(score: float, cutpoints: Sequence[float]) -> np.ndarray:
    """Proportional-odds model: a latent score to an ordinal distribution.

    ``P(Y <= k) = sigmoid(cutpoint_k - score)``. Rows sum to one by
    construction, so no CPT produced this way can be malformed -- which is the
    main reason to generate CPTs rather than type them.
    """
    cumulative = [_sigmoid(c - score) for c in cutpoints]
    probabilities = []
    previous = 0.0
    for c in cumulative:
        probabilities.append(max(c - previous, 0.0))
        previous = c
    probabilities.append(max(1.0 - previous, 0.0))
    array = np.asarray(probabilities, dtype=float)
    total = array.sum()
    if total <= 0:  # pragma: no cover - unreachable with finite cutpoints
        raise ValueError("ordered logit produced an all-zero row")
    return array / total


# ---------------------------------------------------------------------------
# Node naming
# ---------------------------------------------------------------------------

def demand_node(item_id: str) -> str:
    return f"Demand__{item_id}"


def cover_node(item_id: str) -> str:
    return f"Cover__{item_id}"


def stockout_node(item_id: str) -> str:
    return f"Stockout__{item_id}"


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------

def cover_band(stock: int, par_level: int, priors: Mapping) -> str:
    """Map a stock/par ratio onto the cover bands the CPT is defined over."""
    bands = priors["bands"]["cover"]
    if par_level <= 0:
        return "ample"  # made-to-order items never run the case down
    ratio = stock / par_level
    if ratio < bands["tight_below"]:
        return "tight"
    if ratio < bands["adequate_below"]:
        return "adequate"
    return "ample"


def wait_band(seconds: float, priors: Mapping) -> str:
    bands = priors["bands"]["quoted_wait_seconds"]
    if seconds < bands["short_below"]:
        return "short"
    if seconds < bands["medium_below"]:
        return "medium"
    return "long"


def demand_band(units: float, priors: Mapping) -> str:
    bands = priors["bands"]["demand_units"]
    if units < bands["low_below"]:
        return "low"
    if units < bands["medium_below"]:
        return "medium"
    return "high"


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def _root(name: str, states: Sequence[str], prior: Mapping[str, float], source: str) -> Node:
    row = np.asarray([float(prior[s]) for s in states], dtype=float)
    total = row.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name}: root prior sums to {total:.6f}, not 1.0")
    return Node(name=name, states=tuple(states), parents=(), cpt=row / total, source=source)


def _foot_traffic_node(priors: Mapping) -> Node:
    cfg = priors["foot_traffic"]
    shape = (len(DAY_TYPES), len(WEATHERS), len(EVENTS), len(TRAFFIC_LEVELS))
    cpt = np.zeros(shape)
    for i, day in enumerate(DAY_TYPES):
        for j, weather in enumerate(WEATHERS):
            for k, event in enumerate(EVENTS):
                score = (
                    cfg["day_type"][day]
                    + cfg["weather"][weather]
                    + cfg["local_event"][event]
                )
                cpt[i, j, k] = ordered_logit(score, cfg["cutpoints"])
    return Node(
        name="FootTraffic",
        states=TRAFFIC_LEVELS,
        parents=("DayType", "Weather", "LocalEvent"),
        cpt=cpt,
        source="prior: ordered logit over config/priors.yaml:foot_traffic (27 rows generated)",
    )


def _queue_node(priors: Mapping) -> Node:
    cfg = priors["queue_depth"]
    cpt = np.zeros((len(TRAFFIC_LEVELS), len(QUEUE_LEVELS)))
    for i, traffic in enumerate(TRAFFIC_LEVELS):
        cpt[i] = ordered_logit(cfg["foot_traffic"][traffic], cfg["cutpoints"])
    return Node(
        name="QueueDepth",
        states=QUEUE_LEVELS,
        parents=("FootTraffic",),
        cpt=cpt,
        source="prior: ordered logit over config/priors.yaml:queue_depth",
    )


def _abandon_node(priors: Mapping) -> Node:
    table = priors["abandon"]
    cpt = np.zeros((len(QUEUE_LEVELS), len(WAIT_LEVELS), 2))
    for i, queue in enumerate(QUEUE_LEVELS):
        for j, wait in enumerate(WAIT_LEVELS):
            p_yes = float(table[queue][wait])
            cpt[i, j] = [1.0 - p_yes, p_yes]
    return Node(
        name="Abandon",
        states=BOOLEAN,
        parents=("QueueDepth", "QuotedWait"),
        cpt=cpt,
        source="prior: config/priors.yaml:abandon (elicited)",
    )


def _demand_cpt(profile: ItemProfile, parents: Sequence[str], priors: Mapping) -> np.ndarray:
    cfg = priors["item_demand"]
    weather_cfg = cfg["weather_by_category"].get(
        profile.category, cfg["weather_by_category"]["default"]
    )
    parent_states = [
        TRAFFIC_LEVELS if p == "FootTraffic" else ROOT_STATES[p] for p in parents
    ]
    cpt = np.zeros(tuple(len(s) for s in parent_states) + (len(DEMAND_LEVELS),))

    for index in itertools.product(*[range(len(s)) for s in parent_states]):
        assignment = {
            parent: parent_states[pos][index[pos]] for pos, parent in enumerate(parents)
        }
        score = cfg["foot_traffic"][assignment["FootTraffic"]]
        if "DayType" in assignment:
            score += cfg["day_type"][assignment["DayType"]]
        if "Weather" in assignment:
            score += weather_cfg[assignment["Weather"]]
        if "LocalEvent" in assignment:
            score += cfg["local_event"][assignment["LocalEvent"]]
        cpt[index] = ordered_logit(score, cfg["cutpoints"])
    return cpt


def _stockout_cpt(priors: Mapping) -> np.ndarray:
    table = priors["stockout"]
    cpt = np.zeros((len(DEMAND_LEVELS), len(COVER_LEVELS), 2))
    for i, demand in enumerate(DEMAND_LEVELS):
        for j, cover in enumerate(COVER_LEVELS):
            p_yes = float(table[demand][cover])
            cpt[i, j] = [1.0 - p_yes, p_yes]
    return cpt


def build_network(
    profiles: Mapping[str, ItemProfile],
    priors: Mapping | None = None,
    *,
    estimates: Mapping[str, tuple[np.ndarray, str]] | None = None,
) -> BayesNetwork:
    """Assemble the front-desk network from knowledge-base item profiles.

    Parameters
    ----------
    profiles:
        Output of :meth:`counterpoint.kr.KnowledgeBase.profiles` -- hand-off H1.
    priors:
        Parsed ``config/priors.yaml``. Loaded from disk if omitted.
    estimates:
        Optional ``{node_name: (cpt, source)}`` learned from POS history. Any
        node present here uses the learned table instead of the prior, and its
        ``source`` string records the sample size.
    """
    priors = priors or load_priors()
    estimates = dict(estimates or {})
    root_priors = priors["root_priors"]
    network = BayesNetwork()

    network.add(_root("DayType", DAY_TYPES, root_priors["day_type"], "prior: elicited (5 weekdays, 2 weekend days, ~13 holidays/year)"))
    network.add(_root("Weather", WEATHERS, root_priors["weather"], "prior: elicited coastal-winter base rate"))
    network.add(_root("LocalEvent", EVENTS, root_priors["local_event"], "prior: elicited (weekly market, occasional conference)"))
    network.add(_root("QuotedWait", WAIT_LEVELS, root_priors["quoted_wait"], "prior: replaced by evidence from the A* schedule (H6)"))
    network.add(_foot_traffic_node(priors))
    network.add(_queue_node(priors))
    network.add(_abandon_node(priors))

    stockout_cpt = _stockout_cpt(priors)

    for item_id, profile in sorted(profiles.items()):
        # ---- the hand-off: structure derived from knowledge-base tags ------
        derived_parents = [p for p in profile.bn_parents if p in ROOT_STATES]
        parents = ("FootTraffic",) + tuple(sorted(derived_parents))

        name = demand_node(item_id)
        if name in estimates:
            cpt, source = estimates[name]
            cpt = np.asarray(cpt, dtype=float)
        else:
            cpt = _demand_cpt(profile, parents, priors)
            source = (
                "prior: ordered logit; parents derived from KB tags "
                f"{profile.bn_parents or '()'}"
            )
        network.add(Node(name, DEMAND_LEVELS, parents, cpt, source))

        network.add(
            _root(
                cover_node(item_id),
                COVER_LEVELS,
                root_priors["cover"],
                "prior: replaced by evidence from the live case count",
            )
        )
        network.add(
            Node(
                stockout_node(item_id),
                BOOLEAN,
                (demand_node(item_id), cover_node(item_id)),
                stockout_cpt.copy(),
                "prior: config/priors.yaml:stockout (elicited)",
            )
        )

    network.validate()
    return network
