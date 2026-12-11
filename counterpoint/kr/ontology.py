"""The knowledge base: a triple store plus a loader for domain YAML files.

Why a triple store rather than a pile of dictionaries
-----------------------------------------------------
The AAI6600 brief asks for "a structured knowledge base ... that supports
queries or inference". A dictionary keyed by item id supports *lookup*, not
inference: it can answer "what does the almond croissant contain?" but not
"what is unsafe for a nut allergy?" without a bespoke Python function per
question.

Representing everything as ``(subject, predicate, object)`` triples means one
generic join operator answers every question, and new questions need new
*rules* (data) rather than new code. That is the whole point of the component.

The store is indexed three ways (by predicate, by subject, and by the
subject-predicate pair) because the rule engine's inner loop is a join and an
unindexed scan makes forward chaining quadratic in the fact count.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import yaml

Triple = tuple[str, str, str]

# Shelf-life banding. Kept here (not in YAML) because it is a *representation*
# choice -- how to discretise a continuous attribute so rules can reason over
# it -- rather than a domain fact. Rule R07 consumes the band, never the hours.
SHELF_LIFE_BANDS: tuple[tuple[int, str], ...] = (
    (12, "short"),
    (36, "medium"),
    (10 ** 6, "long"),
)


def band_shelf_life(hours: int) -> str:
    for threshold, label in SHELF_LIFE_BANDS:
        if hours <= threshold:
            return label
    return "long"


class TripleStore:
    """An in-memory set of ground triples with three indices."""

    __slots__ = ("_triples", "_by_pred", "_by_subj", "_by_sp")

    def __init__(self, triples: Iterable[Triple] = ()) -> None:
        self._triples: set[Triple] = set()
        self._by_pred: dict[str, set[Triple]] = defaultdict(set)
        self._by_subj: dict[str, set[Triple]] = defaultdict(set)
        self._by_sp: dict[tuple[str, str], set[str]] = defaultdict(set)
        for t in triples:
            self.add(*t)

    # -- mutation -----------------------------------------------------------
    def add(self, subject: str, predicate: str, obj: str) -> bool:
        """Assert a triple. Returns True if it was new (drives fixpoint tests)."""
        triple = (str(subject), str(predicate), str(obj))
        if triple in self._triples:
            return False
        self._triples.add(triple)
        self._by_pred[triple[1]].add(triple)
        self._by_subj[triple[0]].add(triple)
        self._by_sp[(triple[0], triple[1])].add(triple[2])
        return True

    def extend(self, triples: Iterable[Triple]) -> int:
        return sum(1 for t in triples if self.add(*t))

    # -- querying -----------------------------------------------------------
    def __contains__(self, triple: object) -> bool:
        return triple in self._triples

    def __len__(self) -> int:
        return len(self._triples)

    def __iter__(self) -> Iterator[Triple]:
        return iter(sorted(self._triples))

    def by_predicate(self, predicate: str) -> set[Triple]:
        return self._by_pred.get(predicate, set())

    def by_subject(self, subject: str) -> set[Triple]:
        return self._by_subj.get(subject, set())

    def objects(self, subject: str, predicate: str) -> set[str]:
        """All ``o`` such that ``(subject, predicate, o)`` holds."""
        return set(self._by_sp.get((subject, predicate), set()))

    def subjects(self, predicate: str, obj: str) -> set[str]:
        return {s for (s, _p, o) in self.by_predicate(predicate) if o == obj}

    def holds(self, subject: str, predicate: str, obj: str) -> bool:
        return (subject, predicate, obj) in self._triples

    def snapshot(self) -> frozenset[Triple]:
        return frozenset(self._triples)

    def predicates(self) -> set[str]:
        return set(self._by_pred)

    def describe(self) -> dict[str, int]:
        """Fact counts per predicate -- used in the report's KB-scale table."""
        return {p: len(ts) for p, ts in sorted(self._by_pred.items())}


# ---------------------------------------------------------------------------
# Domain specification (the parsed YAML, before inference)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StationSpec:
    station_id: str
    name: str
    parallel: int
    changeover_seconds: int


@dataclass(frozen=True)
class ItemSpec:
    item_id: str
    name: str
    category: str
    price: float
    ingredients: tuple[str, ...]
    station: str
    service_seconds: int
    shelf_life_hours: int
    par_level: int
    demand_tags: tuple[str, ...]


@dataclass(frozen=True)
class DomainSpec:
    """A parsed domain YAML file. Pure data -- no inference has run yet."""

    domain: str
    display_name: str
    meta: dict
    allergens: tuple[dict, ...]
    items: tuple[ItemSpec, ...]
    stations: tuple[StationSpec, ...]
    ingredients: tuple[dict, ...]
    taxonomy: dict[str, str]
    ingredient_allergens: dict[str, list[str]]
    allergen_free: tuple[str, ...]
    substitutable_for: dict[str, list[str]]
    pairs_with: dict[str, list[str]]
    rules: tuple[dict, ...]
    source_path: Path

    @property
    def item_ids(self) -> tuple[str, ...]:
        return tuple(i.item_id for i in self.items)

    def item(self, item_id: str) -> ItemSpec:
        for i in self.items:
            if i.item_id == item_id:
                return i
        raise KeyError(item_id)

    def station(self, station_id: str) -> StationSpec:
        for s in self.stations:
            if s.station_id == station_id:
                return s
        raise KeyError(station_id)

    @property
    def allergen_ids(self) -> tuple[str, ...]:
        return tuple(a["id"] for a in self.allergens)


def load_domain(path: str | Path) -> DomainSpec:
    """Parse a domain YAML file into a :class:`DomainSpec`.

    Supports ``rules_file:`` so several domains can share one rule set -- the
    mechanism that lets ``deli.yaml`` reuse the cafe's rules verbatim and so
    demonstrate that the rules are domain-general.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    rules = raw.get("rules")
    if rules is None and "rules_file" in raw:
        rules_path = path.parent / raw["rules_file"]
        with rules_path.open("r", encoding="utf-8") as fh:
            rules = yaml.safe_load(fh).get("rules", [])
    if not rules:
        raise ValueError(f"{path}: domain defines no rules and no rules_file")

    items = tuple(
        ItemSpec(
            item_id=d["id"],
            name=d["name"],
            category=d["category"],
            price=float(d["price"]),
            ingredients=tuple(d.get("ingredients", ())),
            station=d["station"],
            service_seconds=int(d["service_seconds"]),
            shelf_life_hours=int(d.get("shelf_life_hours", 0)),
            par_level=int(d.get("par_level", 0)),
            demand_tags=tuple(d.get("demand_tags", ())),
        )
        for d in raw["items"]
    )
    stations = tuple(
        StationSpec(
            station_id=d["id"],
            name=d["name"],
            parallel=int(d.get("parallel", 1)),
            changeover_seconds=int(d.get("changeover_seconds", 0)),
        )
        for d in raw["stations"]
    )

    known_stations = {s.station_id for s in stations}
    for item in items:
        if item.station not in known_stations:
            raise ValueError(
                f"{path}: item '{item.item_id}' needs station '{item.station}', "
                f"which the domain does not define"
            )

    return DomainSpec(
        domain=raw["domain"],
        display_name=raw.get("display_name", raw["domain"]),
        meta=raw.get("meta", {}),
        allergens=tuple(raw.get("allergens", ())),
        items=items,
        stations=stations,
        ingredients=tuple(raw.get("ingredients", ())),
        taxonomy=dict(raw.get("taxonomy", {})),
        ingredient_allergens={
            k: list(v) for k, v in raw.get("ingredient_allergens", {}).items()
        },
        allergen_free=tuple(raw.get("allergen_free", ())),
        substitutable_for={
            k: list(v) for k, v in raw.get("substitutable_for", {}).items()
        },
        pairs_with={k: list(v) for k, v in raw.get("pairs_with", {}).items()},
        rules=tuple(rules),
        source_path=path,
    )


def base_triples(spec: DomainSpec) -> TripleStore:
    """Assert the *extensional* knowledge base -- facts, before any inference.

    Everything derivable (allergens on items, substitute relations, BN parent
    edges) is deliberately left out: those are the rule engine's job, and
    asserting them here would hollow out the component.
    """
    store = TripleStore()

    for station in spec.stations:
        store.add(station.station_id, "is_a", "station")
        store.add(station.station_id, "has_parallelism", str(station.parallel))

    for allergen in spec.allergens:
        store.add(allergen["id"], "is_a", "allergen")
        if allergen.get("fail_closed", True):
            store.add(allergen["id"], "has_tag", "fail_closed")

    for ing in spec.ingredients:
        store.add(ing["id"], "is_a", "ingredient")

    for child, parent in spec.taxonomy.items():
        store.add(child, "is_a", parent)

    for subject, allergens in spec.ingredient_allergens.items():
        for allergen in allergens:
            store.add(subject, "has_allergen", allergen)

    # Affirmative clearance, on its own predicate.
    #
    # It would read more naturally as `(ingredient, has_tag, allergen_free)`,
    # but `has_tag` is also *derived* (rules R05/R07/R08/R09), and rule R13
    # needs to negate clearance. Negating a predicate that is still being
    # derived in the same stratum is exactly what stratification forbids, and
    # `validate_stratification` is predicate-granular, so overloading `has_tag`
    # makes the rule set unstratifiable. A distinct concept gets a distinct
    # predicate -- which is better modelling anyway.
    for ingredient in spec.allergen_free:
        store.add(ingredient, "allergen_cleared", "true")

    for ingredient, alternatives in spec.substitutable_for.items():
        for alt in alternatives:
            store.add(ingredient, "substitutable_by", alt)

    for item in spec.items:
        store.add(item.item_id, "is_a", "menu_item")
        store.add(item.item_id, "in_category", item.category)
        store.add(item.item_id, "served_at", item.station)
        store.add(item.item_id, "shelf_life_band", band_shelf_life(item.shelf_life_hours))
        for ingredient in item.ingredients:
            store.add(item.item_id, "contains", ingredient)
        for tag in item.demand_tags:
            store.add(item.item_id, "has_tag", tag)
        # A display item is one held as finished stock in the case. Made-to-
        # order drinks have par_level 0 and a nominal shelf life of 0 hours,
        # which would otherwise band as "short" and make them look perishable
        # and therefore restockable -- you cannot restock a case with a latte.
        if item.par_level > 0:
            store.add(item.item_id, "has_tag", "display_item")

    for item_id, partners in spec.pairs_with.items():
        for partner in partners:
            store.add(item_id, "pairs_with", partner)

    return store
