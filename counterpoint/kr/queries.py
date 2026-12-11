"""The knowledge base's public API -- the only surface other components touch.

Everything here is a *query against derived facts*. No component reaches past
this class into the triple store, which is what keeps the representation
swappable: ``domains/deli.yaml`` changes every answer below and no caller
notices.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..contracts import ItemProfile, SafetyVerdict
from .ontology import DomainSpec, TripleStore, base_triples, load_domain
from .rules import ChainReport, RuleEngine, parse_rules

__all__ = ["KnowledgeBase", "SafetyAnswer"]


@dataclass(frozen=True)
class SafetyAnswer:
    """A three-valued allergen verdict with its justification.

    Two-valued safety ("safe" / "unsafe") is the design error that gets people
    hurt, because it forces the unknown case into one of the two buckets and
    the convenient bucket is "safe". The fourth value, UNKNOWN, routes the
    question to a human.
    """

    item_id: str
    verdict: SafetyVerdict
    reason: str
    offending_allergens: tuple[str, ...] = ()
    substitutions: tuple[tuple[str, str], ...] = ()

    @property
    def servable(self) -> bool:
        """Only a proof of safety permits serving. UNKNOWN never does."""
        return self.verdict in (
            SafetyVerdict.SAFE,
            SafetyVerdict.SAFE_WITH_SUBSTITUTION,
        )


class KnowledgeBase:
    """Loaded domain + saturated triple store + query methods."""

    def __init__(
        self,
        spec: DomainSpec,
        store: TripleStore,
        engine: RuleEngine,
        report: ChainReport,
    ) -> None:
        self.spec = spec
        self.store = store
        self.engine = engine
        self.report = report

    # -- construction -------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "KnowledgeBase":
        spec = load_domain(path)
        store = base_triples(spec)
        engine = RuleEngine(parse_rules(spec.rules))
        report = engine.run(store)
        return cls(spec, store, engine, report)

    # -- introspection ------------------------------------------------------
    @property
    def domain(self) -> str:
        return self.spec.domain

    @property
    def item_ids(self) -> tuple[str, ...]:
        return self.spec.item_ids

    def scale(self) -> dict[str, int]:
        """KB size, for the report's "minimum expectations" table."""
        return {
            "entities": len(
                {s for (s, _p, _o) in self.store} | {o for (_s, _p, o) in self.store}
            ),
            "triples_total": len(self.store),
            "triples_asserted": self.report.base_facts,
            "triples_derived": self.report.derived,
            "rules": len(self.engine.rules),
            "predicates": len(self.store.predicates()),
            "items": len(self.spec.items),
            "fixpoint_iterations": self.report.iterations,
        }

    # -- safety (the component's highest-stakes query) ----------------------
    def safety(
        self, item_id: str, exclude_allergens: tuple[str, ...] | list[str] = ()
    ) -> SafetyAnswer:
        """Three-valued allergen verdict for one item against one restriction set."""
        excluded = tuple(exclude_allergens)
        if not excluded:
            if self.store.holds(item_id, "has_tag", "unverified_ingredients"):
                return SafetyAnswer(
                    item_id,
                    SafetyVerdict.SAFE,
                    "No restriction requested.",
                )
            return SafetyAnswer(item_id, SafetyVerdict.SAFE, "No restriction requested.")

        blocking: list[str] = []
        swaps: list[tuple[str, str]] = []
        conditional: list[str] = []

        for allergen in excluded:
            if not self.store.holds(item_id, "unsafe_for", allergen):
                continue
            if self.store.holds(item_id, "conditionally_safe_for", allergen):
                conditional.append(allergen)
                swaps.extend(self._substitutions_for(item_id, allergen))
            else:
                blocking.append(allergen)

        if blocking:
            labels = ", ".join(self._label(a) for a in blocking)
            return SafetyAnswer(
                item_id,
                SafetyVerdict.UNSAFE,
                f"Contains {labels}.",
                offending_allergens=tuple(blocking),
            )

        # Fail-closed gate. An item with an uncharacterised ingredient cannot be
        # *proved* free of the excluded allergens, so it is never reported safe.
        if self.store.holds(item_id, "has_tag", "unverified_ingredients"):
            unknown = self._uncharacterised_ingredients(item_id)
            return SafetyAnswer(
                item_id,
                SafetyVerdict.UNKNOWN,
                "Cannot confirm -- no allergen record for: "
                + ", ".join(sorted(unknown))
                + ". Ask a staff member.",
            )

        if conditional:
            labels = ", ".join(self._label(a) for a in conditional)
            swap_text = "; ".join(f"{src} -> {dst}" for src, dst in sorted(set(swaps)))
            return SafetyAnswer(
                item_id,
                SafetyVerdict.SAFE_WITH_SUBSTITUTION,
                f"Contains {labels}, but every source can be swapped ({swap_text}).",
                offending_allergens=tuple(conditional),
                substitutions=tuple(sorted(set(swaps))),
            )

        return SafetyAnswer(
            item_id,
            SafetyVerdict.SAFE,
            "No excluded allergen present in any ingredient.",
        )

    def safe_items(
        self, exclude_allergens: tuple[str, ...] | list[str] = (), *, category: str | None = None
    ) -> list[SafetyAnswer]:
        """Every item that can be *proved* servable under the restriction."""
        answers = []
        for item_id in self.item_ids:
            if category and not self.store.holds(item_id, "in_category", category):
                continue
            answer = self.safety(item_id, exclude_allergens)
            if answer.servable:
                answers.append(answer)
        return answers

    def explain_safety(self, item_id: str, allergen: str) -> list[str]:
        """Derivation tree behind an UNSAFE verdict, for the UI's "why?" link."""
        return self.engine.explain((item_id, "unsafe_for", allergen))

    def _substitutions_for(self, item_id: str, allergen: str) -> list[tuple[str, str]]:
        swaps: list[tuple[str, str]] = []
        for ingredient in self.store.objects(item_id, "contains"):
            if allergen not in self.store.objects(ingredient, "has_allergen"):
                continue
            for alternative in self.store.objects(ingredient, "substitutable_by"):
                swaps.append((ingredient, alternative))
        return swaps

    def _uncharacterised_ingredients(self, item_id: str) -> set[str]:
        unknown = set()
        for ingredient in self.store.objects(item_id, "contains"):
            has_allergen = bool(self.store.objects(ingredient, "has_allergen"))
            cleared = self.store.holds(ingredient, "allergen_cleared", "true")
            if not has_allergen and not cleared:
                unknown.add(ingredient)
        return unknown

    def _label(self, allergen_id: str) -> str:
        for allergen in self.spec.allergens:
            if allergen["id"] == allergen_id:
                return str(allergen.get("label", allergen_id)).lower()
        return allergen_id

    # -- relations ----------------------------------------------------------
    def substitutes(self, item_id: str) -> tuple[str, ...]:
        """Items derived (rule R06) as standing in for this one."""
        return tuple(sorted(self.store.objects(item_id, "substitutes_for")))

    def pairs(self, item_id: str) -> tuple[str, ...]:
        return tuple(sorted(self.store.objects(item_id, "pairs_with")))

    def tags(self, item_id: str) -> tuple[str, ...]:
        return tuple(sorted(self.store.objects(item_id, "has_tag")))

    def restockable(self) -> tuple[str, ...]:
        return tuple(sorted(self.store.subjects("has_tag", "restockable")))

    # -- HAND-OFF 1 ---------------------------------------------------------
    def profiles(self) -> dict[str, ItemProfile]:
        """**HAND-OFF 1 (KR -> Bayesian network).**

        ``bn_parents`` comes from rules R10-R12 firing on ``demand_tags``, so
        the network's structure is *derived from the knowledge base* rather
        than hand-drawn. Retag an item in YAML and its parent set changes.
        """
        profiles: dict[str, ItemProfile] = {}
        for spec_item in self.spec.items:
            item_id = spec_item.item_id
            profiles[item_id] = ItemProfile(
                item_id=item_id,
                name=spec_item.name,
                category=spec_item.category,
                price=spec_item.price,
                station=spec_item.station,
                service_seconds=spec_item.service_seconds,
                shelf_life_hours=spec_item.shelf_life_hours,
                par_level=spec_item.par_level,
                bn_parents=tuple(sorted(self.store.objects(item_id, "bn_parent"))),
                tags=self.tags(item_id),
                substitutes=self.substitutes(item_id),
                unsafe_for=tuple(sorted(self.store.objects(item_id, "unsafe_for"))),
                conditionally_safe_for=tuple(
                    sorted(self.store.objects(item_id, "conditionally_safe_for"))
                ),
            )
        return profiles
