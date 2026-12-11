"""A forward-chaining production-rule engine with stratified negation.

Scope and honesty
-----------------
This is a deliberately small Datalog-with-negation engine, not a general
theorem prover. It is written from scratch because the assignment forbids
delegating a component's core reasoning to a library, and because the
provenance tracking below is the feature the front desk actually needs: when
the system says "not safe for a nut allergy", staff must be able to see
*which chain of facts* produced that, or they will not trust it.

Semantics
---------
* A rule body is a **conjunction** of triple patterns. ``?x`` is a variable.
* ``not:`` is a list of patterns, each **independently negated**:
  ``not: [[?i, unsafe_for, dairy], [?i, unsafe_for, egg]]`` means
  *neither* holds, not "not both".
* Negation is **stratified**: a rule at stratum *k* evaluates its negative
  patterns against the fact set as it stood at the *start* of stratum *k*, so
  negation never reads a predicate still being derived.
  :func:`validate_stratification` rejects a rule set that breaks this.
* Chaining runs to a fixpoint per stratum, strata in ascending order.

Complexity
----------
Each iteration joins every body pattern against the predicate index, so one
pass is O(sum over rules of prod over patterns of |matching triples|). Bounded
by the fact count, which for a counter-service menu is in the low thousands --
a fixpoint lands in milliseconds. A production deployment with 10^6 facts
would want semi-naive evaluation with delta relations; that is noted in
docs/ethics_and_limitations.md as a scaling limit rather than pretended away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence

from .ontology import Triple, TripleStore

Pattern = tuple[str, str, str]
Bindings = dict[str, str]

MAX_ITERATIONS = 100


def is_variable(term: str) -> bool:
    return term.startswith("?")


@dataclass(frozen=True)
class Rule:
    rule_id: str
    body: tuple[Pattern, ...]
    head: tuple[Pattern, ...]
    negative: tuple[Pattern, ...] = ()
    distinct: tuple[str, ...] = ()
    stratum: int = 0
    comment: str = ""

    @property
    def head_predicates(self) -> set[str]:
        return {p for (_s, p, _o) in self.head if not is_variable(p)}

    @property
    def negative_predicates(self) -> set[str]:
        return {p for (_s, p, _o) in self.negative if not is_variable(p)}


def parse_rules(raw_rules: Sequence[Mapping]) -> tuple[Rule, ...]:
    """Turn the YAML ``rules:`` block into :class:`Rule` objects."""
    parsed: list[Rule] = []
    for raw in raw_rules:
        if "id" not in raw:
            raise ValueError(f"rule without an id: {raw}")
        body = tuple(tuple(p) for p in raw.get("if", ()))
        head = tuple(tuple(p) for p in raw.get("then", ()))
        if not body or not head:
            raise ValueError(f"rule {raw['id']}: needs both 'if' and 'then'")
        for pattern in body + head + tuple(tuple(p) for p in raw.get("not", ())):
            if len(pattern) != 3:
                raise ValueError(
                    f"rule {raw['id']}: pattern {pattern} is not a triple"
                )
        parsed.append(
            Rule(
                rule_id=raw["id"],
                body=body,
                head=head,
                negative=tuple(tuple(p) for p in raw.get("not", ())),
                distinct=tuple(raw.get("distinct", ())),
                stratum=int(raw.get("stratum", 0)),
                comment=str(raw.get("comment", "")).strip(),
            )
        )
    return tuple(parsed)


def validate_stratification(rules: Sequence[Rule]) -> list[str]:
    """Return a list of stratification violations (empty means well-stratified).

    A rule may only negate a predicate whose derivation is *complete*, i.e.
    every rule deriving that predicate sits in a strictly earlier stratum.
    """
    derived_at: dict[str, set[int]] = {}
    for rule in rules:
        for predicate in rule.head_predicates:
            derived_at.setdefault(predicate, set()).add(rule.stratum)

    problems: list[str] = []
    for rule in rules:
        for predicate in rule.negative_predicates:
            for stratum in derived_at.get(predicate, set()):
                if stratum >= rule.stratum:
                    problems.append(
                        f"rule {rule.rule_id} (stratum {rule.stratum}) negates "
                        f"'{predicate}', which is still derived at stratum {stratum}"
                    )
    return problems


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------

def _match(
    store: TripleStore, pattern: Pattern, bindings: Bindings
) -> Iterator[Bindings]:
    """Yield every extension of ``bindings`` that satisfies ``pattern``."""
    subject, predicate, obj = pattern

    if not is_variable(predicate):
        candidates: Iterable[Triple] = store.by_predicate(predicate)
    elif not is_variable(subject) and subject in bindings:
        candidates = store.by_subject(bindings[subject])
    elif not is_variable(subject):
        candidates = store.by_subject(subject)
    else:
        candidates = iter(store)

    for triple in candidates:
        extended = dict(bindings)
        for term, value in zip(pattern, triple):
            if is_variable(term):
                bound = extended.get(term)
                if bound is not None and bound != value:
                    break
                extended[term] = value
            elif term != value:
                break
        else:
            yield extended


def _solve(
    store: TripleStore, patterns: Sequence[Pattern], bindings: Bindings | None = None
) -> Iterator[Bindings]:
    """Yield every solution of a conjunction of patterns."""
    frontier: list[Bindings] = [dict(bindings or {})]
    for pattern in patterns:
        nxt: list[Bindings] = []
        for partial in frontier:
            nxt.extend(_match(store, pattern, partial))
        frontier = nxt
        if not frontier:
            return
    yield from frontier


def _ground(pattern: Pattern, bindings: Bindings) -> Triple:
    return tuple(bindings.get(t, t) if is_variable(t) else t for t in pattern)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

@dataclass
class Derivation:
    """Provenance for one derived triple: the rule and the facts it used."""

    rule_id: str
    support: tuple[Triple, ...]


@dataclass
class ChainReport:
    """Diagnostics from one forward-chaining run (shown in Part 1)."""

    iterations: int
    derived: int
    base_facts: int
    fired: dict[str, int] = field(default_factory=dict)

    @property
    def total_facts(self) -> int:
        return self.base_facts + self.derived


class RuleEngine:
    """Forward-chains a rule set over a triple store, to a fixpoint per stratum."""

    def __init__(self, rules: Sequence[Rule], *, strict: bool = True) -> None:
        self.rules = tuple(rules)
        problems = validate_stratification(self.rules)
        if problems and strict:
            raise ValueError(
                "rule set is not stratified:\n  " + "\n  ".join(problems)
            )
        self.stratification_problems = problems
        self.provenance: dict[Triple, Derivation] = {}

    @property
    def strata(self) -> list[int]:
        return sorted({r.stratum for r in self.rules})

    def run(self, store: TripleStore) -> ChainReport:
        """Saturate ``store`` in place. Returns diagnostics."""
        base_facts = len(store)
        fired: dict[str, int] = {r.rule_id: 0 for r in self.rules}
        iterations = 0

        for stratum in self.strata:
            stratum_rules = [r for r in self.rules if r.stratum == stratum]
            # Snapshot for stratified negation: negative patterns are evaluated
            # against the facts available when the stratum began.
            negation_view = TripleStore(store.snapshot())

            changed = True
            while changed:
                changed = False
                iterations += 1
                if iterations > MAX_ITERATIONS:
                    raise RuntimeError(
                        "forward chaining failed to reach a fixpoint within "
                        f"{MAX_ITERATIONS} iterations -- check for a rule whose "
                        "head re-triggers its own body"
                    )
                for rule in stratum_rules:
                    for bindings in _solve(store, rule.body):
                        if not self._distinct_ok(rule, bindings):
                            continue
                        if self._negation_blocks(rule, negation_view, bindings):
                            continue
                        support = tuple(_ground(p, bindings) for p in rule.body)
                        for head_pattern in rule.head:
                            fact = _ground(head_pattern, bindings)
                            if any(is_variable(t) for t in fact):
                                raise ValueError(
                                    f"rule {rule.rule_id}: unbound variable in head "
                                    f"{head_pattern}"
                                )
                            if store.add(*fact):
                                changed = True
                                fired[rule.rule_id] += 1
                                self.provenance.setdefault(
                                    fact, Derivation(rule.rule_id, support)
                                )

        return ChainReport(
            iterations=iterations,
            derived=len(store) - base_facts,
            base_facts=base_facts,
            fired=fired,
        )

    @staticmethod
    def _distinct_ok(rule: Rule, bindings: Bindings) -> bool:
        if not rule.distinct:
            return True
        values = [bindings.get(v) for v in rule.distinct]
        return len(set(values)) == len(values)

    @staticmethod
    def _negation_blocks(
        rule: Rule, view: TripleStore, bindings: Bindings
    ) -> bool:
        """True if any independently-negated pattern is satisfied."""
        for pattern in rule.negative:
            if next(_solve(view, (pattern,), bindings), None) is not None:
                return True
        return False

    # -- explainability ----------------------------------------------------
    def explain(self, fact: Triple, *, depth: int = 0, _seen: set | None = None) -> list[str]:
        """Render the derivation tree for ``fact`` as indented lines.

        This is what the UI shows behind an allergen verdict. A verdict a human
        cannot audit is a verdict a human cannot safely override.
        """
        seen = _seen if _seen is not None else set()
        indent = "  " * depth
        rendered = f"{indent}{fact[0]} --{fact[1]}--> {fact[2]}"
        if fact in seen:
            return [rendered + "  (already shown)"]
        seen.add(fact)

        derivation = self.provenance.get(fact)
        if derivation is None:
            return [rendered + "   [asserted fact]"]

        lines = [rendered + f"   [by {derivation.rule_id}]"]
        for support in derivation.support:
            lines.extend(self.explain(support, depth=depth + 1, _seen=seen))
        return lines
