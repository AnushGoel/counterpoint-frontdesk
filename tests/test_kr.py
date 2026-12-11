"""Knowledge representation tests.

The allergen tests are the ones that matter. Everything else in this system
degrades gracefully when it is wrong -- a bad schedule means a slow morning.
A bad allergen verdict means an ambulance.
"""

from __future__ import annotations

import pytest

from counterpoint.contracts import SafetyVerdict
from counterpoint.kr import KnowledgeBase, RuleEngine, parse_rules, validate_stratification
from counterpoint.kr.ontology import TripleStore


# -- assignment minimums ----------------------------------------------------

def test_kb_meets_assignment_minimums(kb: KnowledgeBase) -> None:
    scale = kb.scale()
    assert scale["entities"] >= 30, "brief requires >= 30 facts/entities"
    assert scale["rules"] >= 10, "brief requires >= 10 rules or typed relations"
    assert scale["triples_derived"] > 0, "a KB that derives nothing is a lookup table"


def test_forward_chaining_reaches_a_fixpoint(kb: KnowledgeBase) -> None:
    assert kb.report.iterations < 100
    # Re-running must add nothing: saturation is idempotent.
    before = len(kb.store)
    kb.engine.run(kb.store)
    assert len(kb.store) == before


# -- multi-hop inference ----------------------------------------------------

def test_allergen_inherits_through_taxonomy(kb: KnowledgeBase) -> None:
    """almond_croissant -> almond_flour -> nut_derivative -> nut (two hops)."""
    assert kb.store.holds("almond_croissant", "unsafe_for", "nut")
    chain = kb.explain_safety("almond_croissant", "nut")
    assert any("R01" in line for line in chain), "taxonomic inheritance must appear"
    assert any("R02" in line for line in chain), "ingredient propagation must appear"


def test_sourdough_starter_carries_gluten(kb: KnowledgeBase) -> None:
    """A derived fact that is easy to miss by hand: starter is flour and water."""
    assert kb.store.holds("sourdough_loaf", "unsafe_for", "gluten")


# -- the three-valued verdict ----------------------------------------------

def test_unsafe_item_is_refused(kb: KnowledgeBase) -> None:
    answer = kb.safety("almond_croissant", ("nut",))
    assert answer.verdict is SafetyVerdict.UNSAFE
    assert not answer.servable


def test_conditional_safety_is_universal_not_existential(kb: KnowledgeBase) -> None:
    """The bug this test exists to prevent.

    A latte's only dairy source is milk, which has a substitute, so it is safe
    with a swap. A croissant contains butter *and* milk; butter has no
    substitute, so the croissant is simply unsafe. An existential rule ("some
    source can be swapped") would call both of them safe-with-substitution and
    hand a dairy-allergic customer a butter croissant.
    """
    latte = kb.safety("latte", ("dairy",))
    assert latte.verdict is SafetyVerdict.SAFE_WITH_SUBSTITUTION
    assert latte.substitutions

    croissant = kb.safety("croissant", ("dairy",))
    assert croissant.verdict is SafetyVerdict.UNSAFE


def test_safe_item_is_proved_safe(kb: KnowledgeBase) -> None:
    assert kb.safety("drip_coffee", ("dairy", "nut", "gluten")).verdict is SafetyVerdict.SAFE


def test_unknown_ingredient_fails_closed(cafe_path) -> None:
    """An uncharacterised ingredient must produce UNKNOWN, never SAFE."""
    kb = KnowledgeBase.from_yaml(cafe_path)
    # Inject an item with an ingredient that is neither cleared nor characterised.
    kb.store.add("mystery_bun", "is_a", "menu_item")
    kb.store.add("mystery_bun", "contains", "unlisted_syrup")
    kb.engine.run(kb.store)

    answer = kb.safety("mystery_bun", ("nut",))
    assert answer.verdict is SafetyVerdict.UNKNOWN
    assert not answer.servable, "UNKNOWN must never be servable"
    assert "unlisted_syrup" in answer.reason


def test_safe_items_never_includes_an_unsafe_one(kb: KnowledgeBase) -> None:
    for allergen in ("nut", "dairy", "gluten", "sesame", "soy", "egg"):
        for answer in kb.safe_items((allergen,)):
            assert answer.verdict is not SafetyVerdict.UNSAFE
            assert not kb.store.holds(answer.item_id, "has_tag", "unverified_ingredients")


# -- rule engine ------------------------------------------------------------

def test_stratification_violation_is_rejected() -> None:
    bad = parse_rules(
        [
            {"id": "A", "stratum": 0, "if": [["?x", "p", "?y"]], "then": [["?x", "q", "?y"]]},
            {
                "id": "B",
                "stratum": 0,
                "if": [["?x", "p", "?y"]],
                "not": [["?x", "q", "?y"]],
                "then": [["?x", "r", "?y"]],
            },
        ]
    )
    assert validate_stratification(bad), "negating a same-stratum predicate must be flagged"
    with pytest.raises(ValueError, match="not stratified"):
        RuleEngine(bad)


def test_negation_is_per_pattern_not_conjunctive() -> None:
    """``not: [P, Q]`` must mean (not P) and (not Q), not not(P and Q)."""
    rules = parse_rules(
        [
            {
                "id": "clean",
                "stratum": 1,
                "if": [["?x", "is_a", "thing"]],
                "not": [["?x", "flag", "a"], ["?x", "flag", "b"]],
                "then": [["?x", "status", "clean"]],
            }
        ]
    )
    store = TripleStore()
    for name in ("none", "only_a", "both"):
        store.add(name, "is_a", "thing")
    store.add("only_a", "flag", "a")
    store.add("both", "flag", "a")
    store.add("both", "flag", "b")

    RuleEngine(rules).run(store)
    assert store.holds("none", "status", "clean")
    assert not store.holds("only_a", "status", "clean")
    assert not store.holds("both", "status", "clean")


def test_distinct_prevents_self_substitution(kb: KnowledgeBase) -> None:
    assert "croissant" not in kb.substitutes("croissant")


def test_unbound_head_variable_is_an_error() -> None:
    rules = parse_rules(
        [{"id": "bad", "if": [["?x", "p", "q"]], "then": [["?x", "r", "?unbound"]]}]
    )
    store = TripleStore([("a", "p", "q")])
    with pytest.raises(ValueError, match="unbound variable"):
        RuleEngine(rules).run(store)


# -- portability ------------------------------------------------------------

def test_second_domain_loads_and_infers(deli_kb: KnowledgeBase) -> None:
    """The portability claim: same rules, different facts, no code change."""
    assert deli_kb.domain == "deli"
    assert deli_kb.scale()["triples_derived"] > 0
    assert deli_kb.safety("veg_ciabatta", ("nut",)).verdict is SafetyVerdict.UNSAFE  # pesto
    assert deli_kb.safety("hummus_wrap", ("sesame",)).verdict is SafetyVerdict.UNSAFE
