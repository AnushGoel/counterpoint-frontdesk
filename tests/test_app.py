"""Tests for the Streamlit interface.

Why these exist
---------------
The package had 108 tests and the interface had none. That gap let a real
defect ship: the demo presets held hardcoded cafe item ids, so every preset
button silently produced an empty queue on the deli domain. The reasoning was
correct, every package test passed, and the portability demo was a dead end.

``test_every_preset_loads_orders_on_every_domain`` is the regression test for
exactly that, and the rest cover the interface behaviours that carry a claim:
that no unsafe recommendation can be surfaced, that the degradation banner
appears when the search is skipped, and that the audit trail does not inflate
itself on idle reruns.

These are slower than the package tests because each interaction re-executes
the whole script. ``-m "not slow"`` skips the heaviest.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
TIMEOUT = 300

DOMAINS = ["Cafe / bakery", "Deli (portability proof)"]
PRESETS = [
    "Morning rush",
    "Quiet Tuesday",
    "Overload",
    "Saturday market",
]


def launch(domain: str | None = None) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception, [str(e) for e in app.exception]
    if domain and domain != DOMAINS[0]:
        app.sidebar.selectbox[0].select(domain).run()
        assert not app.exception, [str(e) for e in app.exception]
    return app


def press_preset(app: AppTest, label: str) -> AppTest:
    index = next(
        i for i, b in enumerate(app.sidebar.button) if label in b.label
    )
    app.sidebar.button[index].click().run()
    assert not app.exception, [str(e) for e in app.exception]
    return app


# -- boot -------------------------------------------------------------------

def test_app_starts_without_a_queue() -> None:
    """An empty queue must guide, not crash."""
    app = launch()
    assert app.tabs == []
    assert any("demo scenario" in m.value for m in app.info)


def test_domain_switch_does_not_break_the_app() -> None:
    app = launch(DOMAINS[1])
    assert not app.exception


# -- the regression test ----------------------------------------------------

@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_loads_orders_on_every_domain(domain: str, preset: str) -> None:
    """Every preset must produce a usable queue on every domain.

    Presets resolve items by CATEGORY against the loaded menu. Hardcoded item
    ids are what broke this, so a preset that comes back empty is a failure
    even though nothing raised.
    """
    app = press_preset(launch(domain), preset)
    orders = app.session_state["orders"]
    assert orders, f"{preset} on {domain} produced an empty queue"
    for order in orders:
        assert order["items"], "an order was created with no items"
    assert len(app.tabs) == 6


@pytest.mark.parametrize("domain", DOMAINS)
def test_overload_preset_contends_for_one_station(domain: str) -> None:
    """The overload preset must pile work onto a single-slot station."""
    app = press_preset(launch(domain), "Overload")
    assert app.session_state["staff"] == 1
    assert len(app.session_state["orders"]) >= 4


# -- safety -----------------------------------------------------------------

@pytest.mark.parametrize(
    "allergen", ["nut", "dairy", "gluten", "sesame", "soy", "egg"]
)
def test_interface_never_shows_an_unsafe_item(allergen: str) -> None:
    """The safety invariant, asserted at the surface the customer sees.

    The package tests prove the recommender never returns an UNSAFE verdict.
    This proves the interface cannot put one on screen.
    """
    app = press_preset(launch(), "Morning rush")
    app.multiselect[0].set_value([allergen]).run()
    assert not app.exception, [str(e) for e in app.exception]

    for entry in app.session_state["audit"]:
        if entry["restriction"] == allergen:
            assert entry["verdict"] != "unsafe"

    body = " ".join(m.value for m in app.markdown)
    assert "UNSAFE" not in body.upper().replace("CANNOT CONFIRM", "")


# -- the case view ----------------------------------------------------------

def test_sold_decrements_and_refill_restores() -> None:
    app = press_preset(launch(), "Morning rush")
    before = dict(app.session_state["stock"])

    sold = [b for b in app.button if b.label == "Sold"]
    assert sold, "no Sold buttons rendered"
    sold[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]

    # Copy: session_state holds the live dict, so a reference would track the
    # very mutation the next assertion is trying to detect.
    after = dict(app.session_state["stock"])
    changed = [k for k in before if before[k] != after[k]]
    assert len(changed) == 1
    item = changed[0]
    assert after[item] == before[item] - 1

    refill = [b for b in app.button if b.label == "Refill"]
    refill[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert app.session_state["stock"][item] > after[item]


# -- the order builder ------------------------------------------------------

def test_orders_can_hold_several_items() -> None:
    """Multi-item orders are the case the scheduler's objective exists for."""
    app = launch()
    app.sidebar.multiselect[0].set_value(["latte", "croissant"]).run()
    add = next(b for b in app.sidebar.button if b.label == "Add order to queue")
    add.click().run()
    assert not app.exception, [str(e) for e in app.exception]

    orders = app.session_state["orders"]
    assert len(orders) == 1
    assert len(orders[0]["items"]) == 2
    assert app.session_state["draft"] == [], "the draft should clear after adding"


def test_an_order_can_be_removed() -> None:
    app = press_preset(launch(), "Morning rush")
    before = len(app.session_state["orders"])
    next(b for b in app.sidebar.button if b.label == "x").click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.session_state["orders"]) == before - 1


# -- the audit trail --------------------------------------------------------

def test_audit_trail_does_not_inflate_on_idle_reruns() -> None:
    """Streamlit reruns constantly; the log must record decisions, not redraws."""
    app = press_preset(launch(), "Morning rush")
    settled = len(app.session_state["audit"])
    assert settled > 0

    for _ in range(3):
        app.run()
    assert len(app.session_state["audit"]) == settled

    app.multiselect[0].set_value(["nut"]).run()
    assert len(app.session_state["audit"]) > settled, (
        "a changed restriction is a new decision and must be logged"
    )


# -- degradation ------------------------------------------------------------

@pytest.mark.slow
def test_deep_queue_warns_that_sequencing_was_skipped() -> None:
    """Past the node budget the pipeline degrades to FIFO. It must say so."""
    app = launch()
    app.session_state["orders"] = [
        {"id": f"o{i}", "items": ("latte", "croissant"), "released_at": 0}
        for i in range(1, 8)
    ]
    app.run()
    assert not app.exception, [str(e) for e in app.exception]
    assert any("too deep" in w.value for w in app.warning), (
        "a silent fallback to FIFO is exactly what the code comments forbid"
    )


# -- shareable links --------------------------------------------------------

def test_demo_query_parameter_loads_a_scenario() -> None:
    app = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    app.query_params["demo"] = "rush"
    app.run()
    assert not app.exception, [str(e) for e in app.exception]
    assert app.session_state["orders"], "?demo=rush should load a queue"
    assert app.session_state["preset_name"] == "Morning rush, 08:35"
