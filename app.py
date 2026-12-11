"""Counterpoint -- the front-desk terminal.

The brief's "one interface" requirement: a counter staff member drives the
whole pipeline from this page. Sidebar controls stand in for the sensors a
deployed system would read (clock, POS, weather feed, case counts); everything
else is produced by the four components on each rerun.

Run locally:      streamlit run app.py
Deploy:           point Streamlit Community Cloud at this repo, main file app.py
"""

from __future__ import annotations

import copy
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from counterpoint.contracts import (  # noqa: E402
    CustomerRequest,
    DayType,
    LocalEvent,
    QueuedOrder,
    SafetyVerdict,
    Scenario,
    Weather,
)
from counterpoint.evaluation import NaiveBaseline  # noqa: E402
from counterpoint.integration import FrontDeskSystem, PipelineOptions  # noqa: E402
from counterpoint.planning import build_domain, plan, reweight_goals  # noqa: E402
from counterpoint.viz import SEQUENTIAL, SERIES, station_colour  # noqa: E402

st.set_page_config(
    page_title="Counterpoint - front desk",
    page_icon=":coffee:",
    layout="wide",
)

DOMAINS = {
    "Cafe / bakery": "domains/cafe.yaml",
    "Deli (portability proof)": "domains/deli.yaml",
}

VERDICT_STYLE = {
    SafetyVerdict.SAFE: ("SAFE", "#008a17", "●"),
    SafetyVerdict.SAFE_WITH_SUBSTITUTION: ("SAFE WITH SWAP", "#b07800", "◐"),
    SafetyVerdict.UNKNOWN: ("CANNOT CONFIRM - ask staff", "#c62828", "▲"),
}


@st.cache_resource(show_spinner="Loading knowledge base and building the network...")
def load_system(domain_path: str) -> FrontDeskSystem:
    return FrontDeskSystem(REPO_ROOT / domain_path)


# ---------------------------------------------------------------------------
# Demo presets
#
# A live demo has twelve minutes and no room for hunting sliders. Each preset
# sets the whole situation in one click, including a queue that exercises the
# behaviour it is named for.
# ---------------------------------------------------------------------------

# Orders are specified by CATEGORY, not by item id.
#
# The first version hardcoded cafe item ids, so every preset silently produced
# an empty queue on the deli domain: the button appeared to do nothing, and the
# portability claim had no demo path. Slots are now lists of acceptable
# categories in preference order, resolved against whatever menu is loaded, so
# a third domain works without touching this file.
DRINK = ("hot_drink", "soup", "sandwich")
FOOD = ("savoury", "sandwich", "pastry", "side")
SWEET = ("cake", "pastry", "side", "sandwich")
STAPLE = ("bread", "sandwich", "pastry", "side")

#: Marker for an order set built from the domain's bottleneck station, so the
#: overload preset contends for one resource whatever the business sells.
BOTTLENECK = "*bottleneck"

PRESETS: dict[str, dict] = {
    "Morning rush, 08:35": {
        "help": "Burst arrivals, case running low. Where A* earns its keep.",
        "day": "weekday", "weather": "cold_wet", "event": "none",
        "minute": 95, "staff": 2, "stock_fraction": 0.15, "burst": True,
        "orders": [(DRINK, FOOD), (DRINK, FOOD), (DRINK,), (DRINK, SWEET)],
    },
    "Quiet Tuesday": {
        "help": "Light load. The naive baseline does just as well here.",
        "day": "weekday", "weather": "mild", "event": "none",
        "minute": 150, "staff": 2, "stock_fraction": 0.85, "burst": False,
        "orders": [(DRINK,), (FOOD,)],
    },
    "Overload (fires the H5 feedback loop)": {
        "help": "Five orders contending for one station, one staff member. "
                "The schedule breaches, the planner sacrifices a goal and "
                "replans.",
        "day": "weekday", "weather": "cold_wet", "event": "none",
        "minute": 95, "staff": 1, "stock_fraction": 0.0, "burst": True,
        "orders": BOTTLENECK,
    },
    "Saturday market": {
        "help": "Weekend plus a farmers' market: high traffic, treat-driven demand.",
        "day": "weekend", "weather": "warm_sunny", "event": "market",
        "minute": 110, "staff": 3, "stock_fraction": 0.30, "burst": True,
        "orders": [(SWEET, DRINK), (STAPLE,), (FOOD, DRINK)],
    },
}


#: Short keys for ?demo=... links, so a scenario can be shared or bookmarked
#: rather than rebuilt by hand in front of an audience.
PRESET_SLUGS = {
    "rush": "Morning rush, 08:35",
    "quiet": "Quiet Tuesday",
    "overload": "Overload (fires the H5 feedback loop)",
    "market": "Saturday market",
}


def items_by_category(profiles) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for item_id, profile in sorted(profiles.items(), key=lambda kv: kv[1].name):
        grouped.setdefault(profile.category, []).append(item_id)
    return grouped


def bottleneck_items(system, count: int = 5) -> list[str]:
    """Items on the single-slot station carrying the most work.

    Contention is what makes the overload preset overload. Finding the
    bottleneck from the loaded domain means the preset keeps working when the
    menu, the stations or the business change.
    """
    parallelism = {s.station_id: s.parallel for s in system.kb.spec.stations}
    load: dict[str, int] = {}
    for profile in system.profiles.values():
        if parallelism.get(profile.station, 1) == 1:
            load[profile.station] = load.get(profile.station, 0) + profile.service_seconds
    if not load:
        return []
    station = max(load, key=lambda s: load[s])
    members = sorted(
        (i for i, p in system.profiles.items() if p.station == station),
        key=lambda i: -system.profiles[i].service_seconds,
    )
    if not members:
        return []
    return [members[index % len(members)] for index in range(count)]


def resolve_slot(preferences, grouped, used: set[str]) -> str | None:
    """Pick an unused item matching the first category that this menu has."""
    for category in preferences:
        for item in grouped.get(category, []):
            if item not in used:
                return item
    for items in grouped.values():          # any unused item beats none
        for item in items:
            if item not in used:
                return item
    return None


def resolve_orders(system, specification) -> list[tuple[str, ...]]:
    profiles = system.profiles
    if specification == BOTTLENECK:
        return [(item,) for item in bottleneck_items(system)]

    grouped = items_by_category(profiles)
    orders: list[tuple[str, ...]] = []
    used: set[str] = set()
    for slots in specification:
        items: list[str] = []
        for preferences in slots:
            chosen = resolve_slot(preferences, grouped, used)
            if chosen:
                used.add(chosen)
                items.append(chosen)
        if items:
            orders.append(tuple(items))
    return orders


def apply_preset(name: str, system) -> None:
    """Load a preset into session state. Runs as a button callback."""
    preset = PRESETS[name]
    profiles = system.profiles
    st.session_state.day = preset["day"]
    st.session_state.weather = preset["weather"]
    st.session_state.event = preset["event"]
    st.session_state.minute = preset["minute"]
    st.session_state.staff = preset["staff"]
    st.session_state.burst = preset["burst"]
    st.session_state.stock = {
        item: int(round(preset["stock_fraction"] * p.par_level))
        for item, p in profiles.items() if p.par_level > 0
    }
    st.session_state.orders = []
    for index, items in enumerate(resolve_orders(system, preset["orders"])):
        st.session_state.orders.append({
            "id": f"o{index + 1}",
            "items": items,
            "released_at": 0 if preset["burst"] else index * 20,
        })
    st.session_state.draft = []
    st.session_state.preset_name = name


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_state(system) -> None:
    profiles = system.profiles
    defaults = {
        "day": "weekday", "weather": "cold_wet", "event": "none",
        "minute": 95, "staff": 2, "burst": True,
        "orders": [], "draft": [], "audit": [], "last_good": None,
        "preset_name": None, "audit_signature": None,
        "demo_link_applied": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if "stock" not in st.session_state or not st.session_state.stock:
        st.session_state.stock = {
            item: max(1, p.par_level // 4)
            for item, p in profiles.items() if p.par_level > 0
        }

    # ?demo=rush loads a scenario on first open. Applied once per session so a
    # later edit is not undone every time the page reruns.
    if not st.session_state.get("demo_link_applied"):
        st.session_state.demo_link_applied = True
        requested = st.query_params.get("demo")
        if requested in PRESET_SLUGS:
            apply_preset(PRESET_SLUGS[requested], system)


def add_order(profiles) -> None:
    items = tuple(i for i in st.session_state.draft if i in profiles)
    if not items:
        return
    st.session_state.orders.append({
        "id": f"o{len(st.session_state.orders) + 1}",
        "items": items,
        "released_at": 0 if st.session_state.burst
                       else len(st.session_state.orders) * 20,
    })
    st.session_state.draft = []


def remove_order(order_id: str) -> None:
    st.session_state.orders = [
        o for o in st.session_state.orders if o["id"] != order_id
    ]


def sell_one(item_id: str) -> None:
    current = st.session_state.stock.get(item_id, 0)
    st.session_state.stock[item_id] = max(0, current - 1)


def restock_one(item_id: str, par: int) -> None:
    st.session_state.stock[item_id] = par


def log_verdict(scenario, request, recommendations) -> None:
    """Append this interaction to the audit trail, once.

    The ethics analysis argues that an allergen verdict a human cannot audit
    is one they cannot safely override. That holds after the screen has moved
    on, so the trail is appended here rather than only rendered.

    Streamlit re-executes on every interaction, so a naive implementation
    re-logs the same verdicts each time the page redraws and the trail fills
    with duplicates that did not correspond to anything a customer was told.
    The signature below records a verdict only when the question or the answer
    actually changed.
    """
    signature = (
        request.exclude_allergens,
        request.category,
        scenario.day_type.value,
        scenario.weather.value,
        tuple((r.item_id, r.verdict.value, r.units_in_case) for r in recommendations),
    )
    if st.session_state.get("audit_signature") == signature:
        return
    st.session_state.audit_signature = signature

    stamp = datetime.now().isoformat(timespec="seconds")
    restriction = ", ".join(request.exclude_allergens) or "(none)"
    for item in recommendations:
        st.session_state.audit.append({
            "time": stamp,
            "restriction": restriction,
            "item": item.name,
            "verdict": item.verdict.value,
            "reason": item.reason,
            "substitution": item.substitution or "",
            "in_case": item.units_in_case,
            "p_stockout": round(item.p_stockout, 3),
            "day_type": scenario.day_type.value,
            "weather": scenario.weather.value,
        })


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Counterpoint")
st.sidebar.caption("Integrated AI decision system - AAI6600")

domain_label = st.sidebar.selectbox("Business", list(DOMAINS), key="domain")
system = load_system(DOMAINS[domain_label])
profiles = system.profiles
init_state(system)

st.sidebar.subheader("Demo scenarios")
st.sidebar.caption(
    "Shareable: add `?demo=rush`, `?demo=quiet`, `?demo=overload` or "
    "`?demo=market` to the URL."
)
for name, preset in PRESETS.items():
    st.sidebar.button(
        name, width="stretch", help=preset["help"],
        on_click=apply_preset, args=(name, system), key=f"preset_{name}",
    )

with st.sidebar.expander("Situation", expanded=False):
    st.selectbox("Day", [d.value for d in DayType], key="day")
    st.selectbox("Weather", [w.value for w in Weather], key="weather")
    st.selectbox("Local event", [e.value for e in LocalEvent], key="event")
    st.slider("Minutes since opening", 0, 220, key="minute", step=5)
    st.slider("Staff on shift", 1, 3, key="staff")
    st.checkbox(
        "Everyone arrived at once", key="burst",
        help="Burst arrivals are when sequencing matters; staggered arrivals "
             "are nearly FIFO-optimal.",
    )

# --- order builder ---------------------------------------------------------
st.sidebar.subheader("Queue")
orderable = sorted(profiles, key=lambda i: profiles[i].name)
st.sidebar.multiselect(
    "Items for the next order", orderable, key="draft",
    format_func=lambda i: profiles[i].name,
    help="An order can hold several items. This matters: a customer leaves "
         "when their LAST item is ready, which is what the scheduler optimises.",
)
st.sidebar.button(
    "Add order to queue", width="stretch", type="primary",
    on_click=add_order, args=(profiles,),
)

if st.session_state.orders:
    for order in st.session_state.orders:
        names = ", ".join(profiles[i].name for i in order["items"])
        row = st.sidebar.columns([5, 1])
        row[0].caption(f"**{order['id']}** · {names}")
        row[1].button(
            "x", key=f"rm_{order['id']}", help="Remove this order",
            on_click=remove_order, args=(order["id"],),
        )
else:
    st.sidebar.caption("No orders queued. Pick items above, or load a demo scenario.")

st.sidebar.subheader("Ablations")
use_bn = st.sidebar.checkbox("H3: Bayesian goal utilities", value=True)
use_search = st.sidebar.checkbox("A* sequencing (off = FIFO)", value=True)
use_feedback = st.sidebar.checkbox("H5: schedule -> planner feedback", value=True)

# ---------------------------------------------------------------------------
# Build the scenario and run the pipeline
# ---------------------------------------------------------------------------

scenario = Scenario(
    day_type=DayType(st.session_state.day),
    weather=Weather(st.session_state.weather),
    local_event=LocalEvent(st.session_state.event),
    minute=st.session_state.minute,
    queue_depth=max(1, len(st.session_state.orders)),
    staff_available=st.session_state.staff,
    stock=dict(st.session_state.stock),
)
queue = [
    QueuedOrder(o["id"], o["items"], o["released_at"])
    for o in st.session_state.orders
]
options = PipelineOptions(
    use_bayes_utilities=use_bn, use_search=use_search, use_feedback=use_feedback
)

st.title(system.kb.spec.display_name)
if st.session_state.preset_name:
    st.caption(f"Scenario: **{st.session_state.preset_name}**")

if not queue:
    st.info(
        "Add an order in the sidebar, or press one of the demo scenario "
        "buttons, to run the pipeline."
    )
    st.stop()

# --- error boundary --------------------------------------------------------
# A traceback on the counter during a rush is useless to the person reading it.
# Keep the last good decision and say plainly that it is stale.
decision = None
failure = None
try:
    decision = system.decide(scenario, queue, None, options)
    st.session_state.last_good = decision
except Exception as error:  # noqa: BLE001 - deliberately broad at the boundary
    failure = error
    decision = st.session_state.last_good

if failure is not None:
    if decision is None:
        st.error(
            "The pipeline could not produce a decision and there is no earlier "
            f"result to fall back on.\n\n`{type(failure).__name__}: {failure}`"
        )
        st.stop()
    st.error(
        "**Showing the previous result.** The pipeline failed on the current "
        f"inputs.\n\n`{type(failure).__name__}: {failure}`"
    )

# --- degradation banner ----------------------------------------------------
if use_search and decision.degraded:
    st.warning(
        f"**Queue too deep for optimal sequencing** "
        f"({len(decision.schedule.schedule)} work items, limit "
        f"{system.operations['service']['max_work_items_for_search']}). "
        "Serving in arrival order instead. This is deliberate - a slow answer "
        "mid-rush is worse than a good-enough one - but it is not optimal."
    )

counter_tab, case_tab, decision_tab, components_tab, compare_tab, log_tab = st.tabs(
    ["Counter", "Case", "Decision", "Components", "Compare", "Log"]
)


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------

@st.fragment
def customer_panel(demand, scenario) -> None:
    """Allergen filtering reruns only this fragment.

    Changing the restriction is the most frequent interaction at the counter,
    and it does not change demand, the plan or the schedule. Without the
    fragment every tick of a checkbox would re-run inference, planning and A*.
    """
    left, right = st.columns([2, 3], gap="medium")

    with left:
        st.subheader("Customer at the counter")
        allergens = st.multiselect(
            "Allergies to avoid",
            [a["id"] for a in system.kb.spec.allergens],
            format_func=lambda a: next(
                x.get("label", a) for x in system.kb.spec.allergens if x["id"] == a
            ),
        )
        categories = sorted({p.category for p in profiles.values()})
        category = st.selectbox("Looking for", ["anything", *categories])
        hurry = st.checkbox("In a hurry")

        request = CustomerRequest(
            exclude_allergens=tuple(allergens),
            category=None if category == "anything" else category,
            in_a_hurry=hurry,
        )
        recommendations = system.recommend(request, demand, scenario)
        log_verdict(scenario, request, recommendations)

    with right:
        st.subheader("What we can safely offer")
        if not recommendations:
            st.warning(
                "Nothing on the menu can be **proved** safe under that "
                "restriction. That is the system working: it refuses to guess. "
                "Ask the kitchen."
            )
        for item in recommendations:
            label, colour, mark = VERDICT_STYLE[item.verdict]
            st.markdown(
                f"**{item.name}** &nbsp; "
                f"<span style='color:{colour};font-weight:700'>{mark} {label}</span>"
                f"<br><span style='color:#666'>{item.price:.2f} &nbsp;·&nbsp; "
                + ("made to order"
                   if item.made_to_order
                   else f"{item.units_in_case} in the case &nbsp;·&nbsp; "
                        f"{item.p_stockout:.0%} chance of running out")
                + "</span>",
                unsafe_allow_html=True,
            )
            st.caption(item.reason)
            if item.substitution:
                st.caption(f"Swap required: {item.substitution}")
            if item.pairs_with:
                partners = ", ".join(
                    profiles[p].name for p in item.pairs_with if p in profiles
                )
                if partners:
                    st.caption(f"Goes well with: {partners}")

        if allergens:
            with st.expander("Why did it rule something out?"):
                blocked = [
                    i for i in profiles
                    if any(system.kb.store.holds(i, "unsafe_for", a) for a in allergens)
                ]
                if blocked:
                    target = st.selectbox(
                        "Item", blocked, format_func=lambda i: profiles[i].name
                    )
                    allergen = next(
                        a for a in allergens
                        if system.kb.store.holds(target, "unsafe_for", a)
                    )
                    st.code("\n".join(system.kb.explain_safety(target, allergen)))


with counter_tab:
    customer_panel(decision.demand, scenario)


# ---------------------------------------------------------------------------
# Case -- the display case as a physical object
# ---------------------------------------------------------------------------

with case_tab:
    st.subheader("Display case")
    st.caption(
        "Tap **Sold** as you serve. Staff reason about the case spatially "
        "because it is a physical object in front of them."
    )

    case_items = [(i, p) for i, p in sorted(
        profiles.items(), key=lambda kv: kv[1].name) if p.par_level > 0]
    columns = st.columns(4, gap="small")

    for index, (item_id, profile) in enumerate(case_items):
        posterior = decision.demand.posteriors.get(item_id)
        risk = posterior.p_stockout if posterior else 0.0
        count = st.session_state.stock.get(item_id, 0)
        shade = SEQUENTIAL[min(int(risk * len(SEQUENTIAL)), len(SEQUENTIAL) - 1)]

        # Fixed height keeps the Sold/Refill buttons on one line across the
        # grid; without it a two-line product name shunts its own row down.
        with columns[index % 4].container(height=205, border=False):
            st.markdown(
                f"<div style='border-left:6px solid {shade};padding:6px 10px;"
                f"background:#fafafa;border-radius:4px;margin-bottom:4px'>"
                f"<b>{profile.name}</b><br>"
                f"<span style='font-size:1.6em;font-weight:700'>{count}</span>"
                f"<span style='color:#666'> / {profile.par_level}</span><br>"
                f"<span style='color:#666;font-size:0.85em'>"
                f"{risk:.0%} chance of running out</span></div>",
                unsafe_allow_html=True,
            )
            buttons = st.columns(2)
            buttons[0].button(
                "Sold", key=f"sell_{item_id}", width="stretch",
                disabled=count == 0, on_click=sell_one, args=(item_id,),
            )
            buttons[1].button(
                "Refill", key=f"fill_{item_id}", width="stretch",
                on_click=restock_one, args=(item_id, profile.par_level),
            )


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

with decision_tab:
    st.info(decision.narrative)

    risk = system.estimator.abandon_risk(scenario, decision.quoted_wait_seconds)
    quote = decision.quoted_wait_seconds
    a, b, c, d = st.columns(4)
    a.metric("Quote the customer", f"{quote // 60}m {quote % 60:02d}s")
    b.metric("Mean wait", f"{decision.schedule.mean_wait_seconds:.0f}s")
    c.metric("Chance they walk", f"{risk:.0%}")
    d.metric(
        "Service level",
        "within" if decision.schedule.feasible else "BREACHED",
        delta=f"{decision.replans} replans" if decision.replans else None,
    )

    # --- morning timeline --------------------------------------------------
    st.subheader("The morning")
    peak = int(system.kb.spec.meta.get("peak_start_minute", 120))
    catering = int(system.operations["goals"]["catering_deadline_minute"])
    marks = pd.DataFrame([
        {"event": "now", "minute": scenario.minute, "kind": "now"},
        {"event": "peak starts", "minute": peak, "kind": "deadline"},
        {"event": "catering due", "minute": catering, "kind": "deadline"},
    ])
    window = pd.DataFrame([{
        "start": min(scenario.minute, peak), "end": max(scenario.minute, peak),
    }])
    # Explicit pixel y-extents: a rect or rule with no y encoding collapses to
    # nothing, and text with a negative dy lands outside the plot and is clipped.
    axis = alt.Axis(title="minutes since opening", tickCount=12)
    scale = alt.Scale(domain=[0, max(catering + 20, 240)], nice=False)

    band = alt.Chart(window).mark_rect(opacity=0.18, color=SERIES[0]).encode(
        x=alt.X("start:Q", title=None, scale=scale, axis=axis),
        x2="end:Q",
        y=alt.value(28), y2=alt.value(72),
    )
    rules = alt.Chart(marks).mark_rule(size=2.5).encode(
        x=alt.X("minute:Q", scale=scale, axis=axis),
        y=alt.value(18), y2=alt.value(82),
        color=alt.Color("kind:N", scale=alt.Scale(
            domain=["now", "deadline"], range=[SERIES[1], "#6d6d6d"]), legend=None),
        tooltip=["event", "minute"],
    )
    labels = alt.Chart(marks).mark_text(
        align="left", dx=6, fontSize=11, color="#333", fontWeight="bold",
    ).encode(
        x=alt.X("minute:Q", scale=scale, axis=axis),
        y=alt.value(12),
        text="event:N",
    )
    st.altair_chart(
        (band + rules + labels).properties(height=110),
        width="stretch",
    )
    st.caption(
        "The shaded band is the restock window. Stock that reaches the case "
        "after the peak has started has missed the thing it was for - which is "
        "why the planner budgets staff time to the peak, not to closing."
    )

    # --- schedule ----------------------------------------------------------
    st.subheader("Schedule")
    if decision.schedule.schedule:
        names = {
            f"{o['id']}#{position}": profiles[item].name
            for o in st.session_state.orders
            for position, item in enumerate(o["items"]) if item in profiles
        }
        rows = pd.DataFrame([{
            "order": s.work_id.split("#", 1)[0],
            "item": names.get(s.work_id, s.work_id),
            "station": s.station,
            "start": s.start_second,
            "end": s.end_second,
        } for s in decision.schedule.schedule])
        stations = sorted(rows["station"].unique())
        gantt = alt.Chart(rows).mark_bar(cornerRadius=4, height=18).encode(
            x=alt.X("start:Q", title="seconds from now"),
            x2="end:Q",
            y=alt.Y("station:N", title=None, sort=stations),
            color=alt.Color("station:N", scale=alt.Scale(
                domain=stations, range=[station_colour(s) for s in stations]),
                legend=None),
            tooltip=["order", "item", "station", "start", "end"],
        ).properties(height=30 * len(stations) + 40)
        labels = gantt.mark_text(
            align="left", dx=4, fontSize=10, color="#666"
        ).encode(text="item:N", x="start:Q")
        st.altair_chart(gantt + labels, width="stretch")
        st.dataframe(rows, hide_index=True, width="stretch")

    # --- plan --------------------------------------------------------------
    st.subheader("What the planner committed to - and dropped")
    plan_rows = pd.DataFrame(
        [{"goal": g.description, "utility": round(g.utility, 1),
          "status": "committed"} for g in decision.plan.achieved]
        + [{"goal": g.description, "utility": round(g.utility, 1),
            "status": "dropped"} for g in decision.plan.unachieved]
    ).sort_values("utility", ascending=False)
    st.dataframe(plan_rows, hide_index=True, width="stretch")
    st.caption(
        f"Staff time used: {decision.plan.utilisation.get('staff_seconds', 0):.0%}. "
        f"Branch and bound expanded {decision.plan.nodes_expanded} nodes "
        f"(optimal={decision.plan.optimal}). Negative utility means restocking "
        "would cost more in waste than it recovers in sales."
    )

    # --- staffing what-if --------------------------------------------------
    st.subheader("What if I had one more person?")
    if st.button("Re-plan with one extra staff member"):
        richer = Scenario(
            day_type=scenario.day_type, weather=scenario.weather,
            local_event=scenario.local_event, minute=scenario.minute,
            queue_depth=scenario.queue_depth,
            staff_available=scenario.staff_available + 1,
            stock=scenario.stock,
        )
        try:
            alternative = system.decide(richer, queue, None, options)
        except Exception as error:  # noqa: BLE001
            st.error(f"Could not replan: {error}")
        else:
            left, right = st.columns(2)
            left.metric(
                f"Now ({scenario.staff_available} staff)",
                f"{decision.schedule.mean_wait_seconds:.0f}s mean wait",
                delta=f"{len(decision.restock_actions)} restocks",
                delta_color="off",
            )
            right.metric(
                f"With {richer.staff_available} staff",
                f"{alternative.schedule.mean_wait_seconds:.0f}s mean wait",
                delta=(f"{alternative.schedule.mean_wait_seconds - decision.schedule.mean_wait_seconds:+.0f}s, "
                       f"{len(alternative.restock_actions)} restocks"),
                delta_color="inverse",
            )
            gained = set(alternative.restock_actions) - set(decision.restock_actions)
            if gained:
                st.success("Newly affordable: " + ", ".join(
                    profiles[a.split('::', 1)[1]].name for a in sorted(gained)))
            else:
                st.caption("No additional goals become affordable.")

    # --- latency -----------------------------------------------------------
    if decision.timings:
        with st.expander("Where the time went"):
            timing_rows = pd.DataFrame(
                [{"stage": k, "ms": round(v, 1)} for k, v in decision.timings.items()]
            ).sort_values("ms", ascending=False)
            chart = alt.Chart(timing_rows).mark_bar(cornerRadius=4).encode(
                x=alt.X("ms:Q", title="milliseconds"),
                y=alt.Y("stage:N", title=None, sort="-x"),
                color=alt.value(SERIES[0]),
                tooltip=["stage", "ms"],
            ).properties(height=28 * len(timing_rows) + 30)
            text = chart.mark_text(
                align="left", dx=4, fontSize=10, color="#666"
            ).encode(text=alt.Text("ms:Q", format=".0f"))
            st.altair_chart(chart + text, width="stretch")
            st.caption(
                f"Total {sum(decision.timings.values()):.0f} ms. A counter "
                "interaction tolerates roughly 200 ms before it feels laggy."
            )


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

with components_tab:
    st.subheader("Bayesian network: stockout risk before the peak")
    risk_rows = pd.DataFrame([{
        "item": profiles[p.item_id].name,
        "risk": p.p_stockout,
        "expected_units": round(p.expected_units, 1),
        "in_case": scenario.stock.get(p.item_id, 0),
    } for p in decision.demand.posteriors.values()
        if profiles[p.item_id].par_level > 0]).sort_values(
        "risk", ascending=False).head(12)

    risk_chart = alt.Chart(risk_rows).mark_bar(cornerRadius=4, height=16).encode(
        x=alt.X("risk:Q", title="P(stockout)", axis=alt.Axis(format="%")),
        y=alt.Y("item:N", title=None, sort="-x"),
        color=alt.Color("risk:Q", scale=alt.Scale(range=list(SEQUENTIAL)),
                        legend=None),
        tooltip=["item", alt.Tooltip("risk:Q", format=".1%"),
                 "expected_units", "in_case"],
    ).properties(height=22 * len(risk_rows) + 30)
    risk_labels = risk_chart.mark_text(
        align="left", dx=4, fontSize=10, color="#666"
    ).encode(text=alt.Text("risk:Q", format=".0%"))
    st.altair_chart(risk_chart + risk_labels, width="stretch")

    traffic = decision.demand.foot_traffic
    st.caption(
        "Foot traffic posterior: "
        + ", ".join(f"{k} {v:.0%}" for k, v in traffic.items())
        + f"  -  inference by {decision.demand.inference_method}"
    )

    st.subheader("Knowledge base")
    scale = system.kb.scale()
    columns = st.columns(4)
    columns[0].metric("Items", scale["items"])
    columns[1].metric("Triples", scale["triples_total"])
    columns[2].metric("Derived by rules", scale["triples_derived"])
    columns[3].metric("Rules", scale["rules"])
    with st.expander("Predicate breakdown"):
        st.dataframe(
            pd.DataFrame(sorted(system.kb.store.describe().items()),
                         columns=["predicate", "facts"]),
            hide_index=True, width="stretch",
        )


# ---------------------------------------------------------------------------
# Compare -- ablations and the margin explorer
# ---------------------------------------------------------------------------

with compare_tab:
    st.subheader("This situation, under each configuration")
    st.caption(
        "Same scenario, same queue, same stock. Only the configuration "
        "changes, so any difference is attributable to the component ablated."
    )

    variants = {
        "Full system": PipelineOptions(),
        "No Bayesian utilities": PipelineOptions(use_bayes_utilities=False),
        "FIFO instead of A*": PipelineOptions(use_search=False),
        "No feedback loop": PipelineOptions(use_feedback=False),
    }
    rows = []
    for label, variant in variants.items():
        try:
            result = system.decide(scenario, queue, None, variant)
        except Exception:  # noqa: BLE001
            continue
        rows.append({
            "configuration": label,
            "mean wait (s)": round(result.schedule.mean_wait_seconds, 1),
            "longest wait (s)": result.schedule.max_wait_seconds,
            "restocks": len(result.restock_actions),
            "replans": result.replans,
            "within service level": result.schedule.feasible,
        })
    naive = NaiveBaseline(system).decide(scenario, queue, None)
    rows.append({
        "configuration": "Naive (par-level + FIFO)",
        "mean wait (s)": round(naive.schedule.mean_wait_seconds, 1),
        "longest wait (s)": naive.schedule.max_wait_seconds,
        "restocks": len(naive.restock_actions),
        "replans": 0,
        "within service level": naive.schedule.feasible,
    })
    frame = pd.DataFrame(rows)

    bars = alt.Chart(frame).mark_bar(cornerRadius=4).encode(
        y=alt.Y("configuration:N", title=None, sort="-x"),
        x=alt.X("mean wait (s):Q", title="mean customer wait (seconds)"),
        color=alt.value(SERIES[0]),
        tooltip=list(frame.columns),
    ).properties(height=38 * len(frame) + 30)
    bar_labels = bars.mark_text(
        align="left", dx=4, fontSize=10, color="#666"
    ).encode(text=alt.Text("mean wait (s):Q", format=".0f"))
    st.altair_chart(bars + bar_labels, width="stretch")
    st.dataframe(frame, hide_index=True, width="stretch")

    st.divider()

    # --- margin explorer ---------------------------------------------------
    st.subheader("Why the naive baseline wins on money")
    st.caption(
        "Our evaluation found the naive rule generates significantly more "
        "contribution. The cause is not the reasoning - it is this number."
    )

    default_margin = float(system.operations["economics"]["gross_margin"])
    waste_fraction = float(system.operations["economics"]["waste_fraction"])
    margin = st.slider(
        "Gross margin", 0.20, 0.95, default_margin, 0.01,
        help="The fraction of price that is contribution. Everything below "
             "recomputes live.",
    )

    cost_lost = margin
    cost_waste = (1.0 - margin) * waste_fraction
    ratio = cost_lost / cost_waste if cost_waste > 0 else float("inf")

    left, middle, right = st.columns(3)
    left.metric("Cost of a lost sale", f"{cost_lost:.3f} x price")
    middle.metric("Cost of a wasted unit", f"{cost_waste:.3f} x price")
    right.metric(
        "Lost sale vs waste",
        f"{ratio:.2f}x" if ratio != float("inf") else "inf",
        delta="over-stocking pays" if ratio > 1 else "selectivity pays",
        delta_color="off",
    )

    def restocks_at(value: float) -> list[str]:
        operations = copy.deepcopy(system.operations)
        operations["economics"]["gross_margin"] = value
        domain = build_domain(
            profiles, queue, scenario, system.kb.spec, operations
        )
        domain = reweight_goals(domain, decision.demand, profiles, operations)
        result = plan(domain, staff_count=scenario.staff_available)
        return sorted(
            g.item_id for g in result.achieved
            if g.goal_id.startswith("restock::") and g.item_id
        )

    sweep = pd.DataFrame([
        {"margin": value, "restocks": len(restocks_at(value))}
        for value in [round(0.20 + 0.05 * step, 2) for step in range(16)]
    ])
    line = alt.Chart(sweep).mark_line(point=True, color=SERIES[0]).encode(
        x=alt.X("margin:Q", title="gross margin", axis=alt.Axis(format="%")),
        y=alt.Y("restocks:Q", title="restock runs the planner commits to"),
        tooltip=[alt.Tooltip("margin:Q", format=".0%"), "restocks"],
    ).properties(height=220)
    marker = alt.Chart(pd.DataFrame([{"margin": margin}])).mark_rule(
        color=SERIES[1], size=2).encode(x="margin:Q")
    st.altair_chart(line + marker, width="stretch")

    chosen = restocks_at(margin)
    if chosen:
        st.success(
            f"At a {margin:.0%} margin the planner restocks: "
            + ", ".join(profiles[i].name for i in chosen)
        )
    else:
        st.info(f"At a {margin:.0%} margin no restock run is worth the staff time.")
    st.caption(
        "The planner is maximising the utility function it was given, "
        "correctly. The utility function encodes a margin nobody measured - "
        "which is why the technical report treats this as a result about an "
        "operating parameter rather than about the inference."
    )


# ---------------------------------------------------------------------------
# Log -- the audit trail
# ---------------------------------------------------------------------------

with log_tab:
    st.subheader("Audit trail")
    st.caption(
        "Every allergen verdict shown this session, with the restriction it "
        "answered and the reasoning behind it. A verdict a human cannot audit "
        "is a verdict a human cannot safely override - and that remains true "
        "after the screen has moved on."
    )

    if not st.session_state.audit:
        st.info("No verdicts yet. Use the Counter tab.")
    else:
        audit = pd.DataFrame(st.session_state.audit)
        totals = st.columns(4)
        totals[0].metric("Verdicts logged", len(audit))
        totals[1].metric(
            "Safe", int((audit["verdict"] == "safe").sum()))
        totals[2].metric(
            "Needed a swap",
            int((audit["verdict"] == "safe_with_substitution").sum()))
        totals[3].metric(
            "Could not confirm", int((audit["verdict"] == "unknown").sum()))

        st.dataframe(
            audit.iloc[::-1], hide_index=True, width="stretch", height=380
        )
        st.download_button(
            "Download the audit trail (CSV)",
            audit.to_csv(index=False).encode("utf-8"),
            file_name=f"counterpoint-audit-{datetime.now():%Y%m%d-%H%M}.csv",
            mime="text/csv",
        )
        if st.button("Clear the log"):
            st.session_state.audit = []
            st.session_state.audit_signature = None
            st.rerun()
