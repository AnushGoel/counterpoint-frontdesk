# System Design — Backend, Frontend, and Deployment in a Bakery

How Counterpoint is built, what the staff actually see, and how it gets from
GitHub onto the counter.

---

## 1. Where this runs, physically

Before any architecture, the deployment reality. This is a bakery with two
staff and no IT budget.

```
   ┌──────────────────────────── THE SHOP ────────────────────────────┐
   │                                                                  │
   │   ┌───────────┐      ┌──────────────┐      ┌─────────────────┐   │
   │   │  DISPLAY  │      │   COUNTER    │      │  ESPRESSO BAR   │   │
   │   │   CASE    │      │  ┌────────┐  │      │                 │   │
   │   │           │      │  │ TABLET │  │      │   ┌─────────┐   │   │
   │   │ croissant │      │  │ 10"    │  │      │   │ 2nd     │   │   │
   │   │ pastries  │      │  │        │  │      │   │ screen  │   │   │
   │   │ loaves    │      │  └────────┘  │      │   │(make    │   │   │
   │   └───────────┘      │   staff #1   │      │   │ queue)  │   │   │
   │                      └──────────────┘      │   └─────────┘   │   │
   │                             ▲              │    staff #2     │   │
   │                             │              └─────────────────┘   │
   │                        CUSTOMER                                  │
   └──────────────────────────────────────────────────────────────────┘
                                 │
                            Wi-Fi │ HTTPS
                                 ▼
                   ┌──────────────────────────┐
                   │   Streamlit Community    │
                   │   Cloud (free tier)      │
                   │   counterpoint.streamlit │
                   │          .app            │
                   └──────────────────────────┘
                                 ▲
                            git push
                                 │
                   ┌──────────────────────────┐
                   │   GitHub repository      │
                   └──────────────────────────┘
```

**Hardware: one tablet.** A £120 Android tablet or an old iPad on a counter
stand, running a browser in kiosk mode. Optionally a second cheap screen at
the bar showing the make-queue. No install, no app store, no local server. If
the tablet dies, any phone opens the same URL.

**Why a web app rather than native.** The bakery has no device-management
capability and no appetite for one. A URL that works on whatever hardware is
in the shop, updates when we push to `main`, and costs nothing to host is the
only shape of system that would actually survive contact with this business.

---

## 2. Backend

### 2.1 Layered architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  PRESENTATION            app.py  (Streamlit)                        │
│                          run_pipeline.py  (CLI)                     │
├─────────────────────────────────────────────────────────────────────┤
│  ORCHESTRATION           integration/pipeline.py                    │
│                          · runs the 6 hand-offs                     │
│                          · owns the H5 replan loop                  │
├─────────────────────────────────────────────────────────────────────┤
│  REASONING      ┌────────┬──────────┬────────────┬──────────────┐   │
│                 │  kr/   │  bayes/  │ sequencing/│  planning/   │   │
│                 │ triple │ factors  │ A*, UCS,   │ STRIPS +     │   │
│                 │ store, │ VE, LW,  │ BFS, FIFO  │ resources,   │   │
│                 │ rules  │ learning │ heuristics │ branch&bound │   │
│                 └────────┴──────────┴────────────┴──────────────┘   │
├─────────────────────────────────────────────────────────────────────┤
│  CONTRACTS               contracts.py                               │
│                          frozen dataclasses · stdlib only           │
│                          ← every component imports ONLY this        │
├─────────────────────────────────────────────────────────────────────┤
│  DOMAIN DATA             domains/*.yaml   config/*.yaml             │
│                          facts, rules, priors, business parameters  │
└─────────────────────────────────────────────────────────────────────┘
```

**The rule that keeps it honest:** no reasoning module imports another
reasoning module. They communicate only through `contracts.py`, which depends
on nothing but the standard library. This is what makes each hand-off a
testable function rather than a shared mutable blob.

### 2.2 Request lifecycle

What happens between a staff member tapping an item and the screen updating.
Measured on the reference scenario:

```
  TAP  ──▶ Streamlit rerun
            │
            │  (1) build Scenario from widget state            <1 ms
            ▼
       ┌─────────────────────────────────────────┐
       │ KnowledgeBase (cached, loaded once)     │
       │   profiles() ──────── H1 ──────────┐    │   ~0 ms (cached)
       └────────────────────────────────────┼────┘
                                            ▼
       ┌─────────────────────────────────────────┐
       │ DemandEstimator.report()                │
       │   variable elimination × 24 items  H3   │   ~40 ms
       └────────────────────────┬────────────────┘
                                ▼
       ┌─────────────────────────────────────────┐
       │ build_domain()  ◀────── H2 ── KB        │
       │ reweight_goals() ◀───── H3 ── posteriors│   ~5 ms
       └────────────────────────┬────────────────┘
                                ▼
       ┌─────────────────────────────────────────┐   ┌──────────────┐
       │ plan()   branch and bound               │──▶│ committed    │
       └────────────────────────┬────────────────┘   │ work  (H4)   │
                                ▼                     └──────┬───────┘
       ┌─────────────────────────────────────────┐          │
       │ sequence()  A* over orderings           │◀─────────┘
       └────────────────────────┬────────────────┘   ~30–400 ms
                                │
                     feasible? ─┴─ no ──▶ drop lowest non-serving goal (H5)
                                │                 └──▶ replan (max 3×)
                               yes
                                ▼
       ┌─────────────────────────────────────────┐
       │ abandon_risk(quoted_wait)   ◀─── H6     │   ~2 ms
       └────────────────────────┬────────────────┘
                                ▼
                        FrontDeskDecision ──▶ render
                                            TOTAL ≈ 110 ms typical
```

**Latency budget.** A counter interaction tolerates roughly 200 ms before it
feels laggy. The measured typical path is ~110 ms, dominated almost equally by
Bayesian inference (~53 ms) and planning-plus-search (~55 ms); the knowledge
base and domain construction together cost under 1 ms. These figures are
measured per run and shown in the interface under *Decision → Where the time
went*, rather than asserted here. The variable component is A*,
which is capped at 12 committed work items; beyond that the pipeline degrades
to FIFO deliberately, because a slow answer mid-rush is worse than a
good-enough one. The degradation is recorded in `ScheduleResult.algorithm` so
it is visible rather than silent.

### 2.3 State and caching

Streamlit re-executes the whole script on every interaction, so state
discipline matters.

| What | Lifetime | Mechanism | Why |
|---|---|---|---|
| Knowledge base (saturated triple store) | Process | `@st.cache_resource` | Loading + forward chaining costs ~80 ms; doing it per tap would dominate latency |
| Bayesian network (79 nodes, CPTs built) | Process | `@st.cache_resource` | CPT generation is pure and deterministic |
| Scenario, queue, request | Per interaction | Widget state | These *are* the user's input |
| Decision, schedule, posteriors | Per interaction | Recomputed | Cheap enough; caching would risk showing stale advice |

**Deliberate non-caching.** The decision is never cached. A café's state
changes under the staff's hands, and a cached recommendation that says "6 in
the case" when there are none is worse than a slower screen.

### 2.4 Data contracts

Every boundary is a frozen dataclass with validation in `__post_init__`.
Invalid states are unrepresentable rather than merely unlikely:

```python
@dataclass(frozen=True)
class DemandPosterior:
    item_id: str
    demand_distribution: Mapping[str, float]
    p_stockout: float
    expected_units: float

    def __post_init__(self):
        if abs(sum(self.demand_distribution.values()) - 1.0) > 1e-6:
            raise ValueError(...)      # a malformed distribution cannot exist
        if not 0.0 <= self.p_stockout <= 1.0:
            raise ValueError(...)
```

### 2.5 Integration points for a real bakery

The current build takes its inputs from on-screen controls. A deployment
replaces each with a real feed. The contract does not change — only who fills
it in.

| Input | Now | In a real shop |
|---|---|---|
| Display-case counts | Slider | Square/Toast inventory API, or a 10-second morning tap-count |
| Queue | Multiselect | POS open-orders endpoint |
| Day type | Dropdown | System clock + holiday calendar |
| Weather | Dropdown | Free weather API by postcode |
| Local event | Dropdown | Shared calendar the owner maintains |
| Staff on shift | Slider | Rota, or a tap at open |
| Historical demand | Synthetic generator | POS export, stripped to `date, item, units, transactions` |

**Realistic first deployment:** counts and staff tapped in once at open;
weather and day type automatic; queue typed as orders are taken. No POS
integration in version one, because requiring it would stop the project dead.

---

## 3. Frontend

### 3.1 Design constraints specific to this setting

| Constraint | Consequence for the design |
|---|---|
| Used with a customer waiting | The answer must be readable in under two seconds |
| Floury, wet hands | Large tap targets; no drag, no hover, no small close buttons |
| Glare from a shop window | High contrast; no thin grey-on-white text |
| Staff turnover is high | Zero training: the screen must be self-explanatory |
| Safety-critical output | Verdicts must be unmissable and never colour-only |
| Staff may distrust it | Every recommendation shows its reason; the derivation is one tap away |

### 3.2 Screen inventory

Four tabs. The first is the one that is open 95% of the time.

```
┌──────────────────────────────────────────────────────────────────────┐
│  Corner Bakery & Café — front desk                                   │
│ ┌────────┬──────────┬────────────┬─────────┐                         │
│ │COUNTER │ DECISION │ COMPONENTS │ COMPARE │                         │
│ └────────┴──────────┴────────────┴─────────┘                         │
└──────────────────────────────────────────────────────────────────────┘
```

| Tab | Who uses it | When |
|---|---|---|
| **Counter** | Front-of-house | Constantly. The customer-facing answer. |
| **Case** | Front-of-house | Tap *Sold* as stock leaves the case |
| **Decision** | Front-of-house / supervisor | When deciding to restock, or quoting a long wait |
| **Components** | Owner | Weekly, to see what the model believes |
| **Compare** | Evaluator | Demonstrations; holds the margin explorer |
| **Log** | Owner / auditor | After an incident, or to export the allergen trail |

**Demo scenarios.** Four presets load a complete situation in one click, and
are shareable as links (`?demo=rush`, `?demo=quiet`, `?demo=overload`,
`?demo=market`). A live demonstration has no room for hunting sliders.

### 3.3 Counter — the primary screen

```
┌──────────────────────┬───────────────────────────────────────────────┐
│ SITUATION            │  CUSTOMER AT THE COUNTER                      │
│ (sidebar)            │                                               │
│                      │  Allergies to avoid                           │
│ Day     [weekday ▾]  │  ┌─────────────────────────────────────────┐  │
│ Weather [cold/wet ▾] │  │ ✕ Tree nut / peanut                     │  │
│ Event   [none    ▾]  │  └─────────────────────────────────────────┘  │
│                      │  Looking for  [ anything ▾ ]   □ In a hurry   │
│ Minutes open  ▬▬●▬▬  │                                               │
│ 95                   │ ───────────────────────────────────────────   │
│ Staff on shift ▬●▬   │  WHAT WE CAN SAFELY OFFER                     │
│ 2                    │                                               │
│ Units per item ▬●▬   │  ┌─────────────────────────────────────────┐  │
│ 3                    │  │ Pain au chocolat          ● SAFE        │  │
│                      │  │ $4.75 · 6 in case · 18% chance of       │  │
│ QUEUE                │  │ running out                             │  │
│ ┌──────────────────┐ │  │ No excluded allergen in any ingredient. │  │
│ │ ✕ Latte          │ │  │ Goes well with: Latte, Cappuccino       │  │
│ │ ✕ Croissant      │ │  └─────────────────────────────────────────┘  │
│ │ ✕ Americano      │ │                                               │
│ └──────────────────┘ │  ┌─────────────────────────────────────────┐  │
│ ☑ Everyone at once   │  │ Latte                 ◐ SAFE WITH SWAP  │  │
│                      │  │ $5.25 · made to order                   │  │
│ ABLATIONS            │  │ Contains dairy, but every source can be │  │
│ ☑ Bayesian utilities │  │ swapped (milk → oat milk).              │  │
│ ☑ A* sequencing      │  │ ⚠ Swap required: milk → oat_milk        │  │
│ ☑ Feedback loop      │  └─────────────────────────────────────────┘  │
│                      │                                               │
│                      │  ┌─────────────────────────────────────────┐  │
│                      │  │ Seeded sourdough      ▲ CANNOT CONFIRM  │  │
│                      │  │ No allergen record for: poppy_seed.     │  │
│                      │  │ ASK A STAFF MEMBER.                     │  │
│                      │  └─────────────────────────────────────────┘  │
│                      │                                               │
│                      │  ▸ Why did it rule something out?             │
└──────────────────────┴───────────────────────────────────────────────┘
```

**Verdict presentation rules.**

| Verdict | Marker | Colour | Rule |
|---|---|---|---|
| Safe | ● | green | Shown first |
| Safe with substitution | ◐ | amber | Required swap always printed |
| Cannot confirm | ▲ | red | Never above a proved-safe item; "ask a staff member" |
| Unsafe | — | — | **Never rendered at all** |

Unsafe items are not shown greyed out or crossed through. They are absent.
A crossed-out item on a screen is one mis-tap from being read as available.

Every verdict carries a shape *and* a word, never colour alone — roughly 1 in
12 men has a colour vision deficiency, and this is a safety output.

**The "why" expander.** Tapping it shows the derivation straight from the rule
engine:

```
 almond_croissant --unsafe_for--> nut            [by R02_item_allergen_propagation]
   almond_croissant --contains--> almond_flour   [asserted fact]
   almond_flour --has_allergen--> nut            [by R01_allergen_inheritance]
     almond_flour --is_a--> nut_derivative       [asserted fact]
     nut_derivative --has_allergen--> nut        [asserted fact]
```

This is not a debugging feature. Staff who cannot see why a system said
something will either obey it blindly or ignore it entirely, and both are
worse than understanding it.

### 3.4 Decision — what to promise and what to do next

```
┌──────────────────────────────────────────────────────────────────────┐
│  Foot traffic is most likely medium (45% confidence). Highest        │
│  stockout risk: Butter croissant at 65%. Plan commits to restocking: │
│  Spinach & feta roll, Ham & cheese croissant, Baguette.              │
├───────────────┬───────────────┬───────────────┬──────────────────────┤
│ QUOTE THEM    │ MEAN WAIT     │ CHANCE THEY   │ SERVICE LEVEL        │
│               │               │ WALK          │                      │
│   4m 15s      │    151s       │     9%        │   ✓ within           │
├───────────────┴───────────────┴───────────────┴──────────────────────┤
│  SCHEDULE                                                            │
│                                                                      │
│  steam   ▐████████ Latte ▌▐████████ Cappuccino ▌                     │
│  bar     ▐████ Americano ▌                                           │
│  counter ▐██ Croissant ▌▐██ Tart ▌                                   │
│  oven    ▐███████████ Ham & cheese ▌                                 │
│          └────┴────┴────┴────┴────┴────┴────┴──── seconds            │
│          0   60  120  180  240  300  360  420                        │
├──────────────────────────────────────────────────────────────────────┤
│  WHAT THE PLANNER COMMITTED TO — AND DROPPED                         │
│  ┌────────────────────────────────────────┬─────────┬─────────────┐  │
│  │ Serve order o1 (2 items)               │   114.3 │ committed   │  │
│  │ Restock Ham & cheese croissant         │    18.2 │ committed   │  │
│  │ Restock Blueberry muffin               │     9.4 │ DROPPED     │  │
│  │ Restock Roast veg focaccia             │    -2.9 │ DROPPED     │  │
│  └────────────────────────────────────────┴─────────┴─────────────┘  │
│  Staff time used: 97%                                                │
└──────────────────────────────────────────────────────────────────────┘
```

Two design decisions worth noting. The quoted wait is given in **minutes and
seconds**, because "255s" is not something you say to a customer. And dropped
goals are shown alongside committed ones, with their utilities — including the
negative one. A planner that silently discards work invites the staff to
second-guess it; one that shows its reasoning invites them to disagree
productively.

### 3.5 Components — for the owner, weekly

Stockout risk as a horizontal bar chart, ordered by risk, with the percentage
printed on each bar. A single hue from light to dark, because this is
magnitude rather than category, and direct labels so nothing depends on
reading a colour against a legend. Below it, knowledge-base scale and a
predicate breakdown.

### 3.6 Compare — ablations side by side

The same scenario under each configuration, as a table plus a bar chart of
mean wait. Used in the demo to show the components earning (or not earning)
their place. Carries an explicit caption that one scenario is an anecdote and
the paired sweep is the evidence.

### 3.7 Visual system

| Token | Value | Use |
|---|---|---|
| Primary | `#257de0` | Series 1, selected states |
| Series 2–5 | `#f47230` `#00b894` `#f2a600` `#ee7fac` | Stations, categories |
| Safe | `#008a17` | Safety verdict only |
| Caution | `#f2a600` | Substitution required |
| Stop | `#ec4647` | Cannot confirm |
| Ink | `#191919` | All text, never a series colour |
| Grid | `#e4e4e4` | Axes, rules |

The categorical palette was validated with a colourblind-separation check
rather than chosen by eye; the first five hues clear the adjacent-pair
threshold used for bar and Gantt charts. Status colours are reserved and never
reused as series colours.

---

## 4. Deployment: GitHub → Streamlit

### 4.1 Pipeline

```
   developer                GitHub                  Streamlit Cloud
   ─────────                ──────                  ───────────────
   git commit                                   
   git push    ──────────▶  main branch
                              │
                              │  webhook
                              ▼
                            (optional) CI:
                            pytest + verify.py
                              │
                              ▼
                                         ────────▶ pip install -r
                                                    requirements.txt
                                                        │
                                                        ▼
                                                   streamlit run app.py
                                                        │
                                                        ▼
                                              https://<app>.streamlit.app
                                                        │
                                                        ▼
                                                  tablet on the counter
```

### 4.2 Why this topology suits a bakery

| Property | Consequence |
|---|---|
| Push to deploy | The owner never updates anything. A fix is live in ~90 seconds. |
| No server to administer | Nobody in the shop has to know what a server is. |
| Free tier is sufficient | One concurrent user, ~100 ms per interaction, 79-node network in ~200 MB. |
| Repository is the source of truth | The menu lives in `domains/cafe.yaml`; changing a recipe is a one-line commit, reviewable and revertable. |
| Rolls back by reverting | A bad menu change is `git revert`, not a database restore. |

### 4.3 Repository layout that makes this work

```
counterpoint/
├── app.py                  ← Streamlit entry point (main file path)
├── requirements.txt        ← Streamlit Cloud installs exactly this
├── counterpoint/           ← package AT THE ROOT, not src/
├── domains/cafe.yaml       ← the menu: edit this to change the shop
├── config/                 ← priors and business parameters
└── .streamlit/config.toml  ← theme
```

The package sits at the repository root rather than under `src/`
deliberately: Streamlit Cloud runs `pip install -r requirements.txt` and then
`streamlit run app.py` with no editable install step, so a `src/` layout would
require either a packaging workaround or an `-e .` line. Avoiding that is
worth more than layout purity.

### 4.4 Deploying it

1. Push the repository to GitHub.
2. At `share.streamlit.io`, create an app from the repo, **main file path
   `app.py`**.
3. There is no step three.

### 4.5 Recommended CI

```yaml
# .github/workflows/verify.yml
name: verify
on: [push, pull_request]
jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements-dev.txt
      - run: pytest -q
      - run: python verify.py --quick
```

`verify.py --quick` runs the structural and hand-off checks in about six
seconds without the evaluation sweep, which is the right granularity for a
pre-merge gate. A menu edit that breaks an allergen rule fails CI before it
reaches the counter — which, for this system, is the single most valuable
thing CI can do.

`pytest` covers the interface as well as the package. That split matters: the
demo presets once held hardcoded cafe item ids, so every preset silently
produced an empty queue on the deli domain. Every package test passed, the
reasoning was correct, and the portability demo was a dead end. Presets now
resolve items by **category** against whatever menu is loaded, and
`tests/test_app.py` fails if any preset comes back with an empty queue on any
domain.

---

## 5. Production path

What this build is not, and what a real deployment would add.

| Gap | Why it matters | Work |
|---|---|---|
| **Cross-contamination not modelled** | Shared ovens, slicers, tongs. Recipe-level reasoning is insufficient. | Contact graph over equipment; extend the rule set. **Blocker.** |
| No authentication | Anyone with the URL sees the shop's data | Streamlit auth or a reverse proxy |
| No persistence | Case counts re-entered each session | Small datastore keyed by shop and day |
| No POS integration | Manual count entry | Square/Toast API; strip personal data on ingest |
| Single tenant | One shop per deployment | Shop ID in the path; domain file per shop |
| No offline mode | Shop Wi-Fi drops | Service worker with the last decision cached read-only |
| Margins unmeasured | The evaluation's economic result turns on this | Obtain real margin and waste costs — see the technical report, §9.2 |

**Order of work.** Cross-contamination first, because it is a safety blocker.
Then real economics, because the technical report shows the system's business
case depends entirely on it. Authentication and persistence after that.
POS integration last: it is the most visible and the least urgent, and
requiring it in version one would stop the project before it started.

---

## 6. Design decisions and their rationale

| Decision | Alternative | Why this one |
|---|---|---|
| Rules in YAML, not Python | Hardcoded rules | Lets a second domain reuse them verbatim; lets a menu change be reviewed as data |
| Four-valued safety | Boolean | A boolean forces the unknown case into a bucket, and the convenient bucket is "safe" |
| Package at repo root | `src/` layout | Streamlit Cloud needs no install step |
| Decision never cached | Cache per scenario | Stale advice about stock is worse than a slower screen |
| A* capped at 12 items | Let it run | A slow answer mid-rush is worse than a good-enough one; degradation is recorded, not hidden |
| Unsafe items absent, not greyed | Show struck through | A crossed-out item is one mis-tap from being read as available |
| Shape + word, not colour alone | Colour-coded badges | ~1 in 12 men has a colour vision deficiency; this is a safety output |
| Dropped goals shown | Show committed only | A planner that silently discards work invites being overridden blindly |

---

## See also

- `docs/architecture.md` — component internals and the six hand-offs
- `docs/technical_report.md` — the full academic treatment and evaluation
- `docs/ethics_and_limitations.md` — safety analysis and deployment blockers
- `README.md` — running it
