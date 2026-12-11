# Architecture

## The design rule that holds it together

**No component imports another component.** Each imports
`counterpoint/contracts.py` and speaks only in the frozen dataclasses defined
there. Everything else follows from that:

- the hand-offs are independently testable, because each one is a function from
  one contract type to another;
- a component can be replaced without touching its neighbours;
- the pipeline is the only module that knows the components exist.

`contracts.py` depends on nothing but the standard library.

```
counterpoint/
  contracts.py          ← every component imports this, and nothing else of ours
  kr/        → emits ItemProfile, PlanningDomain inputs
  bayes/     → consumes ItemProfile, emits DemandReport
  planning/  → consumes PlanningDomain + DemandReport, emits CommittedWork
  sequencing/→ consumes CommittedWork, emits ScheduleResult
  integration/pipeline.py  ← the only module that imports all four
```

## The six hand-offs

```
          ┌──────────────────────────── H2 ─────────────────────────────┐
          │                                                             ▼
  ┌───────────────┐    H1     ┌─────────────────┐    H3    ┌────────────────────┐
  │   Knowledge   │ ────────▶ │    Bayesian     │ ───────▶ │      Planner       │
  │ representation│ bn_parents│    network      │P(stockout)│ branch and bound  │
  └───────────────┘           └─────────────────┘          └────────────────────┘
                                      ▲                              │
                                      │ H6 quoted wait               │ H4 CommittedWork
                                      │                              ▼
                               ┌──────────────────────────────────────────────┐
                               │            A* queue sequencer                │
                               └──────────────────────────────────────────────┘
                                      │
                                      └─ H5 infeasible → drop a goal → replan
```

### H1 · Knowledge base → Bayesian network

`KnowledgeBase.profiles()` returns `ItemProfile` objects whose `bn_parents`
field is **derived by forward chaining**, not written down. Rules R10–R12 map
demand tags onto parent nodes:

```yaml
- id: R10_weather_demand_parent
  if:  [["?item", has_tag, weather_sensitive]]
  then: [["?item", bn_parent, Weather]]
```

`bayes/build.py` reads that field and wires the edge. Retag `latte` in
`domains/cafe.yaml` and its demand node loses a parent and shrinks its CPT,
with no Python change. Test: `test_h1_retagging_changes_the_network_structure`.

### H2 · Knowledge base → planner

`planning/domain.py:build_domain` turns the knowledge base into a planning
model. Recipes become resource draws; `served_at` becomes a station; the
derived `restockable` tag decides which items get a restock goal and a
back-stock pool at all. Test: `test_h2_kb_tags_decide_which_restock_goals_exist`.

### H3 · Bayesian network → planner

`reweight_goals` replaces every restock goal's placeholder utility with an
expected-value calculation:

```
gain  = P(stockout) × units × price × margin
waste = (1 − P(stockout)) × units × price × (1 − margin) × waste_fraction
U     = gain − waste
```

A high stockout probability buys the restock run its staff time; a low one
loses it to the queue. Some goals come out **negative** — restocking that item
would cost more in waste than it recovers in sales, which a par-level rule
cannot express. Test: `test_h3_posterior_changes_which_goals_the_planner_commits_to`.

### H4 · Planner → A* sequencer

`committed_work` projects the plan's serve commitments onto `WorkItem`s. Orders
the planner declined are *absent*, so they never enter the search space. That
absence is the hand-off doing its job. Test:
`test_h4_uncommitted_orders_never_enter_the_search_space`.

### H5 · A* sequencer → planner · **the feedback edge**

When the best achievable schedule breaches the service level, the pipeline
returns to the planner, drops the **lowest-utility non-serving goal**, and
re-runs. Dropping that goal frees a staff member, who opens a second slot at
the bottleneck station — so the next schedule is genuinely better, not merely
re-sorted.

Queue orders are never dropped. A cafe that turns away the customer in front
of it to protect an average has misunderstood the average. Tests:
`test_h5_feedback_improves_the_schedule`,
`test_h5_never_sacrifices_a_waiting_customer`.

### H6 · A* sequencer → Bayesian network

The schedule's longest wait becomes evidence on the `QuotedWait` node, giving
`P(customer abandons)`. Not a cycle: it is a second query against the same
network, after the pipeline has finished. Test: `test_h6_quoted_wait_becomes_evidence`.

---

## Component notes

### Knowledge representation

A `(subject, predicate, object)` triple store with three indices, plus a
forward-chaining rule engine with **stratified negation** and provenance
tracking. Fourteen rules, chained to a fixpoint per stratum.

Negation semantics: `not: [P, Q]` means *(not P) and (not Q)*, each pattern
independently negated. `validate_stratification` is conservative at predicate
granularity and rejects a rule set that negates a predicate still being
derived — it caught the first version of this rule set, which overloaded
`has_tag` for both asserted allergen clearance and derived tags.

Provenance matters operationally, not just academically: when the terminal says
"not safe for a nut allergy", staff can see the derivation chain. A verdict a
human cannot audit is a verdict a human cannot safely override.

### Bayesian network

Variable elimination with a **min-fill** elimination order and **ancestral
pruning**, written from scratch over a small factor algebra. Pruning is what
keeps a 79-node network tractable: a query about one item touches that item's
sub-network and the shared traffic core, and nothing else. Full report for 24
items: ~40 ms.

Likelihood weighting is provided for approximate inference and reports
effective sample size, which exposes the method's weakness honestly. A
brute-force enumeration exists **only** to verify VE in the test suite — a
slow, obviously-correct reference is how you earn the right to trust the fast
one.

CPTs are **generated** from interpretable parameters by an ordered-logit
(proportional-odds) model rather than typed in: rows are valid by construction,
and each parameter is a claim a cafe owner can agree or disagree with. Item
demand CPTs can be re-estimated from POS history by MAP with a Dirichlet prior;
every node carries a `source` string recording its provenance.

### Search

Queue sequencing as parallel-machine scheduling with sequence-dependent setup
times. State is `(completed_set, slot_free_times, slot_configs, order_end)` —
encoding `completed` as a **set** collapses n! orderings into 2ⁿ states.

Objective is the **sum of per-order waits**, charged as the increment to each
order's running maximum so it stays additive along a path. The heuristic bounds
each incomplete order's remaining wait by the earliest possible completion of
its remaining items; admissible, and deliberately weaker than the
Smith's-rule bound available for the wrong objective. See README, "Three bugs
worth knowing about".

Measured scaling sets the production cap at 12 committed items; beyond it the
pipeline degrades to FIFO on purpose, and says so in `ScheduleResult.algorithm`.

### Planning

STRIPS actions extended with numeric resource consumption. Depth-first
**branch and bound** over sets of applicable actions, pruned by a
fractional-knapsack upper bound on staff time.

Deadlines are approximated as `staff_seconds_used / staff_count`, exact when
work divides perfectly among staff and optimistic otherwise. A full temporal
planner with per-agent timelines would remove the approximation; this is listed
as future work rather than claimed.

---

## Domain portability

The components contain no cafe-specific logic. `domains/deli.yaml` sets
`rules_file: cafe.yaml`, reusing the fourteen rules **verbatim** and changing
only the facts:

```bash
python run_pipeline.py --domain domains/deli.yaml
```

Every answer changes; no Python changes. This is the strongest available
evidence that the knowledge base encodes *counter service* rather than *this
cafe*, and it is why the rules live in YAML rather than in Python. The
Streamlit app exposes the same switch in its sidebar.

## Configuration

| File | Holds | Changes when |
|---|---|---|
| `domains/*.yaml` | Facts and rules — the knowledge base | The business changes |
| `config/priors.yaml` | Beliefs about the world: CPT parameters, discretisation bands | Evidence accumulates |
| `config/operations.yaml` | Facts about the business: margin, labour times, deadlines | The books change |

Priors and operations are separated on purpose. A prior is uncertain and gets a
sensitivity analysis; a margin is simply looked up.
