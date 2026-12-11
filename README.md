# Counterpoint

**An integrated AI decision system for a counter-service front desk.**

AAI6600 final group project. Four classical AI components — knowledge
representation, Bayesian inference, heuristic search and resource planning —
wired into one pipeline that answers a question none of them could answer
alone.

> It is 08:35 on a wet Tuesday. A customer with a nut allergy is at the
> counter, five orders are waiting, the pastry case is half empty and there is
> a catering order due at ten. Two people are working.
>
> **What do we offer them, what do we promise, what do we make first, and do we
> pull someone off the bar to restock?**

```bash
pip install -r requirements.txt
python verify.py                # ← check the whole submission (one command)
python run_pipeline.py          # the whole pipeline, one command
streamlit run app.py            # the front-desk terminal
```

**Marking this?** Run `python verify.py`. It checks every claim below against
the code — component minimums, all six hand-offs, algorithmic correctness
against independent references, the safety invariant, the test suite, the
end-to-end run, and the baseline comparison — and writes
`results/verification_report.md`. First run ≈ 4 minutes; it caches the
evaluation sweep, so **every run after that takes about 50 seconds**, nearly
all of it the test suite. A
completed report from our own run is already in `results/`.

**Reading this?** [`Counterpoint_Complete.ipynb`](Counterpoint_Complete.ipynb)
is the whole project in one notebook, already executed with outputs.

---

## Why this is one system and not four scripts

The brief's test is that *the output of one component becomes the input of
another*. Six hand-offs do that here, and one of them runs backwards.

```
          ┌─────────────────────────── H2 ──────────────────────────┐
          │                                                         ▼
  ┌───────────────┐   H1    ┌──────────────────┐   H3    ┌──────────────────┐
  │   Knowledge   │ ──────▶ │     Bayesian     │ ──────▶ │     Planner      │
  │ representation│ parents │     network      │ P(out)  │  branch & bound  │
  └───────────────┘         └──────────────────┘         └──────────────────┘
                                     ▲                            │
                                     │ H6  quoted wait            │ H4  committed work
                                     │                            ▼
                                ┌─────────────────────────────────────────┐
                                │        A* queue sequencer               │
                                └─────────────────────────────────────────┘
                                     │
                                     └── H5  infeasible → drop a goal, replan
```

| ID | Producer | Payload | Consumer | What it changes |
|----|----------|---------|----------|-----------------|
| **H1** | Knowledge base | `ItemProfile.bn_parents` | Bayesian network | Rules R10–R12 turn demand tags into network **edges**. Retag an item in YAML and the graph changes. |
| **H2** | Knowledge base | `PlanningDomain` | Planner | Recipes become action preconditions and resource draws; `restockable` decides which goals exist at all. |
| **H3** | Bayesian network | `DemandReport` | Planner | `P(stockout)` sets restock utility by expected value. Changes **which** items get restocked. |
| **H4** | Planner | `CommittedWork` | A* sequencer | Orders the planner declined never enter the search space. |
| **H5** | A* sequencer | `ScheduleResult.feasible` | Planner (**feedback**) | A breached service level makes the planner drop a back-of-house goal, freeing a station slot. |
| **H6** | A* sequencer | quoted wait | Bayesian network | The schedule's wait becomes evidence for `P(customer walks out)`. |

Every hand-off has an automated test in `tests/test_handoffs.py`, and each test
checks two things: that the payload crosses the boundary, **and that it changes
what the consumer does**. A test that only checks the first passes just as
happily when the consumer ignores the payload.

---

## Quick start

```bash
git clone <your-fork-url> && cd counterpoint
pip install -r requirements.txt

# Verification — the single command for a marker
python verify.py                          # full check (~4 min first time, ~50s after)
python verify.py --quick                  # structural checks only, ~6 seconds
python verify.py --refresh                # re-run the evaluation sweep from scratch
python verify.py --days 50                # shorter sweep (wider intervals)

# The system
python run_pipeline.py                    # one worked scenario, all four components
python run_pipeline.py --compare-search   # A* vs UCS vs BFS vs greedy vs FIFO
python run_pipeline.py --generate-data    # 540 days of synthetic POS history
python run_pipeline.py --learn            # re-estimate demand CPTs from it
python run_pipeline.py --evaluate --days 200   # the full paired ablation sweep
python run_pipeline.py --domain domains/deli.yaml   # same code, different business

pytest                                    # 132 tests, ~50 seconds
streamlit run app.py                      # the terminal
jupyter lab Counterpoint_Complete.ipynb   # the whole project, one notebook
```

### What `verify.py` checks

| § | Checks |
|---|---|
| **A** | Python version, dependencies, package imports |
| **B** | The brief's minimums: ≥30 entities / ≥10 rules, ≥6 BN nodes, ≥3 competing goals, informed **and** uninformed search — plus that the resource constraint actually binds |
| **C** | All six hand-offs, each verified to **change the consumer's behaviour**, not merely to type-check |
| **D** | Variable elimination against exhaustive enumeration; explaining-away; A\* optimality against uninformed search; heuristic admissibility on sampled instances; A\* never losing to FIFO; branch and bound ≥ greedy; domain portability |
| **E** | The safety invariant: no unsafe recommendation, universal (not existential) substitution, fail-closed on unknown ingredients, auditable verdicts |
| **F** | The full pytest suite (108 package + 24 interface tests) |
| **G** | End-to-end execution in one call and via the CLI |
| **H** | The paired evaluation sweep and the baseline comparison |

Output: a console report, `results/verification_report.md` (human-readable),
`results/verification.json` (machine-readable), and the cached sweep in
`results/evaluation_raw.csv`. Exit code is 0 on success, so it works in CI.

One deliberate design decision: **the baseline-comparison check passes as long
as the comparison exists and is reported**, not as long as the integrated
system wins. Our finding is that on contribution it does *not* win (see
Headline results below), and a verification script that failed on an honest
negative result would be worthless.

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the
   repo with **main file path** `app.py`.
3. Nothing else to configure — `requirements.txt` is at the root and the
   package sits at the repository root, so no editable install is needed.

---

## What each component does

| Component | Role here | Implementation | Minimum required / actual |
|---|---|---|---|
| **Knowledge representation** | What can we safely serve, and what substitutes for what | Triple store + forward-chaining production rules with **stratified negation** | ≥30 entities / **99**; ≥10 rules / **14** |
| **Bayesian network** | What is likely to run out before the peak | Hand-written **variable elimination** (min-fill order, ancestral pruning) + likelihood weighting | ≥6 nodes / **79**; ≥2 queries / **3**; sensitivity analysis **✓** |
| **Search** | What order to make the queue in | **A\*** over parallel-machine schedules with a domain-specific admissible heuristic, vs UCS/BFS/greedy/FIFO | informed + uninformed **✓**; admissibility argument **✓** |
| **Planning** | What to commit to and what to give up | STRIPS actions with **numeric resources**, utility **branch and bound** with a fractional-knapsack bound | ≥3 competing goals / **13**; resource analysis **✓** |

No component's core reasoning is delegated to a library. `numpy`/`pandas` do
arithmetic and tables; `PyYAML` parses; `streamlit`/`altair`/`matplotlib` draw.
The inference, the search and the planner are all in this repository.

---

## Repository layout

```
counterpoint/
├── verify.py                   ★ one-command verification for a marker
├── Counterpoint_Complete.ipynb ★ the whole project in one executed notebook
├── app.py                      Streamlit front-desk terminal (the "one interface")
├── run_pipeline.py             one-command CLI entry point
├── results/                    saved verification + evaluation output (cached)
├── domains/
│   ├── cafe.yaml               THE KNOWLEDGE BASE — facts + 14 production rules
│   └── deli.yaml               a second business, reusing the same rules
├── config/
│   ├── priors.yaml             Bayesian priors, generated CPTs, discretisation bands
│   └── operations.yaml         business parameters (margin, labour, deadlines)
├── counterpoint/
│   ├── contracts.py            ★ typed data contracts for all six hand-offs
│   ├── kr/                     triple store, rule engine, query API
│   ├── bayes/                  factors, VE, sampling, CPT learning, sensitivity
│   ├── sequencing/             state space, heuristics, A*/UCS/BFS/greedy/FIFO
│   ├── planning/               STRIPS + resources, branch and bound, domain builder
│   ├── integration/pipeline.py ★ the orchestrator and the H5 feedback loop
│   ├── evaluation/             ground-truth simulator, baselines, paired sweeps
│   └── data/synthetic.py       synthetic POS generator (no personal data)
├── tests/                      132 tests: one per hand-off, plus interface tests
├── tools/build_notebooks.py    regenerates the notebook (it is a build artefact)
├── tools/build_report_pdf.py   renders docs/*.md to submittable PDFs
└── docs/                       problem statement, architecture, ethics, AI use
```

### The notebook

**There is one notebook: `Counterpoint_Complete.ipynb`.** All five parts in a
single file, committed with outputs, so nothing has to be run to read it.

Its first cell is a **setup cell that finds the project by itself** — there is
no path to edit and no cell to configure:

| Where you open it | What happens |
|---|---|
| **Google Colab** | Upload `counterpoint-aai6600.zip` to Drive *or* to the file pane, Run All. The cell mounts Drive if needed, finds the zip, unpacks it, installs what's missing. |
| **VS Code / JupyterLab**, notebook inside the project | Found immediately; nothing to unpack. |
| **Anywhere**, with the zip beside the notebook | Unpacks it and continues. |

The search runs in priority order — this folder, then a zip you placed beside
the notebook, then nearby folders, then Drive — so a deliberate placement
always beats an old copy lying around. It prints where it looked and what it
found.

The notebook is **generated** by `tools/build_notebooks.py`; edit that, not the
`.ipynb`:

```bash
python tools/build_notebooks.py --execute   # rebuild and run it
python tools/build_notebooks.py --all       # also emit the five parts separately
```

---

## Headline results

`python run_pipeline.py --evaluate --days 150` — 150 paired days × 3 load
regimes × 6 configurations (2,700 runs). Each configuration sees the identical
scenario, queue and realised demand, so differences are attributable to the
configuration rather than to luck.

**Where integration helps**

- **A\* cuts customer wait against FIFO in every regime.** Under rush load, 7.5 s
  of mean wait (95% CI −8.7 to −6.4 s; A\* wins 124 days, loses 0). Against the
  naive baseline, 9.9 s. A\* expands 2–3× fewer nodes than uniform-cost search
  for the identical optimal cost.
- **The H5 feedback loop cuts service-level breaches six-fold** under rush,
  from 4.0% of days to 0.67%, and to zero under normal load. This is the
  clearest attributable effect of any single hand-off.
- **Zero allergen-unsafe recommendations in 2,700 runs** — from the knowledge
  base being four-valued and fail-closed, not from the integration.

**Where it does not — including one result that goes against the system**

- **The naive par-level + FIFO baseline significantly *beats* the integrated
  system on contribution**: by $13.2/day under rush (95% CI −21.7 to −4.7) and
  $6.3/day under normal load (CI −12.2 to −0.4). Both intervals exclude zero.
  This is not noise and it is not rounded away here.

  The cause is specific and worth stating. The naive rule restocks more
  aggressively (6.5 vs 5.4 runs under rush), so it carries more waste (23.8 vs
  20.2 units) but suffers fewer lost sales (112.8 vs 119.6). Under the assumed
  65% gross margin a lost sale costs 0.65 × price while a wasted unit costs
  0.28 × price — **a lost sale is 2.3× more expensive than waste**, so
  over-stocking is simply the right economic call, and the planner's more
  selective restocking loses money by being selective.

  The planner is correctly maximising the utility function it was given. The
  utility function encodes a margin nobody measured. That is a finding about
  **the economic parameters, not about the inference** — and it is the single
  most important thing a real cafe would need to pin down before deploying
  any of this.

- **On quiet mornings the naive baseline is statistically indistinguishable**
  from the full system, and it is simpler, faster and easier to explain. A cafe
  without a rush should not deploy this.
- **The Bayesian hand-off (H3) demonstrably changes *which* items get
  restocked, but its contribution effect is inside the noise** in all three
  regimes (rush +$0.2/day, CI −3.0 to +3.4). The posteriors are doing
  something; the evidence that it pays is not there.
- **Branch and bound finds the same plan as greedy density ordering** on 138 of
  150 rush days. The optimality guarantee is real and rarely needed.

**The summary.** This system makes customers wait less and keeps the counter
inside its service level. On the evidence collected here it does **not** make
more money than a clipboard, and the reason is a margin assumption rather than
anything about the AI.

Part 5 has the full tables, the paired intervals and the discussion.

---

## Four bugs worth knowing about

Kept in the history and reproduced in the notebooks, because they are more
instructive than the working code.

1. **The search optimised the wrong thing.** The objective was the sum of
   *item* completion times (which admits a sharp Smith's-rule bound); the report
   showed per-*order* wait. On ~12% of instances A\* came out **behind plain
   FIFO** on the metric being reported, by up to 71 s. Fixed by making the
   search objective the reported metric and accepting a weaker heuristic.
   Part 3 reproduces it; `test_astar_never_loses_to_fifo` prevents it.

2. **The planner was a rubber stamp.** Staff time was budgeted across the whole
   service window, so every goal was affordable, nothing competed, and the
   planner "chose" all 13 goals at 24% utilisation. The budget is now the time
   until the **peak**, which is what a restock run is actually racing.
   `test_resources_actually_bind` prevents it.

3. **Conditional allergen safety was existential, not universal.** The rule said
   "some source of this allergen can be swapped". A latte's only dairy is milk,
   which has substitutes — fine. A croissant has milk *and* butter, and butter
   has none. The existential rule would have called the croissant safe-with-a-swap
   and handed it to a dairy-allergic customer. Rewritten as two rules using
   stratified negation; `test_conditional_safety_is_universal_not_existential`
   prevents it.

4. **The demo presets were dead on the second domain.** They held hardcoded cafe
   item ids, so on `domains/deli.yaml` every preset resolved to an empty queue
   and the button appeared to do nothing. The engine was fine and all 108
   package tests passed; what was broken was the only path by which anyone could
   *see* the portability claim. Presets now resolve items by **category** against
   whatever menu is loaded — the overload preset even finds each domain's
   bottleneck station — and `tests/test_app.py` fails if any preset returns an
   empty queue on any domain. This one is why the interface has tests at all.

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/technical_report.md`](docs/technical_report.md) | **The academic technical report** (APA 7th citations) — also rendered as `technical_report.pdf` |
| [`docs/system_design.md`](docs/system_design.md) | **Backend and frontend design** — how it runs in a bakery, with interface wireframes and the GitHub → Streamlit deployment |
| [`docs/problem_statement.md`](docs/problem_statement.md) | The one-paragraph problem statement the brief requires |
| [`docs/architecture.md`](docs/architecture.md) | Component design, data contracts, domain portability |
| [`docs/from_assignment_to_system.md`](docs/from_assignment_to_system.md) | **Required report section** — what each original assignment did, what changed, why |
| [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) | Paired design, regimes, metrics, what the experiments cannot show |
| [`docs/ethics_and_limitations.md`](docs/ethics_and_limitations.md) | Allergen safety, labour pacing, data privacy, scaling limits |
| [`docs/ai_use_statement.md`](docs/ai_use_statement.md) | **Required report section** — tools used and for what |

---

## Data and privacy

All data is **synthetic**, generated by `counterpoint/data/synthetic.py` from
documented parameters. No real customer, staff or transaction data is used, and
none is required to run anything here. If you connect a real POS export, strip
loyalty identifiers and card fragments first — see
[`docs/ethics_and_limitations.md`](docs/ethics_and_limitations.md).

## Licence

MIT — see [`LICENSE`](LICENSE).
