# Evaluation protocol

> The brief: compare the integrated system with at least one simpler baseline
> and report where it helps, where it does not, and why.

Reproduce everything here with:

```bash
python run_pipeline.py --evaluate --days 200
```

## Design

**Paired.** Every configuration sees the *same* simulated day — same scenario,
same queue, same realised demand — because the day's seed drives all three.
Differences are therefore attributable to the configuration rather than to
luck, and a paired comparison detects a real effect with far fewer days than
an unpaired one.

**Ablations, not variants.** Each configuration disables exactly one thing,
holding everything else fixed, so the table reads as *what does this hand-off
buy us*.

| Configuration | What is disabled |
|---|---|
| `full` | nothing — the integrated system |
| `no_bayes_utilities` | H3: restock goals keep flat knowledge-base utilities |
| `no_search_fifo` | A*: schedule in arrival order instead |
| `no_feedback` | H5: an infeasible schedule is shipped rather than replanned |
| `greedy_planner` | branch and bound → greedy density ordering |
| `naive_par_fifo` | **the real baseline**: no planner, no search, no network |

`naive_par_fifo` restocks anything below par in a fixed order until the staff
budget runs out, and serves first come, first served. That is not a straw man —
it is an accurate description of counter service everywhere, and it is cheap,
explainable and robust. The integrated system has to beat *this*. Beating
uniform-cost search only proves the heuristic works.

**Three load regimes**, because averaging them hides both results. A planner
and a search have nothing to decide on a quiet morning.

| Regime | Orders | Staff | Stock (fraction of par) | Burst arrivals |
|---|---|---|---|---|
| `quiet` | 2–3 | 2–3 | 0.60–1.00 | 15% |
| `normal` | 3–5 | 2–3 | 0.25–0.80 | 45% |
| `rush` | 5–6 | 1–2 | 0.00–0.35 | 90% |

Order counts are capped so committed work stays inside the A* node budget;
beyond it the pipeline degrades to FIFO and the comparison stops being about
search.

## Ground truth is independent of the system's beliefs

**The principle:** if realised demand were drawn from the same network the
planner consults, the evaluation would measure self-consistency and would
report a glowing result no matter how wrong the model was about the world.

- Realised demand comes from the *generative* parameters in `config/priors.yaml`
  plus Poisson noise — an honest test of estimation.
- Customer abandonment uses an **independent logistic** in the *actual* wait
  (`GROUND_TRUTH_ABANDON`: midpoint 300 s, scale 90 s, ceiling 0.85), never
  the network's own `Abandon` CPT.

**The limit this leaves, stated plainly:** the simulator and the model share a
generative family. These experiments show the pipeline *uses* its beliefs well.
They cannot show the beliefs are *right* about a real cafe. Only a real POS
history would, and getting one is the single highest-value next step for this
project.

## Metrics

| Metric | Meaning |
|---|---|
| `lost_sales` | units demanded that could not be served |
| `waste` | unsold perishable units at close |
| `mean_wait` / `max_wait` | per-order wait, seconds |
| `breach` | 1 if `max_wait` exceeded the service level |
| `abandoned` | expected orders lost to the queue |
| `contribution` | revenue proxy: margin on sales, less waste, less abandonment |
| `unsafe` | allergen-unsafe recommendations. **Must be 0. Not a trade-off.** |

`paired_deltas` reports mean difference, standard error, a 95% normal-approximation
interval, and win/loss/tie counts. The normal approximation is adequate at a
few hundred paired days; it is not a substitute for a proper test, and this
project does not claim it is.

## Results

150 paired days × 3 regimes × 6 configurations = 2,700 runs. Full tables in
[Part 5 of `Counterpoint_Complete.ipynb`](../Counterpoint_Complete.ipynb).

### Service quality — integration wins

| Metric, rush regime | `full` | `no_search_fifo` | `naive_par_fifo` |
|---|---|---|---|
| mean wait (s) | **94.7** | 102.3 | 104.6 |
| breach rate | **0.7%** | 0.7% | 4.0% |
| breach rate, `no_feedback` | 4.0% | — | — |

Paired difference `full − no_search_fifo` on mean wait under rush:
**−7.53 s**, 95% CI (−8.69, −6.37), 124 wins / 0 losses. Against the naive
baseline: **−9.90 s**, CI (−12.12, −7.67).

The H5 feedback loop cuts the rush breach rate from 4.0% to 0.67%, and the
normal-load rate from 1.3% to 0%.

**Allergen-unsafe recommendations: 0 out of 2,700 runs.**

### Contribution — the baseline wins, and the reason matters

| Paired difference `full − naive_par_fifo` | Mean | 95% CI | Verdict |
|---|---|---|---|
| quiet | −$1.09 | (−5.26, +3.07) | not distinguishable |
| normal | −$6.30 | (−12.16, −0.43) | **naive significantly better** |
| rush | −$13.20 | (−21.74, −4.65) | **naive significantly better** |

This is reported as found. The mechanism:

| Rush regime | `full` | `naive_par_fifo` |
|---|---|---|
| restock runs | 5.45 | 6.49 |
| lost sales (units) | 119.6 | 112.8 |
| waste (units) | 20.2 | 23.8 |

The naive rule over-stocks. It wastes more and loses fewer sales. With
`gross_margin = 0.65` and `waste_fraction = 0.80`, a lost sale costs
`0.65 × price` and a wasted unit costs `(1 − 0.65) × 0.80 × price = 0.28 ×
price` — **a lost sale is 2.3× more expensive than waste**. Under those
numbers, over-stocking is the correct economic policy, and the planner's
selectivity is a liability.

The planner is maximising the utility function it was given, correctly. The
utility function encodes a margin nobody measured. **This is a result about
`config/operations.yaml`, not about the inference** — and it is the parameter a
real deployment would have to establish first. Swap in a business with thin
margins or short shelf lives and the sign of this result can change; the
machinery to test that is `economics.gross_margin`.

### Ablations

| Paired difference vs `full`, rush | Mean contribution | 95% CI |
|---|---|---|
| `no_bayes_utilities` | +$0.21 | (−2.96, +3.39) |
| `greedy_planner` | −$1.41 | (−3.99, +1.16) |
| `no_feedback` | +$2.12 | (−0.65, +4.90) |
| `no_search_fifo` | −$0.03 | (−0.06, −0.001) |

H3 demonstrably changes *which* items are restocked, but its contribution
effect is inside the noise in all three regimes. Greedy matches branch and
bound on 138 of 150 rush days.

### Summary

The search earns its place under burst load. The feedback loop earns its place
by removing service-level breaches. The knowledge base earns its place on
safety alone. **Neither the Bayesian network nor the integrated system as a
whole is shown to make more money than a clipboard** — and the evidence points
at an unmeasured margin as the reason, not at the inference.

## Component-level experiments

| Question | Where |
|---|---|
| Does VE match exhaustive enumeration? | Part 2 |
| Does likelihood weighting converge on the exact posterior? | Part 2 |
| At what parameter value does the restock decision flip? | Part 2 |
| Is the heuristic admissible? Consistent? | Part 3, `tests/test_sequencing.py` |
| How many nodes does the heuristic save? | Part 3 |
| When does sequencing help — burst vs staggered arrivals? | Part 3 |
| Where does A* stop being fast enough? | Part 3 |
| What changes when staff are removed? | Part 4 |
| Does branch and bound beat greedy? | Part 4 |
