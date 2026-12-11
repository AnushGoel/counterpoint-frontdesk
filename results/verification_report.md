# Counterpoint — verification report

**Verdict: PASS** — 34 passed, 0 failed, 0 skipped, in 51.1s.

Generated 2026-12-11T01:20:27+00:00 · Python 3.13.18 · Linux-6.18.44-fc-v1523-x86_64-with-glibc2.39

Reproduce with `python verify.py`.


## A. ENVIRONMENT

| Check | Result | Detail |
|---|---|---|
| Python version | PASS | Python 3.13.18 (requires >= 3.10) |
| Required dependencies | PASS | core dependencies present (numpy 2.5.3, pandas 3.0.5, yaml 6.0.3) |
| Package imports | PASS | counterpoint 1.0.0 imports cleanly |

## B. COMPONENT MINIMUMS REQUIRED BY THE BRIEF

| Check | Result | Detail |
|---|---|---|
| KR: >= 30 entities and >= 10 rules | PASS | Knowledge representation meets the stated minimums |
| KR: inference, not lookup | PASS | KB performs multi-hop inference, not lookup |
| BN: >= 6 nodes with justified structure | PASS | Bayesian network meets the stated minimums |
| BN: CPT sources documented | PASS | Every CPT records its provenance |
| Planning: >= 3 competing goals | PASS | Planner has at least three competing goals |
| Planning: resource constraint binds | PASS | Resource constraint genuinely binds |
| Search: informed + uninformed implemented | PASS | Both an informed and an uninformed search are implemented |

## C. HAND-OFFS  (payload crosses AND changes the consumer)

| Check | Result | Detail |
|---|---|---|
| H1  KR -> Bayesian network | PASS | H1 KR -> BN: KB tags determine the network's edges |
| H2  KR -> planner | PASS | H2 KR -> planner: derived tags decide which goals exist |
| H3  Bayesian network -> planner | PASS | H3 BN -> planner: posteriors change what is committed |
| H4  planner -> A* sequencer | PASS | H4 planner -> search: commitments define the search space |
| H5  A* sequencer -> planner  (FEEDBACK) | PASS | H5 search -> planner: infeasibility forces a better plan |
| H6  A* sequencer -> Bayesian network | PASS | H6 search -> BN: quoted wait becomes evidence |

## D. ALGORITHMIC CORRECTNESS (checked against references)

| Check | Result | Detail |
|---|---|---|
| BN: variable elimination vs exhaustive enumeration | PASS | Variable elimination matches exhaustive enumeration (worst difference 1.11e-16) |
| BN: explaining-away behaviour | PASS | Network reproduces explaining-away (a known qualitative behaviour) |
| Search: A* optimal (agrees with uninformed search) | PASS | A* reaches the same optimal cost as uninformed search, expanding 2.6x fewer nodes |
| Search: heuristic admissible on sampled instances | PASS | Heuristic never exceeded the true optimal cost on 8 instances |
| Search: A* never loses to the FIFO baseline | PASS | A* never loses to FIFO on the metric it optimises |
| Planning: branch and bound >= greedy | PASS | Branch and bound never scores below greedy |
| Portability: same rules, different domain | PASS | A second business runs on the same rules, no code change |

## E. SAFETY INVARIANT  (no acceptable trade-off)

| Check | Result | Detail |
|---|---|---|
| No unsafe recommendation is ever returned | PASS | No unsafe recommendation across 6 allergens (36 recommendations checked) |
| Conditional safety is universal, not existential | PASS | Substitution relief requires EVERY allergen source to be swappable |
| Fails closed on an uncharacterised ingredient | PASS | An uncharacterised ingredient yields UNKNOWN, never SAFE |
| Allergen verdicts are auditable | PASS | Every verdict exposes its derivation chain |

## F. AUTOMATED TEST SUITE

| Check | Result | Detail |
|---|---|---|
| pytest tests/ (includes one test per hand-off) | PASS | All tests pass |

## G. END-TO-END EXECUTION  (the brief's one-command requirement)

| Check | Result | Detail |
|---|---|---|
| Pipeline in one call | PASS | Full pipeline runs in a single call (73 ms) |
| Command-line entry point | PASS | `python run_pipeline.py` completes successfully |

## H. EVALUATION vs A SIMPLER BASELINE

| Check | Result | Detail |
|---|---|---|
| A* reduces customer wait vs FIFO | PASS | A* significantly reduces customer wait in 3/3 regimes |
| H5 feedback reduces service-level breaches | PASS | Feedback loop lowers the rush breach rate (0.0400 -> 0.0067) |
| Zero unsafe recommendations across the sweep | PASS | Zero allergen-unsafe recommendations across 2700 runs |
| Honest baseline comparison reported | PASS | Baseline comparison present and reported (see README 'Headline results') |
