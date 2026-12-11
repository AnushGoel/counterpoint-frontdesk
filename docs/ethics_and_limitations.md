# Ethics, limitations and reflection

> The brief asks for risks **specific to this system**, with mitigations — not
> a generic AI ethics statement.

## 1. Allergen advice is the serious one

Everything else here degrades gracefully. A bad schedule means a slow morning.
A bad allergen verdict means an ambulance.

**The risk.** A system that confidently reports "nut free" because the
knowledge base has no record of nuts is more dangerous than no system at all,
because it replaces a staff member's caution with a screen's certainty. The
failure is silent: the output looks identical whether the knowledge base
*knows* an item is safe or merely *fails to know* that it is not.

**What is implemented.**

| Mitigation | Where |
|---|---|
| **Four-valued verdict.** SAFE / SAFE_WITH_SUBSTITUTION / UNSAFE / **UNKNOWN**. A boolean forces the unknown case into a bucket, and the convenient bucket is "safe". | `contracts.SafetyVerdict` |
| **Fail-closed by affirmative clearance.** An ingredient is treated as allergen-free only if it is *listed* as cleared. Anything uncharacterised taints its item, and the verdict becomes UNKNOWN — "cannot confirm, ask staff". Closed-world absence is never read as a safety guarantee. | rule R13, `allergen_cleared` |
| **Universal, not existential, substitution.** An item is safe-with-a-swap only if **every** source of the allergen can be swapped. The existential version would have called a butter croissant dairy-safe. | rules R04a/R04b |
| **UNKNOWN is never servable.** `SafetyAnswer.servable` excludes it, and the recommender never ranks an UNKNOWN item above a proved-safe one. | `kr/queries.py`, `pipeline.recommend` |
| **Auditable derivations.** The terminal shows the inference chain behind any verdict. A verdict a human cannot audit is one they cannot safely override. | `RuleEngine.explain` |
| **Zero-unsafe is a test, not a metric.** `test_no_unsafe_recommendation_is_ever_returned` runs every allergen against every scenario. It is not traded off against anything. | `tests/test_handoffs.py` |

**What is not implemented, and must be before any real use.**

- **Cross-contamination is not modelled.** Shared ovens, shared slicers, flour
  dust, one pair of tongs. `oat_milk` is cleared in the cafe domain as a
  modelling simplification; real oats carry a gluten cross-contact risk. A
  deployment needs a contact graph over equipment and surfaces, not just a
  recipe graph.
- **The knowledge base trusts its supplier data.** A reformulated product with
  an unchanged name silently invalidates every verdict about it. Real use needs
  a supplier-spec refresh cycle and a staleness flag per item.
- **It should never answer the customer directly.** The system advises the
  staff member, who remains responsible. A customer-facing kiosk would remove
  the human check that catches exactly the cases the model cannot see — the
  severity of the allergy, the regular who always asks twice, the day the
  delivery came in different.
- **A language model must never be the thing asserting safety.** If a natural
  language front end is added, it may only parse the request into a
  `CustomerRequest` and verbalise the knowledge base's answer. The verdict
  itself comes from the rules, which fail closed and can be audited. This is
  both a safety position and the right engineering.

## 2. Algorithmic pacing of staff work

**The risk.** The sequencer tells a person what to make next, and the planner
decides when they get pulled off the bar to restock. That is a schedule for a
human being, produced by software, optimised for throughput. Systems like this
have a documented tendency to ratchet: the optimised pace becomes the expected
pace, slack disappears, and the measure becomes the target.

**Mitigations.** `productive_fraction` (0.70) explicitly reserves nearly a
third of staff time for the interruptions, cleaning and conversation the model
does not represent, and it is a configuration value a manager can raise rather
than a constant buried in code. The system produces a *recommended* order, not
an instruction, and the UI shows reasoning rather than a bare directive.

**Unresolved.** Nothing in the code stops an owner lowering
`productive_fraction` to 0.95 and using the model's output as a productivity
baseline. That is a governance problem, not a software one, and it should be
named in a deployment agreement rather than assumed away.

## 3. The fairness of optimising an average

The sequencer minimises **mean** per-order wait. Measured in testing: on some
instances it reduces the mean while *increasing* the worst single wait. The
customer who waits longest is systematically likely to be the one with the
most complex order — which in this menu correlates with dietary substitutions.

**A system that quietly makes allergic customers wait longer in order to
improve an average is doing something wrong**, even though every individual
step is optimal. Mitigations available but not implemented: optimise max wait
instead of mean, add a fairness penalty on the variance, or cap the per-order
wait as a hard constraint rather than a reported metric. The evaluation
reports both mean and max so the trade is visible rather than hidden.

## 4. Data and privacy

- **All data here is synthetic**, generated from documented parameters
  (`counterpoint/data/synthetic.py`). No real customer, staff or transaction
  data is used, and none is needed to run anything in this repository.
- **A real POS export is personal data.** Loyalty identifiers, card fragments
  and timestamped purchase sequences re-identify individuals easily. Any real
  history must be stripped to `(date, item, units, transaction count)` before
  it comes near this repository.
- **Allergy disclosures are health data.** The system takes an allergen
  restriction as a transient, in-memory `CustomerRequest`. It is never
  persisted, logged or associated with a customer record, and it must stay that
  way: a cafe does not need a database of its customers' medical conditions.

## 5. Where the model is wrong about the world

Stated plainly, because an evaluation that does not say what it cannot show is
not an honest evaluation.

| Limitation | Consequence |
|---|---|
| **The simulator shares the model's generative family.** Realised demand is drawn from the same ordered-logit structure the network assumes. The experiments show the pipeline *uses* its beliefs well; they cannot show the beliefs are *right* about a real cafe. Only a real POS history would. | The headline results are an upper bound on real-world performance. |
| **Most CPTs are elicited, not measured.** Only item-demand tables are learned. `Stockout` and `Abandon` are author judgement throughout. | The sensitivity analysis exists for this reason, and Part 2 locates the value at which the restock decision flips. |
| **Economic parameters are plausible, not measured.** Margin, waste fraction and abandonment cost are stand-ins. | Contribution figures are directional only. Treated as measured, they would be the weakest link in the project. |
| **Deadlines use pooled staff time ÷ head count.** Exact when work divides perfectly among staff, optimistic otherwise. | Plans may be slightly over-committed near a deadline. A temporal planner with per-agent timelines would fix it. |
| **Search is capped at 12 committed items.** Beyond that the pipeline degrades to FIFO (measured: 13 items runs to 5.7 s worst case, 15 blows the node limit). | A genuinely busy cafe exceeds this. Beam search or a rolling horizon would be the next step. |
| **Forward chaining is naive, not semi-naive.** Fine at ~700 facts; quadratic-ish at 10⁶. | Fine for one menu, wrong for a chain. |
| **One-at-a-time sensitivity cannot see interactions.** | Stated rather than solved. |

## 6. Reflection — what we would do differently

1. **Write the metric before the optimiser.** The search bug (optimising item
   completion while reporting order wait) existed because the objective was
   chosen for the heuristic it admitted rather than for the question being
   asked. The sharp bound was the reason the wrong objective survived review.
2. **Make the constraint bind before trusting the planner.** A planner that
   achieves every goal is not planning. `test_resources_actually_bind` now
   fails if the staff budget covers every action — that test should have
   existed before the planner did.
3. **Test that a hand-off changes behaviour, not that it type-checks.** Three
   of the six hand-off tests originally only confirmed the payload arrived.
   They passed when the consumer ignored it.
4. **Be suspicious of a component with no measurable benefit.** The Bayesian
   network is the most sophisticated piece here and the one whose business
   case the evaluation does not establish. The honest conclusion is that it
   changes decisions demonstrably and that we could not show those changed
   decisions pay — not that it must be helping somewhere we did not look.
