# Counterpoint: An Integrated AI Decision System for Counter-Service Food Retail

**AAI6600 — Final Group Project · Technical Report**

*[Team members and student numbers] · [Institution] · [Date]*

> *Draft for team review. Every number in this report is produced by the
> accompanying repository and can be regenerated with `python verify.py`.
> Before submission, complete the authorship details above, fill in Appendix B
> (From Assignment to System) and the AI Use Statement, and satisfy yourselves
> that you can defend every claim made here. Delete this note.*

---

## Abstract

Small independent food businesses make consequential operational decisions in
seconds, under time pressure, using knowledge held informally in one or two
people's heads. This project asks whether four classical artificial
intelligence techniques — knowledge representation, probabilistic reasoning,
heuristic search and automated planning — can be integrated into a single
decision support system for a bakery-café counter, and whether that
integration earns its complexity. We built Counterpoint, a system in which the
output of each component becomes the input of another across six explicit
hand-offs, including a feedback edge from the scheduler back into the planner.
A declarative knowledge base of 14 production rules derives 320 facts from 341
asserted ones and supplies the structure of a 79-node Bayesian network;
posterior stockout probabilities set the utilities of competing planning
goals; the planner's commitments define the state space of an A* scheduler;
and the scheduler's verdict on feasibility returns to the planner, which
sacrifices a lower-value goal and replans. We evaluated the system against a
naïve par-level-and-first-come-first-served baseline over 150 paired simulated
days in each of three load regimes. The integrated system significantly
reduced mean customer waiting time in every regime (7.53 s under rush load,
95% CI [−8.69, −6.37], winning 124 of 124 non-tied days), reduced
service-level breaches six-fold, and produced no allergen-unsafe
recommendation in 2,700 runs. It did not, however, outperform the baseline
economically: the naïve rule generated significantly greater contribution
under both normal (−$6.29/day, 95% CI [−12.16, −0.43]) and rush
(−$13.20/day, 95% CI [−21.74, −4.65]) conditions. We trace this result to the
assumed gross margin rather than to any component's reasoning, and argue that
locating it is more useful than a favourable result would have been.

**Keywords:** knowledge representation, Bayesian networks, heuristic search,
automated planning, system integration, decision support, food allergy safety

---

## 1. Introduction

### 1.1 Motivation

Artificial intelligence coursework tends to present its techniques in
isolation. A search algorithm finds a path through a grid; a Bayesian network
diagnoses a textbook disease; a planner stacks blocks. Each exercise is
tractable precisely because it has been stripped of the context that makes
real decisions difficult. Russell and Norvig (2021) observe that the agent
abstraction exists to reunite these fragments, yet most teaching leaves the
reunification as an exercise.

Real decisions do not arrive pre-decomposed. Consider a concrete moment. It is
08:35 on a wet Tuesday in a small bakery-café. A customer at the counter has
disclosed a nut allergy and wants something sweet. Five orders are waiting.
The pastry case is half empty and the morning peak has not yet arrived. A
catering order is due at ten. Two people are working. The staff member at the
till must decide, in the time it takes to make eye contact, what to recommend,
what waiting time to promise, what order to make the queued items in, and
whether to send their only colleague to restock the case.

Each of those four questions belongs to a different branch of artificial
intelligence, and none of them can be answered well in isolation. Whether an
item is safe is a question of inference over a taxonomy of ingredients and
allergens. Whether it will still be available at nine is a question of
probability. Which jobs to do is a question of planning under resource
scarcity. What order to do them in is a question of combinatorial search. The
answers are coupled: the probability of a stockout determines whether
restocking is worth a person's time, and whether a person is restocking
determines how quickly the queue can be served.

### 1.2 Research questions

This project addresses three questions.

**RQ1 (Integration).** Can four independently developed AI components be
connected so that each one's output demonstrably changes another's behaviour,
rather than merely being passed to it?

**RQ2 (Benefit).** Does the integrated system outperform a simple, explainable
baseline of the kind a small business would plausibly already use?

**RQ3 (Safety).** Can a knowledge-based component provide allergen guidance
that is safe by construction rather than safe on average?

### 1.3 Contributions

1. An integrated system with six documented hand-offs, each covered by an
   automated test that verifies not only that data crosses the boundary but
   that it alters the consumer's behaviour (Section 6).
2. A four-valued, fail-closed allergen reasoning scheme in which closed-world
   absence of evidence is never interpreted as a safety guarantee
   (Section 5.1).
3. A paired, regime-stratified evaluation against a realistic baseline,
   including a result unfavourable to the system we built, with its cause
   isolated to a specific modelling parameter (Sections 8 and 9).
4. A reproducible artefact: 132 automated tests, a 34-check verification
   script, and a cached evaluation sweep, all runnable from one command.

### 1.4 Scope

Counterpoint is a decision support system. It advises a human operator who
retains responsibility for every decision. It is not an autonomous agent, it
does not interact with customers directly, and — for reasons set out in
Section 11 — we argue it should not.

---

## 2. Background and Related Work

### 2.1 Knowledge representation and rule-based inference

The distinction that matters here is between *lookup* and *inference*. A
dictionary keyed by product name answers "what does the almond croissant
contain?" but cannot answer "what is unsafe for a nut allergy?" without a
bespoke procedure per question. Brachman and Levesque (2004) frame knowledge
representation as a trade between expressive power and tractable reasoning;
for a menu-sized domain the tractable end of that spectrum suffices, and the
gain over a lookup table is decisive.

We represent knowledge as subject–predicate–object triples and forward-chain
to a fixpoint. The semantics required for non-circular negation is *stratified
negation*, developed for deductive databases by Apt et al. (1988) and standard
in the Datalog literature (Abiteboul et al., 1995): a rule may negate a
predicate only once that predicate's derivation is complete. Section 5.1
describes how this constraint reshaped our rule set.

### 2.2 Probabilistic reasoning

Bayesian networks compactly factorise a joint distribution over discrete
variables, exploiting conditional independence for tractable inference (Pearl,
1988; Koller & Friedman, 2009). Variable elimination is a special case of
bucket elimination (Dechter, 1999), with cost governed by the induced width of
the elimination ordering; finding an optimal ordering is NP-hard, so
heuristics such as minimum-fill are standard. For parameter estimation we use
MAP under a Dirichlet prior — the conjugate choice for multinomial CPTs, which
behaves sensibly when a parent configuration is observed rarely or never
(Koller & Friedman, 2009).

### 2.3 Heuristic search and scheduling

A* is optimal when its heuristic is admissible, never overestimating remaining
cost (Hart et al., 1968). The difficulty in a novel domain is rarely the
algorithm; it is constructing a heuristic that is both admissible and
informative, and establishing which of the two a given construction actually
has.

Our problem is parallel-machine scheduling with sequence-dependent setup
times, classified in the notation of Graham et al. (1979) and treated
comprehensively by Pinedo (2016). One classical result is directly relevant:
Smith (1956) showed that sequencing by shortest processing time minimises the
sum of completion times on a single machine, yielding a strong lower bound for
a relaxation of our problem — though, as Section 5.3 recounts, for the wrong
objective.

### 2.4 Automated planning under resource constraints

STRIPS (Fikes & Nilsson, 1971) models actions as preconditions and add/delete
effects over ground literals. It has no notion of numeric resources, yet
resource contention is the entirety of the café decision: the question is
never whether restocking is possible but what is given up to do it. Ghallab et
al. (2004) survey the extensions admitting numeric fluents, which is the
direction we take. Because our goals compete and cannot all be achieved, the
problem is better framed as utility maximisation under a budget than as
reachability — connecting to decision-theoretic planning and the value of
information (Howard, 1966), identified as future work in Section 12.

### 2.5 Algorithmic management, measurement, and allergy

A system that sequences work also paces the people doing it. Kellogg et al.
(2020) synthesise the literature on algorithmic workplace control, identifying
mechanisms by which algorithmic direction becomes algorithmic discipline.
Strathern's (1997) formulation of what is now called Goodhart's law bears
directly on a system optimising mean waiting time. Both are revisited in
Section 11.

Gupta et al. (2019) estimate that 10.8% of US adults have a convincing food
allergy and that 51.1% of those have experienced a severe reaction. This is
the empirical basis for treating allergen guidance as the system's
highest-stakes function: a frequent query with a low-probability,
high-severity failure mode, answered under time pressure by whoever is on
shift.

---

## 3. Problem Formulation

### 3.1 Problem statement

The decision-maker is the front-of-house staff member working the counter of a
small independent bakery-café during the morning rush. Standing at the till
with a queue in front of them, they face four interlocking decisions in the
space of a few seconds: what to recommend to the customer in front of them,
including whether it is safe given a stated allergy; what waiting time to
promise; what order to make the queued items in; and whether to divert their
only colleague from the espresso bar to restock the pastry case before the
08:30 peak. The system knows with certainty the menu and its recipes — which
items contain which ingredients, which ingredients carry which allergens, what
substitutes for what, how long each item takes and at which station, each
item's shelf life and par level, and the current count in the display case.
What is uncertain is demand: how busy the next ninety minutes will be, which
items will sell out before the peak ends, and whether a customer quoted a
four-minute wait will stay or leave — none of which is determined by, but all
of which is informed by, the day of week, the weather, whether the farmers'
market is on, and the depth of the queue. What is limited is everything that
matters: two pairs of hands for the twenty-five minutes before the peak, one
espresso machine, one steam wand, two oven slots, finite back-stock, and a
service-level commitment that no customer waits longer than five minutes. The
four goals — serve the queue, restock the case, prepare the pre-booked
catering order, and keep every quoted wait under the service level — cannot
all be met. The system's task is to decide, explicitly and defensibly, which
to forgo.

### 3.2 Agent specification

Following the PEAS framework (Russell & Norvig, 2021), Counterpoint is a
utility-based agent:

| Element | Specification |
|---|---|
| **Performance measure** | Mean and maximum customer wait; service-level breach rate; lost sales; waste; contribution; **zero allergen-unsafe recommendations** |
| **Environment** | The counter during service: partially observable, stochastic, sequential, dynamic, discrete-in-decision, single-agent |
| **Actuators** | Item recommendations with safety verdicts; a quoted waiting time; a processing order for queued work; restock and preparation commitments |
| **Sensors** | Point-of-sale entries, display-case counts, queue depth, clock, day type, weather, local-event calendar |

The environment characterisation does real explanatory work. *Partially
observable* and *stochastic* is why a probabilistic component is required
rather than a lookup of historical averages. *Sequential* and resource-limited
is why a planner is required rather than a greedy rule. These are the
justifications the architecture rests on, not post-hoc rationalisations of a
technique list.

Each of the four sub-problems maps onto exactly one technique and resists the
others. Allergen safety requires multi-hop inference over a taxonomy and a
universally quantified claim about substitutability — not a probability and
not a search. Stockout risk is genuinely uncertain with several interacting
observable causes and no deterministic rule, so it is not derivable from the
knowledge base. The restock decision is a choice among competing goals under a
hard budget, where each goal's value depends on the probability above. And the
processing order is an NP-hard combinatorial problem with sequence-dependent
setup times, expressible neither as a rule nor as a probability.

---

## 4. System Architecture

### 4.1 Design principle

The architecture rests on a single rule: **no component imports another
component.** Each imports a shared module of frozen data classes and speaks
only in those types. Three consequences follow. Each hand-off becomes a
function from one contract type to another and is therefore independently
testable. Any component can be replaced without touching its neighbours. And
only one module — the pipeline — knows that all four components exist.

### 4.2 The six hand-offs

The dataflow is shown in Figure A1 (Appendix A). Each edge carries one
contract type:

| ID | From → To | Payload, and what it changes in the consumer |
|:---|:----------------------------|:-------------------------------------------------------|
| H1 | Knowledge base → Bayesian network | *ItemProfile.* Fixes the network's edge set and CPT dimensionality. |
| H2 | Knowledge base → Planner | *PlanningDomain.* Fixes which goals and resource pools exist. |
| H3 | Bayesian network → Planner | *DemandReport.* Fixes which items are restocked. |
| H4 | Planner → Sequencer | *CommittedWork.* Fixes the search state space. |
| H5 | Sequencer → Planner | *ScheduleResult.* Triggers goal sacrifice and replanning. |
| H6 | Sequencer → Bayesian network | *Quoted wait.* Conditions the abandonment estimate. |

H5 is the architecturally interesting edge because it runs backwards. When the
scheduler reports that the best achievable schedule breaches the service
level, control returns to the planner, which drops its lowest-utility
*non-serving* goal and replans. Dropping that goal frees a staff member, who
opens a second slot at the bottleneck station, so the resulting schedule is
genuinely better rather than merely re-sorted. Queued orders are never
dropped: a café that turns away the customer in front of it in order to
protect an average has misunderstood the average.

---

## 5. Component Design and Implementation

No component's core reasoning is delegated to a library. Numerical and tabular
libraries perform arithmetic and data handling; parsing and visualisation use
standard packages. The inference engine, the variable elimination procedure,
the search algorithms and the planner are implemented in full within the
project.

### 5.1 Knowledge representation

**Representation.** The knowledge base is a triple store with indices on
predicate, subject, and subject–predicate pairs, the last two because the
rule engine's inner loop is a join and an unindexed scan makes forward
chaining quadratic in the fact count. Domain content lives entirely in YAML;
no domain fact appears in source code.

**Inference.** Fourteen production rules are forward-chained to a fixpoint per
stratum. From 341 asserted triples the engine derives 320 more across 17
predicates and 99 entities, reaching a fixpoint in six iterations. Rules are
declarative, with variables bound by pattern matching, so a new question
requires a new rule rather than new code — which is what permits the entire
system to be retargeted to a delicatessen by exchanging the facts file while
reusing the rules verbatim.

**Safety semantics.** Allergen guidance uses four values rather than two.
A binary verdict forces the unknown case into one of the available buckets,
and the convenient bucket is "safe". Our scheme distinguishes *proved safe*,
*safe only with a substitution*, *unsafe*, and *cannot confirm*. The fourth
value routes the question to a human and is never treated as servable.

Two design decisions deserve particular attention.

*Universal rather than existential substitution.* An item is reported as safe
with a substitution only if **every** source of the allergen can be
substituted. The distinction is not academic. A latte's only dairy source is
milk, for which oat and soy substitutes are approved; it is servable with a
swap. A butter croissant contains both milk and butter, and butter has no
substitute; it is simply unsafe. An existential rule — "some source can be
swapped" — would classify both identically and hand a butter croissant to a
dairy-allergic customer. Expressing a universal claim in a language whose
joins are existential requires negation: one rule derives the existence of an
unsubstitutable source, and a second, in a later stratum, concludes
conditional safety from the *absence* of that derived fact.

*Affirmative clearance and fail-closed behaviour.* An ingredient is treated as
allergen-free only if it is explicitly listed as cleared. Any ingredient that
is neither characterised nor cleared taints every item containing it, and
safety queries for those items return "cannot confirm". Closed-world absence
is never read as a safety guarantee. This is the difference between "we have
no record of nuts" and "this contains no nuts".

**Explainability.** Every derived triple records the rule that produced it and
the facts it consumed, so the interface can display the derivation chain
behind any verdict. A verdict that a human cannot audit is a verdict that a
human cannot safely override.

**An unanticipated constraint.** Our stratification validator rejected the
first version of the rule set. The predicate `has_tag` was being used both for
asserted allergen clearance and for derived properties, and the fail-closed
rule needed to negate clearance — negating a predicate still being derived in
the same stratum, which stratification forbids. The remedy was to give
clearance its own predicate. The episode is instructive: a formal constraint
we adopted for correctness produced a better model than we would have reached
by taste.

### 5.2 Bayesian network

**Structure.** The network comprises 79 nodes and 106 edges with a maximum of
three parents per node and 1,488 CPT entries. A shared core of six nodes
models day type, weather, local event, foot traffic, queue depth and
abandonment; each menu item contributes three further nodes for demand, stock
cover and stockout.

Crucially, each item's demand node takes foot traffic as a parent *plus
whatever parents the knowledge base derived* from that item's demand tags
(hand-off H1). The network's structure is therefore a consequence of the
knowledge base rather than a drawing: retagging an item in YAML changes the
graph and the dimensionality of its CPT with no code change.

**CPT construction.** Hand-entering a 27-row conditional probability table
invites two failure modes: rows that do not sum to one, and numbers nobody can
defend. We instead generate CPTs from a small set of interpretable parameters
using an ordered-logit (proportional-odds) model, in which a latent additive
score is mapped to an ordinal distribution through cutpoints. Rows are valid by
construction, and each parameter is a claim a café owner can agree or disagree
with. In the default configuration, all 79 CPTs derive from documented
elicited priors; item-demand tables can be re-estimated by MAP under a
Dirichlet prior from a point-of-sale history, and each node carries a
provenance string recording which applies.

**Inference.** Exact inference uses variable elimination with a minimum-fill
ordering and ancestral pruning. Pruning is what makes a 79-node network
tractable at the counter: a query about one item touches that item's
sub-network and the shared core and nothing else, and a full report over all
24 items completes in approximately 40 ms. Likelihood weighting provides
approximate inference and reports effective sample size, which exposes the
method's weakness honestly rather than concealing it behind a nominal sample
count.

**Verification.** A brute-force enumeration of the joint distribution exists
solely to verify variable elimination in the test suite. This matters more
than it may appear: a subtly incorrect implementation of variable elimination
returns plausible numbers rather than raising an exception, so the only
reliable defence is a slow, obviously correct reference implementation to
check against. We additionally verify a qualitative behaviour — explaining
away — that no test on probability sums would catch.

### 5.3 Heuristic search

**Problem.** Given a set of committed work items, each requiring a particular
station, find the processing order minimising total customer waiting time
subject to fixed parallelism per station and a setup penalty when consecutive
items on a station require different configurations.

**State encoding.** A state records the set of completed items, the time each
station slot becomes free, the configuration last run on each slot, and a
running maximum completion time per order. Encoding completion as a *set*
rather than a sequence is the single most consequential decision: two
orderings that have finished the same items and left the stations in the same
condition are the same state, so the search explores O(2ⁿ) states rather than
O(n!) orderings.

**A methodological failure worth reporting.** Our first implementation
minimised the sum of *item* completion times, an objective admitting a strong
lower bound by Smith's (1956) rule. The evaluation, meanwhile, reported
per-*order* waiting time, since a customer leaves when the last item of their
order is ready. These are different objectives. Optimising the former produced
schedules that were *worse* than first-come-first-served on the latter: across
180 generated instances, the misaligned objective lost to FIFO on 22 (12%), by
as much as 71 s.

The error was not in the algorithm, which was correct throughout. It was in
choosing the objective for the strength of the heuristic it admitted rather
than for the question being asked. The remedy was to make the search objective
identical to the reported metric, accepting a weaker bound as the price. A
regression test now asserts that A* never loses to FIFO.

**Heuristic and admissibility.** For an incomplete order *o*, completion is the
maximum over its items, so *C_o ≥ max_i C_i* over remaining items *i*. Item *i*
runs on station *s(i)*, cannot start before that station's earliest free slot
or its own release time, and then occupies a slot for its full duration, so
*C_i ≥ max(free(s(i)), release_i) + p_i*. Summing the resulting increments to
each order's running maximum over incomplete orders therefore never exceeds
the true remaining cost. The heuristic is **admissible**, and A* returns an
optimal schedule (Hart et al., 1968).

The bound ignores station contention, which makes it weaker than it could be.
We regard this as the correct trade: a weaker bound on the right objective
dominates a sharp bound on the wrong one. Consistency is **not** claimed
analytically; it is measured empirically over sampled transitions, and A*
retains optimality under admissibility alone.

**Comparators.** We implement uniform-cost search (the required uninformed
comparator), breadth-first search, greedy best-first search, and
first-come-first-served. FIFO is not a straw man — it is what counter service
does everywhere, and it is cheap, explainable and robust.

### 5.4 Automated planning

**Model.** Actions follow STRIPS (Fikes & Nilsson, 1971) — preconditions, add
effects, delete effects over ground literals — extended with numeric resource
consumption, since the decision is entirely about contention. Thirteen goals
compete: one per waiting order, one per restockable item, and the catering
commitment. Each carries a utility and a deadline.

**Algorithm.** Depth-first branch and bound over sets of applicable actions,
pruned by a fractional-knapsack upper bound on remaining achievable utility
given the staff-time budget. Relaxing integrality and ignoring non-staff
constraints can only raise achievable utility, so the bound is valid and
pruning preserves optimality. Searching over action *sets* rather than
sequences collapses the n! orderings of independent actions into 2ⁿ subsets.

**A second methodological failure.** Our first model budgeted staff time
across the entire service window. Every goal was consequently affordable, none
competed, and the planner "chose" all thirteen goals at 24% utilisation — a
rubber stamp with a search algorithm attached. The error was conceptual:
restocking the case is worth doing only if it lands *before* the peak, so the
binding budget is the staff time remaining until the peak, not until closing.
With the horizon corrected, demand exceeds capacity by roughly a factor of
two, and a regression test now fails if the staff budget ever covers every
action.

**Utility from probability.** Restock-goal utilities are set by the Bayesian
posterior through hand-off H3:

&nbsp;&nbsp;&nbsp;&nbsp;*U* = P(stockout) × units × price × margin − (1 − P(stockout)) × units × price × (1 − margin) × waste_fraction

In words: restocking pays off exactly when the item was going to run out, and
costs the cost-of-goods on whatever remains when it was not. Some goals
evaluate to negative utility — restocking that item would cost more in waste
than it recovers in sales — which a par-level rule cannot express at all.

---

## 6. Integration

### 6.1 Testing a hand-off

A hand-off test must establish two things, and the second is routinely
omitted: that the data crosses the boundary in the agreed contract, and that
it **changes what the consumer does**. A test satisfying only the first passes
equally well when the consumer ignores the payload — precisely the failure
mode of components that run side by side without integrating.

Three of our six hand-off tests initially verified only the contract. We
rewrote them. H1 is now tested by stripping an item's derived tags and
asserting that the resulting network has a smaller CPT. H3 is tested by
searching for a scenario in which Bayesian utilities and flat utilities lead
the planner to restock different items, and failing if no such scenario
exists. H5 is tested by constructing an over-committed queue and asserting
that the feedback loop produces a strictly shorter maximum wait.

### 6.2 A property of H3 worth recording

Constructing the H3 test revealed that the hand-off has no effect when every
item is stocked at the same *fraction* of its par level: stockout
probabilities then coincide, Bayesian utilities collapse onto a price
ordering, and the planner chooses as it would have without them. H3 earns its
place only when stock cover varies across the menu — which in a working café
it always does. We record this as a finding about the system's operating
envelope rather than a test artefact.

---

## 7. Evaluation Methodology

### 7.1 Design

The evaluation is **paired**: every configuration sees the same simulated day —
the same scenario, queue and realised demand — because a single seed drives all
three. Differences are therefore attributable to the configuration rather than
to sampling variation, and a paired comparison detects a given effect with
substantially fewer days than an unpaired design.

Configurations are **ablations**, each disabling exactly one element:

| Configuration | Disabled |
|---|---|
| `full` | nothing |
| `no_bayes_utilities` | H3; restock goals keep flat knowledge-base utilities |
| `no_search_fifo` | A*; schedule in arrival order |
| `no_feedback` | H5; an infeasible schedule is shipped rather than replanned |
| `greedy_planner` | branch and bound, replaced by greedy density ordering |
| `naive_par_fifo` | **the baseline**: no planner, no search, no network |

The baseline restocks anything below par in fixed order until the staff budget
is exhausted and serves first come, first served.

### 7.2 Load regimes

Results are stratified into three regimes, because averaging them conceals
both. A planner and a search have nothing to decide on a quiet morning.

| Regime | Orders | Staff | Stock (fraction of par) | Burst arrivals |
|---|---|---|---|---|
| quiet | 2–3 | 2–3 | 0.60–1.00 | 15% |
| normal | 3–5 | 2–3 | 0.25–0.80 | 45% |
| rush | 5–6 | 1–2 | 0.00–0.35 | 90% |

### 7.3 Independence of ground truth

If realised demand were drawn from the same network the planner consults, the
evaluation would measure self-consistency and would report a favourable result
regardless of how wrong the model was about the world. We therefore draw
realised demand from the generative parameters plus Poisson noise, and model
customer abandonment with an independent logistic function of the *actual*
wait, never the network's own abandonment table.

A limitation remains and is stated plainly: the simulator and the model share
a generative family. These experiments demonstrate that the pipeline *uses* its
beliefs well. They cannot demonstrate that those beliefs are *correct* about a
real café. Only a real point-of-sale history could.

### 7.4 Metrics

Lost sales; waste; mean and maximum per-order wait; service-level breach rate;
expected abandonment; a contribution proxy (margin on sales, less waste, less
abandonment); and allergen-unsafe recommendations, which must be zero and are
not traded against anything.

### 7.5 Statistical treatment

Paired differences are summarised by their mean, standard error and a 95%
interval under the normal approximation, with win/loss counts reported
alongside. At 150 paired days the approximation is adequate; we do not claim
it substitutes for an exact test, and the win/loss counts are given so that a
reader can judge consistency independently of the interval.

---

## 8. Results

Across 150 paired days in each of three regimes and six configurations
(2,700 runs).

### 8.1 Service quality

**Sequencing.** A* reduced mean per-order waiting time against FIFO in every
regime, with paired 95% confidence intervals excluding zero throughout.

| Regime | Mean difference (s) | 95% CI | Days won / lost |
|---|---|---|---|
| quiet | −1.45 | [−2.41, −0.48] | 25 / 0 |
| normal | −3.53 | [−4.46, −2.59] | 72 / 0 |
| rush | −7.53 | [−8.69, −6.37] | 124 / 0 |

A* never lost a single day, which is expected: it is optimal for the
objective, so its worst case is a tie. Against the naïve baseline the rush
improvement was 9.90 s, 95% CI [−12.12, −7.67].

**Feedback loop.** Disabling H5 raised the service-level breach rate
six-fold under rush load.

| Regime | `full` | `no_feedback` | `naive_par_fifo` |
|---|---|---|---|
| quiet | 0.0000 | 0.0067 | 0.0000 |
| normal | 0.0000 | 0.0133 | 0.0067 |
| rush | 0.0067 | 0.0400 | 0.0400 |

**Search efficiency.** A* expanded roughly two to three times fewer nodes than
uniform-cost search while reaching an identical optimal cost — on a
representative instance, 98 nodes against 258.

### 8.2 Safety

**Zero allergen-unsafe recommendations across all 2,700 runs**, spanning six
allergens and every configuration.

### 8.3 Economic outcome

| Regime | `full` − `naive_par_fifo` | 95% CI | Interpretation |
|---|---|---|---|
| quiet | −$1.09 | [−5.25, +3.07] | not distinguishable |
| normal | −$6.29 | [−12.16, −0.43] | **baseline significantly better** |
| rush | −$13.20 | [−21.74, −4.65] | **baseline significantly better** |

The mechanism, under rush load:

| | `full` | `naive_par_fifo` |
|---|---|---|
| restock runs | 5.45 | 6.49 |
| lost sales (units) | 119.6 | 112.8 |
| waste (units) | 20.2 | 23.8 |

### 8.4 Ablations

| Configuration | Mean contribution difference vs `full`, rush | 95% CI |
|---|---|---|
| `no_bayes_utilities` | +$0.21 | [−2.96, +3.39] |
| `greedy_planner` | −$1.41 | [−3.99, +1.16] |
| `no_feedback` | +$2.12 | [−0.65, +4.90] |

Greedy density ordering matched branch and bound exactly on 148 of 150 rush
days.

---

## 9. Discussion

### 9.1 Answering the research questions

**RQ1 (Integration): yes, demonstrably** — each hand-off alters its consumer's
behaviour under automated verification. **RQ2 (Benefit): partially, and not
economically** — measurably shorter waits and fewer breaches, but significantly
less contribution than the baseline under normal and rush load. **RQ3
(Safety): yes, by construction** — zero unsafe recommendations is a structural
consequence of four-valued, fail-closed reasoning with universal
quantification over allergen sources, not a statistical outcome.

### 9.2 Interpreting the economic result

The temptation is to attribute an unfavourable result to insufficient tuning.
The data do not support that reading. The mechanism is visible in Section 8.3:
the naïve rule over-stocks, so it wastes more and loses fewer sales. Under the
assumed gross margin of 0.65 and waste fraction of 0.80, a lost sale costs
0.65 × price while a wasted unit costs (1 − 0.65) × 0.80 × price = 0.28 ×
price. **A lost sale is 2.32 times as expensive as a wasted unit.** Under those
economics, over-stocking is simply correct, and the planner's selectivity is a
liability.

The planner is maximising the utility function it was given, correctly. The
utility function encodes a margin nobody measured. This is therefore a result
about an operating parameter, not about the reasoning — and it identifies
precisely the measurement a real deployment would need to make first. A
business with thinner margins, shorter shelf lives or higher disposal costs
could reverse the sign; the parameter to vary is the gross margin, and the
machinery to vary it is in place.

We consider locating this more useful than a favourable result would have
been. A system that reported a modest unexplained gain would have told its
operator nothing actionable. This one identifies the single number that
determines whether the approach is worth adopting.

### 9.3 Which components earned their place

The search component earns its place under burst load and is close to
irrelevant under a steady trickle, where arrival order and a good processing
order largely coincide. The feedback loop earns its place by removing
service-level breaches. The knowledge base earns its place on safety alone,
independently of any integration benefit. The Bayesian network is the
component whose business case this evaluation does **not** establish: it
demonstrably changes decisions, and we could not show that the changed
decisions pay.

Branch and bound deserves comment. It matched greedy on 148 of 150 rush days.
The optimality guarantee is real and almost never exercised. For a deployment
at this scale, greedy would be the defensible engineering choice; branch and
bound is justified here by the requirement to demonstrate a planning
algorithm, and by the guarantee becoming relevant as the goal set grows.

### 9.4 On three bugs

The failures described in Sections 5.3 and 5.4 share a structure: a component
was correct with respect to a specification that was itself wrong. The search
optimised the wrong objective; the planner optimised over the wrong horizon.
Neither produced an error message. Both produced plausible output. They were
caught by comparing against a baseline and by asserting an invariant about
resource contention — not by unit tests of the algorithms, which passed
throughout.

A third defect had the same shape at the interface. The demonstration presets
held hardcoded cafe item identifiers, so on the delicatessen domain every
preset resolved to an empty queue and the button appeared to do nothing. The
reasoning components were untouched and every one of their tests passed; what
failed was the only path by which a viewer could see the portability claim
demonstrated. Presets now resolve items by category against whatever menu is
loaded, and the interface test suite fails if any preset returns an empty
queue on any domain. The lesson generalises the other two: a correct engine
reached through a broken surface is, to the person in front of it,
indistinguishable from a broken engine.

The lesson we draw is that in an integrated system the highest-risk defects
are at the boundaries between a component and the question it was meant to
answer, and that the defences are adversarial baselines and invariants about
the problem rather than tests of the implementation.

---

## 10. Limitations

| Limitation | Consequence |
|---|---|
| Simulator and model share a generative family | Results bound the pipeline's use of its beliefs, not the beliefs' correctness. An upper bound on real-world performance. |
| All 79 CPTs are elicited priors in the default configuration | The sensitivity analysis exists for this reason; learned tables are available but not enabled by default. |
| Economic parameters are plausible but unmeasured | Contribution figures are directional only, as Section 9.2 makes central. |
| Deadlines approximate elapsed time as pooled staff time ÷ head count | Plans may be marginally over-committed near a deadline. |
| Search capped at 12 committed work items | Beyond this the pipeline degrades to FIFO by design; measured runtime at 15 items exceeds the node budget. |
| Forward chaining is naive rather than semi-naive | Adequate at ~660 facts; inappropriate for a chain of stores. |
| One-at-a-time sensitivity cannot detect parameter interactions | Stated rather than solved. |
| Cross-contamination is not modelled | Shared equipment and airborne allergens are absent. A deployment blocker (Section 11). |

---

## 11. Ethics

### 11.1 Allergen advice

Everything else in this system degrades gracefully; a poor schedule means a
slow morning. A wrong allergen verdict means an ambulance. Given that 10.8% of
adults are food-allergic and half of those have experienced a severe reaction
(Gupta et al., 2019), this is a frequent query with a severe tail.

The implemented mitigations — four-valued verdicts, affirmative clearance,
universal substitution, non-servable unknowns, auditable derivations, and a
zero-unsafe assertion in the test suite — are described in Section 5.1. Three
unimplemented requirements are deployment blockers:

1. **Cross-contamination is not modelled.** Shared ovens, shared slicers,
   flour dust, one pair of tongs. A deployment requires a contact graph over
   equipment and surfaces, not merely a recipe graph.
2. **Supplier data is trusted.** A reformulated product with an unchanged name
   silently invalidates every verdict about it. A refresh cycle and a
   per-item staleness flag are required.
3. **A language model must never assert safety.** If a natural-language
   interface is added, it may parse the request and verbalise the knowledge
   base's answer; the verdict must come from rules that fail closed and can be
   audited.

The system advises staff, who remain responsible. We argue against a
customer-facing kiosk: it would remove the human check that catches what the
model cannot see — the severity of the allergy, the regular who always asks
twice, the morning the delivery arrived different.

### 11.2 Algorithmic pacing and the hazard of optimising an average

The sequencer tells a person what to make next and the planner decides when
they are diverted to restock: a schedule for a human being, produced by
software, optimised for throughput. Kellogg et al. (2020) document how such
systems ratchet, an optimised pace becoming an expected pace as slack
disappears. Our mitigation is a configurable productive fraction, set at 0.70,
reserving nearly a third of staff time for interruptions the model does not
represent. Nothing in the software, however, prevents an owner lowering it to
0.95 and using the output as a productivity baseline; that is a governance
problem for a deployment agreement rather than one the code can solve.

A related hazard is internal to the objective. The scheduler minimises *mean*
waiting time, and in testing we observed instances where it reduced the mean
while increasing the worst single wait. The customer waiting longest is
systematically likely to have the most complex order, which on this menu
correlates with dietary substitutions. A system that quietly makes allergic
customers wait longer in order to improve an average is doing something wrong,
even where every individual step is optimal — Strathern's (1997) point made
concrete. We report both mean and maximum so the trade is visible;
constraining maximum wait directly is future work.

### 11.3 Data

All data is synthetic and generated from documented parameters; no customer,
staff or transaction data is used. A real point-of-sale export is personal
data and must be reduced to date, item, units and transaction count before
use. Allergy disclosures are health data: they are held transiently in memory,
never persisted or associated with a customer record, and must remain so.

---

## 12. Conclusion and Future Work

We built an integrated AI decision system for a bakery-café counter in which
four classical components exchange data across six explicit hand-offs, each
verified to alter its consumer's behaviour. The system reduces customer
waiting time significantly in all load regimes, reduces service-level breaches
six-fold, and produces no allergen-unsafe recommendation in 2,700 evaluation
runs. It does not outperform a naïve baseline economically, and we traced that
result to an assumed gross margin rather than to any component's reasoning.

Four directions follow.

**Measure the economics.** The single highest-value next step is obtaining a
real margin, waste-disposal cost and shelf-life profile from a cooperating
business. Section 9.2 shows the conclusion turns on these.

**Model cross-contamination.** A contact graph over equipment and surfaces is
required before any real allergen use.

**Add value of information.** The network supports it directly: computing which
unobserved variable would most reduce uncertainty (Howard, 1966) would let the
counter ask the single most informative question.

**Constrain maximum wait.** Replacing the mean-wait objective with a
constrained formulation would address the fairness concern of Section 11.3.

The methodological lesson of Section 9.4 is what we would carry forward:
in an integrated system the dangerous defects live at the seam between a
component and the question it was meant to answer, and the defences are
adversarial baselines, invariants about the problem, and a willingness to
report an unfavourable result.

---

## References

Abiteboul, S., Hull, R., & Vianu, V. (1995). *Foundations of databases*.
Addison-Wesley.

Apt, K. R., Blair, H. A., & Walker, A. (1988). Towards a theory of declarative
knowledge. In J. Minker (Ed.), *Foundations of deductive databases and logic
programming* (pp. 89–148). Morgan Kaufmann.

Brachman, R. J., & Levesque, H. J. (2004). *Knowledge representation and
reasoning*. Morgan Kaufmann.

Dechter, R. (1999). Bucket elimination: A unifying framework for reasoning.
*Artificial Intelligence, 113*(1–2), 41–85.
https://doi.org/10.1016/S0004-3702(99)00059-4

Fikes, R. E., & Nilsson, N. J. (1971). STRIPS: A new approach to the
application of theorem proving to problem solving. *Artificial Intelligence,
2*(3–4), 189–208. https://doi.org/10.1016/0004-3702(71)90010-5

Ghallab, M., Nau, D., & Traverso, P. (2004). *Automated planning: Theory and
practice*. Morgan Kaufmann.

Graham, R. L., Lawler, E. L., Lenstra, J. K., & Rinnooy Kan, A. H. G. (1979).
Optimization and approximation in deterministic sequencing and scheduling: A
survey. *Annals of Discrete Mathematics, 5*, 287–326.
https://doi.org/10.1016/S0167-5060(08)70356-X

Gupta, R. S., Warren, C. M., Smith, B. M., Jiang, J., Blumenstock, J. A.,
Davis, M. M., Schleimer, R. P., & Nadeau, K. C. (2019). Prevalence and
severity of food allergies among US adults. *JAMA Network Open, 2*(1),
e185630. https://doi.org/10.1001/jamanetworkopen.2018.5630

Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the
heuristic determination of minimum cost paths. *IEEE Transactions on Systems
Science and Cybernetics, 4*(2), 100–107.
https://doi.org/10.1109/TSSC.1968.300136

Howard, R. A. (1966). Information value theory. *IEEE Transactions on Systems
Science and Cybernetics, 2*(1), 22–26.
https://doi.org/10.1109/TSSC.1966.300074

Kellogg, K. C., Valentine, M. A., & Christin, A. (2020). Algorithms at work:
The new contested terrain of control. *Academy of Management Annals, 14*(1),
366–410. https://doi.org/10.5465/annals.2018.0174

Koller, D., & Friedman, N. (2009). *Probabilistic graphical models: Principles
and techniques*. MIT Press.

Pearl, J. (1988). *Probabilistic reasoning in intelligent systems: Networks of
plausible inference*. Morgan Kaufmann.

Pinedo, M. L. (2016). *Scheduling: Theory, algorithms, and systems* (5th ed.).
Springer. https://doi.org/10.1007/978-3-319-26580-3

Russell, S. J., & Norvig, P. (2021). *Artificial intelligence: A modern
approach* (4th ed.). Pearson.

Smith, W. E. (1956). Various optimizers for single-stage production. *Naval
Research Logistics Quarterly, 3*(1–2), 59–66.
https://doi.org/10.1002/nav.3800030106

Strathern, M. (1997). 'Improving ratings': Audit in the British University
system. *European Review, 5*(3), 305–321.
https://doi.org/10.1017/S1062798700002660

---

## Appendix A — System dataflow and reproducibility

**Figure A1.** The six hand-offs. H5 is the feedback edge.

```
        ┌─────────────────────── H2 ────────────────────────┐
        │                                                   ▼
 ┌──────────────┐   H1    ┌───────────────┐   H3   ┌──────────────────┐
 │  Knowledge   │────────▶│   Bayesian    │───────▶│     Planner      │
 │ representation│ profiles│   network     │P(stock-│ branch and bound │
 │              │         │               │  out)  │                  │
 └──────────────┘         └───────────────┘        └──────────────────┘
                                  ▲                          │
                                  │ H6 quoted wait           │ H4 committed
                                  │                          ▼    work
                          ┌────────────────────────────────────────┐
                          │          A* queue sequencer            │
                          └────────────────────────────────────────┘
                                  │
                                  └─ H5 infeasible → drop a goal → replan
```

**Reproducibility.** Every figure in this report is generated by the
accompanying repository.

```bash
pip install -r requirements.txt
python verify.py                 # 34 checks against the cached sweep
python verify.py --refresh       # regenerate the 2,700-run evaluation
pytest                           # 132 automated tests
python run_pipeline.py           # one worked scenario, end to end
```

Saved outputs are in `results/`: `verification_report.md`,
`verification.json`, `evaluation_summary.csv`, `evaluation_raw.csv`. The
complete analysis with figures is `Counterpoint_Complete.ipynb`.

Two independent executions on different machines produced byte-identical
evaluation figures, the seed being fixed at 20260408.

## Appendix B — From Assignment to System

*Required section. See `docs/from_assignment_to_system.md` for the structured
table; complete the "original assignment" column for each of the four
components and name each component owner.*

## Appendix C — AI Use Statement

*Required section. See `docs/ai_use_statement.md`.*

## Appendix D — Individual Contributions

*Required section. State each member's component ownership and contribution.*
