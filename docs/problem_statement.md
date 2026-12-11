# Problem statement

> The brief requires a one-paragraph statement answering: who is the
> decision-maker, what decision do they face, what does the system know, what
> is uncertain, and what resources are limited.

## The paragraph

**The decision-maker is the front-of-house staff member working the counter of
a small independent bakery-cafe during the morning rush.** Standing at the
till with a queue in front of them, they face four interlocking decisions in
the space of a few seconds: what to recommend to the customer in front of them
(including whether it is safe for a stated allergy), what waiting time to
promise, what order to make the queued items in, and whether to pull their
only colleague off the espresso bar to restock the pastry case before the
08:30 peak. **The system knows**, with certainty, the menu and its recipes:
which items contain which ingredients, which ingredients carry which
allergens, what substitutes for what, how long each item takes to make and at
which station, each item's shelf life and par level, and the current count in
the display case. **What is uncertain** is demand: how busy the next ninety
minutes will be, which items will sell out before the peak ends, and whether a
customer quoted a four-minute wait will stay or leave — all of which depend on
the day of week, the weather, whether the farmers' market is on, and the depth
of the queue, none of which determine the outcome but all of which inform it.
**What is limited** is everything that matters: two pairs of hands for the
twenty-five minutes before the peak, one espresso machine, one steam wand, two
oven slots, a finite back-stock of each item, and a service-level commitment
that no customer waits longer than five minutes. The four goals — serve the
queue, restock the case, prep the pre-booked catering order due at ten, and
keep every quoted wait under the service level — cannot all be met, and the
system's job is to decide, explicitly and defensibly, which to give up.

---

## Why this problem needs all four components

The decision decomposes cleanly onto the four techniques, and — more
importantly — **no single component can answer it**:

| Sub-problem | Technique | Why not the others |
|---|---|---|
| Is this safe for a nut allergy, and what substitutes for it? | **Knowledge representation** | Requires multi-hop inference over a taxonomy (`marzipan → nut derivative → nut`) and a universally quantified claim about substitutability. Not a probability; not a search. |
| Will the croissants run out before the peak? | **Bayesian network** | Genuinely uncertain, with several interacting observable causes and no deterministic rule. Not derivable from the knowledge base. |
| Restock the case, or keep both staff serving? | **Planning** | A choice among competing goals under a hard resource budget, where the value of each goal depends on the probability from the previous row. |
| In what order do we make eight queued items across four stations? | **Search** | NP-hard combinatorial ordering with sequence-dependent setup times. Not expressible as a rule or a probability. |

The integration is what produces an answer: the knowledge base's tags shape the
network's structure, the network's posteriors set the planner's priorities, the
planner's commitments define the search's state space, and the search's verdict
on feasibility sends the planner back to reconsider. See
[`architecture.md`](architecture.md).

## Why a cafe

Small independent food businesses run on exactly the kind of knowledge this
system represents — held in one or two people's heads, lost when they are
away, and consequential when it is wrong. The allergen case is the sharp end:
a counter decision made in four seconds, under time pressure, by whoever is on
shift, with a serious downside. That is a defensible place to put a decision
support system, and a demanding one, because it is the case where "the model
was usually right" is not good enough.
