#!/usr/bin/env python3
"""Generate the five component notebooks.

Notebooks are build artefacts here, not hand-edited sources. Keeping the text
and code in one Python file means a change to the API cannot leave five
notebooks quietly stale, and `make notebooks` regenerates all of them.

    python tools/build_notebooks.py            # write Counterpoint_Complete.ipynb
    python tools/build_notebooks.py --all      # also write the five per-part notebooks
    python tools/build_notebooks.py --execute  # write and run them
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"

BOOTSTRAP = '''\
# ============================================================================
# SETUP - run this cell first. Nothing else needs configuring.
#
# The same cell works in Google Colab, VS Code, JupyterLab, classic Jupyter
# and a plain terminal. In order, it:
#   1. looks for the project folder (here, above, or one level below)
#   2. if it finds only the .zip, unpacks it
#   3. in Colab, mounts Google Drive and searches there too
#   4. installs any missing packages
#   5. chdir's into the project so every relative path below resolves
# ============================================================================
import importlib.util, os, subprocess, sys, zipfile
from pathlib import Path

MARKERS = ("counterpoint/contracts.py", "domains/cafe.yaml")
ZIP_GLOB = "counterpoint*.zip"
IN_COLAB = importlib.util.find_spec("google.colab") is not None


def _is_project(path):
    try:
        return all((path / marker).exists() for marker in MARKERS)
    except OSError:
        return False


def _project_in(directory):
    """A project directly in ``directory``, or one folder down inside it."""
    for candidate in (directory, directory / "counterpoint"):
        if _is_project(candidate):
            return candidate
    return None


def _scan(directories):
    """First project found across ``directories`` and their immediate children."""
    for base in directories:
        if base is None or not base.exists():
            continue
        hit = _project_in(base)
        if hit:
            return hit
        try:
            children = sorted(c for c in base.iterdir()
                              if c.is_dir() and not c.name.startswith("."))
        except OSError:
            continue
        for child in children:
            hit = _project_in(child)
            if hit:
                return hit
    return None


def _zip_in(directories):
    for base in directories:
        if base is None or not base.exists():
            continue
        try:
            hits = sorted(base.glob(ZIP_GLOB))
        except OSError:
            continue
        if hits:
            return hits[0]
    return None


def _colab_dirs():
    return [Path(p) for p in (
        "/content",
        "/content/drive/MyDrive",
        "/content/drive/MyDrive/Colab Notebooks",
    )]


def _unpack(archive):
    # Unpack beside the notebook, never into Drive: Drive is slow and the
    # extracted tree is disposable. In Colab the working directory is local.
    target = Path.cwd().resolve()
    print(f"  unpacking {archive.name} -> {target}")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    if _is_project(target):
        return target
    for candidate in sorted(target.iterdir()):
        if candidate.is_dir() and _is_project(candidate):
            return candidate
    return None


def _mount_drive():
    if not IN_COLAB or Path("/content/drive").exists():
        return
    try:
        from google.colab import drive
        print("  mounting Google Drive (approve the prompt if one appears) ...")
        drive.mount("/content/drive")
    except Exception as error:
        print(f"  could not mount Drive: {error}")


def locate_project():
    """Search in priority order, nearest and most deliberate first.

    The order matters. An earlier version walked up to the filesystem root and
    scanned every sibling folder before looking at the zip sitting next to the
    notebook -- so on a machine with an old copy lying around it would happily
    run that one instead. Anything the user placed deliberately (this folder,
    a zip beside the notebook) now wins over anything merely found nearby.
    """
    here = Path.cwd().resolve()

    # 1. The project is right here, or one folder down.
    root = _project_in(here)
    if root:
        print(f"  found the project at {root}")
        return root

    # 2. A zip the user put beside this notebook. Deliberate, so trust it.
    archive = _zip_in([here])
    if archive:
        print(f"  found {archive.name} here")
        root = _unpack(archive)
        if root:
            print(f"  ready at {root}")
            return root

    # 3. Nearby: our ancestors and their immediate children.
    root = _scan([here, *list(here.parents)[:3]])
    if root:
        print(f"  found the project nearby, at {root}")
        return root

    # 4. Colab: mount Drive, then look in the usual places.
    if IN_COLAB:
        _mount_drive()
        root = _scan(_colab_dirs())
        if root:
            print(f"  found the project in Drive, at {root}")
            return root
        archive = _zip_in(_colab_dirs())
        if archive:
            print(f"  found {archive.name} in Drive")
            root = _unpack(archive)
            if root:
                print(f"  ready at {root}")
                return root

    # 5. Last resort: a zip anywhere nearby.
    archive = _zip_in([here, *list(here.parents)[:3]])
    if archive:
        print(f"  found {archive.name} at {archive.parent}")
        root = _unpack(archive)
        if root:
            print(f"  ready at {root}")
            return root
    return None


print("Locating the project ...")
ROOT = locate_project()
if ROOT is None:
    raise SystemExit(
        "Could not find the Counterpoint project.\\n\\n"
        "Put this notebook in the project folder, or put counterpoint-aai6600.zip\\n"
        "next to it, then run this cell again.\\n\\n"
        "In Google Colab: upload the .zip to your Drive (or to the file pane on\\n"
        "the left) and re-run. The cell will mount Drive and search it.\\n\\n"
        f"Looked in: {Path.cwd()} and nearby folders."
    )

os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

missing = [name for name, module in
           [("numpy", "numpy"), ("pandas", "pandas"),
            ("pyyaml", "yaml"), ("matplotlib", "matplotlib")]
           if importlib.util.find_spec(module) is None]
if missing:
    print(f"  installing {', '.join(missing)} ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

import counterpoint
print(f"  counterpoint {counterpoint.__version__} ready")
print(f"  working directory: {Path.cwd()}")
print(f"  environment: {'Google Colab' if IN_COLAB else 'local (VS Code / Jupyter)'}")
'''

PREAMBLE = """\
import pathlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from counterpoint.viz import apply_matplotlib_style, SERIES, SEQUENTIAL, INK, GRID, label_bars

apply_matplotlib_style()
pd.set_option('display.width', 160)

ROOT = pathlib.Path.cwd()
DOMAIN = ROOT / 'domains' / 'cafe.yaml'
print('domain file:', DOMAIN, '-', 'found' if DOMAIN.exists() else 'MISSING')
"""


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


# ===========================================================================
# 01 :: knowledge representation
# ===========================================================================

NB01 = [
    md("""
# 01 - Knowledge Representation

**Component evidence required by the brief:** a schema of the representation,
example queries with their outputs, and an explanation of how the knowledge
base feeds the other components.

The claim this notebook defends: the knowledge base *infers*, it does not look
up. Every fact shown below under "derived" was produced by forward-chaining
production rules over asserted triples, and none of it is written in Python.
"""),
    code(PREAMBLE),
    md("""
## 1.1 Schema

Everything is a `(subject, predicate, object)` triple. One generic join
answers every question, so a new question needs a new **rule** (data), not new
code. That is the whole reason to pay the cost of a triple store rather than
keeping a dictionary of items.
"""),
    code("""
from counterpoint.kr import KnowledgeBase
kb = KnowledgeBase.from_yaml(DOMAIN)

scale = kb.scale()
print('Knowledge base scale')
for k, v in scale.items():
    print(f'  {k:24s} {v}')
print()
print(f"Brief requires >=30 entities: {scale['entities']} -> {'PASS' if scale['entities']>=30 else 'FAIL'}")
print(f"Brief requires >=10 rules   : {scale['rules']} -> {'PASS' if scale['rules']>=10 else 'FAIL'}")
"""),
    code("""
breakdown = pd.DataFrame(sorted(kb.store.describe().items()), columns=['predicate', 'facts'])
asserted = {'is_a','contains','in_category','served_at','shelf_life_band','has_parallelism',
            'substitutable_by','pairs_with','allergen_cleared'}
breakdown['origin'] = np.where(breakdown['predicate'].isin(asserted), 'asserted', 'derived')
display(breakdown.sort_values(['origin','facts'], ascending=[True,False]).reset_index(drop=True))
print(f"\\n{breakdown.loc[breakdown.origin=='derived','facts'].sum()} of "
      f"{breakdown['facts'].sum()} facts exist only because a rule fired.")
"""),
    md("""
## 1.2 The rules

Twelve production rules, forward-chained to a fixpoint, with **stratified
negation**. The stratification validator is not decorative: it rejected the
first version of this rule set, because `has_tag` was being used both as an
asserted predicate (allergen clearance) and a derived one, and rule R13 needs
to negate clearance. The fix was to model clearance on its own predicate.
"""),
    code("""
rules = pd.DataFrame([
    {'id': r.rule_id, 'stratum': r.stratum,
     'body': len(r.body), 'negated': len(r.negative),
     'derives': ', '.join(sorted(r.head_predicates)),
     'fired': kb.report.fired.get(r.rule_id, 0)}
    for r in kb.engine.rules
]).sort_values(['stratum','id'])
display(rules.reset_index(drop=True))
print(f"fixpoint reached in {kb.report.iterations} iterations across strata {kb.engine.strata}")
"""),
    md("""
## 1.3 Example queries

### Query 1 - multi-hop allergen inference

Nothing in the data says the almond croissant contains a nut. It says the
croissant contains almond flour, that almond flour *is a* nut derivative, and
that nut derivatives carry the nut allergen. Two rule applications close the
gap, and the derivation is recoverable.
"""),
    code("""
print('\\n'.join(kb.explain_safety('almond_croissant', 'nut')))
"""),
    md("""
### Query 2 - three-valued safety, and why two values are dangerous

A two-valued verdict forces the unknown case into one of the buckets, and the
convenient bucket is "safe". The third and fourth values keep the distinction
between *proved safe*, *safe only if we swap something*, and *we have no
record*.

Watch the latte and the croissant. Both contain dairy. The latte's only dairy
source is milk, which has approved substitutes, so it is servable with a swap.
The croissant contains butter as well, and butter has no substitute, so it is
simply unsafe. An existential rule - "some dairy source can be swapped" -
would have called both of them safe.
"""),
    code("""
rows = []
for item in ['latte','croissant','hot_chocolate','oat_scone','drip_coffee','almond_croissant','carrot_cake']:
    for allergen in ['dairy','nut']:
        a = kb.safety(item, (allergen,))
        rows.append({'item': kb.spec.item(item).name, 'allergen': allergen,
                     'verdict': a.verdict.value, 'servable': a.servable, 'reason': a.reason[:64]})
display(pd.DataFrame(rows))
"""),
    md("""
### Query 3 - fail-closed on an uncharacterised ingredient

An ingredient that is neither known to carry an allergen nor affirmatively
cleared taints its item, and safety queries return `UNKNOWN`. Closed-world
absence is never read as a safety guarantee.
"""),
    code("""
kb2 = KnowledgeBase.from_yaml(DOMAIN)
kb2.store.add('mystery_bun', 'is_a', 'menu_item')
kb2.store.add('mystery_bun', 'contains', 'unlisted_syrup')
kb2.engine.run(kb2.store)
a = kb2.safety('mystery_bun', ('nut',))
print(f'verdict : {a.verdict.value}')
print(f'servable: {a.servable}')
print(f'reason  : {a.reason}')
"""),
    md("""
## 1.4 How the knowledge base feeds the other components

Two hand-offs originate here.

**H1 -> Bayesian network.** Rules R10-R12 turn each item's demand tags into
`bn_parent` edges. The network's *structure* is therefore derived from the
knowledge base: retag an item in the YAML and its demand node gains or loses a
parent, with no Python change.

**H2 -> planner.** Rules R07/R08 derive which items are `restockable`; only
those get a restock goal and a back-stock resource pool.
"""),
    code("""
profiles = kb.profiles()
handoff = pd.DataFrame([
    {'item': p.name, 'demand tags': ', '.join(t for t in p.tags if t in
        {'commute_driven','weather_sensitive','treat_driven'}),
     'H1 bn_parents': ', '.join(p.bn_parents) or '(none)',
     'H2 restockable': p.is_restockable}
    for p in profiles.values()
]).sort_values('item')
display(handoff.reset_index(drop=True))
"""),
    code("""
# Proof that H1 is a real hand-off: strip the derived tags and the graph changes.
import dataclasses
from counterpoint.bayes import build_network, load_priors
from counterpoint.bayes.build import demand_node

priors = load_priors()
before = build_network(profiles, priors)[demand_node('latte')]
stripped = dict(profiles); stripped['latte'] = dataclasses.replace(profiles['latte'], bn_parents=())
after = build_network(stripped, priors)[demand_node('latte')]

print(f'latte demand node, parents from KB : {before.parents}  CPT entries {before.cpt.size}')
print(f'latte demand node, tags removed    : {after.parents}  CPT entries {after.cpt.size}')
"""),
    md("""
## 1.5 Portability

The same twelve rules, pointed at a different facts file, run a delicatessen.
`domains/deli.yaml` sets `rules_file: cafe.yaml`, so the rules are literally
the same text - only the facts differ. This is the strongest available
evidence that the component encodes *counter service*, not *this cafe*.
"""),
    code("""
deli = KnowledgeBase.from_yaml(ROOT / 'domains' / 'deli.yaml')
print(f"deli: {deli.scale()['items']} items, {deli.scale()['triples_derived']} derived facts, "
      f"{deli.scale()['rules']} rules (same rule set)")
for item, allergen in [('veg_ciabatta','nut'), ('hummus_wrap','sesame'), ('lentil_soup','gluten')]:
    a = deli.safety(item, (allergen,))
    print(f'  {item:16s} vs {allergen:7s} -> {a.verdict.value:24s} {a.reason[:50]}')
"""),
]


# ===========================================================================
# 02 :: Bayesian network
# ===========================================================================

NB02 = [
    md("""
# 02 - Bayesian Network

**Component evidence required by the brief:** a network diagram, CPT sources,
at least two inference queries with interpretation, and one sensitivity
analysis on a key probability.

Inference is variable elimination, written from scratch. The first thing this
notebook does is check it against a brute-force enumeration of the joint,
because a subtly wrong implementation of VE returns plausible numbers rather
than raising.
"""),
    code(PREAMBLE),
    md("## 2.1 Correctness first: VE against exhaustive enumeration"),
    code("""
from counterpoint.bayes import BayesNetwork, Node

sprinkler = BayesNetwork([
    Node('Cloudy',   ('no','yes'), (), np.array([0.5,0.5])),
    Node('Sprinkler',('no','yes'), ('Cloudy',), np.array([[0.5,0.5],[0.9,0.1]])),
    Node('Rain',     ('no','yes'), ('Cloudy',), np.array([[0.8,0.2],[0.2,0.8]])),
    Node('WetGrass', ('no','yes'), ('Sprinkler','Rain'),
         np.array([[[1.0,0.0],[0.1,0.9]],[[0.1,0.9],[0.01,0.99]]])),
])
sprinkler.validate()

checks = []
for target, ev in [('Rain', {}), ('Rain', {'WetGrass':'yes'}),
                   ('Rain', {'WetGrass':'yes','Sprinkler':'yes'}),
                   ('Cloudy', {'WetGrass':'yes'})]:
    fast = sprinkler.query(target, ev).distribution
    slow = sprinkler.enumerate_exact(target, ev).distribution
    checks.append({'query': f'P({target}|{ev or "-"})',
                   've': round(fast['yes'],6), 'enumeration': round(slow['yes'],6),
                   'abs diff': abs(fast['yes']-slow['yes'])})
display(pd.DataFrame(checks))
"""),
    md("""
**Explaining away.** Learning the sprinkler was on should *lower* the
probability of rain given wet grass - two causes competing for one
observation. If this number went the other way, the implementation would be
wrong in a way no unit test on sums would catch.
"""),
    code("""
a = sprinkler.query('Rain', {'WetGrass':'yes'})['yes']
b = sprinkler.query('Rain', {'WetGrass':'yes','Sprinkler':'yes'})['yes']
print(f'P(rain | wet)              = {a:.4f}')
print(f'P(rain | wet, sprinkler on) = {b:.4f}   ({"lower - correct" if b<a else "HIGHER - WRONG"})')
"""),
    md("""
## 2.2 The front-desk network

Six shared nodes plus three per item. The per-item demand node's parents are
**derived from the knowledge base** (hand-off H1), so the diagram below is a
consequence of the domain YAML rather than a drawing.
"""),
    code("""
from counterpoint.integration import FrontDeskSystem
system = FrontDeskSystem(DOMAIN)
net = system.network
print(net.summary())
"""),
    code("""
# Network diagram: the shared core plus one item's sub-network.
fig, ax = plt.subplots(figsize=(9, 5.2))
nodes = {
    'DayType': (0.5, 4.2), 'Weather': (0.5, 3.2), 'LocalEvent': (0.5, 2.2),
    'FootTraffic': (3.0, 3.2), 'QueueDepth': (5.2, 4.3), 'QuotedWait': (5.2, 5.2),
    'Abandon': (7.4, 4.7),
    'Demand__croissant': (5.2, 2.2), 'Cover__croissant': (5.2, 1.1),
    'Stockout__croissant': (7.6, 1.6),
}
edges = [('DayType','FootTraffic'),('Weather','FootTraffic'),('LocalEvent','FootTraffic'),
         ('FootTraffic','QueueDepth'),('QueueDepth','Abandon'),('QuotedWait','Abandon'),
         ('FootTraffic','Demand__croissant'),('DayType','Demand__croissant'),
         ('Demand__croissant','Stockout__croissant'),('Cover__croissant','Stockout__croissant')]
evidence = {'DayType','Weather','LocalEvent','Cover__croissant','QuotedWait','QueueDepth'}

for a, b in edges:
    x1,y1 = nodes[a]; x2,y2 = nodes[b]
    ax.annotate('', xy=(x2-0.02,y2), xytext=(x1+0.02,y1),
                arrowprops=dict(arrowstyle='-|>', color='#9c9c9c', lw=1.2,
                                shrinkA=26, shrinkB=26))
for name,(x,y) in nodes.items():
    observed = name in evidence
    ax.scatter([x],[y], s=2100, facecolor=(SERIES[0] if not observed else '#ffffff'),
               edgecolor=SERIES[0], linewidth=1.6, zorder=3)
    ax.text(x, y, name.replace('__','\\n'), ha='center', va='center', zorder=4,
            fontsize=7.2, color=('white' if not observed else INK), fontweight='medium')

ax.set_xlim(-0.4, 8.8); ax.set_ylim(0.3, 5.9); ax.axis('off'); ax.grid(False)
ax.set_title('Front-desk network: shared core + one item sub-network\\n'
             'hollow = observed (evidence), filled = inferred', loc='left')
plt.show()
print(f'The full network instantiates the right-hand pattern once per item: {net.summary()["nodes"]} nodes total.')
"""),
    md("""
## 2.3 CPT sources

The brief asks where the numbers come from. Carrying provenance on each node
means this table is generated, not maintained by hand - and it makes visible
how much of the network is still elicited guesswork.
"""),
    code("""
sources = pd.DataFrame(
    [{'node': k, 'origin': v.split(':')[0], 'detail': v.split(':',1)[1].strip()[:72]}
     for k, v in net.cpt_sources().items()]
)
display(sources.groupby('origin').size().rename('nodes').to_frame())
display(sources[~sources.node.str.startswith(('Demand__','Cover__','Stockout__'))])
"""),
    md("""
### Learning the demand CPTs from a POS history

Only the per-item demand tables are learned. `FootTraffic`, `Stockout` and
`Abandon` keep elicited priors, because a POS export has no column for "would
this customer have walked out".
"""),
    code("""
from counterpoint.data import generate_history, GeneratorConfig
from counterpoint.bayes.learn import learn_demand_cpts, coverage_report, max_abs_deviation
from counterpoint.bayes import build_network, load_priors

priors = load_priors()
profiles = system.profiles
history = generate_history(profiles, GeneratorConfig(days=540), priors)
print(f'{len(history)} rows, {history["day"].nunique()} days, {history["item_id"].nunique()} items')

estimates = learn_demand_cpts(history, profiles, priors)
cov = coverage_report(history, profiles, priors)
print(f'learned {len(estimates)} CPTs; mean parent-row coverage {cov["coverage"].mean():.1%}')
display(cov.nsmallest(6, 'coverage')[['name','parents','cpt_rows','rows_observed','coverage','observations']])
"""),
    code("""
prior_net = build_network(profiles, priors)
dev = pd.DataFrame([{'node': n, 'max |learned - prior|': max_abs_deviation(c, prior_net[n].cpt)}
                    for n,(c,_s) in estimates.items()]).sort_values('max |learned - prior|', ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
top = dev.head(10)[::-1]
ax.barh(top['node'].str.replace('Demand__',''), top['max |learned - prior|'],
        color=SERIES[0], height=0.62)
for y, v in enumerate(top['max |learned - prior|']):
    ax.annotate(f'{v:.2f}', (v, y), xytext=(3,0), textcoords='offset points',
                va='center', fontsize=8, color='#666666')
ax.set_xlabel('largest absolute CPT difference'); ax.set_title('How far the data moved each table from its prior', loc='left')
ax.grid(axis='y', visible=False)
plt.show()
print(f'median deviation {dev["max |learned - prior|"].median():.3f}')
"""),
    md("""
The deviations are substantial even though the generator uses the *same*
ordered-logit structure the prior assumes. That is not a bug and it is worth
understanding: the generator samples a latent demand level and then draws
Poisson unit counts, and the learner only ever sees the counts, which it
re-bands. The Poisson noise blurs the level, so the learner recovers the
*observable* distribution rather than the latent one. A real deployment faces
exactly this: you never observe "demand was high", only "we sold eleven".
"""),
    md("""
## 2.4 Inference query 1 - a cold weekday against a sunny market weekend

Interpretation matters more than the numbers. Watch two things: hot chocolate
rises in cold weather (it has a `Weather` parent, derived from its tag), and
the butter croissant barely moves between the two scenarios - because it is
`commute_driven`, so the weekend's traffic gain is cancelled by the loss of
weekday commuters. That cancellation is a modelling consequence nobody typed
in, and it is the sort of thing a flat average would miss.
"""),
    code("""
from counterpoint.contracts import Scenario, DayType, Weather, LocalEvent
stock = {i: 3 for i in profiles}
cold = Scenario(day_type=DayType.WEEKDAY, weather=Weather.COLD_WET,
                local_event=LocalEvent.NONE, minute=95, queue_depth=7, stock=stock)
sunny = Scenario(day_type=DayType.WEEKEND, weather=Weather.WARM_SUNNY,
                 local_event=LocalEvent.MARKET, minute=95, queue_depth=7, stock=stock)
r_cold, r_sunny = system.estimator.report(cold), system.estimator.report(sunny)

comp = pd.DataFrame([
    {'item': profiles[i].name, 'tags': ', '.join(t for t in profiles[i].tags
        if t in {'commute_driven','weather_sensitive','treat_driven'}),
     'cold weekday': r_cold[i].p_stockout, 'sunny weekend + market': r_sunny[i].p_stockout}
    for i in ['hot_chocolate','chai_latte','croissant','pain_au_chocolat','sourdough_loaf','carrot_cake','drip_coffee']
])
comp['shift'] = comp['sunny weekend + market'] - comp['cold weekday']
display(comp.style.format({'cold weekday':'{:.1%}','sunny weekend + market':'{:.1%}','shift':'{:+.1%}'}))
print('foot traffic, cold weekday     :', {k: f'{v:.0%}' for k,v in r_cold.foot_traffic.items()})
print('foot traffic, sunny weekend+mkt:', {k: f'{v:.0%}' for k,v in r_sunny.foot_traffic.items()})
"""),
    md("""
## 2.5 Inference query 2 - diagnostic reasoning, and approximate inference

Queue depth is observed, so the network reasons *backwards* from it to foot
traffic. Below, exact variable elimination is compared with likelihood
weighting at increasing sample sizes; the effective sample size is reported
because that, not the nominal count, governs the noise.
"""),
    code("""
ev = system.estimator.evidence_for(cold)
exact = net.query('FootTraffic', {k:v for k,v in ev.items() if k!='FootTraffic'})
print('exact   P(FootTraffic|evidence):', {k: round(v,4) for k,v in exact.distribution.items()})
print(f'  elimination order length {len(exact.elimination_order)}, max factor width {exact.max_factor_width}')

rows=[]
for n in (500, 2000, 8000, 32000):
    approx = net.likelihood_weighting('FootTraffic', {k:v for k,v in ev.items() if k!='FootTraffic'},
                                      samples=n, rng=np.random.default_rng(11))
    rows.append({'samples': n, 'P(high)': approx['high'],
                 'abs error': abs(approx['high']-exact['high']),
                 'effective sample size': round(approx.effective_sample_size,1)})
conv = pd.DataFrame(rows); display(conv)

fig, ax = plt.subplots(figsize=(6.4,3.0))
ax.plot(conv['samples'], conv['abs error'], marker='o', color=SERIES[0])
ax.axhline(0, color=GRID, lw=1)
ax.set_xscale('log'); ax.set_xlabel('samples'); ax.set_ylabel('|LW - exact|')
ax.set_title('Likelihood weighting converges on the exact posterior', loc='left')
plt.show()
"""),
    md("""
## 2.6 Sensitivity analysis

`P(stockout | demand=high, cover=tight) = 0.92` is elicited, not measured. If
the planner's decision flips inside the plausible range of that number, then
the system is reporting a guess with extra steps, and the report must say so.

Two analyses: how much the **belief** moves, and - the question that matters -
whether the **decision** changes.
"""),
    code("""
from counterpoint.bayes.sensitivity import sweep, tornado, decision_threshold
from counterpoint.bayes.build import stockout_node, demand_node, cover_node

node = stockout_node('croissant')
ev_item = {demand_node('croissant'):'high', cover_node('croissant'):'tight'}
values = np.linspace(0.5, 1.0, 11)
pts = sweep(net, node=node, index=(2,0,1), values=values,
            target=node, target_state='yes', evidence=ev_item)

fig, ax = plt.subplots(figsize=(6.4,3.2))
ax.plot([p.value for p in pts], [p.posterior for p in pts], marker='o', color=SERIES[0])
ax.axvline(0.92, color='#9c9c9c', ls='--', lw=1)
ax.annotate('elicited value 0.92', (0.92, 0.6), xytext=(-6,0), textcoords='offset points',
            ha='right', fontsize=8, color='#666666')
ax.set_xlabel('P(stockout | high demand, tight cover)'); ax.set_ylabel('posterior P(stockout)')
ax.set_title('Belief sensitivity to the key elicited probability', loc='left')
plt.show()
"""),
    code("""
# Which elicited cells actually matter? One-at-a-time swings, +/- 0.10.
params = {
    'stockout | high, tight': (stockout_node('croissant'), (2,0,1)),
    'stockout | high, adequate': (stockout_node('croissant'), (2,1,1)),
    'stockout | medium, tight': (stockout_node('croissant'), (1,0,1)),
    'stockout | low, ample': (stockout_node('croissant'), (0,2,1)),
}
sw = tornado(net, parameters=params, delta=0.10, target=node, target_state='yes', evidence=ev_item)
fig, ax = plt.subplots(figsize=(6.6,2.8))
names, vals = list(sw)[::-1], list(sw.values())[::-1]
ax.barh(names, vals, color=SERIES[0], height=0.6)
for y,v in enumerate(vals):
    ax.annotate(f'{v:.3f}', (v,y), xytext=(3,0), textcoords='offset points', va='center',
                fontsize=8, color='#666666')
ax.set_xlabel('posterior swing from +/- 0.10'); ax.set_title('Which elicited numbers move the answer', loc='left')
ax.grid(axis='y', visible=False)
plt.show()
print('One-at-a-time analysis cannot see interactions between parameters. Stated as a limit, not solved.')
"""),
    code("""
# The decision question: at what value would the planner stop restocking?
from counterpoint.planning import build_domain, reweight_goals, plan
from counterpoint.contracts import QueuedOrder
queue = [QueuedOrder('o1',('latte','croissant'),0), QueuedOrder('o2',('americano',),0)]
base_domain = build_domain(profiles, queue, cold, system.kb.spec, system.operations)

def restocks_croissant(p_threshold):
    import dataclasses
    rep = system.estimator.report(cold)
    posts = dict(rep.posteriors)
    posts['croissant'] = dataclasses.replace(posts['croissant'], p_stockout=p_threshold)
    forced = dataclasses.replace(rep, posteriors=posts)
    rw = reweight_goals(base_domain, forced, profiles, system.operations)
    return 'restock::croissant' in plan(rw, staff_count=2).achieved_ids

lo, hi = 0.0, 1.0
for _ in range(24):
    mid = (lo+hi)/2
    if restocks_croissant(mid): hi = mid
    else: lo = mid
print(f'The planner commits to restocking croissants once P(stockout) exceeds ~{(lo+hi)/2:.3f}.')
print(f'Current posterior: {r_cold["croissant"].p_stockout:.3f}')
print('If the break-even sits inside the plausible range of the posterior, the decision is')
print('sensitive to a number nobody measured - which is exactly what the report must disclose.')
"""),
]


# ===========================================================================
# 03 :: search
# ===========================================================================

NB03 = [
    md("""
# 03 - Search: queue sequencing

**Component evidence required by the brief:** an informed search with a
domain-specific heuristic compared against an uninformed search, an
admissibility argument, and nodes expanded / path cost / run time for both.

The problem is parallel-machine scheduling with sequence-dependent setups:
order the committed drinks and food through the stations to minimise total
customer waiting time. It is NP-hard in general, which is why it is a search.
"""),
    code(PREAMBLE),
    md("""
## 3.1 The objective, and a bug worth recording

The first version of this component minimised the sum of **item** completion
times, because that objective admits a sharp heuristic (Smith's rule). The
report, meanwhile, showed per-**order** wait, which is what a customer feels:
an order is done when its *last* item is done.

Those are different objectives, and optimising the first made the system
**lose to plain FIFO** on the second. The fix was to make the search objective
the reported metric. Both objectives are kept in the code so the failure can be
measured rather than described - the cell below reproduces it.

The failure is intermittent, which is what made it dangerous: on a small
sample of instances it does not appear at all, and the system looks fine.
"""),
    code("""
import random
from counterpoint.contracts import CommittedWork, WorkItem
from counterpoint.sequencing import sequence, fifo_schedule

MENU = [('latte','steam',95,'hot_drink'),('cappuccino','steam',95,'hot_drink'),
        ('matcha','steam',100,'hot_drink'),('americano','bar',50,'hot_drink'),
        ('espresso','bar',45,'hot_drink'),('croissant','counter',25,'pastry'),
        ('drip','counter',20,'hot_drink'),('tart','counter',30,'cake'),
        ('hamcheese','oven',150,'savoury')]

def instance(seed, orders=5, burst=True):
    rng = random.Random(seed); work=[]; k=0
    for o in range(orders):
        for _ in range(rng.choice([1,1,2])):
            item,st,sec,cfg = rng.choice(MENU)
            work.append(WorkItem(f'w{k}',item,st,sec,f'o{o}',0 if burst else o*20,cfg)); k+=1
    return CommittedWork(tuple(work), {'steam':1,'bar':1,'counter':1,'oven':2},
                         {'steam':15,'bar':20,'counter':0,'oven':45}, 300)

rows=[]
for orders in (4,5,6):
    for seed in range(60):
        inst = instance(seed, orders=orders)
        if len(inst.work) > 12: continue
        right = sequence(inst, strategy='astar', objective='order_wait')
        wrong = sequence(inst, strategy='astar', objective='item_completion')
        base  = fifo_schedule(inst)
        rows.append({'orders': orders, 'seed': seed, 'items': len(inst.work),
                     'FIFO': base.mean_wait_seconds,
                     'A* on order wait': right.mean_wait_seconds,
                     'A* on item completion': wrong.mean_wait_seconds})
obj = pd.DataFrame(rows)
obj['wrong objective loses to FIFO'] = obj['A* on item completion'] > obj['FIFO'] + 1e-9
obj['right objective loses to FIFO'] = obj['A* on order wait'] > obj['FIFO'] + 1e-9

n_bad = int(obj['wrong objective loses to FIFO'].sum())
worst = (obj['A* on item completion'] - obj['FIFO']).max()
print(f"instances tested                        : {len(obj)}")
print(f"wrong objective loses to FIFO           : {n_bad} ({n_bad/len(obj):.0%}), worst by {worst:.0f}s")
print(f"correct objective loses to FIFO         : {int(obj['right objective loses to FIFO'].sum())}  <- must be 0")
display(obj[obj['wrong objective loses to FIFO']].head(6).reset_index(drop=True))
"""),
    md("""
## 3.2 Admissibility

Path cost is the sum of per-order waits. The heuristic must lower-bound the
waits still to be incurred.

For an incomplete order `o`, its completion is the max over its items, so
`C_o >= max over remaining i in o of C_i`. Item `i` runs on station `s(i)`,
cannot start before that station's earliest-free slot or its own release, and
then occupies the slot for its full duration, so

    C_i >= max(earliest_free(s(i)), released_at_i) + p_i  =:  EC_i

The cost still to be charged for `o` is the increment to its running maximum,
so `remaining(o) >= max(0, max_i EC_i - order_end[o])`. Summing over incomplete
orders gives a quantity that never exceeds the true remaining cost.
**Admissible**, so A* returns an optimal schedule.

The bound ignores station contention, which makes it weaker than it could be.
That is a deliberate trade: a weaker bound on the right objective beats a
sharp bound on the wrong one.

Consistency is **not** claimed analytically - it is measured.
"""),
    code("""
from counterpoint.sequencing import SequencingProblem, check_consistency, HEURISTICS
from counterpoint.sequencing.heuristics import order_wait_lower_bound

checks=[]
for seed in range(6):
    inst = instance(seed, orders=4)
    prob = SequencingProblem(inst, objective='order_wait')
    h0 = order_wait_lower_bound(prob, prob.initial())
    opt = sequence(inst, strategy='ucs', objective='order_wait')
    true_cost = opt.mean_wait_seconds * len(prob.order_ids)
    # sample a path of states and test the consistency inequality on each transition
    states=[prob.initial()]; s=prob.initial()
    for _ in range(6):
        succ = prob.successors(s)
        if not succ: break
        s = succ[len(states)%len(succ)][0]; states.append(s)
    viol = check_consistency(prob, HEURISTICS['order_wait'], states)
    checks.append({'seed': seed, 'h(root)': round(h0,1), 'true optimal': round(true_cost,1),
                   'admissible': h0 <= true_cost + 1e-6,
                   'h/optimal': round(h0/true_cost,3) if true_cost else None,
                   'consistency violations': len(viol)})
display(pd.DataFrame(checks))
"""),
    md("""
`h/optimal` is the informedness ratio: closer to 1 means fewer nodes expanded.
The values below ~0.6 are the price of ignoring contention, and they show up
directly in the node counts next.
"""),
    md("## 3.3 Informed vs uninformed: nodes, cost, time"),
    code("""
rows=[]
for seed in range(6):
    inst = instance(seed, orders=5)
    if len(inst.work) > 12: continue
    for label, kwargs in [('A* (order_wait heuristic)', dict(strategy='astar')),
                          ('UCS (uninformed)', dict(strategy='ucs')),
                          ('BFS (uninformed)', dict(strategy='bfs')),
                          ('Greedy best-first', dict(strategy='greedy'))]:
        r = sequence(inst, **kwargs)
        rows.append({'seed':seed,'algorithm':label,'items':len(inst.work),
                     'nodes expanded':r.nodes_expanded,'nodes generated':r.nodes_generated,
                     'path cost (mean wait s)':round(r.mean_wait_seconds,1),
                     'runtime ms':round(r.runtime_seconds*1000,1),'optimal':r.optimal})
    b = fifo_schedule(inst)
    rows.append({'seed':seed,'algorithm':'FIFO (no search)','items':len(inst.work),
                 'nodes expanded':0,'nodes generated':len(inst.work),
                 'path cost (mean wait s)':round(b.mean_wait_seconds,1),
                 'runtime ms':round(b.runtime_seconds*1000,1),'optimal':False})
search = pd.DataFrame(rows)
display(search.groupby('algorithm').agg({'nodes expanded':'mean','nodes generated':'mean',
        'path cost (mean wait s)':'mean','runtime ms':'mean'}).round(1))
"""),
    code("""
agg = search.groupby('algorithm')['nodes expanded'].mean().sort_values()
fig, ax = plt.subplots(figsize=(7.2,3.0))
bars = ax.barh(list(agg.index), list(agg.values), color=SERIES[0], height=0.6)
for y,v in enumerate(agg.values):
    ax.annotate(f'{v:,.0f}', (v,y), xytext=(4,0), textcoords='offset points',
                va='center', fontsize=8, color='#666666')
ax.set_xlabel('mean nodes expanded'); ax.grid(axis='y', visible=False)
ax.set_title('What the heuristic buys: A* vs uninformed search (same optimal cost)', loc='left')
plt.show()

a = search[search.algorithm.str.startswith('A*')]['nodes expanded'].mean()
u = search[search.algorithm.str.startswith('UCS')]['nodes expanded'].mean()
print(f'A* expands {u/a:.1f}x fewer nodes than UCS, and reaches the identical cost.')
"""),
    md("""
## 3.4 When does sequencing actually help?

This is the honest part. A* is optimal, so it can never be *worse* than FIFO -
but "not worse" is not the same as "worth deploying". The gain depends almost
entirely on whether arrivals are bursty.
"""),
    code("""
rows=[]
for burst in (True, False):
    for seed in range(12):
        inst = instance(seed, orders=5, burst=burst)
        if len(inst.work) > 12: continue
        a = sequence(inst, strategy='astar'); f = fifo_schedule(inst)
        rows.append({'arrivals': 'burst' if burst else 'staggered', 'seed': seed,
                     'A*': a.mean_wait_seconds, 'FIFO': f.mean_wait_seconds,
                     'gain %': 100*(f.mean_wait_seconds-a.mean_wait_seconds)/f.mean_wait_seconds})
burst_df = pd.DataFrame(rows)
display(burst_df.groupby('arrivals')['gain %'].agg(['mean','max','count']).round(2))

fig, ax = plt.subplots(figsize=(6.6,3.0))
for i, mode in enumerate(['burst','staggered']):
    sub = burst_df[burst_df.arrivals==mode]
    ax.scatter(sub['seed'], sub['gain %'], color=SERIES[i], s=42, label=mode, zorder=3,
               edgecolor='white', linewidth=1.2)
ax.axhline(0, color='#9c9c9c', lw=1)
ax.set_xlabel('instance'); ax.set_ylabel('wait reduction vs FIFO (%)')
ax.set_title('Sequencing pays off under burst arrivals, and almost never otherwise', loc='left')
ax.legend()
plt.show()
"""),
    md("""
**Finding.** Under burst arrivals A* cuts mean wait by roughly 4-6% and
occasionally 14%. Under staggered arrivals the gain is usually exactly zero -
FIFO is already optimal, because arrival order and a good processing order
coincide. A cafe with a steady trickle of customers should not deploy this
component; a cafe with a 08:30 wave should.

## 3.5 Where it stops working

The state space is `O(2^n)` in committed items. Measured scaling decides the
production cap.
"""),
    code("""
import time
rows=[]
for n in (6, 8, 10, 12, 13):
    for seed in range(4):
        rng = random.Random(100+seed); work=[]
        for k in range(n):
            item,st,sec,cfg = rng.choice(MENU)
            work.append(WorkItem(f'w{k}',item,st,sec,f'o{k//2}',0,cfg))
        inst = CommittedWork(tuple(work), {'steam':1,'bar':1,'counter':1,'oven':2},
                             {'steam':15,'bar':20,'counter':0,'oven':45}, 300)
        t=time.perf_counter()
        try:
            r = sequence(inst, strategy='astar'); ms=(time.perf_counter()-t)*1000
            rows.append({'items':n,'ms':ms,'expanded':r.nodes_expanded,'completed':True})
        except RuntimeError:
            rows.append({'items':n,'ms':np.nan,'expanded':np.nan,'completed':False})
scaling = pd.DataFrame(rows).groupby('items').agg(
    median_ms=('ms','median'), max_ms=('ms','max'),
    median_expanded=('expanded','median'), completed=('completed','mean')).round(1)
display(scaling)

fig, ax = plt.subplots(figsize=(6.4,3.0))
ax.plot(scaling.index, scaling['median_ms'], marker='o', color=SERIES[0], label='median')
ax.plot(scaling.index, scaling['max_ms'], marker='o', color=SERIES[1], ls='--', label='worst case')
ax.axhline(1000, color='#9c9c9c', lw=1, ls=':')
ax.annotate('1s - a counter terminal cannot stall longer', (6, 1050), fontsize=8, color='#666666')
ax.set_yscale('log'); ax.set_xlabel('committed work items'); ax.set_ylabel('runtime (ms, log)')
ax.set_title('A* runtime scaling sets the production cap', loc='left')
ax.legend()
plt.show()
print('Beyond 12 items the pipeline degrades to FIFO on purpose (config/operations.yaml:')
print('max_work_items_for_search). A slow answer mid-rush is worse than a good-enough one.')
"""),
]


# ===========================================================================
# 04 :: planning
# ===========================================================================

NB04 = [
    md("""
# 04 - Planning: allocating a shift

**Component evidence required by the brief:** a formal planning model with
preconditions, effects and explicit resource constraints; at least three goals
competing for resources; the generated plan; and an analysis of plan quality
and what changes when resources change.

The question is not *how do we achieve the goal*. The front desk cannot
achieve all its goals. The question is **which goals to give up**.
"""),
    code(PREAMBLE),
    code("""
from counterpoint.integration import FrontDeskSystem
from counterpoint.contracts import Scenario, QueuedOrder, DayType, Weather, LocalEvent
from counterpoint.planning import build_domain, reweight_goals, plan, greedy_plan

system = FrontDeskSystem(DOMAIN)
profiles = system.profiles
scenario = Scenario(day_type=DayType.WEEKDAY, weather=Weather.COLD_WET,
                    local_event=LocalEvent.NONE, minute=95, queue_depth=6,
                    staff_available=2, stock={i:3 for i in profiles})
queue = [QueuedOrder('o1',('latte','croissant'),0), QueuedOrder('o2',('americano','ham_cheese_croissant'),0),
         QueuedOrder('o3',('cappuccino',),20), QueuedOrder('o4',('matcha_latte','lemon_tart'),35)]
domain = build_domain(profiles, queue, scenario, system.kb.spec, system.operations)
print(f'{len(domain.actions)} actions, {len(domain.goals)} goals, {len(domain.resources)} resource pools')
"""),
    md("## 4.1 The domain: actions with preconditions, effects and resource draws"),
    code("""
display(pd.DataFrame([
    {'action': a.name,
     'preconditions': ', '.join(sorted(a.preconditions)),
     'add': ', '.join(sorted(a.add_effects)),
     'delete': ', '.join(sorted(a.delete_effects)),
     'staff s': a.consumes.get('staff_seconds',0),
     'achieves': a.achieves}
    for a in domain.actions
]).head(12))
"""),
    md("""
## 4.2 The problem: the resource has to actually bind

A planner whose every goal is affordable is a rubber stamp. The budget is
staff time between **now and the peak** - not the whole service window -
because stock that reaches the case after the rush has started has missed the
thing it was for. Budgeting the whole window was the first version of this
model, and it made every goal affordable and the planner decorative.
"""),
    code("""
capacity = domain.resource('staff_seconds').capacity
demanded = sum(a.consumes.get('staff_seconds',0) for a in domain.actions)
print(f'staff-seconds available : {capacity:,.0f}')
print(f'staff-seconds demanded  : {demanded:,.0f}')
print(f'oversubscription        : {demanded/capacity:.2f}x  -> the constraint binds')
print()
kinds = pd.Series([g.goal_id.split('::')[0] for g in domain.goals]).value_counts()
print('competing goal types:'); print(kinds.to_string())
"""),
    md("""
## 4.3 The generated plan (hand-off H3 applied)

Restock utilities come from the Bayesian network:

    gain  = P(stockout) x units x price x margin
    waste = (1 - P(stockout)) x units x price x (1-margin) x waste_fraction
    U     = gain - waste

Note the goals that come out **negative**: for those, the expected waste
exceeds the expected recovered sale, so restocking is actively the wrong move.
A par-level rule cannot represent that at all.
"""),
    code("""
report = system.estimator.report(scenario)
weighted = reweight_goals(domain, report, profiles, system.operations)
result = plan(weighted, staff_count=scenario.staff_available)

print(result.summary()); print()
rows = [{'goal': g.description, 'utility': round(g.utility,1), 'outcome': 'committed'} for g in result.achieved]
rows += [{'goal': g.description, 'utility': round(g.utility,1), 'outcome': 'DROPPED'} for g in result.unachieved]
display(pd.DataFrame(rows).sort_values('utility', ascending=False).reset_index(drop=True))
"""),
    code("""
plan_rows = pd.DataFrame(rows).sort_values('utility')
fig, ax = plt.subplots(figsize=(7.6,4.2))
colours = [SERIES[0] if o=='committed' else '#c8c8c8' for o in plan_rows['outcome']]
ax.barh(plan_rows['goal'].str.slice(0,42), plan_rows['utility'], color=colours, height=0.62)
ax.axvline(0, color='#9c9c9c', lw=1)
for y,(v,o) in enumerate(zip(plan_rows['utility'], plan_rows['outcome'])):
    ax.annotate(f'{v:.0f}', (v,y), xytext=(4 if v>=0 else -4,0), textcoords='offset points',
                va='center', ha='left' if v>=0 else 'right', fontsize=8, color='#666666')
ax.set_xlabel('utility (expected contribution)'); ax.grid(axis='y', visible=False)
ax.set_title('Committed (blue) vs dropped (grey) goals\\nNegative utility = restocking would cost more in waste than it recovers', loc='left')
plt.show()
"""),
    md("## 4.4 Plan quality: branch and bound against a greedy baseline"),
    code("""
comp=[]
for label, fn in [('branch and bound', plan), ('greedy density', greedy_plan)]:
    r = fn(weighted, staff_count=scenario.staff_available)
    comp.append({'planner': label, 'utility': round(r.total_utility,2),
                 'goals committed': len(r.achieved), 'goals dropped': len(r.unachieved),
                 'staff utilisation': round(r.utilisation.get('staff_seconds',0),3),
                 'nodes expanded': r.nodes_expanded, 'ms': round(r.runtime_seconds*1000,2),
                 'optimal': r.optimal})
display(pd.DataFrame(comp))
print('Greedy is often optimal here. The report should say so: branch and bound buys')
print('a guarantee, and on this problem size the guarantee is usually free but rarely needed.')
"""),
    md("""
## 4.5 What changes when resources change

The brief asks for this explicitly. Staff count is the resource that matters,
so sweep it and watch which goals survive.
"""),
    code("""
import dataclasses
rows=[]
for staff in (1,2,3,4):
    sc = dataclasses.replace(scenario, staff_available=staff)
    d = build_domain(profiles, queue, sc, system.kb.spec, system.operations)
    w = reweight_goals(d, system.estimator.report(sc), profiles, system.operations)
    r = plan(w, staff_count=staff)
    rows.append({'staff': staff,
                 'staff-seconds': round(d.resource('staff_seconds').capacity),
                 'utility': round(r.total_utility,1),
                 'orders served': sum(1 for g in r.achieved if g.goal_id.startswith('serve::')),
                 'restocks': sum(1 for g in r.achieved if g.goal_id.startswith('restock::')),
                 'catering': any(g.goal_id=='catering' for g in r.achieved),
                 'utilisation': round(r.utilisation.get('staff_seconds',0),2)})
sweep_df = pd.DataFrame(rows); display(sweep_df)

fig, ax = plt.subplots(figsize=(6.8,3.2))
w = 0.38
x = np.arange(len(sweep_df))
b1 = ax.bar(x-w/2, sweep_df['orders served'], w, color=SERIES[0], label='orders served')
b2 = ax.bar(x+w/2, sweep_df['restocks'], w, color=SERIES[1], label='restock runs')
label_bars(ax, b1, sweep_df['orders served']); label_bars(ax, b2, sweep_df['restocks'])
ax.set_xticks(x); ax.set_xticklabels([f'{s} staff' for s in sweep_df['staff']])
ax.set_ylabel('goals committed'); ax.grid(axis='x', visible=False)
ax.set_title('Serving the queue is protected; restocking absorbs the cut', loc='left')
ax.legend()
plt.show()
"""),
    md("""
**Reading it.** Orders served barely moves as staff are removed - serve goals
carry utility around 110 against a restock's 15-25, so the planner protects
the queue and lets back-of-house work absorb the loss. That is the correct
priority for a cafe, and it is a *consequence* of the utility model rather
than a special case in the code. It is also the behaviour the H5 feedback loop
relies on: when a schedule breaches the service level, there is always a
lower-value non-serving goal available to sacrifice.
"""),
    code("""
# Deadline pressure: the same goals, consulted later in the morning.
rows=[]
for minute in (30, 60, 90, 110, 125):
    sc = dataclasses.replace(scenario, minute=minute)
    d = build_domain(profiles, queue, sc, system.kb.spec, system.operations)
    w = reweight_goals(d, system.estimator.report(sc), profiles, system.operations)
    r = plan(w, staff_count=2)
    rows.append({'minute': minute, 'staff-seconds': round(d.resource('staff_seconds').capacity),
                 'restocks': sum(1 for g in r.achieved if g.goal_id.startswith('restock::')),
                 'utility': round(r.total_utility,1)})
late = pd.DataFrame(rows); display(late)
print('Peak starts at minute', system.kb.spec.meta['peak_start_minute'],
      '- the restock window closes as it approaches.')
"""),
]


# ===========================================================================
# 05 :: integration + evaluation
# ===========================================================================

NB05 = [
    md("""
# 05 - Integration and Evaluation

**Brief requirements covered here:** the two-or-more real hand-offs, the
end-to-end run, and an honest comparison against at least one simpler baseline
reporting where integration helps, where it does not, and why.

Six hand-offs are wired, including a feedback edge from the search back into
the planner.
"""),
    code(PREAMBLE),
    code("""
from counterpoint.integration import FrontDeskSystem, PipelineOptions
from counterpoint.contracts import Scenario, QueuedOrder, CustomerRequest, DayType, Weather, LocalEvent
system = FrontDeskSystem(DOMAIN)
profiles = system.profiles
"""),
    md("""
## 5.1 The hand-offs

| ID | Producer | Payload | Consumer |
|----|----------|---------|----------|
| H1 | Knowledge representation | `ItemProfile` (bn_parents) | Bayesian network |
| H2 | Knowledge representation | `PlanningDomain` | Planner |
| H3 | Bayesian network | `DemandReport` | Planner |
| H4 | Planner | `CommittedWork` | A* sequencer |
| H5 | A* sequencer | `ScheduleResult.feasible` | Planner (**feedback**) |
| H6 | A* sequencer | quoted wait | Bayesian network |

Each has an automated test in `tests/test_handoffs.py`, and each test checks
two things: that the payload crosses the boundary, and that it **changes what
the consumer does**. A test that only checks the first passes just as happily
when the consumer ignores the payload.
"""),
    code("""
# H3 demonstrated: the same situation, with and without Bayesian utilities.
from counterpoint.planning import build_domain, reweight_goals, plan
scenario = Scenario(day_type=DayType.WEEKDAY, weather=Weather.COLD_WET, local_event=LocalEvent.NONE,
                    minute=95, queue_depth=6, staff_available=2, stock={i:3 for i in profiles})
queue = [QueuedOrder('o1',('latte','croissant'),0), QueuedOrder('o2',('americano','ham_cheese_croissant'),0),
         QueuedOrder('o3',('cappuccino',),20), QueuedOrder('o4',('matcha_latte','lemon_tart'),35)]

d = build_domain(profiles, queue, scenario, system.kb.spec, system.operations)
flat = plan(d, staff_count=2)
bayes = plan(reweight_goals(d, system.estimator.report(scenario), profiles, system.operations), staff_count=2)

def restocks(p): return sorted(g.goal_id.split('::')[1] for g in p.achieved if g.goal_id.startswith('restock::'))
print('without H3 (flat KB utilities):', restocks(flat))
print('with    H3 (BN posteriors)    :', restocks(bayes))
print('\\nsame staff budget, different choice ->', set(restocks(flat)) != set(restocks(bayes)))
"""),
    code("""
# H5 demonstrated: an overloaded queue pushes feasibility back to the planner.
overload = Scenario(day_type=DayType.WEEKDAY, weather=Weather.COLD_WET, local_event=LocalEvent.NONE,
                    minute=95, queue_depth=9, staff_available=1, stock={i:0 for i in profiles})
heavy = [QueuedOrder(f'o{i}',(item,),0) for i,item in
         enumerate(['latte','cappuccino','matcha_latte','hot_chocolate','chai_latte'],1)]

with_fb = system.decide(overload, heavy, None, PipelineOptions(use_feedback=True))
without  = system.decide(overload, heavy, None, PipelineOptions(use_feedback=False))
display(pd.DataFrame([
    {'configuration':'feedback ON','replans':with_fb.replans,'longest wait s':with_fb.schedule.max_wait_seconds,
     'mean wait s':round(with_fb.schedule.mean_wait_seconds,1),'within service level':with_fb.schedule.feasible},
    {'configuration':'feedback OFF','replans':without.replans,'longest wait s':without.schedule.max_wait_seconds,
     'mean wait s':round(without.schedule.mean_wait_seconds,1),'within service level':without.schedule.feasible},
]))
print('The loop drops a back-of-house goal, which frees a staff member to open a second')
print('slot at the bottleneck station. Queued orders are never sacrificed.')
"""),
    md("## 5.2 End to end, one call"),
    code("""
decision = system.decide(scenario, queue, CustomerRequest(exclude_allergens=('nut',)))
print(decision.narrative); print()
print('Recommendations under a nut allergy:')
for r in decision.recommendations:
    print(f'  {r.name:28s} {r.verdict.value:24s} stockout {r.p_stockout:5.1%}  {r.reason[:44]}')
print()
print(f'Quote: {decision.quoted_wait_seconds}s   '
      f'P(walk out): {system.estimator.abandon_risk(scenario, decision.quoted_wait_seconds):.0%}')
"""),
    md("""
## 5.3 Evaluation

Paired design: every configuration sees the **same** day - same scenario, same
queue, same realised demand - so differences are attributable to the
configuration rather than to luck.

Three load regimes, because averaging them hides both results. A planner and a
search have nothing to decide on a quiet morning.

**A limit stated up front:** realised demand is drawn from the same generative
family the network assumes. These experiments can show the pipeline *uses* its
beliefs well. They cannot show the beliefs are *right* about a real cafe. Only
a real POS history would.
"""),
    code("""
from counterpoint.evaluation import run_experiment, summarise, paired_deltas
import time
t = time.perf_counter()
DAYS = 150          # matches the figures quoted in README.md and docs/
results = run_experiment(system, days=DAYS, seed=20260408)
print(f'{len(results)} runs in {time.perf_counter()-t:.0f}s')
display(summarise(results)[['contribution','lost_sales','waste','mean_wait','max_wait',
                            'breach_rate','restocks','replans','unsafe']])
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
for ax, regime in zip(axes, ['quiet','normal','rush']):
    sub = results[results.regime==regime].groupby('config')['mean_wait'].mean().sort_values()
    colours = [SERIES[0] if c=='full' else '#c8c8c8' for c in sub.index]
    ax.barh(list(sub.index), list(sub.values), color=colours, height=0.6)
    for y,v in enumerate(sub.values):
        ax.annotate(f'{v:.0f}', (v,y), xytext=(3,0), textcoords='offset points',
                    va='center', fontsize=8, color='#666666')
    ax.set_title(regime, loc='left'); ax.grid(axis='y', visible=False)
axes[0].set_xlabel('mean customer wait (s)')
fig.suptitle('Full system (blue) vs ablations and the naive baseline, by load regime',
             x=0.005, ha='left', fontsize=11, fontweight='semibold')
plt.tight_layout(); plt.show()
"""),
    code("""
for regime in ['quiet','normal','rush']:
    print(f'--- paired vs full, mean wait, regime={regime} (negative = full is faster) ---')
    display(paired_deltas(results, metric='mean_wait', regime=regime))
"""),
    code("""
print('--- paired vs full, contribution, rush ---')
display(paired_deltas(results, metric='contribution', regime='rush'))
print('\\nBreach rate (fraction of days over the service level):')
display(results.pivot_table(index='config', columns='regime', values='breach', aggfunc='mean').round(4))
print('\\nAllergen-unsafe recommendations, all configs, all days:',
      int(results['unsafe'].sum()), 'out of', len(results), 'runs')
"""),
    md("""
## 5.4 The findings, computed rather than asserted

The cell below derives each headline claim from `results` and prints whether
the paired interval supports it. Writing conclusions by hand is how a report
ends up contradicting its own table: an earlier draft of this notebook claimed
contribution differences were "within noise", which was true at 40 simulated
days and false at 150.
"""),
    code("""
def verdict(delta_row):
    lo, hi = delta_row['ci95_low'], delta_row['ci95_high']
    if lo > 0:  return 'full significantly BETTER'
    if hi < 0:  return 'full significantly WORSE'
    return 'not distinguishable'

print('=' * 74)
print('1. SEQUENCING  - does A* beat FIFO on customer wait?')
print('=' * 74)
for reg in ['quiet','normal','rush']:
    d = paired_deltas(results, metric='mean_wait', regime=reg)
    r = d[d.config=='no_search_fifo'].iloc[0]
    print(f'  {reg:7s} full - FIFO = {r["mean_mean_wait_gain"]:+7.2f}s  '
          f'CI({r["ci95_low"]:+.2f}, {r["ci95_high"]:+.2f})  '
          f'wins {r["losses"]:3d} / loses {r["wins"]:3d}   '
          f'{"A* FASTER, significant" if r["ci95_high"] < 0 else "not distinguishable"}')

print()
print('=' * 74)
print('2. FEEDBACK LOOP (H5) - does it remove service-level breaches?')
print('=' * 74)
br = results.pivot_table(index='config', columns='regime', values='breach', aggfunc='mean')
for reg in ['quiet','normal','rush']:
    print(f'  {reg:7s} full {br.loc["full",reg]:.4f}   no_feedback {br.loc["no_feedback",reg]:.4f}   '
          f'naive {br.loc["naive_par_fifo",reg]:.4f}')

print()
print('=' * 74)
print('3. SAFETY - the metric with no acceptable trade-off')
print('=' * 74)
print(f'  allergen-unsafe recommendations: {int(results.unsafe.sum())} out of {len(results)} runs')

print()
print('=' * 74)
print('4. CONTRIBUTION - does the integrated system make more money?')
print('=' * 74)
for reg in ['quiet','normal','rush']:
    d = paired_deltas(results, metric='contribution', regime=reg)
    r = d[d.config=='naive_par_fifo'].iloc[0]
    print(f'  {reg:7s} vs naive baseline = {r["mean_contribution_gain"]:+8.2f}  '
          f'CI({r["ci95_low"]:+7.2f}, {r["ci95_high"]:+7.2f})   {verdict(r)}')
"""),
    code("""
# Why does the baseline win on money? Decompose the trade it is making.
rush = results[results.regime=='rush'].groupby('config')[['restocks','lost_sales','waste','contribution']].mean()
display(rush.loc[['full','naive_par_fifo']].round(2))

econ = system.operations['economics']
m, wf = econ['gross_margin'], econ['waste_fraction']
cost_lost  = m
cost_waste = (1-m)*wf
print(f"cost of one lost sale  : {cost_lost:.3f} x price")
print(f"cost of one wasted unit: {cost_waste:.3f} x price")
print(f"ratio                  : {cost_lost/cost_waste:.2f}x  -> a lost sale is "
      f"{cost_lost/cost_waste:.1f}x more expensive than waste")
print()
print('Under these numbers, over-stocking is the correct economic policy, and the')
print("planner's selectivity is a liability. The planner is maximising the utility")
print('function it was given, correctly. The utility function encodes a margin')
print('nobody measured.')
"""),
    md("""
### What this means

**Where integration helps.**

- **Sequencing.** A* cuts mean customer wait against FIFO in every regime, and
  the paired interval excludes zero under rush load. It is the most reliable
  gain in the system, and it never loses - A* is optimal for the objective, so
  the worst case is a tie.
- **The feedback loop.** H5 cuts the rush breach rate roughly six-fold. The
  planner always has a lower-value back-of-house goal to sacrifice, and
  sacrificing it frees a station slot, so the next schedule is genuinely
  better rather than merely re-sorted.
- **Safety.** Zero unsafe recommendations across every configuration and every
  simulated day. That comes from the knowledge base being four-valued and
  fail-closed - not from the integration, and it is worth being precise about
  which component earned it.

**Where it does not.**

- **Contribution: the integrated system does not beat the naive baseline -
  and at 150 days per regime it loses to it under normal and rush load.** Read
  the verdicts printed above rather than this sentence: they are computed from
  this run, and at smaller day counts the same point estimates sit inside the
  interval and read as "not distinguishable". The direction is stable; the
  significance depends on how many days you run.

  The cause is decomposed above: the naive rule over-stocks, and under a 65%
  margin a lost sale costs 2.3x what waste costs, so over-stocking is right.
  This is a result about
  `config/operations.yaml`, not about the inference - and it is the parameter
  a real cafe would have to pin down before deploying any of this. A business
  with thinner margins or shorter shelf lives could flip the sign; the knob to
  test that with is `economics.gross_margin`.
- **Quiet mornings.** The naive baseline is statistically indistinguishable
  from the full system, and it is simpler, faster and easier to explain.
- **The Bayesian hand-off.** H3 demonstrably changes *which* items get
  restocked - section 5.1 shows it directly - but its contribution effect sits
  inside the noise in all three regimes. The posteriors are doing something;
  the evidence that it pays is not here.
- **Branch and bound** matches greedy density ordering on the large majority of
  days. The optimality guarantee is real and rarely needed.

**The honest summary.** This system makes customers wait less and keeps the
counter inside its service level. On this evidence it does **not** make more
money than a clipboard, and the reason is an economic assumption rather than
anything about the AI. That is a more useful conclusion than a win would have
been, because it names the measurement that would settle the question.
"""),
]


DOWNLOAD_SECTION = [
    md("""
---

# Download the results

Run the cell below once the notebook has finished. It bundles everything worth
keeping — the saved evaluation sweep, the verification report, and this
notebook with its outputs — into a single zip.

* **In Colab** it downloads straight to your computer, and also drops a copy in
  your Drive if Drive is mounted.
* **Locally** it writes the zip beside the project and prints the full path.

This is what you attach to a submission, or hand to someone who wants the
numbers without running anything.
"""),
    code('''
# ============================================================================
# DOWNLOAD RESULTS - run after the notebook has finished.
# ============================================================================
import importlib.util, shutil, zipfile
from datetime import datetime
from pathlib import Path

IN_COLAB = importlib.util.find_spec("google.colab") is not None
ROOT = Path.cwd()
bundle = ROOT / f"counterpoint-results-{datetime.now():%Y%m%d-%H%M}.zip"

WANTED = ["results", "Counterpoint_Complete.ipynb", "README.md", "docs"]

with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in WANTED:
        source = ROOT / name
        if not source.exists():
            print(f"  skipped (not found): {name}")
            continue
        if source.is_dir():
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(ROOT))
        else:
            archive.write(source, source.relative_to(ROOT))

print(f"bundled {bundle.name}  ({bundle.stat().st_size / 1e6:.2f} MB)")
with zipfile.ZipFile(bundle) as archive:
    for entry in archive.namelist():
        print("   ", entry)

if IN_COLAB:
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        shutil.copy2(bundle, drive / bundle.name)
        print(f"\\nsaved to Drive: MyDrive/{bundle.name}")
    from google.colab import files
    print("\\nstarting download ...")
    files.download(str(bundle))
else:
    print(f"\\nsaved locally:\\n  {bundle.resolve()}")
'''),
    md("""
### If you only want the raw numbers

`results/` already holds everything, with no need to re-run anything:

| File | What it is |
|---|---|
| `verification_report.md` | the 34-check pass/fail report, human-readable |
| `verification.json` | the same, machine-readable |
| `evaluation_summary.csv` | mean outcome per configuration and load regime |
| `evaluation_raw.csv` | all 2,700 per-day runs behind the summary |
| `evaluation_meta.json` | how and when the sweep was generated |

In Colab you can also grab a single file from the pane on the left, or:

```python
from google.colab import files
files.download("results/verification_report.md")
```
"""),
]

NOTEBOOKS = {
    "01_knowledge_representation.ipynb": NB01,
    "02_bayesian_network.ipynb": NB02,
    "03_search_sequencing.ipynb": NB03,
    "04_planning_allocation.ipynb": NB04,
    "05_integration_and_evaluation.ipynb": NB05,
}

COMBINED_NAME = "Counterpoint_Complete.ipynb"

COMBINED_HEADER = """\
# Counterpoint — Integrated AI Decision System

### AAI6600 Final Group Project · complete notebook

**One working AI system for a counter-service front desk**, integrating all
four assignment components. The output of one component is the input of
another, and the system answers a question none of them could answer alone:

> It is 08:35 on a wet Tuesday. A customer with a nut allergy is at the
> counter, five orders are waiting, the pastry case is half empty and there is
> a catering order due at ten. Two people are working.
>
> **What do we offer them, what do we promise, what do we make first, and do we
> pull someone off the bar to restock?**

---

## Contents

| § | Component | Brief requirement evidenced |
|---|---|---|
| **1** | Knowledge representation | schema, example queries with outputs, how the KB feeds other components |
| **2** | Bayesian network | network diagram, CPT sources, ≥2 inference queries with interpretation, sensitivity analysis |
| **3** | Search | informed vs uninformed, admissibility argument, nodes expanded / path cost / runtime |
| **4** | Planning | formal model with resource constraints, ≥3 competing goals, plan, resource analysis |
| **5** | Integration & evaluation | the six hand-offs, end-to-end run, comparison against a simpler baseline |

## The six hand-offs

| ID | Producer | Payload | Consumer |
|----|----------|---------|----------|
| **H1** | Knowledge base | `ItemProfile.bn_parents` | Bayesian network |
| **H2** | Knowledge base | `PlanningDomain` | Planner |
| **H3** | Bayesian network | `DemandReport` | Planner |
| **H4** | Planner | `CommittedWork` | A* sequencer |
| **H5** | A* sequencer | `ScheduleResult.feasible` | Planner (**feedback**) |
| **H6** | A* sequencer | quoted wait | Bayesian network |

---

## How to run this

**Kernel → Restart & Run All.** The first cell finds the project by itself —
there is nothing to configure and no path to edit. Expect roughly 6–10
minutes; Part 5 runs a 150-day paired evaluation sweep.

| Where you are | What to do |
|---|---|
| **Google Colab** | Upload `counterpoint-aai6600.zip` to your Drive *or* to the file pane on the left, open this notebook, and Run All. The setup cell mounts Drive if it needs to, finds the zip, unpacks it and installs anything missing. |
| **VS Code** | Open the project folder, open this notebook, pick a Python 3.10+ interpreter, Run All. |
| **JupyterLab / classic Jupyter** | `pip install -r requirements.txt`, then open this notebook and Run All. |
| **Only have the zip?** | Put it in the same folder as this notebook and Run All — the setup cell unpacks it. |

The setup cell searches the current folder, its parents, their immediate
subfolders, and (in Colab) `/content` and your Drive. It prints where it found
things, so if something is wrong you can see what it saw.

---

**This notebook is generated** by `tools/build_notebooks.py`. Edit that file,
not this one — `python tools/build_notebooks.py --execute` rebuilds it.
"""

SECTION_DIVIDERS = {
    "01_knowledge_representation.ipynb": (
        "# Part 1 — Knowledge Representation\n\n"
        "*What can we safely serve, and what substitutes for what.*\n\n---"
    ),
    "02_bayesian_network.ipynb": (
        "# Part 2 — Bayesian Network\n\n"
        "*What is likely to run out before the peak.*\n\n---"
    ),
    "03_search_sequencing.ipynb": (
        "# Part 3 — Search: queue sequencing\n\n"
        "*What order to make the queue in.*\n\n---"
    ),
    "04_planning_allocation.ipynb": (
        "# Part 4 — Planning: allocating a shift\n\n"
        "*What to commit to, and what to give up.*\n\n---"
    ),
    "05_integration_and_evaluation.ipynb": (
        "# Part 5 — Integration and Evaluation\n\n"
        "*The six hand-offs, the end-to-end run, and an honest comparison.*\n\n---"
    ),
}


def combined_cells() -> list[nbf.NotebookNode]:
    """Merge the five notebooks into one, with a single shared preamble.

    Each source notebook opens with the same import preamble. Running it five
    times would be harmless but noisy, so the preamble is hoisted once to the
    top and the per-notebook copies are dropped. Everything else runs in
    order; later parts deliberately rebind `system`, `profiles` and so on, so
    each part stays readable on its own.
    """
    preamble_source = PREAMBLE.strip()
    cells = [md(COMBINED_HEADER), code(BOOTSTRAP.strip()), code(preamble_source)]

    for filename, source_cells in NOTEBOOKS.items():
        cells.append(md(SECTION_DIVIDERS[filename]))
        for index, cell in enumerate(source_cells):
            if cell.cell_type == "code" and cell.source.strip() == preamble_source:
                continue
            # The first markdown cell of each notebook repeats its own title,
            # which the section divider above has just supplied.
            if index == 0 and cell.cell_type == "markdown":
                body = cell.source.split("\n", 1)
                cells.append(md(body[1].strip() if len(body) > 1 else cell.source))
                continue
            cells.append(cell)

    cells.extend(DOWNLOAD_SECTION)
    return cells


def _metadata() -> dict:
    return {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }


def build(
    execute: bool = False, combined_only: bool = False, split_only: bool = False
) -> list[Path]:
    written: list[Path] = []

    targets: dict[str, list] = {}
    if not combined_only:
        # The per-part notebooks each need the bootstrap too, since any one of
        # them may be opened on its own.
        for filename, source_cells in NOTEBOOKS.items():
            prepared = list(source_cells)
            for index, cell in enumerate(prepared):
                if cell.cell_type == "code" and cell.source.strip() == PREAMBLE.strip():
                    prepared.insert(index, code(BOOTSTRAP.strip()))
                    break
            targets[filename] = prepared
    if not split_only:
        targets[COMBINED_NAME] = combined_cells()

    for filename, cells in targets.items():
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata.update(_metadata())
        # The combined notebook lives at the repository root: it is the single
        # file a reader opens first, and burying it in notebooks/ alongside the
        # five parts invites opening the wrong one.
        path = (REPO_ROOT if filename == COMBINED_NAME else NOTEBOOK_DIR) / filename
        # Only create notebooks/ when something is actually going into it. An
        # empty directory next to the real notebook is worse than no directory:
        # it is exactly where someone looks first, and finding it empty reads
        # as "the file is missing" rather than "the file is elsewhere".
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(notebook, path)
        written.append(path)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(cells)} cells)")

    if execute:
        for path in written:
            print(f"executing {path.name} ...", flush=True)
            completed = subprocess.run(
                [
                    sys.executable, "-m", "jupyter", "nbconvert",
                    "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1800",
                    str(path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                print(completed.stdout[-3000:])
                print(completed.stderr[-3000:], file=sys.stderr)
                raise SystemExit(f"execution failed: {path.name}")
            print(f"  OK {path.name}")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run the notebooks after writing")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", dest="write_split", action="store_true",
                       help="also write the five per-part notebooks into notebooks/")
    group.add_argument("--split-only", action="store_true",
                       help="write only the five per-part notebooks")
    args = parser.parse_args()
    # One notebook is the deliverable. The five parts are available with --all
    # for anyone who wants to work on a component in isolation, but shipping
    # both invites someone opening the wrong one.
    build(
        execute=args.execute,
        combined_only=not (args.write_split or args.split_only),
        split_only=args.split_only,
    )
