"""A discrete Bayesian network with exact and approximate inference.

Implements, from scratch:

* **Variable elimination** with a min-fill elimination order and ancestral
  pruning. Pruning is what keeps the full 70-plus-node front-desk network
  tractable: a query about one item's stockout risk touches that item's
  sub-network and the shared traffic core, and nothing else.
* **Likelihood weighting**, an importance sampler, so the report can compare
  exact and approximate inference and show the sampler converging.
* **Brute-force enumeration**, used *only* by the test suite to verify
  variable elimination on small networks. Having a slow, obviously-correct
  reference implementation is how you earn the right to trust the fast one.

Conventions
-----------
* A node's CPT has shape ``(*parent_cardinalities, own_cardinality)`` and each
  row over the last axis sums to 1.
* Evidence is given as ``{variable: state_name}``; state names are mapped to
  indices at the boundary so callers never handle indices.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from .factor import Factor, product

__all__ = ["Node", "BayesNetwork", "InferenceResult"]

CPT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Node:
    """One random variable, its parents and its conditional probability table.

    ``source`` records where the numbers came from -- a learned count, a cited
    figure, or documented expert judgement. The assignment requires CPT
    provenance, and carrying it on the node means the report's CPT-source table
    can be generated rather than maintained by hand.
    """

    name: str
    states: tuple[str, ...]
    parents: tuple[str, ...]
    cpt: np.ndarray
    source: str = "expert judgement (undocumented)"

    @property
    def cardinality(self) -> int:
        return len(self.states)

    def state_index(self, state: str) -> int:
        try:
            return self.states.index(state)
        except ValueError as exc:
            raise KeyError(
                f"'{state}' is not a state of {self.name}; valid: {self.states}"
            ) from exc


@dataclass
class InferenceResult:
    """A posterior plus the diagnostics the report needs."""

    variable: str
    distribution: dict[str, float]
    method: str
    elimination_order: tuple[str, ...] = ()
    factors_considered: int = 0
    max_factor_width: int = 0
    samples: int = 0
    effective_sample_size: float = 0.0

    def __getitem__(self, state: str) -> float:
        return self.distribution[state]

    @property
    def mode(self) -> str:
        return max(self.distribution.items(), key=lambda kv: kv[1])[0]


class BayesNetwork:
    """A directed acyclic graph of :class:`Node` objects."""

    def __init__(self, nodes: Iterable[Node] = ()) -> None:
        self._nodes: dict[str, Node] = {}
        for node in nodes:
            self.add(node)

    # -- construction -------------------------------------------------------
    def add(self, node: Node) -> "BayesNetwork":
        if node.name in self._nodes:
            raise ValueError(f"duplicate node '{node.name}'")
        self._nodes[node.name] = node
        return self

    def set_cpt(self, name: str, cpt: np.ndarray, source: str | None = None) -> "BayesNetwork":
        """Return a copy with one CPT replaced -- the basis of sensitivity analysis."""
        node = self._nodes[name]
        updated = replace(node, cpt=np.asarray(cpt, dtype=float),
                          source=source or node.source)
        clone = BayesNetwork()
        for existing in self._nodes.values():
            clone.add(updated if existing.name == name else existing)
        return clone

    # -- structure ----------------------------------------------------------
    def __contains__(self, name: object) -> bool:
        return name in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def __getitem__(self, name: str) -> Node:
        return self._nodes[name]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    @property
    def cardinality(self) -> dict[str, int]:
        return {n.name: n.cardinality for n in self._nodes.values()}

    @property
    def states(self) -> dict[str, tuple[str, ...]]:
        return {n.name: n.states for n in self._nodes.values()}

    def edges(self) -> list[tuple[str, str]]:
        return [(p, n.name) for n in self._nodes.values() for p in n.parents]

    def children(self, name: str) -> tuple[str, ...]:
        return tuple(n.name for n in self._nodes.values() if name in n.parents)

    def validate(self) -> None:
        """Check parents exist, CPT shapes are right, rows normalise, DAG is acyclic."""
        for node in self._nodes.values():
            for parent in node.parents:
                if parent not in self._nodes:
                    raise ValueError(f"{node.name}: unknown parent '{parent}'")
            expected = tuple(
                self._nodes[p].cardinality for p in node.parents
            ) + (node.cardinality,)
            if tuple(node.cpt.shape) != expected:
                raise ValueError(
                    f"{node.name}: CPT shape {node.cpt.shape}, expected {expected}"
                )
            sums = node.cpt.sum(axis=-1)
            if not np.allclose(sums, 1.0, atol=1e-6):
                worst = float(np.max(np.abs(sums - 1.0)))
                raise ValueError(
                    f"{node.name}: CPT rows must sum to 1 (worst error {worst:.2e})"
                )
            if np.any(node.cpt < -CPT_TOLERANCE):
                raise ValueError(f"{node.name}: CPT has a negative entry")
        self.topological_order()  # raises on a cycle

    def topological_order(self) -> tuple[str, ...]:
        """Kahn's algorithm; raises if the graph contains a cycle."""
        indegree = {name: len(node.parents) for name, node in self._nodes.items()}
        ready = sorted(n for n, d in indegree.items() if d == 0)
        order: list[str] = []
        while ready:
            name = ready.pop(0)
            order.append(name)
            for child in sorted(self.children(name)):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
            ready.sort()
        if len(order) != len(self._nodes):
            remaining = set(self._nodes) - set(order)
            raise ValueError(f"network contains a cycle among {sorted(remaining)}")
        return tuple(order)

    def ancestors(self, names: Iterable[str]) -> set[str]:
        """All ancestors of ``names``, inclusive."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._nodes[current].parents)
        return seen

    # -- factors ------------------------------------------------------------
    def factor_for(self, name: str) -> Factor:
        node = self._nodes[name]
        return Factor.from_cpt(name, node.parents, node.cpt, self.cardinality)

    def _evidence_indices(self, evidence: Mapping[str, str]) -> dict[str, int]:
        return {
            variable: self._nodes[variable].state_index(state)
            for variable, state in evidence.items()
        }

    # -- exact inference ----------------------------------------------------
    def query(
        self,
        target: str,
        evidence: Mapping[str, str] | None = None,
        *,
        elimination_order: Sequence[str] | None = None,
    ) -> InferenceResult:
        """P(target | evidence) by variable elimination.

        Ancestral pruning first: only ancestors of the target and the evidence
        can influence the answer, so every other factor is dropped before any
        multiplication happens.
        """
        evidence = dict(evidence or {})
        if target in evidence:
            raise ValueError(f"'{target}' is both the query variable and evidence")
        if target not in self._nodes:
            raise KeyError(target)

        relevant = self.ancestors([target, *evidence.keys()])
        indices = self._evidence_indices(evidence)

        factors = [
            self.factor_for(name).reduce(indices)
            for name in relevant
        ]
        factors = [f for f in factors if f.variables]

        hidden = [
            v for v in relevant
            if v != target and v not in evidence
        ]
        order = (
            tuple(elimination_order)
            if elimination_order is not None
            else self._min_fill_order(hidden, factors)
        )

        max_width = 0
        considered = len(factors)
        for variable in order:
            touching = [f for f in factors if variable in f.scope]
            if not touching:
                continue
            factors = [f for f in factors if variable not in f.scope]
            merged = product(touching)
            max_width = max(max_width, len(merged.variables))
            factors.append(merged.marginalize(variable))
            considered += 1

        remaining = [f for f in factors if f.variables]
        if not remaining:
            raise RuntimeError("variable elimination removed every factor")
        posterior = product(remaining).normalize()

        if posterior.variables != (target,):
            posterior = Factor(
                (target,),
                posterior._aligned((target,), self.cardinality).reshape(
                    self.cardinality[target]
                ),
                self.cardinality,
            ).normalize()

        return InferenceResult(
            variable=target,
            distribution=posterior.to_dict(self.states),
            method="variable_elimination",
            elimination_order=tuple(order),
            factors_considered=considered,
            max_factor_width=max_width,
        )

    def _min_fill_order(
        self, hidden: Sequence[str], factors: Sequence[Factor]
    ) -> tuple[str, ...]:
        """Greedy min-fill: eliminate the variable adding the fewest fill edges.

        Min-fill is a heuristic, not an optimal ordering -- finding the optimal
        one is NP-hard. It reliably beats a random order and is cheap to
        compute, which is the right trade for a network of this size.
        """
        adjacency: dict[str, set[str]] = {v: set() for v in hidden}
        for factor in factors:
            scope = [v for v in factor.variables if v in adjacency]
            for a, b in itertools.combinations(scope, 2):
                adjacency[a].add(b)
                adjacency[b].add(a)

        order: list[str] = []
        remaining = dict(adjacency)
        while remaining:
            def fill_cost(variable: str) -> tuple[int, int, str]:
                neighbours = remaining[variable] & remaining.keys()
                missing = sum(
                    1
                    for a, b in itertools.combinations(sorted(neighbours), 2)
                    if b not in remaining[a]
                )
                return (missing, len(neighbours), variable)

            chosen = min(remaining, key=fill_cost)
            neighbours = remaining[chosen] & remaining.keys()
            for a, b in itertools.combinations(sorted(neighbours), 2):
                remaining[a].add(b)
                remaining[b].add(a)
            for other in remaining.values():
                other.discard(chosen)
            del remaining[chosen]
            order.append(chosen)
        return tuple(order)

    def enumerate_exact(
        self, target: str, evidence: Mapping[str, str] | None = None
    ) -> InferenceResult:
        """Brute-force enumeration of the full joint. Reference only -- O(prod |X|).

        Used by the test suite to verify :meth:`query`. Never call it on the
        full front-desk network; it exists to be obviously correct, not fast.
        """
        evidence = dict(evidence or {})
        order = self.topological_order()
        if len(order) > 18:
            raise ValueError(
                f"refusing to enumerate {len(order)} variables -- "
                "this reference implementation is exponential by design"
            )
        node_states = [self._nodes[n].states for n in order]
        totals = np.zeros(self.cardinality[target])

        for assignment in itertools.product(*node_states):
            world = dict(zip(order, assignment))
            if any(world[v] != s for v, s in evidence.items()):
                continue
            probability = 1.0
            for name in order:
                node = self._nodes[name]
                parent_idx = tuple(
                    self._nodes[p].state_index(world[p]) for p in node.parents
                )
                probability *= float(
                    node.cpt[parent_idx + (node.state_index(world[name]),)]
                )
            totals[self._nodes[target].state_index(world[target])] += probability

        if totals.sum() <= 0:
            raise ZeroDivisionError("evidence has probability zero")
        totals = totals / totals.sum()
        return InferenceResult(
            variable=target,
            distribution={
                state: float(totals[i])
                for i, state in enumerate(self._nodes[target].states)
            },
            method="enumeration",
        )

    # -- approximate inference ---------------------------------------------
    def likelihood_weighting(
        self,
        target: str,
        evidence: Mapping[str, str] | None = None,
        *,
        samples: int = 20_000,
        rng: np.random.Generator | None = None,
    ) -> InferenceResult:
        """Importance sampling with evidence clamped.

        Each sample fixes the evidence variables and weights the sample by the
        likelihood of that evidence given its sampled parents. Unlike rejection
        sampling, no sample is thrown away -- which matters here because the
        evidence (day, weather, event, stock) is fully specified and rejection
        sampling would discard almost everything.

        The reported effective sample size exposes the method's weakness: when
        evidence is unlikely, weight concentrates on a handful of samples and
        the estimate is far noisier than ``samples`` suggests.
        """
        evidence = dict(evidence or {})
        rng = rng or np.random.default_rng(0)
        order = self.topological_order()
        totals = np.zeros(self.cardinality[target])
        weights = np.zeros(samples)

        for s in range(samples):
            world: dict[str, str] = {}
            weight = 1.0
            for name in order:
                node = self._nodes[name]
                parent_idx = tuple(
                    self._nodes[p].state_index(world[p]) for p in node.parents
                )
                row = node.cpt[parent_idx]
                if name in evidence:
                    world[name] = evidence[name]
                    weight *= float(row[node.state_index(evidence[name])])
                else:
                    world[name] = node.states[
                        int(rng.choice(node.cardinality, p=row / row.sum()))
                    ]
            totals[self._nodes[target].state_index(world[target])] += weight
            weights[s] = weight

        if totals.sum() <= 0:
            raise ZeroDivisionError(
                "every sample had zero weight -- evidence is impossible under the model"
            )
        normalised = totals / totals.sum()
        sum_w = float(weights.sum())
        sum_w2 = float((weights ** 2).sum())
        ess = (sum_w ** 2 / sum_w2) if sum_w2 > 0 else 0.0

        return InferenceResult(
            variable=target,
            distribution={
                state: float(normalised[i])
                for i, state in enumerate(self._nodes[target].states)
            },
            method="likelihood_weighting",
            samples=samples,
            effective_sample_size=ess,
        )

    # -- reporting ----------------------------------------------------------
    def cpt_sources(self) -> dict[str, str]:
        return {n.name: n.source for n in sorted(self._nodes.values(), key=lambda x: x.name)}

    def summary(self) -> dict[str, int]:
        parents = [len(n.parents) for n in self._nodes.values()]
        return {
            "nodes": len(self._nodes),
            "edges": len(self.edges()),
            "max_parents": max(parents) if parents else 0,
            "cpt_entries": int(sum(n.cpt.size for n in self._nodes.values())),
        }

    def to_dot(self) -> str:
        """Graphviz source for the network diagram the report requires."""
        lines = ["digraph BN {", '  rankdir=TB;', '  node [shape=ellipse];']
        for parent, child in self.edges():
            lines.append(f'  "{parent}" -> "{child}";')
        lines.append("}")
        return "\n".join(lines)
