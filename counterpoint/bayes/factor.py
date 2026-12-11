"""Factor algebra -- the arithmetic underneath variable elimination.

A factor is a function from an assignment of discrete variables to a
non-negative real. Conditional probability tables are factors; so are the
intermediate products that variable elimination creates and destroys.

Implementing this from scratch (rather than calling pgmpy) is a requirement of
the assignment, but it also buys something real: ``Factor.table`` is a plain
``numpy`` array whose axes are the factor's variables in order, so every
operation below is one broadcast or one ``sum``, and the notebook can print a
factor at any point in the elimination to show the intermediate state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

__all__ = ["Factor", "product"]


@dataclass(frozen=True)
class Factor:
    """A discrete factor over named variables.

    Parameters
    ----------
    variables:
        Variable names, in the same order as ``table``'s axes.
    table:
        Non-negative array with ``table.shape[i] == cardinality[variables[i]]``.
    cardinality:
        Variable name -> number of states. Carried on the factor so that
        multiplication can align two factors without a global registry.
    """

    variables: tuple[str, ...]
    table: np.ndarray
    cardinality: Mapping[str, int]

    def __post_init__(self) -> None:
        expected = tuple(self.cardinality[v] for v in self.variables)
        if tuple(self.table.shape) != expected:
            raise ValueError(
                f"factor over {self.variables} has table shape "
                f"{self.table.shape}, expected {expected}"
            )
        if np.any(self.table < 0):
            raise ValueError("factor contains a negative entry")

    # -- construction -------------------------------------------------------
    @classmethod
    def from_cpt(
        cls,
        variable: str,
        parents: Sequence[str],
        table: np.ndarray,
        cardinality: Mapping[str, int],
    ) -> "Factor":
        """Build a factor from a CPT laid out as ``(*parent_dims, child_dim)``."""
        variables = tuple(parents) + (variable,)
        return cls(variables, np.asarray(table, dtype=float), dict(cardinality))

    # -- core operations ----------------------------------------------------
    def _aligned(
        self, variables: Sequence[str], cardinality: Mapping[str, int]
    ) -> np.ndarray:
        """Reshape this factor's table for broadcasting over ``variables``."""
        order = [self.variables.index(v) for v in variables if v in self.variables]
        table = np.transpose(self.table, order)
        shape = tuple(
            cardinality[v] if v in self.variables else 1 for v in variables
        )
        return table.reshape(shape)

    def multiply(self, other: "Factor") -> "Factor":
        """Pointwise product over the union of the two variable sets."""
        cardinality = {**dict(self.cardinality), **dict(other.cardinality)}
        for shared in set(self.variables) & set(other.variables):
            if self.cardinality[shared] != other.cardinality[shared]:
                raise ValueError(f"cardinality mismatch on '{shared}'")

        variables = list(self.variables) + [
            v for v in other.variables if v not in self.variables
        ]
        table = self._aligned(variables, cardinality) * other._aligned(
            variables, cardinality
        )
        return Factor(tuple(variables), table, cardinality)

    def marginalize(self, variable: str) -> "Factor":
        """Sum ``variable`` out."""
        if variable not in self.variables:
            return self
        axis = self.variables.index(variable)
        variables = tuple(v for v in self.variables if v != variable)
        return Factor(variables, self.table.sum(axis=axis), self.cardinality)

    def reduce(self, evidence: Mapping[str, int]) -> "Factor":
        """Fix the observed variables to their observed state index."""
        table = self.table
        variables = list(self.variables)
        for variable, state in evidence.items():
            if variable not in variables:
                continue
            axis = variables.index(variable)
            table = np.take(table, state, axis=axis)
            variables.pop(axis)
        return Factor(tuple(variables), table, self.cardinality)

    def normalize(self) -> "Factor":
        total = self.table.sum()
        if total <= 0:
            raise ZeroDivisionError(
                "cannot normalise a factor summing to zero -- the evidence has "
                "probability 0 under this model, which usually means an "
                "impossible evidence combination was supplied"
            )
        return Factor(self.variables, self.table / total, self.cardinality)

    # -- convenience --------------------------------------------------------
    @property
    def scope(self) -> frozenset[str]:
        return frozenset(self.variables)

    def to_dict(self, states: Mapping[str, Sequence[str]]) -> dict[str, float]:
        """Render a single-variable factor as ``{state_name: probability}``."""
        if len(self.variables) != 1:
            raise ValueError(
                f"to_dict needs a single-variable factor, got {self.variables}"
            )
        variable = self.variables[0]
        return {
            name: float(self.table[i]) for i, name in enumerate(states[variable])
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Factor({', '.join(self.variables)}; sum={self.table.sum():.4f})"


def product(factors: Sequence[Factor]) -> Factor:
    """Multiply a sequence of factors, left to right."""
    if not factors:
        raise ValueError("product of an empty factor list is undefined")
    result = factors[0]
    for factor in factors[1:]:
        result = result.multiply(factor)
    return result
