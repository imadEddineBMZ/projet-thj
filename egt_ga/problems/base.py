"""Problem and operator interfaces shared by every problem family.

Solutions are rows of a 2-D NumPy array, whatever the representation
(permutation of cities, real vector, ...). All problems are minimised.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np


class Operator:
    """A variation operator = one pure strategy of the operator game.

    Args:
        name: short label used in logs and figures.
        arity: number of parents (1 = mutation, 2 = recombination).
        role: "recombination", "local" or "exploration" (for the analysis).
        fn: if ``vectorized``, ``fn(parents, ctx, rng)`` receives the whole batch
            ``parents`` of shape (n, arity, dim) and returns (n, dim);
            otherwise ``fn(parents_i, ctx, rng)`` handles one child
            (``parents_i`` of shape (arity, dim)).
    """

    def __init__(self, name: str, arity: int, role: str, fn: Callable, vectorized: bool = False):
        self.name = name
        self.arity = arity
        self.role = role
        self.fn = fn
        self.vectorized = vectorized

    def __call__(self, parents: np.ndarray, ctx: dict, rng: np.random.Generator) -> np.ndarray:
        if self.vectorized:
            return self.fn(parents, ctx, rng)
        out = np.empty((parents.shape[0], parents.shape[2]), dtype=parents.dtype)
        for i in range(parents.shape[0]):
            out[i] = self.fn(parents[i], ctx, rng)
        return out

    def __repr__(self) -> str:
        return "Operator({!r}, arity={}, role={!r})".format(self.name, self.arity, self.role)


class Problem:
    """Minimisation problem with its portfolio of variation operators."""

    family = "abstract"

    def __init__(self, name: str, dim: int, operators: List[Operator],
                 optimum: Optional[float] = None, target: Optional[float] = None):
        self.name = name
        self.dim = dim
        self.operators = operators
        self.optimum = optimum   # known optimal value f*, if any
        self.target = target     # absolute value defining a "success"

    @property
    def operator_names(self) -> List[str]:
        return [op.name for op in self.operators]

    def init(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def keys(self, X: np.ndarray) -> List[bytes]:
        """Hashable canonical form of each solution (duplicate detection)."""
        return [row.tobytes() for row in np.ascontiguousarray(X)]

    def context(self, P: np.ndarray, F: np.ndarray) -> dict:
        """Population statistics some operators need (e.g. dispersion)."""
        return {}

    def diversity(self, P: np.ndarray, F: np.ndarray) -> float:
        raise NotImplementedError

    def gap(self, value: float) -> float:
        """Relative distance to the optimum (only meaningful when f* > 0)."""
        if self.optimum is None or self.optimum == 0:
            return float("nan")
        return (value - self.optimum) / abs(self.optimum)
