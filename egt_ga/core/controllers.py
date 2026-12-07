"""Operator-allocation controllers.

A controller owns the vector of operator shares ``p`` (a point of the simplex)
and updates it from the per-operator payoffs of the last generation. The GA
engine only talks to this interface, so the game-theoretic controller
(:class:`egt_ga.game.dynamics.ReplicatorMutator`) and the references below are
interchangeable (strategy pattern).

The references are classical adaptive operator selection rules *without* game
theory. They receive exactly the same information as the game controller.
"""

from __future__ import annotations

import numpy as np


class Controller:
    """Base class: fixed uniform shares."""

    name = "base"

    def __init__(self, n_ops: int):
        if n_ops < 1:
            raise ValueError("n_ops must be >= 1")
        self.K = n_ops
        self.p = np.full(n_ops, 1.0 / n_ops)

    def probs(self) -> np.ndarray:
        """Current operator shares (copy)."""
        return self.p.copy()

    def update(self, payoffs: np.ndarray, counts: np.ndarray) -> None:
        """Receive per-operator mean payoffs (``nan`` when ``counts[k] == 0``)."""


class Uniform(Controller):
    """GA-U: every operator always receives 1/K of the offspring."""

    name = "uniform"


class _QualityController(Controller):
    """Shared machinery: exponential recency-weighted quality estimates."""

    def __init__(self, n_ops: int, p_min: float, alpha: float = 0.3):
        super().__init__(n_ops)
        if not 0.0 <= p_min * n_ops <= 1.0:
            raise ValueError("need 0 <= K * p_min <= 1")
        self.p_min = p_min
        self.alpha = alpha
        self.q = np.full(n_ops, 0.5)  # neutral value of the [0, 1] payoffs

    def _update_quality(self, payoffs: np.ndarray, counts: np.ndarray) -> None:
        seen = (counts > 0) & np.isfinite(payoffs)
        self.q[seen] += self.alpha * (payoffs[seen] - self.q[seen])


class ProbabilityMatching(_QualityController):
    """GA-PM (Goldberg 1990): shares proportional to estimated quality."""

    name = "pm"

    def update(self, payoffs: np.ndarray, counts: np.ndarray) -> None:
        self._update_quality(payoffs, counts)
        total = self.q.sum()
        rel = self.q / total if total > 1e-12 else np.full(self.K, 1.0 / self.K)
        self.p = self.p_min + (1.0 - self.K * self.p_min) * rel


class AdaptivePursuit(_QualityController):
    """GA-AP (Thierens 2005): pursue the operator with the best quality."""

    name = "ap"

    def __init__(self, n_ops: int, p_min: float, alpha: float = 0.3, beta: float = 0.3):
        super().__init__(n_ops, p_min, alpha)
        self.beta = beta
        self.p_max = 1.0 - (n_ops - 1) * p_min

    def update(self, payoffs: np.ndarray, counts: np.ndarray) -> None:
        self._update_quality(payoffs, counts)
        target = np.full(self.K, self.p_min)
        target[int(np.argmax(self.q))] = self.p_max
        self.p = self.p + self.beta * (target - self.p)
        self.p /= self.p.sum()
