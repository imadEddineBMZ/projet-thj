"""Discrete replicator-mutator dynamics over the operator shares (formula 5).

    phi_k      = 1 - w + w * pi_k                       (intensity of selection w)
    x_k(t + 1) = (1 - mu) * x_k phi_k / sum_l x_l phi_l + mu / K

``w`` sets the adaptation speed; ``mu`` is the mutation rate between strategies.
It keeps every share above ``mu / K``, so every operator is still sampled each
generation and can be rediscovered if it becomes useful again.
"""

from __future__ import annotations

import numpy as np

from ..core.controllers import Controller


class ReplicatorMutator(Controller):
    """EGT-GA controller: the population game state is ``self.p``."""

    name = "egt"

    def __init__(self, n_ops: int, w: float = 0.3, mu: float = 0.1):
        super().__init__(n_ops)
        if not 0.0 < w <= 1.0:
            raise ValueError("w must be in (0, 1]")
        if not 0.0 <= mu < 1.0:
            raise ValueError("mu must be in [0, 1)")
        self.w = w
        self.mu = mu

    def fitness(self, payoffs: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Selective value of each strategy.

        An operator that produced no offspring this generation (possible only
        when ``mu == 0``) gets the population-average payoff, i.e. it is
        neither favoured nor penalised.
        """
        pi = np.asarray(payoffs, dtype=float).copy()
        seen = (np.asarray(counts) > 0) & np.isfinite(pi)
        if not seen.any():
            return np.ones(self.K)
        mean = np.average(pi[seen], weights=np.asarray(counts)[seen])
        pi[~seen] = mean
        return 1.0 - self.w + self.w * pi

    def update(self, payoffs: np.ndarray, counts: np.ndarray) -> None:
        phi = self.fitness(payoffs, counts)
        x = self.p * phi
        x /= x.sum()
        self.p = (1.0 - self.mu) * x + self.mu / self.K
