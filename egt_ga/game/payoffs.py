"""Payoffs of the operator game.

Each offspring j comes with an improvement ``delta_j = max(0, f(best parent) - f(child))``
(minimisation). The *contest* payoff makes every offspring play against all the
others of its generation ("playing the field"):

    u_j = 1/(lam - 1) * sum_{i != j} ( [delta_j > delta_i] + 1/2 [delta_j = delta_i] )

i.e. the normalised mid-rank of ``delta_j``. It lies in [0, 1], its mean over a
generation is exactly 1/2 (constant-sum game) and it is invariant to any
increasing affine change of the objective (unit or offset).
"""

from __future__ import annotations

import numpy as np


def contest_payoffs(deltas: np.ndarray) -> np.ndarray:
    """Normalised mid-ranks of the improvements (formula 2 of the report)."""
    d = np.asarray(deltas, dtype=float)
    n = d.size
    if n == 0:
        return np.empty(0)
    if n == 1:
        return np.full(1, 0.5)
    _, inverse, counts = np.unique(d, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts            # 0-based rank of each tie group
    mid = first + (counts - 1) / 2.0              # 0-based mid-rank
    return mid[inverse.ravel()] / (n - 1)


def operator_payoffs(u: np.ndarray, op_ids: np.ndarray, n_ops: int) -> np.ndarray:
    """Mean payoff of each strategy (formula 3); ``nan`` for unused operators."""
    sums = np.bincount(op_ids, weights=u, minlength=n_ops)
    counts = np.bincount(op_ids, minlength=n_ops)
    out = np.full(n_ops, np.nan)
    used = counts > 0
    out[used] = sums[used] / counts[used]
    return out
