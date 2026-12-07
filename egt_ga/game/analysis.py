"""Game-specific diagnostics: empirical payoff matrix, Nash equilibrium, exploitability.

The expected contest payoff is ``E[pi_k] = (A x)_k`` with
``A_kl = P(delta^(k) > delta^(l)) + 1/2 P(delta^(k) = delta^(l))`` and
``A_kl + A_lk = 1``: a symmetric constant-sum game (value 1/2).
"""

from __future__ import annotations

import numpy as np


def pairwise_wins(deltas: np.ndarray, op_ids: np.ndarray, n_ops: int):
    """Count duels between offspring of every pair of operators in one generation.

    Returns ``(W, N)`` where ``W[k, l]`` sums the duel scores of k-offspring
    against l-offspring (1 win, 1/2 tie) and ``N[k, l]`` is the number of duels.
    """
    d = np.asarray(deltas, dtype=float)
    score = (d[:, None] > d[None, :]) + 0.5 * (d[:, None] == d[None, :])
    np.fill_diagonal(score, 0.0)
    onehot = np.zeros((d.size, n_ops))
    onehot[np.arange(d.size), op_ids] = 1.0
    W = onehot.T @ score @ onehot
    n_k = onehot.sum(axis=0)
    N = np.outer(n_k, n_k) - np.diag(n_k)
    return W, N


class PhaseMatrices:
    """Accumulates the duel statistics over phases of the run (start, middle, end)."""

    def __init__(self, n_ops: int, n_phases: int = 3):
        self.n_phases = n_phases
        self.W = np.zeros((n_phases, n_ops, n_ops))
        self.N = np.zeros((n_phases, n_ops, n_ops))

    def add(self, progress: float, deltas: np.ndarray, op_ids: np.ndarray) -> None:
        phase = min(int(progress * self.n_phases), self.n_phases - 1)
        W, N = pairwise_wins(deltas, op_ids, self.W.shape[1])
        self.W[phase] += W
        self.N[phase] += N


def empirical_matrix(W: np.ndarray, N: np.ndarray) -> np.ndarray:
    """``A = W / N``; pairs never observed are set to the neutral value 1/2."""
    A = np.full(W.shape, 0.5)
    seen = N > 0
    A[seen] = W[seen] / N[seen]
    return A


def symmetric_nash(A: np.ndarray) -> np.ndarray:
    """Maximin (= symmetric Nash) mixture of the constant-sum game ``A``.

    Solves ``max_x min_l (A^T x)_l`` by linear programming (scipy).
    """
    from scipy.optimize import linprog

    K = A.shape[0]
    c = np.zeros(K + 1)
    c[-1] = -1.0                                  # maximise v
    A_ub = np.hstack([-A.T, np.ones((K, 1))])     # v - (A^T x)_l <= 0
    b_ub = np.zeros(K)
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, 1))])
    bounds = [(0.0, 1.0)] * K + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = np.clip(res.x[:K], 0.0, None)
    return x / x.sum()


def exploitability(payoffs: np.ndarray, mean_payoff: float = 0.5) -> float:
    """``eps = max_k pi_k - mean payoff`` (formula 6); 0 iff the mixture is an equilibrium."""
    p = np.asarray(payoffs, dtype=float)
    if not np.isfinite(p).any():
        return float("nan")
    return float(np.nanmax(p) - mean_payoff)
