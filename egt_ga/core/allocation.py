"""Stratified allocation of the offspring budget among operators."""

from __future__ import annotations

import numpy as np


def allocate(shares: np.ndarray, n: int) -> np.ndarray:
    """Split ``n`` offspring among operators with the largest-remainder method.

    The result is deterministic given ``shares`` (no sampling noise), so the
    realised proportions ``counts / n`` follow the game state as closely as
    integer counts allow.

    Args:
        shares: non-negative vector summing to 1 (the strategy shares x).
        n: number of offspring to create this generation.

    Returns:
        Integer vector ``counts`` with ``counts.sum() == n``.
    """
    shares = np.asarray(shares, dtype=float)
    if n <= 0:
        return np.zeros(len(shares), dtype=np.int64)
    quotas = shares / shares.sum() * n
    counts = np.floor(quotas).astype(np.int64)
    remaining = n - int(counts.sum())
    if remaining > 0:
        remainders = quotas - counts
        # stable tie-break: lower operator index first
        order = np.argsort(-remainders, kind="stable")
        counts[order[:remaining]] += 1
    return counts
