"""Game-theory component: payoffs, replicator-mutator dynamics, equilibrium analysis."""

from .analysis import PhaseMatrices, exploitability, pairwise_wins, symmetric_nash
from .dynamics import ReplicatorMutator
from .payoffs import contest_payoffs, operator_payoffs

__all__ = [
    "contest_payoffs",
    "operator_payoffs",
    "ReplicatorMutator",
    "pairwise_wins",
    "PhaseMatrices",
    "symmetric_nash",
    "exploitability",
]
