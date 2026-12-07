"""Game component: payoffs, replicator-mutator dynamics, equilibrium analysis."""

import numpy as np
import pytest

from egt_ga.core.allocation import allocate
from egt_ga.game.analysis import empirical_matrix, exploitability, pairwise_wins, symmetric_nash
from egt_ga.game.dynamics import ReplicatorMutator
from egt_ga.game.payoffs import contest_payoffs, operator_payoffs


# --------------------------------------------------------------------------- allocation
@pytest.mark.parametrize("n", [0, 1, 7, 100])
def test_allocation_sums_to_n(n):
    rng = np.random.default_rng(n)
    for _ in range(50):
        x = rng.dirichlet(np.ones(4))
        c = allocate(x, n)
        assert c.sum() == n
        assert np.all(np.abs(c - x * n) < 1.0)   # largest remainder: |n_k - lam x_k| < 1


def test_allocation_floor_guarantees_one_child():
    # mu = 0.05, K = 4, lam = 100 -> every quota >= 1.25 -> every operator gets >= 1 child
    x = np.array([0.0125, 0.0125, 0.0125, 0.9625])
    assert allocate(x, 100).min() >= 1


# --------------------------------------------------------------------------- payoffs
def test_contest_payoffs_are_mid_ranks():
    u = contest_payoffs(np.array([0.0, 3.0, 1.0, 3.0]))
    # ranks among 4: 0 beats nobody, 1 beats one, the two 3s beat two and tie once
    assert np.allclose(u, [0.0, 2.5 / 3, 1.0 / 3, 2.5 / 3])


def test_contest_payoffs_constant_sum_and_bounds():
    rng = np.random.default_rng(0)
    d = np.maximum(0.0, rng.normal(size=100)).round(1)   # many ties at 0
    u = contest_payoffs(d)
    assert np.isclose(u.mean(), 0.5)
    assert u.min() >= 0.0 and u.max() <= 1.0


def test_contest_payoffs_affine_invariance():
    rng = np.random.default_rng(1)
    d = np.maximum(0.0, rng.normal(size=50))
    assert np.allclose(contest_payoffs(d), contest_payoffs(3.7 * d + 0.0))


def test_operator_payoffs_nan_for_unused():
    pi = operator_payoffs(np.array([0.2, 0.8, 0.5]), np.array([0, 0, 2]), 3)
    assert np.isclose(pi[0], 0.5) and np.isnan(pi[1]) and np.isclose(pi[2], 0.5)


# --------------------------------------------------------------------------- dynamics
def test_replicator_stays_on_simplex_with_floor():
    rng = np.random.default_rng(2)
    rm = ReplicatorMutator(4, w=1.0, mu=0.05)
    for _ in range(500):
        rm.update(rng.random(4), np.ones(4, dtype=int))
        assert np.isclose(rm.p.sum(), 1.0)
        assert rm.p.min() >= 0.05 / 4 - 1e-12


def test_replicator_neutral_payoffs_keep_uniform():
    rm = ReplicatorMutator(4, w=0.7, mu=0.1)
    for _ in range(10):
        rm.update(np.full(4, 0.5), np.ones(4, dtype=int))
    assert np.allclose(rm.p, 0.25)


def test_replicator_selects_best_strategy():
    rm = ReplicatorMutator(4, w=1.0, mu=0.04)
    for _ in range(300):
        rm.update(np.array([0.6, 0.5, 0.5, 0.4]), np.ones(4, dtype=int))
    assert np.argmax(rm.p) == 0 and rm.p[0] > 0.8


def test_replicator_unobserved_operator_is_neutral():
    rm = ReplicatorMutator(3, w=1.0, mu=0.0)
    rm.p = np.array([0.5, 0.5, 0.0])
    rm.update(np.array([0.5, 0.5, np.nan]), np.array([5, 5, 0]))
    assert np.allclose(rm.p, [0.5, 0.5, 0.0])


# --------------------------------------------------------------------------- analysis
def test_pairwise_matrix_is_constant_sum():
    rng = np.random.default_rng(3)
    d = np.maximum(0.0, rng.normal(size=60)).round(1)
    ops = rng.integers(0, 4, size=60)
    W, N = pairwise_wins(d, ops, 4)
    A = empirical_matrix(W, N)
    assert np.allclose(A + A.T, 1.0)
    # (A x)_k with x = realised shares reproduces the mean contest payoff of operator k
    u = contest_payoffs(d)
    pi = operator_payoffs(u, ops, 4)
    for k in range(4):
        assert np.isclose(W[k].sum() / N[k].sum(), pi[k])


def test_symmetric_nash_rock_paper_scissors():
    A = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]])
    assert np.allclose(symmetric_nash(A), 1 / 3, atol=1e-6)


def test_symmetric_nash_dominant_strategy():
    A = np.array([[0.5, 0.8, 0.9], [0.2, 0.5, 0.6], [0.1, 0.4, 0.5]])
    assert np.allclose(symmetric_nash(A), [1.0, 0.0, 0.0], atol=1e-6)


def test_exploitability():
    assert np.isclose(exploitability(np.array([0.5, 0.5])), 0.0)
    assert np.isclose(exploitability(np.array([0.7, np.nan, 0.4])), 0.2)
