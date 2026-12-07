"""Problems and operators: correctness of encodings, distances and operators."""

import numpy as np
import pytest

from egt_ga.problems import FUNCTIONS, DEFAULT_DATA_DIR, make_problem
from egt_ga.problems.tsp import read_tour, two_opt_repair


@pytest.fixture(scope="module")
def berlin():
    return make_problem({"family": "tsp", "name": "berlin52"})


def test_tsplib_optimal_tour_length(berlin):
    tour = read_tour(DEFAULT_DATA_DIR / "berlin52.opt.tour")
    assert berlin.evaluate(tour)[0] == 7542 == berlin.optimum


@pytest.mark.parametrize("name", ["eil51", "st70", "kroA100", "ch130"])
def test_other_optima(name):
    p = make_problem({"family": "tsp", "name": name})
    assert p.evaluate(read_tour(DEFAULT_DATA_DIR / "{}.opt.tour".format(name)))[0] == p.optimum


def test_tsp_operators_return_permutations(berlin):
    rng = np.random.default_rng(0)
    P = berlin.init(20, rng)
    F = berlin.evaluate(P)
    ctx = berlin.context(P, F)
    for op in berlin.operators:
        parents = P[rng.integers(0, 20, size=(30, op.arity))]
        C = op(parents, ctx, rng)
        assert C.shape == (30, berlin.dim)
        assert all(np.array_equal(np.sort(c), np.arange(berlin.dim)) for c in C), op.name


def test_tsp_keys_identify_rotations_and_reversals(berlin):
    t = np.random.default_rng(1).permutation(berlin.dim)
    variants = np.stack([t, np.roll(t, 7), t[::-1], np.roll(t[::-1], 3)])
    assert len(set(berlin.keys(variants))) == 1
    assert berlin.keys(t[None])[0] != berlin.keys(np.roll(t, 1)[None][:, [1, 0] + list(range(2, berlin.dim))])[0]


def test_two_opt_repair_never_worsens(berlin):
    rng = np.random.default_rng(2)
    ctx = berlin.context(None, None)
    for _ in range(30):
        t = rng.permutation(berlin.dim)
        r = two_opt_repair(t, ctx["D_list"], ctx["nn_list"], range(berlin.dim))
        assert np.array_equal(np.sort(r), np.arange(berlin.dim))
        assert berlin.evaluate(r)[0] <= berlin.evaluate(t)[0]


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_continuous_optimum_is_zero(name):
    p = make_problem({"family": "continuous", "name": name, "dim": 10})
    assert abs(p.evaluate(p.shift[None])[0]) < 1e-9
    x = p.init(50, np.random.default_rng(0))
    assert np.all(p.evaluate(x) > 0)


def test_continuous_operators_respect_bounds():
    p = make_problem({"family": "continuous", "name": "rastrigin", "dim": 10})
    rng = np.random.default_rng(3)
    P = p.init(40, rng)
    ctx = p.context(P, p.evaluate(P))
    for op in p.operators:
        C = op(P[rng.integers(0, 40, size=(100, op.arity))], ctx, rng)
        assert C.shape == (100, 10)
        assert np.all(C >= p.lo) and np.all(C <= p.hi), op.name
