"""GA engine: budget, reproducibility, interchangeable controllers."""

import numpy as np
import pytest

from egt_ga.core.controllers import AdaptivePursuit, ProbabilityMatching, Uniform
from egt_ga.core.ga import run_ga
from egt_ga.game.dynamics import ReplicatorMutator
from egt_ga.problems import make_problem

SPHERE = {"family": "continuous", "name": "sphere", "dim": 5}


@pytest.mark.parametrize("ctrl", [
    lambda: Uniform(4), lambda: ProbabilityMatching(4, 0.0125),
    lambda: AdaptivePursuit(4, 0.0125), lambda: ReplicatorMutator(4, 1.0, 0.05),
])
def test_every_controller_runs_and_respects_budget(ctrl):
    p = make_problem(SPHERE)
    r = run_ga(p, ctrl(), 3050, np.random.default_rng(0), pop_size=20, n_offspring=20)
    assert r["evals"] == 3050
    assert np.all(np.isfinite(r["curve_best"]))
    assert np.all(np.diff(r["curve_best"]) <= 0)           # elitism: best-so-far never worsens
    assert np.allclose(r["mean_shares"].sum(), 1.0)


def test_same_seed_same_result():
    p = make_problem(SPHERE)
    a = run_ga(p, ReplicatorMutator(4), 2000, np.random.default_rng(42), pop_size=20, n_offspring=20)
    b = run_ga(p, ReplicatorMutator(4), 2000, np.random.default_rng(42), pop_size=20, n_offspring=20)
    assert a["best"] == b["best"]
    assert np.array_equal(a["curve_x"], b["curve_x"])


def test_ga_improves_on_tsp():
    p = make_problem({"family": "tsp", "name": "eil51"})
    r = run_ga(p, ReplicatorMutator(4), 5000, np.random.default_rng(0), pop_size=30, n_offspring=30)
    assert r["best"] < r["curve_best"][0]
    assert np.array_equal(np.sort(r["best_solution"]), np.arange(p.dim))
    assert p.evaluate(r["best_solution"])[0] == r["best"]
