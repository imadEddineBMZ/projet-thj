"""Benchmark problems and a factory building them from JSON specifications."""

from __future__ import annotations

from pathlib import Path

from .base import Operator, Problem
from .continuous import FUNCTIONS, Continuous
from .tsp import TSP, TSPLIB_OPTIMA

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "tsplib"


def make_problem(spec: dict, data_dir=None) -> Problem:
    """Build a problem from a spec such as

    ``{"family": "tsp", "name": "berlin52", "target_gap": 0.02}`` or
    ``{"family": "continuous", "name": "rastrigin", "dim": 30, "target": 1e-4}``.
    """
    family = spec["family"]
    if family == "tsp":
        folder = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        problem = TSP(folder / "{}.tsp".format(spec["name"]), target_gap=spec.get("target_gap"))
    elif family == "continuous":
        problem = Continuous(spec["name"], int(spec["dim"]), shift_seed=int(spec.get("shift_seed", 0)),
                             target=spec.get("target", 1e-4))
    else:
        raise ValueError("unknown problem family {!r}".format(family))
    return problem


def budget_for(spec: dict, problem: Problem) -> int:
    """Evaluation budget: ``budget`` if given, else ``budget_per_dim * dim``."""
    if "budget" in spec:
        return int(spec["budget"])
    return int(spec["budget_per_dim"]) * problem.dim


__all__ = ["Operator", "Problem", "TSP", "Continuous", "FUNCTIONS", "TSPLIB_OPTIMA",
           "make_problem", "budget_for"]
