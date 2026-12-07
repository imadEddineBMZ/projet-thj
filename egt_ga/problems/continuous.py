"""Shifted continuous benchmark functions with a real-coded operator portfolio.

The optimum is moved to a random point ``o`` (fixed per instance) so that no
operator benefits from a bias towards the centre of the domain. f* = 0.

Operators (K = 4):
    SBX       recombination  simulated binary crossover (Deb & Agrawal 1995)
    gauss     local          Gaussian mutation scaled by the population dispersion
    BLX-a     recombination  blend crossover, exploratory (Eshelman & Schaffer 1993)
    cauchy    exploration    heavy-tailed Cauchy mutation (Yao et al. 1999)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import Operator, Problem


def sphere(z: np.ndarray) -> np.ndarray:
    return (z ** 2).sum(axis=1)


def rosenbrock(z: np.ndarray) -> np.ndarray:
    # optimum at z = 1 (the shift adds 1, see Continuous.evaluate)
    return (100.0 * (z[:, 1:] - z[:, :-1] ** 2) ** 2 + (z[:, :-1] - 1.0) ** 2).sum(axis=1)


def rastrigin(z: np.ndarray) -> np.ndarray:
    return 10.0 * z.shape[1] + (z ** 2 - 10.0 * np.cos(2.0 * np.pi * z)).sum(axis=1)


def ackley(z: np.ndarray) -> np.ndarray:
    d = z.shape[1]
    a = -20.0 * np.exp(-0.2 * np.sqrt((z ** 2).sum(axis=1) / d))
    b = -np.exp(np.cos(2.0 * np.pi * z).sum(axis=1) / d)
    return np.maximum(a + b + 20.0 + np.e, 0.0)


# name -> (function, lower bound, upper bound, optimum offset of z)
FUNCTIONS = {
    "sphere": (sphere, -100.0, 100.0, 0.0),
    "rosenbrock": (rosenbrock, -30.0, 30.0, 1.0),
    "rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "ackley": (ackley, -32.0, 32.0, 0.0),
}


# --------------------------------------------------------------------------- operators
def _sbx(par: np.ndarray, ctx: dict, rng: np.random.Generator, eta: float = 15.0) -> np.ndarray:
    p1, p2 = par[:, 0], par[:, 1]
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
    sign = np.where(rng.random(p1.shape) < 0.5, 1.0, -1.0)   # pick one of the two children
    child = 0.5 * ((p1 + p2) + sign * beta * (p1 - p2))
    keep = rng.random(p1.shape) < 0.5                          # per-gene crossover rate 0.5
    child = np.where(keep, p1, child)
    return np.clip(child, ctx["lo"], ctx["hi"])


def _blx(par: np.ndarray, ctx: dict, rng: np.random.Generator, alpha: float = 0.5) -> np.ndarray:
    p1, p2 = par[:, 0], par[:, 1]
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    span = hi - lo
    child = rng.uniform(lo - alpha * span, hi + alpha * span)
    return np.clip(child, ctx["lo"], ctx["hi"])


def _gauss(par: np.ndarray, ctx: dict, rng: np.random.Generator, scale: float = 0.5) -> np.ndarray:
    x = par[:, 0]
    child = x + scale * ctx["std"] * rng.standard_normal(x.shape)
    return np.clip(child, ctx["lo"], ctx["hi"])


def _cauchy(par: np.ndarray, ctx: dict, rng: np.random.Generator, gamma: float = 0.1) -> np.ndarray:
    x = par[:, 0]
    n, d = x.shape
    mask = rng.random((n, d)) < 1.0 / d
    mask[np.arange(n), rng.integers(d, size=n)] = True          # at least one gene
    step = gamma * (ctx["hi"] - ctx["lo"]) * rng.standard_cauchy((n, d))
    return np.clip(np.where(mask, x + step, x), ctx["lo"], ctx["hi"])


def continuous_operators():
    return [
        Operator("SBX", 2, "recombination", _sbx, vectorized=True),
        Operator("gauss", 1, "local", _gauss, vectorized=True),
        Operator("BLX-a", 2, "recombination", _blx, vectorized=True),
        Operator("cauchy", 1, "exploration", _cauchy, vectorized=True),
    ]


# --------------------------------------------------------------------------- problem
class Continuous(Problem):
    family = "continuous"

    def __init__(self, function: str, dim: int, shift_seed: int = 0, target: Optional[float] = 1e-4):
        if function not in FUNCTIONS:
            raise ValueError("unknown function {!r}".format(function))
        f, lo, hi, offset = FUNCTIONS[function]
        super().__init__("{}-{}D".format(function, dim), dim, continuous_operators(), 0.0, target)
        self.function = function
        self._f = f
        self.lo, self.hi, self._offset = lo, hi, offset
        rng = np.random.default_rng(np.random.SeedSequence([shift_seed, dim]))
        self.shift = rng.uniform(0.8 * lo, 0.8 * hi, dim)

    def init(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lo, self.hi, (n, self.dim))

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return self._f(X - self.shift + self._offset)

    def context(self, P: np.ndarray, F: np.ndarray) -> dict:
        tiny = 1e-12 * (self.hi - self.lo)
        return {"lo": self.lo, "hi": self.hi, "std": np.maximum(P.std(axis=0), tiny)}

    def diversity(self, P: np.ndarray, F: np.ndarray) -> float:
        """Mean per-dimension standard deviation, relative to the domain width."""
        return float(P.std(axis=0).mean() / (self.hi - self.lo))
