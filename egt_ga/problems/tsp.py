"""Symmetric TSP from TSPLIB (EUC_2D) with a permutation operator portfolio.

Operators (K = 4, one per role):
    OX            recombination  order crossover
    2opt-nn       local          segment inversion (2-opt move) towards a near neighbour
    or-opt        local          move a segment of 1-3 cities elsewhere
    DB+2opt       exploration    double-bridge kick followed by a local 2-opt repair
                                 around the 8 kick endpoints (iterated local search move)

Why the repair: a raw double-bridge kick applied to a 2-opt local optimum is
almost always worse than its parent, so the elitist (N + lam) replacement
discards it and the search stagnates (observed in the pilot runs). Repairing
the kick locally is the standard ILS move (Lourenco et al. 2003); it stays one
child = one evaluation, like every other operator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .base import Operator, Problem

# Optimal tour lengths published by TSPLIB (TSP-BEST page).
TSPLIB_OPTIMA = {
    "eil51": 426, "berlin52": 7542, "st70": 675, "eil76": 538, "pr76": 108159,
    "kroA100": 21282, "kroC100": 20749, "eil101": 629, "lin105": 14379,
    "ch130": 6110, "ch150": 6528, "a280": 2579, "pcb442": 50778,
}


def read_tsplib(path) -> Tuple[str, np.ndarray]:
    """Parse a TSPLIB ``.tsp`` file with ``EDGE_WEIGHT_TYPE: EUC_2D``."""
    meta, coords, reading = {}, [], False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("NODE_COORD_SECTION"):
                reading = True
                continue
            if s == "EOF":
                break
            if reading:
                parts = s.split()
                coords.append((float(parts[1]), float(parts[2])))
            elif ":" in s:
                key, value = s.split(":", 1)
                meta[key.strip()] = value.strip()
    if meta.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError("only EUC_2D instances are supported: {}".format(path))
    xy = np.array(coords, dtype=float)
    if len(xy) != int(meta["DIMENSION"]):
        raise ValueError("DIMENSION mismatch in {}".format(path))
    return meta.get("NAME", Path(path).stem), xy


def read_tour(path) -> np.ndarray:
    """Parse a TSPLIB ``.opt.tour`` file (0-based city indices)."""
    tour, reading = [], False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("TOUR_SECTION"):
                reading = True
                continue
            if reading:
                for tok in s.split():
                    v = int(tok)
                    if v == -1:
                        return np.array(tour, dtype=np.int64)
                    tour.append(v - 1)
    return np.array(tour, dtype=np.int64)


def euc2d_matrix(xy: np.ndarray) -> np.ndarray:
    """TSPLIB EUC_2D distance: Euclidean distance rounded to the nearest integer."""
    diff = xy[:, None, :] - xy[None, :, :]
    return np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5).astype(np.int64)


# --------------------------------------------------------------------------- operators
def _ox(par: np.ndarray, ctx: dict, rng: np.random.Generator) -> np.ndarray:
    p1, p2 = par[0], par[1]
    n = p1.size
    a, b = np.sort(rng.choice(n, 2, replace=False))
    b += 1
    child = np.empty(n, dtype=p1.dtype)
    child[a:b] = p1[a:b]
    used = np.zeros(n, dtype=bool)
    used[p1[a:b]] = True
    rest = np.roll(p2, -b)
    rest = rest[~used[rest]]
    child[(np.arange(n - (b - a)) + b) % n] = rest
    return child


def _two_opt_nn(par: np.ndarray, ctx: dict, rng: np.random.Generator) -> np.ndarray:
    t = par[0].copy()
    n = t.size
    pos = np.empty(n, dtype=np.int64)
    pos[t] = np.arange(n)
    i = int(rng.integers(n))
    nn = ctx["nn"]
    j = int(pos[nn[t[i], rng.integers(nn.shape[1])]])
    if i < j:      # bring city t[j] right after t[i]
        t[i + 1:j + 1] = t[i + 1:j + 1][::-1].copy()
    elif j < i:    # bring city t[j] right before t[i]
        t[j:i] = t[j:i][::-1].copy()
    return t


def _or_opt(par: np.ndarray, ctx: dict, rng: np.random.Generator) -> np.ndarray:
    t = par[0]
    n = t.size
    length = int(rng.integers(1, 4))
    s = int(rng.integers(n - length + 1))
    seg = t[s:s + length]
    if rng.random() < 0.5:
        seg = seg[::-1]
    rest = np.concatenate([t[:s], t[s + length:]])
    k = int(rng.integers(rest.size + 1))
    return np.concatenate([rest[:k], seg, rest[k:]])


def two_opt_repair(t: np.ndarray, D: list, nn: list, seeds) -> np.ndarray:
    """First-improvement 2-opt with neighbour lists and a queue of "dirty" cities.

    Only cities in ``seeds`` (and the endpoints of applied moves) are examined,
    so repairing a local perturbation costs O(#moves * n) instead of a full descent.
    ``D`` and ``nn`` are plain Python lists (much faster scalar access than NumPy).
    """
    t = t.copy()
    n = t.size
    pos = np.empty(n, dtype=np.int64)
    pos[t] = np.arange(n)
    queue = list(dict.fromkeys(int(c) for c in seeds))
    queued = set(queue)
    while queue:
        a = queue.pop()
        queued.discard(a)
        i = int(pos[a])
        for succ in (True, False):
            b = int(t[(i + 1) % n]) if succ else int(t[i - 1])
            d_ab = D[a][b]
            move = None
            for c in nn[a]:
                d_ac = D[a][c]
                if d_ac >= d_ab:
                    break
                j = int(pos[c])
                d = int(t[(j + 1) % n]) if succ else int(t[j - 1])
                if c == b or d == a:
                    continue
                if d_ab + D[c][d] - d_ac - D[b][d] > 0:
                    move = (j, b, c, d)
                    break
            if move is None:
                continue
            j, b, c, d = move
            if succ:   # edges (a,b) at i and (c,d) at j -> (a,c), (b,d)
                lo, hi = (i + 1, j + 1) if i < j else (j + 1, i + 1)
            else:      # edges (b,a) at i-1 and (d,c) at j-1 -> (b,d), (a,c)
                lo, hi = (i, j) if i < j else (j, i)
            t[lo:hi] = t[lo:hi][::-1].copy()
            pos[t[lo:hi]] = np.arange(lo, hi)
            for city in (a, b, c, d):
                if city not in queued:
                    queued.add(city)
                    queue.append(city)
            break
    return t


def _double_bridge_2opt(par: np.ndarray, ctx: dict, rng: np.random.Generator) -> np.ndarray:
    t = par[0]
    a, b, c = np.sort(rng.choice(np.arange(1, t.size), 3, replace=False))
    kicked = np.concatenate([t[:a], t[b:c], t[a:b], t[c:]])
    ends = t[[0, a - 1, a, b - 1, b, c - 1, c, t.size - 1]]
    return two_opt_repair(kicked, ctx["D_list"], ctx["nn_list"], ends)


def tsp_operators():
    return [
        Operator("OX", 2, "recombination", _ox),
        Operator("2opt-nn", 1, "local", _two_opt_nn),
        Operator("or-opt", 1, "local", _or_opt),
        Operator("DB+2opt", 1, "exploration", _double_bridge_2opt),
    ]


# --------------------------------------------------------------------------- problem
class TSP(Problem):
    family = "tsp"

    def __init__(self, path, optimum: Optional[float] = None, target_gap: Optional[float] = None,
                 n_neighbours: int = 8):
        name, xy = read_tsplib(path)
        if optimum is None:
            optimum = TSPLIB_OPTIMA.get(name)
        target = None
        if optimum is not None and target_gap is not None:
            target = optimum * (1.0 + target_gap)
        super().__init__(name, len(xy), tsp_operators(), optimum, target)
        self.xy = xy
        self.D = euc2d_matrix(xy)
        k = min(n_neighbours, self.dim - 1)
        self.nn = np.argsort(self.D + np.diag(np.full(self.dim, np.iinfo(np.int64).max // 2)), axis=1)[:, :k]
        self._ctx = {"nn": self.nn, "D_list": self.D.tolist(), "nn_list": self.nn.tolist()}

    def init(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.argsort(rng.random((n, self.dim)), axis=1).astype(np.int64)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return self.D[X, np.roll(X, -1, axis=1)].sum(axis=1).astype(float)

    def keys(self, X: np.ndarray):
        """Canonical tour: start at city 0, direction with the smaller second city."""
        X = np.atleast_2d(X)
        n = X.shape[1]
        start = np.argmax(X == 0, axis=1)
        R = np.take_along_axis(X, (start[:, None] + np.arange(n)) % n, axis=1)
        flip = R[:, 1] > R[:, -1]
        R[flip, 1:] = R[flip, 1:][:, ::-1]
        return [row.tobytes() for row in np.ascontiguousarray(R)]

    def context(self, P: np.ndarray, F: np.ndarray) -> dict:
        return self._ctx

    def diversity(self, P: np.ndarray, F: np.ndarray) -> float:
        """Mean fraction of edges of each tour that are absent from the best tour."""
        n = P.shape[1]
        best = P[int(np.argmin(F))]
        succ = np.empty(n, dtype=np.int64)
        pred = np.empty(n, dtype=np.int64)
        succ[best] = np.roll(best, -1)
        pred[best] = np.roll(best, 1)
        nxt = np.roll(P, -1, axis=1)
        shared = (succ[P] == nxt) | (pred[P] == nxt)
        return float(1.0 - shared.mean())
