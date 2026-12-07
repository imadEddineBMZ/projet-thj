"""Generational GA engine shared by every algorithm of the study.

One generation:
    1. the controller gives the operator shares x(t);
    2. the offspring budget lam is split with the largest-remainder method;
    3. parents are chosen by binary tournament, operator k builds n_k children;
    4. children are evaluated (1 evaluation each);
    5. improvements delta_j -> payoffs u_j -> per-operator payoffs pi_k;
    6. the controller updates x(t) -> x(t+1);
    7. (N + lam) replacement without duplicates.

Only step 6 differs between the algorithms (strategy pattern), so every
difference in the results comes from the allocation rule.
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from ..game.analysis import PhaseMatrices, exploitability
from ..game.payoffs import contest_payoffs, operator_payoffs
from .allocation import allocate
from .controllers import Controller


def tournament(F: np.ndarray, shape, rng: np.random.Generator) -> np.ndarray:
    """Binary tournament: indices of the winners, array of the given shape."""
    a = rng.integers(F.size, size=shape)
    b = rng.integers(F.size, size=shape)
    return np.where(F[a] <= F[b], a, b)


def replace(problem, P, F, C, FC, N: int):
    """(N + lam) truncation without duplicates (duplicates fill only if needed)."""
    X = np.concatenate([P, C])
    FX = np.concatenate([F, FC])
    order = np.argsort(FX, kind="stable")
    keys = problem.keys(X)
    seen, chosen, dupes = set(), [], []
    for i in order:
        if keys[i] in seen:
            dupes.append(i)
            continue
        seen.add(keys[i])
        chosen.append(i)
        if len(chosen) == N:
            break
    if len(chosen) < N:
        chosen.extend(dupes[:N - len(chosen)])
    idx = np.array(chosen)
    return X[idx], FX[idx]


def run_ga(problem, controller: Controller, budget: int, rng: np.random.Generator,
           pop_size: int = 100, n_offspring: int = 100,
           grid_points: int = 201) -> Dict[str, np.ndarray]:
    """Run one GA until ``budget`` evaluations are spent.

    Returns a dict of NumPy arrays/scalars. Trajectories are sampled on a common
    grid of evaluation counts so that runs and algorithms can be averaged.
    """
    K = len(problem.operators)
    if controller.K != K:
        raise ValueError("controller and problem disagree on the number of operators")

    t_start = time.perf_counter()
    game_time = 0.0

    P = problem.init(pop_size, rng)
    F = problem.evaluate(P)
    evals = pop_size
    best = float(F.min())
    hit_evals = evals if problem.target is not None and best <= problem.target else None

    grid = np.linspace(0, budget, grid_points)
    g_best = np.full(grid_points, np.nan)
    g_x = np.full((grid_points, K), np.nan)
    g_pi = np.full((grid_points, K), np.nan)
    g_eps = np.full(grid_points, np.nan)
    g_div = np.full(grid_points, np.nan)
    gi = 0

    def record(x, pi, eps):
        nonlocal gi
        div = None
        while gi < grid_points and grid[gi] <= evals:
            g_best[gi] = best
            g_x[gi] = x
            g_pi[gi] = pi
            g_eps[gi] = eps
            if div is None:
                div = problem.diversity(P, F)
            g_div[gi] = div
            gi += 1

    nan_k = np.full(K, np.nan)
    record(controller.probs(), nan_k, np.nan)
    phases = PhaseMatrices(K)
    n_gen = 0
    x_sum = np.zeros(K)

    while evals < budget:
        lam = min(n_offspring, budget - evals)
        x = controller.probs()
        counts = allocate(x, lam)
        x_sum += x
        ctx = problem.context(P, F)

        children, parent_best, op_ids = [], [], []
        for k, op in enumerate(problem.operators):
            n_k = int(counts[k])
            if n_k == 0:
                continue
            idx = tournament(F, (n_k, op.arity), rng)
            children.append(op(P[idx], ctx, rng))
            parent_best.append(F[idx].min(axis=1))
            op_ids.append(np.full(n_k, k))
        C = np.concatenate(children)
        f_par = np.concatenate(parent_best)
        op_ids = np.concatenate(op_ids)

        FC = problem.evaluate(C)
        evals += C.shape[0]

        t0 = time.perf_counter()
        deltas = np.maximum(0.0, f_par - FC)
        u = contest_payoffs(deltas)
        pi = operator_payoffs(u, op_ids, K)
        controller.update(pi, counts)
        eps = exploitability(pi)
        phases.add(evals / budget, deltas, op_ids)
        game_time += time.perf_counter() - t0

        P, F = replace(problem, P, F, C, FC, pop_size)
        best = float(F[0])
        if hit_evals is None and problem.target is not None and best <= problem.target:
            hit_evals = evals
        n_gen += 1
        record(x, pi, eps)

    return {
        "best": best,
        "best_solution": P[0].copy(),
        "evals": evals,
        "generations": n_gen,
        "hit_evals": np.nan if hit_evals is None else float(hit_evals),
        "time": time.perf_counter() - t_start,
        "game_time": game_time,
        "mean_shares": x_sum / max(n_gen, 1),
        "grid": grid,
        "curve_best": g_best,
        "curve_x": g_x,
        "curve_pi": g_pi,
        "curve_eps": g_eps,
        "curve_div": g_div,
        "phase_W": phases.W,
        "phase_N": phases.N,
    }
