"""Run an experimental campaign described by a JSON configuration.

Usage::

    python -m egt_ga.experiments.run configs/main.json --workers 11

For every (problem, algorithm) pair the ``runs`` independent runs are stored in
``results/<campaign>/<problem>/<algorithm>.npz``. Existing files are skipped,
so an interrupted campaign can be resumed by re-running the same command.

Reproducibility: run ``r`` on problem ``p`` uses the seed
``SeedSequence(seed, spawn_key=(crc32(p), r))`` for *every* algorithm
(common random numbers: same initial population for all algorithms).
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread per worker process: the campaign is parallel over runs,
# nested threading only oversubscribes the cores. Must be set before NumPy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import itertools
import json
import platform
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..core.controllers import AdaptivePursuit, ProbabilityMatching, Uniform
from ..core.ga import run_ga
from ..game.dynamics import ReplicatorMutator
from ..problems import budget_for, make_problem

ROOT = Path(__file__).resolve().parents[2]
SCALARS = ("best", "evals", "generations", "hit_evals", "time", "game_time")
ARRAYS = ("mean_shares", "curve_best", "curve_x", "curve_pi", "curve_eps", "curve_div",
          "phase_W", "phase_N", "best_solution")


# --------------------------------------------------------------------------- factories
def make_controller(spec: dict, n_ops: int):
    kind = spec["controller"]
    if kind == "uniform":
        return Uniform(n_ops)
    if kind == "egt":
        return ReplicatorMutator(n_ops, w=float(spec["w"]), mu=float(spec["mu"]))
    if kind == "pm":
        return ProbabilityMatching(n_ops, p_min=float(spec["mu"]) / n_ops)
    if kind == "ap":
        return AdaptivePursuit(n_ops, p_min=float(spec["mu"]) / n_ops)
    raise ValueError("unknown controller {!r}".format(kind))


def expand_algorithms(config: dict) -> List[dict]:
    """Expand ``sweep`` blocks (grids of parameters) into plain algorithm specs."""
    algos = []
    for spec in config["algorithms"]:
        sweep = spec.get("sweep")
        if not sweep:
            algos.append(dict(spec))
            continue
        keys = sorted(sweep)
        for values in itertools.product(*(sweep[k] for k in keys)):
            new = {k: v for k, v in spec.items() if k != "sweep"}
            new.update(zip(keys, values))
            new["label"] = spec["label"].format(**new)
            algos.append(new)
    return algos


def problem_key(spec: dict) -> str:
    return spec["name"] if spec["family"] == "tsp" else "{}-{}D".format(spec["name"], spec["dim"])


def run_seed(base_seed: int, pkey: str, run: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(base_seed, spawn_key=(zlib.crc32(pkey.encode()), run))


# --------------------------------------------------------------------------- worker
_PROBLEMS: Dict[str, object] = {}


def _task(pspec: dict, aspec: dict, ga: dict, base_seed: int, run: int) -> dict:
    pkey = problem_key(pspec)
    if pkey not in _PROBLEMS:
        _PROBLEMS[pkey] = make_problem(pspec)
    problem = _PROBLEMS[pkey]
    rng = np.random.default_rng(run_seed(base_seed, pkey, run))
    controller = make_controller(aspec, len(problem.operators))
    return run_ga(problem, controller, budget_for(pspec, problem), rng,
                  pop_size=int(ga.get("pop_size", 100)),
                  n_offspring=int(ga.get("n_offspring", 100)))


def _save(path: Path, results: List[dict], pspec: dict, aspec: dict, problem) -> None:
    out = {k: np.array([r[k] for r in results], dtype=float) for k in SCALARS}
    for k in ARRAYS:
        out[k] = np.stack([r[k] for r in results])
    out["grid"] = results[0]["grid"]
    meta = {"problem": pspec, "algorithm": aspec, "operators": problem.operator_names,
            "optimum": problem.optimum, "target": problem.target, "dim": problem.dim}
    out["meta"] = np.array(json.dumps(meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- campaign
def run_campaign(config: dict, out_dir: Path, workers: int, runs: int = None) -> None:
    runs = int(runs or config["runs"])
    seed = int(config.get("seed", 2026))
    ga = config.get("ga", {})
    algos = expand_algorithms(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "environment.json").write_text(json.dumps({
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "runs": runs, "workers": workers, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2), encoding="utf-8")

    pending, jobs = {}, []
    for pspec in config["problems"]:
        pkey = problem_key(pspec)
        for aspec in algos:
            path = out_dir / pkey / "{}.npz".format(aspec["label"])
            if path.exists():
                continue
            pending[(pkey, aspec["label"])] = (path, pspec, aspec, [None] * runs)
            jobs.extend((pkey, pspec, aspec, r) for r in range(runs))
    if not jobs:
        print("nothing to do: all results exist in", out_dir)
        return

    print("{} runs to do ({} pairs) with {} workers".format(len(jobs), len(pending), workers))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_task, pspec, aspec, ga, seed, r): (pkey, aspec["label"], r)
                   for pkey, pspec, aspec, r in jobs}
        for fut in as_completed(futures):
            pkey, label, r = futures[fut]
            path, pspec, aspec, slots = pending[(pkey, label)]
            slots[r] = fut.result()
            done += 1
            if all(s is not None for s in slots):
                _save(path, slots, pspec, aspec, make_problem(pspec))
                best = np.array([s["best"] for s in slots])
                print("[{:5.0f}s] {:5d}/{} {:<14} {:<22} mean={:.6g} std={:.3g}".format(
                    time.time() - t0, done, len(jobs), pkey, label, best.mean(), best.std(ddof=1)), flush=True)
                del pending[(pkey, label)]
    print("campaign finished in {:.0f}s -> {}".format(time.time() - t0, out_dir))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="JSON configuration file")
    parser.add_argument("--out", help="output folder (default: results/<config name>)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--runs", type=int, help="override the number of runs")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else ROOT / "results" / config["name"]
    run_campaign(config, out, args.workers, args.runs)


if __name__ == "__main__":
    main()
