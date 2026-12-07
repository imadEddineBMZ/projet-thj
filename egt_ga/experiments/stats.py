"""Statistics of a campaign: summary tables, Wilcoxon tests, effect sizes, Friedman ranks.

Usage::

    python -m egt_ga.experiments.stats results/main --ref EGT-GA

Writes CSV and Markdown tables to ``results/<campaign>/tables``.

Measures (Part E of the brief):
    best / mean / std / median of the final value, success rate, ERT
    (expected running time, Hansen et al.), area under the convergence curve
    (AUC, anytime quality), CPU time and share of time spent in the game.
Tests:
    two-sided Wilcoxon rank-sum (Mann-Whitney U) of the reference against
    every other algorithm on each problem, Holm correction over all those
    comparisons, Vargha-Delaney A12 effect size (A12 > 0.5: reference better),
    Friedman test over problems with average ranks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

# --------------------------------------------------------------------------- loading
class Result:
    """All runs of one algorithm on one problem."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as d:
            self.data = {k: d[k] for k in d.files}
        self.meta = json.loads(str(self.data["meta"]))
        self.label = path.stem
        self.problem = path.parent.name

    def __getitem__(self, key):
        return self.data[key]

    @property
    def family(self) -> str:
        return self.meta["problem"]["family"]


def load_campaign(folder) -> Dict[str, Dict[str, Result]]:
    """``{problem: {algorithm label: Result}}`` for the pairs declared in ``config.json``.

    Files left in the folder by an older configuration are ignored.
    """
    from .run import expand_algorithms, problem_key

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    labels = [a["label"] for a in expand_algorithms(config)]
    out: Dict[str, Dict[str, Result]] = {}
    for pspec in config["problems"]:
        pkey = problem_key(pspec)
        for label in labels:
            path = folder / pkey / "{}.npz".format(label)
            if path.exists():
                out.setdefault(pkey, {})[label] = Result(path)
    return out


# --------------------------------------------------------------------------- measures
def quality(res: Result) -> np.ndarray:
    """Final quality used in the tests: gap to the optimum (TSP) or f (continuous)."""
    best = res["best"]
    opt = res.meta.get("optimum")
    if res.family == "tsp" and opt:
        return 100.0 * (best - opt) / opt          # gap in %
    return best


def curve_quality(res: Result) -> np.ndarray:
    c = res["curve_best"]
    opt = res.meta.get("optimum")
    if res.family == "tsp" and opt:
        return 100.0 * (c - opt) / opt
    return c


def ert(res: Result) -> float:
    """Expected running time to the target: total evaluations / number of successes."""
    hits = res["hit_evals"]
    ok = np.isfinite(hits)
    if not ok.any():
        return float("inf")
    spent = np.where(ok, hits, res["evals"]).sum()
    return float(spent / ok.sum())


def auc(res: Result) -> np.ndarray:
    """Normalised area under the log-quality convergence curve (lower is better), per run."""
    q = curve_quality(res)
    q = np.log10(np.maximum(q, 1e-12) + (1e-3 if res.family == "tsp" else 0.0))
    q = np.nan_to_num(q, nan=np.nanmax(q))
    return q.mean(axis=1)


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A12 for minimisation: P(x < y) + 0.5 P(x = y)."""
    x = np.asarray(x)[:, None]
    y = np.asarray(y)[None, :]
    return float(((x < y) + 0.5 * (x == y)).mean())


def holm(pvalues: List[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- tables
def summary_rows(campaign) -> List[dict]:
    rows = []
    for prob, algos in campaign.items():
        for label, r in algos.items():
            q = quality(r)
            hits = np.isfinite(r["hit_evals"])
            rows.append({
                "problem": prob, "algorithm": label,
                "best": q.min(), "mean": q.mean(), "std": q.std(ddof=1), "median": np.median(q),
                "success": hits.mean(), "ERT": ert(r), "AUC": auc(r).mean(),
                "time_s": r["time"].mean(),
                "game_pct": 100.0 * r["game_time"].mean() / r["time"].mean(),
                "runs": q.size,
            })
    return rows


METRICS = {"final": quality, "speed": auc}   # speed = AUC of the log-quality curve


def tests_rows(campaign, ref: str, metric: str = "final") -> List[dict]:
    """Reference vs every other algorithm on each problem, for one metric (lower is better)."""
    from scipy.stats import mannwhitneyu

    measure = METRICS[metric]
    rows = []
    for prob, algos in campaign.items():
        if ref not in algos:
            continue
        qr = measure(algos[ref])
        for label, r in algos.items():
            if label == ref:
                continue
            q = measure(r)
            if np.allclose(qr, q) or (np.ptp(np.concatenate([qr, q])) == 0):
                p = 1.0
            else:
                p = mannwhitneyu(qr, q, alternative="two-sided").pvalue
            rows.append({"problem": prob, "versus": label, "p": p, "A12": a12(qr, q),
                         "ref_mean": qr.mean(), "other_mean": q.mean()})
    adj = holm([r["p"] for r in rows]) if rows else []
    for r, pa in zip(rows, adj):
        r["p_holm"] = pa
        if pa >= 0.05:
            r["verdict"] = "="
        else:
            r["verdict"] = "+" if r["A12"] > 0.5 else "-"
    return rows


def friedman(campaign, algorithms: List[str], key=lambda r: quality(r).mean()) -> dict:
    """Average ranks over problems (1 = best) and Friedman test."""
    from scipy.stats import friedmanchisquare, rankdata

    probs = [p for p, a in campaign.items() if all(x in a for x in algorithms)]
    if not probs:
        return {"problems": [], "ranks": {}, "p": float("nan")}
    M = np.array([[key(campaign[p][a]) for a in algorithms] for p in probs])
    ranks = np.array([rankdata(row) for row in M])
    p = float("nan")
    if len(algorithms) >= 3 and len(probs) >= 2:
        p = float(friedmanchisquare(*M.T).pvalue)
    return {"problems": probs, "ranks": dict(zip(algorithms, ranks.mean(axis=0))), "p": p}


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "inf" if v > 0 else "nan"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return "{:.2e}".format(v)
        return "{:.4g}".format(v)
    return str(v)


def write_table(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    cols = list(rows[0])
    with open(path.with_suffix(".csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    with open(path.with_suffix(".md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(cols) + " |\n")
        fh.write("|" + "---|" * len(cols) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(_fmt(r[c]) for c in cols) + " |\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Statistics of a campaign")
    parser.add_argument("folder")
    parser.add_argument("--ref", default="EGT-GA", help="reference algorithm for the tests")
    parser.add_argument("--rank", nargs="*", help="algorithms entering the Friedman ranking")
    args = parser.parse_args(argv)

    campaign = load_campaign(args.folder)
    out = Path(args.folder) / "tables"
    out.mkdir(exist_ok=True)

    summary = summary_rows(campaign)
    write_table(summary, out / "summary")
    tests = {m: tests_rows(campaign, args.ref, m) for m in METRICS}
    for m, rows in tests.items():
        write_table(rows, out / "wilcoxon_{}".format(m))

    algos = args.rank
    if not algos:
        common = set.intersection(*(set(a) for a in campaign.values()))
        algos = sorted(common)
    fr = friedman(campaign, algos)
    rank_rows = [{"algorithm": a, "avg_rank": r} for a, r in sorted(fr["ranks"].items(), key=lambda t: t[1])]
    write_table(rank_rows, out / "friedman")

    for prob in campaign:
        print("\n==", prob)
        for r in sorted((r for r in summary if r["problem"] == prob), key=lambda r: r["mean"]):
            print("  {:<22} mean={:<10} std={:<10} succ={:<5} ERT={:<10} AUC={:<8} t={:.1f}s".format(
                r["algorithm"], _fmt(r["mean"]), _fmt(r["std"]), _fmt(r["success"]),
                _fmt(r["ERT"]), _fmt(r["AUC"]), r["time_s"]))
    for m, rows in tests.items():
        if not rows:
            continue
        print("\n{} vs others on {} ({}; Holm, alpha=0.05):".format(
            args.ref, m, "final value" if m == "final" else "AUC of the convergence curve"))
        for r in rows:
            print("  {:<16} vs {:<8} A12={:.2f} p_holm={:<9} {}".format(
                r["problem"], r["versus"], r["A12"], _fmt(r["p_holm"]), r["verdict"]))
        print("  total: {} wins / {} ties / {} losses".format(
            *(sum(r["verdict"] == v for r in rows) for v in "+=-")))
    print("\nFriedman p = {} over {} problems; average ranks:".format(_fmt(fr["p"]), len(fr["problems"])))
    for r in rank_rows:
        print("  {:<22} {:.2f}".format(r["algorithm"], r["avg_rank"]))
    print("\ntables written to", out)


if __name__ == "__main__":
    main()
