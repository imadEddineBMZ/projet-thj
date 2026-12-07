"""Figures of a campaign (Part F of the brief).

Usage::

    python -m egt_ga.experiments.plots results/main --ref EGT-GA

Figures written to ``results/<campaign>/figures``:
    convergence.png   mean best-so-far curves with 95 % confidence bands
    shares.png        evolution of the strategy shares x_k(t) of the reference
    exploitability.png  epsilon(t) = max_k pi_k - 1/2 (distance to equilibrium)
    diversity.png     population diversity over time
    payoff_matrix_<problem>.png  empirical game A per phase + Nash mixture
    boxplots.png      distribution of the final quality
    sensitivity.png   heat map over a (w, mu) grid, if the campaign is a sweep
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import List

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from ..game.analysis import empirical_matrix, symmetric_nash  # noqa: E402
from .stats import auc, curve_quality, load_campaign, quality  # noqa: E402

# Categorical palette in fixed order (validated reference palette, light mode).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#7a7a7a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
# Fixed identity of the algorithms of the study (colour follows the entity).
ALGO_ORDER = ["EGT-GA", "GA-U", "GA-PM", "GA-AP"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "savefig.dpi": 200, "figure.dpi": 100,
    "legend.frameon": False,
})


def algo_style(label: str, ref: str):
    """Colour and line style of an algorithm; the reference is always slot 1."""
    order = [ref] + [a for a in ALGO_ORDER if a != ref]
    if label in order:
        i = order.index(label)
        color = NEUTRAL if label == "GA-U" else PALETTE[i % len(PALETTE)]
        return color, STYLES[i % len(STYLES)]
    return NEUTRAL, ":"


def _ordered(algos, ref: str) -> List[str]:
    keep = [a for a in [ref] + ALGO_ORDER if a in algos]
    return list(dict.fromkeys(keep))


def _grid(n: int):
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _evals_axis(ax) -> None:
    """Evaluation counts as 0, 50k, 100k ... (avoids overlapping tick labels)."""
    ax.set_xlabel("évaluations")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:g}k".format(v / 1000) if v else "0"))


def _ylabel(res) -> str:
    return "écart à l'optimum (%)" if res.family == "tsp" else "f(x) - f*"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- figures
def convergence(campaign, ref: str, out: Path) -> None:
    probs = list(campaign)
    fig, axes = _grid(len(probs))
    for ax, prob in zip(axes, probs):
        algos = campaign[prob]
        for label in _ordered(algos, ref):
            r = algos[label]
            q = curve_quality(r)
            q = np.maximum(q, 1e-3 if r.family == "tsp" else 1e-12)
            x = r["grid"]
            m = q.mean(axis=0)
            half = 1.96 * q.std(axis=0, ddof=1) / np.sqrt(q.shape[0])
            color, ls = algo_style(label, ref)
            ax.plot(x, m, color=color, ls=ls, label=label, lw=2.0 if label == ref else 1.4)
            ax.fill_between(x, np.maximum(m - half, m * 1e-3), m + half, color=color, alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_title(prob, color=TEXT)
        _evals_axis(ax)
        ax.set_ylabel(_ylabel(r))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    _save(fig, out / "convergence")


def shares(campaign, ref: str, out: Path) -> None:
    probs = [p for p in campaign if ref in campaign[p]]
    if not probs:
        return
    fig, axes = _grid(len(probs))
    for ax, prob in zip(axes, probs):
        r = campaign[prob][ref]
        x = r["grid"]
        X = np.nanmean(r["curve_x"], axis=0)            # (grid, K)
        names = r.meta["operators"]
        polys = ax.stackplot(x, X.T, labels=names, colors=PALETTE[:len(names)], alpha=0.9,
                             edgecolor="white", linewidth=0.8)
        del polys
        ax.set_ylim(0, 1)
        ax.set_xlim(x[0], x[-1])
        ax.set_title("{} : parts x_k(t) ({})".format(prob, ref), color=TEXT)
        _evals_axis(ax)
        ax.set_ylabel("part des descendants")
        ax.legend(loc="lower right", fontsize=7, ncol=2, frameon=True, framealpha=0.85)
        ax.grid(False)
    _save(fig, out / "shares")


def exploitability_fig(campaign, ref: str, out: Path) -> None:
    probs = list(campaign)
    fig, axes = _grid(len(probs))
    for ax, prob in zip(axes, probs):
        for label in _ordered(campaign[prob], ref):
            r = campaign[prob][label]
            eps = np.nanmean(r["curve_eps"][:, 1:], axis=0)            # grid point 0 = before any game round
            color, ls = algo_style(label, ref)
            # light smoothing (moving average over 5 grid points) for readability
            k = 5
            sm = np.convolve(np.nan_to_num(eps), np.ones(k) / k, mode="same")
            ax.plot(r["grid"][1:], sm, color=color, ls=ls, label=label)
        ax.set_title(prob, color=TEXT)
        _evals_axis(ax)
        ax.set_ylabel("ε(t) = max π_k − 1/2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    _save(fig, out / "exploitability")


def diversity(campaign, ref: str, out: Path) -> None:
    probs = list(campaign)
    fig, axes = _grid(len(probs))
    for ax, prob in zip(axes, probs):
        for label in _ordered(campaign[prob], ref):
            r = campaign[prob][label]
            color, ls = algo_style(label, ref)
            ax.plot(r["grid"], np.nanmean(r["curve_div"], axis=0), color=color, ls=ls, label=label)
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_title(prob, color=TEXT)
        _evals_axis(ax)
        ax.set_ylabel("diversité")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    _save(fig, out / "diversity")


def payoff_matrices(campaign, ref: str, out: Path) -> None:
    """Empirical constant-sum game per phase, its Nash mixture and the mean shares."""
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#f2f2f2", "#257de0"])
    phase_names = ["début", "milieu", "fin"]
    for prob, algos in campaign.items():
        if ref not in algos:
            continue
        r = algos[ref]
        W, N = r["phase_W"].sum(axis=0), r["phase_N"].sum(axis=0)   # sum over runs
        names = r.meta["operators"]
        K = len(names)
        fig, axes = plt.subplots(1, W.shape[0], figsize=(3.4 * W.shape[0], 3.4))
        X = np.nanmean(r["curve_x"], axis=0)
        thirds = np.array_split(np.arange(1, X.shape[0]), W.shape[0])
        for ph, ax in enumerate(np.atleast_1d(axes)):
            A = empirical_matrix(W[ph], N[ph])
            nash = symmetric_nash(A)
            xbar = X[thirds[ph]].mean(axis=0)
            ax.imshow(A, cmap=cmap, vmin=0.3, vmax=0.7)
            for i in range(K):
                for j in range(K):
                    ax.text(j, i, "{:.2f}".format(A[i, j]), ha="center", va="center", fontsize=7, color=TEXT)
            ax.set_xticks(range(K))
            ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
            ax.set_yticks(range(K))
            ax.set_yticklabels(["{}\nNE {:.2f} | x̄ {:.2f}".format(n, nash[k], xbar[k]) for k, n in enumerate(names)],
                               fontsize=7)
            ax.set_title("{} - phase {}".format(prob, phase_names[ph] if ph < 3 else ph), color=TEXT)
            ax.grid(False)
        _save(fig, out / "payoff_matrix_{}".format(prob))


def boxplots(campaign, ref: str, out: Path) -> None:
    probs = list(campaign)
    fig, axes = _grid(len(probs))
    for ax, prob in zip(axes, probs):
        labels = _ordered(campaign[prob], ref)
        data = [quality(campaign[prob][a]) for a in labels]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": TEXT})
        for patch, a in zip(bp["boxes"], labels):
            patch.set_facecolor(algo_style(a, ref)[0])
            patch.set_alpha(0.55)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        if all(np.all(d > 0) for d in data):
            ax.set_yscale("log")
        ax.set_title(prob, color=TEXT)
        ax.set_ylabel(_ylabel(campaign[prob][labels[0]]))
    _save(fig, out / "boxplots")


def sensitivity(campaign, out: Path, pattern=r"EGT_w(?P<w>[\d.]+)_mu(?P<mu>[\d.]+)") -> None:
    """Average rank (over problems) of every (w, mu) cell of a sweep; lower is better.

    Ranked on the AUC of the convergence curve (anytime quality), which still
    separates the settings when several of them reach the optimum.
    """
    from scipy.stats import rankdata

    rx = re.compile(pattern)
    cells = {}
    for prob, algos in campaign.items():
        labels = [a for a in algos if rx.fullmatch(a)]
        if not labels:
            continue
        ranks = rankdata([auc(algos[a]).mean() for a in labels])
        for a, rk in zip(labels, ranks):
            m = rx.fullmatch(a)
            cells.setdefault((float(m["w"]), float(m["mu"])), []).append(rk)
    if not cells:
        return
    ws = sorted({w for w, _ in cells})
    mus = sorted({m for _, m in cells})
    M = np.full((len(ws), len(mus)), np.nan)
    for (w, m), rk in cells.items():
        M[ws.index(w), mus.index(m)] = np.mean(rk)
    cmap = LinearSegmentedColormap.from_list("seq", ["#0b3d7a", "#257de0", "#cfe3f8"])
    fig, ax = plt.subplots(figsize=(1.1 * len(mus) + 1.8, 0.8 * len(ws) + 1.4))
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    for i in range(len(ws)):
        for j in range(len(mus)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, "{:.1f}".format(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < np.nanmean(M) else TEXT)
    ax.set_xticks(range(len(mus)))
    ax.set_xticklabels(mus)
    ax.set_yticks(range(len(ws)))
    ax.set_yticklabels(ws)
    ax.set_xlabel("μ (taux de mutation entre stratégies)")
    ax.set_ylabel("w (intensité de sélection)")
    ax.set_title("Rang moyen (1 = meilleur)", color=TEXT)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, out / "sensitivity")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Figures of a campaign")
    parser.add_argument("folder")
    parser.add_argument("--ref", default="EGT-GA")
    args = parser.parse_args(argv)
    campaign = load_campaign(args.folder)
    out = Path(args.folder) / "figures"
    out.mkdir(exist_ok=True)
    sweep = any(re.fullmatch(r"EGT_w.*", a) for algos in campaign.values() for a in algos)
    if sweep:
        sensitivity(campaign, out)
    for fn in (convergence, shares, exploitability_fig, diversity, payoff_matrices, boxplots):
        fn(campaign, args.ref, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
