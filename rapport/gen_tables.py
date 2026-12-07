"""Generate the LaTeX tables of the report from the campaign CSV files.

Usage (from the project root)::

    python rapport/gen_tables.py

Every number of the report tables comes from ``results/*/tables/*.csv``;
nothing is typed by hand.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "tables"
ALGOS = ["EGT-GA", "GA-U", "GA-PM", "GA-AP"]
PROBLEMS = ["berlin52", "kroA100", "ch130", "pcb442", "rosenbrock-30D", "rastrigin-30D", "ackley-30D"]
NAMES = {"rosenbrock-30D": "Rosenbrock-30", "rastrigin-30D": "Rastrigin-30", "ackley-30D": "Ackley-30"}


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fr(x: float, digits: int = 3) -> str:
    """French number for LaTeX math mode: decimal comma, scientific form if needed."""
    x = float(x)
    if math.isinf(x):
        return r"\infty"
    if x == 0:
        return "0"
    if abs(x) < 1e-2 or abs(x) >= 1e5:
        mant, exp = "{:.{}e}".format(x, digits - 1).split("e")
        return r"{}\cdot 10^{{{}}}".format(mant.replace(".", "{,}"), int(exp))
    s = "{:.{}g}".format(x, digits)
    if "e" in s:
        s = "{:.0f}".format(x)
    return s.replace(".", "{,}")


def fixed(x: float, decimals: int) -> str:
    return "{:.{}f}".format(float(x), decimals).replace(".", "{,}")


def thousands(x: float) -> str:
    if math.isinf(float(x)):
        return r"\infty"
    return "{:,.0f}".format(float(x)).replace(",", r"\,")


def results_table() -> str:
    rows = read(ROOT / "results/main/tables/summary.csv")
    data = {(r["problem"], r["algorithm"]): r for r in rows}
    lines = []
    for prob in PROBLEMS:
        means = [float(data[(prob, a)]["mean"]) for a in ALGOS]
        best_mean = min(means)
        for i, a in enumerate(ALGOS):
            r = data[(prob, a)]
            mean = fr(r["mean"])
            if float(r["mean"]) == best_mean and means.count(best_mean) < len(ALGOS):
                mean = r"\mathbf{" + mean + "}"
            name = r"\multirow{4}{*}{" + NAMES.get(prob, prob) + "}" if i == 0 else ""
            lines.append(r"{} & {} & ${}$ & ${}$ & ${}$ & ${}$ & ${}$ & ${}$ \\".format(
                name, a, fr(r["best"]), mean, fr(r["std"]),
                fixed(100 * float(r["success"]), 0) + r"\,\%", thousands(r["ERT"]), fixed(r["time_s"], 1)))
        lines.append(r"\midrule" if prob != PROBLEMS[-1] else r"\bottomrule")
    return "\n".join(lines) + "\n"


def wilcoxon_table() -> str:
    final = {(r["problem"], r["versus"]): r for r in read(ROOT / "results/main/tables/wilcoxon_final.csv")}
    speed = {(r["problem"], r["versus"]): r for r in read(ROOT / "results/main/tables/wilcoxon_speed.csv")}
    sym = {"+": r"\textcolor{gagne}{$+$}", "-": r"\textcolor{perd}{$-$}", "=": r"$=$"}
    lines, tally = [], {"final": [0, 0, 0], "speed": [0, 0, 0]}
    for prob in PROBLEMS:
        cells = []
        for table, key in ((final, "final"), (speed, "speed")):
            for other in ALGOS[1:]:
                r = table[(prob, other)]
                v = r["verdict"]
                tally[key]["+=-".index(v)] += 1
                cells.append(r"${}$ {}".format(fixed(r["A12"], 2), sym[v]))
        lines.append(NAMES.get(prob, prob) + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    f, s = tally["final"], tally["speed"]
    lines.append(r"\multicolumn{{4}}{{c}}{{{} / {} / {}}} & \multicolumn{{3}}{{c}}{{{} / {} / {}}} \\".format(
        *f, *s).replace(r"\multicolumn{4}{c}", r"\textbf{V / E / D} & \multicolumn{3}{c}"))
    lines.append(r"\bottomrule")
    return "\n".join(lines) + "\n"


def friedman_line() -> str:
    rows = read(ROOT / "results/main/tables/friedman.csv")
    return ", ".join(r"{} (${}$)".format(r["algorithm"], fr(r["avg_rank"], 3)) for r in rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "resultats.tex").write_text(results_table(), encoding="utf-8")
    (OUT / "wilcoxon.tex").write_text(wilcoxon_table(), encoding="utf-8")
    (OUT / "friedman.tex").write_text(friedman_line() + "%\n", encoding="utf-8")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
