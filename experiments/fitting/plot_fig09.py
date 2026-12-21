"""Plot the relative L2 error of the unweighted H4 fits for Figure 9 (SM3)."""

import csv
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FITTING_OUTPUT_DIR", ROOT / "data/fitting")) / "fig09"
SOURCE = ROOT / "figures/source"
RANKS = (6, 12, 20, 30, 40, 48)


def read_rows(name):
    with (DATA / name).open(newline="") as handle:
        return sorted(csv.DictReader(handle), key=lambda row: float(row["epsilon"]))


def main():
    bases = read_rows("baselines.csv")
    results = read_rows("all_results.csv")
    targets = read_rows("target_norms.csv")
    eps = [float(row["epsilon"]) for row in bases]
    if len(set(eps)) != 14 or len(eps) != 14 or len(results) != 14 * len(RANKS):
        raise ValueError("Incomplete H4 sweep")
    if [float(row["epsilon"]) for row in targets] != eps:
        raise ValueError("Target and baseline epsilon grids differ")
    norms = [float(row["target_norm"]) for row in targets]
    if any(not math.isfinite(norm) or norm < 1 for norm in norms):
        raise ValueError("Invalid H4 target norm for reference coefficient one")

    # The full unweighted loss is the squared residual norm. Each epsilon
    # has its own target, shared by the two baselines and all six ranks.
    def errors(rows, column):
        if [float(row["epsilon"]) for row in rows] != eps:
            raise ValueError("Rank and baseline epsilon grids differ")
        losses = [float(row[column]) for row in rows]
        if any(not math.isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError(f"Invalid loss in {column}")
        return [math.sqrt(loss) / norm for loss, norm in zip(losses, norms)]

    plt.rcdefaults()
    fig = plt.figure(figsize=(7.8, 4.5))
    # Match the source axes in PDF points so generate.py scales all strokes alike.
    w, h = fig.get_size_inches() * 72
    ax = fig.add_axes([50.1375 / w, 37.54375 / h, 307.4174285714 / w, 272.4331428571 / h])
    ax.plot(eps, errors(bases, "q0_final_absolute_loss"), color="black", ls="--",
            lw=2, label="Cluster-analysis baseline")
    ax.plot(eps, errors(bases, "fit_final_absolute_loss"), color="0.45", ls=":",
            lw=2.2, label="Fit baseline")
    for rank, marker in zip(RANKS, "os^DvP"):
        rows = [row for row in results if int(row["rank"]) == rank]
        label = f"Rank {rank} ({round(100 * rank / 48, 2):g}%)"
        ax.plot(eps, errors(rows, "final_absolute_loss"), lw=1.5, marker=marker,
                markersize=4, label=label)

    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, ls="--", alpha=0.28)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    SOURCE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SOURCE / "L2_ABD_eps_sweep.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
