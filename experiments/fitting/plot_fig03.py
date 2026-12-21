"""Draw the Figure 3 H4 sweep from the archived (or recomputed) CI errors."""

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FITTING_OUTPUT_DIR", ROOT / "data/fitting"))
SOURCE = ROOT / "figures/source"
RANKS = (6, 12, 20, 30, 40, 48)


def main():
    with (DATA / "fig03_h4.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    eps = [float(row["epsilon"]) for row in rows]
    if eps != sorted([n / 10 for n in range(11)] + [0.75, 0.85, 0.95]):
        raise ValueError("Incomplete normalized H4 sweep")

    def errors(column):
        return [float(row[column]) for row in rows]

    plt.rcdefaults()
    fig = plt.figure(figsize=(7.8, 4.5))
    # Use the same axes in PDF points as plot_fig09.py.
    w, h = fig.get_size_inches() * 72
    ax = fig.add_axes([50.1375 / w, 37.54375 / h, 307.4174285714 / w, 272.4331428571 / h])
    ax.plot(eps, errors("anal_state_err"), color="black", ls="--", lw=2,
            label="Cluster-analysis baseline")
    ax.plot(eps, errors("fit_state_err"), color="0.45", ls=":", lw=2.2, label="Fit baseline")
    ax.plot(eps, eps, color="red", ls="--", lw=1.2)
    for rank, marker in zip(RANKS, "os^DvP"):
        ax.plot(eps, errors(f"rank_{rank}"), lw=1.5, marker=marker, markersize=4,
                label=f"Rank {rank} ({round(100 * rank / 48, 2):g}%)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel("Per-Rank RMS Relative CI Error")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, ls="--", alpha=0.28)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    SOURCE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SOURCE / "ABD_eps_sweep.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
