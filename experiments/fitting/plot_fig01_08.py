"""Draw Figures 1 and 8 from the 5-occupied, 8-virtual sampling sweeps.

Bands span one sample standard deviation across 20 trials. Both panels use
the fixed runs at 0% and 100%. Figure 1 measures the per-rank RMS relative CI
error. Figure 8 measures relative state error. See docs/fitting.md for settings.
"""

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("FITTING_OUTPUT_DIR", ROOT / "data/fitting"))
SOURCE = ROOT / "figures/source"
RATIOS = ["1.0", "0.8", "0.6", "0.4", "0.2", "0.02", "0.002", "0.0"]
NAMES = ["100%", "80%", "60%", "40%", "20%", "2%", "0.2%", "0%"]
TITLE = r"Second-Order Subsampling-Fitting Error vs. $\epsilon$"
SETUP = "with 5 Occ, 8 Vir, 20 Trials"
FIGURES = {
    "eps_T_CCSD_subsample.pdf": dict(
        ylabel="Per-Rank RMS Relative CI Error",
        fixed="fig01_fixed_q{q}.csv",
        resampled="fig01_resampled_q{q}.csv",
        heading="Resampling Every 20 Iterations",
    ),
    "L2_eps_T_CCSD_subsample.pdf": dict(
        ylabel="Relative Error",
        fixed="fig08_fixed_q{q}.csv",
        resampled="fig08_resampled_q{q}.csv",
        heading="Resampling Every 10 Iterations",
    ),
}


def load(name):
    with open(RESULTS / name, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return ([float(row["eps"]) for row in rows],
            [float(row["mean_sample_error"]) for row in rows],
            [float(row["std_sample_error"]) for row in rows])


def draw(name, ylabel, fixed, resampled, heading):
    panels = [("Fixed Subsampling Subset", lambda q: fixed),
              (heading, lambda q: fixed if q in ("1.0", "0.0") else resampled)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (mode, pattern) in zip(axes, panels):
        for index, (ratio, label) in enumerate(zip(RATIOS, NAMES)):
            eps, mean, std = load(pattern(ratio).format(q=ratio))
            color = f"C{index}"
            ax.plot(eps, mean, marker="o", color=color, label=label)
            ax.fill_between(eps, [m - s for m, s in zip(mean, std)],
                            [m + s for m, s in zip(mean, std)], color=color, alpha=0.2)
        ax.set_title(f"{TITLE}\n{mode}\n{SETUP}")
        ax.set_xlabel(r"$\epsilon$")
        ax.grid(True)
        ax.legend(loc="upper left")
    axes[0].set_ylabel(ylabel)
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    output = SOURCE / name
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(output)


def main():
    for name, figure in FIGURES.items():
        draw(name, **figure)


if __name__ == "__main__":
    main()
