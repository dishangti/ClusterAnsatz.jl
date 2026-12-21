#!/usr/bin/env python3
"""Figure 10. Plot final sampling errors from archived metrics or a fresh run."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "data/sampling"
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
SEEDS = (20260906, 20260907, 20260908)
SYSTEMS = {
    # label, steps, initialization rank, ratios
    "LiH": ("LiH", 1800, 12, (0, .2, .4, .6, .8, 1)),
    "H2O": (r"H$_2$O", 900, 14, (0, .2, .4, .6, .8, 1)),
    "H4": (r"H$_4$", 1200, 12, (0, .05, .1, .15, .2, .4, .6, .8, 1)),
}


def tag(value: float) -> str:
    return f"{value:.6g}".replace(".", "p")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_runs(root: Path, baselines: dict) -> pd.DataFrame:
    rows = []
    for molecule, (_, steps, init_rank, ratios) in SYSTEMS.items():
        fci = float(baselines[molecule]["FCI_Total_Energy"])
        for ratio in ratios:
            for seed in (SEEDS[:1] if ratio in (0, 1) else SEEDS):
                folder = root / molecule / "direct" / f"q_{tag(ratio)}" / f"seed_{seed}"
                traces = sorted(folder.glob("*_trace.csv"))
                if not (traces and any(folder.glob("*_final_res.csv"))):
                    raise FileNotFoundError(f"missing run: {folder}")
                trace_path, = traces
                stem = trace_path.name.removesuffix("_trace.csv")
                config = pd.read_csv(folder / f"{stem}_config.csv").iloc[-1]
                check(config["SamplingStrategy"] == "resampled", f"strategy: {folder}")
                check(config["ObjectiveMode"] == "absolute", f"objective: {folder}")
                check(config["Parameterization"] == "direct", f"parameterization: {folder}")
                check(np.isclose(float(config["TQSampleRatio"]), ratio), f"ratio: {folder}")
                check(int(config["Steps"]) == steps, f"steps: {folder}")
                check(int(config["InitializationRank"]) == init_rank, f"init rank: {folder}")
                check(abs(float(config["FCIGroundEnergy"]) - fci) < 1e-9, f"FCI energy: {folder}")
                if seed is not None:
                    check(int(config["SamplingSeed"]) == seed, f"seed: {folder}")
                trace = pd.read_csv(trace_path)
                np.testing.assert_array_equal(trace.Iteration, np.arange(1, steps + 1))
                np.testing.assert_allclose(trace.EnergyError, np.abs(trace.Energy - fci), atol=1e-10, rtol=1e-8)
                energy = trace.EnergyError / abs(fci)
                state = trace.GlobalL2Absolute
                rows.append({
                    "Molecule": molecule, "Ratio": ratio, "Seed": seed, "Steps": steps,
                    "GlobalL2AbsoluteFinal": state.iloc[-1],
                    "EnergyRelativeFinal": energy.iloc[-1],
                })
    return pd.DataFrame(rows)


def render(runs, baselines, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3))
    for axis, (molecule, (label, _, _, _)) in zip(axes, SYSTEMS.items()):
        frame = runs.loc[runs.Molecule == molecule].copy()
        frame["StatePlot"] = frame["GlobalL2AbsoluteFinal"]
        frame["EnergyPlot"] = frame["EnergyRelativeFinal"]
        group = frame.groupby("Ratio")[["StatePlot", "EnergyPlot"]]
        means, std = group.mean(), group.std(ddof=1).fillna(0)
        energy_axis = axis.twinx()
        for ax, column, color, reference in (
            (axis, "StatePlot", BLUE, "GlobalL2Absolute"),
            (energy_axis, "EnergyPlot", ORANGE, "ProjectiveEnergyRelativeError"),
        ):
            ax.errorbar(means.index, means[column], yerr=std[column], color=color,
                        marker="o", markersize=5.5, linewidth=2, capsize=2.5)
            ax.axhline(float(baselines[molecule][reference]), color=color, linestyle="--", linewidth=1.8)
            ax.tick_params(axis="y", colors=color)
            ax.ticklabel_format(axis="y", useOffset=False)
        energy_axis.margins(y=.09)
        # State-axis labels must stay at <= 4 decimals ("0.0065") for generate.py
        # to fit them between the panels: no 2.5 steps, and no spacing below 1e-4.
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        low, high = axis.get_ylim()
        visible = [t for t in axis.get_yticks() if low <= t <= high]
        if len(visible) > 1 and np.min(np.diff(visible)) < 1e-4 - 1e-12:
            axis.set_ylim(np.floor(low / 1e-4) * 1e-4, np.ceil(high / 1e-4) * 1e-4)
            axis.yaxis.set_major_locator(MultipleLocator(1e-4))
        axis.set_title(label)
        axis.set_xlabel("Sampling ratio")
        axis.set_ylabel("State L2 Error", color=BLUE)
        energy_axis.set_ylabel("Energy relative error", color=ORANGE)
        energy_axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
        energy_axis.yaxis.get_offset_text().set_color(ORANGE)
        ratios = means.index.to_numpy()
        axis.set_xticks(ratios, [f"{q:g}" for q in ratios])
        if len(ratios) > 7:
            axis.tick_params(axis="x", labelrotation=45)
            for tick in axis.get_xticklabels():
                tick.set_horizontalalignment("right")
        axis.set_xlim(min(ratios) - .035, max(ratios) + .035)
        axis.grid(True, alpha=.55)
    fig.legend(handles=[
        Line2D([0], [0], color=BLUE, marker="o", linewidth=2,
               label="Evolution state error"),
        Line2D([0], [0], color=BLUE, linestyle="--", linewidth=1.8, label="CCSD state error"),
        Line2D([0], [0], color=ORANGE, marker="o", linewidth=2,
               label="Evolution energy error (variational)"),
        Line2D([0], [0], color=ORANGE, linestyle="--", linewidth=1.8, label="CCSD energy (projective)"),
    ], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1))
    fig.subplots_adjust(left=.055, right=.95, bottom=.15, top=.85, wspace=.43)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="read complete Julia traces from this directory")
    parser.add_argument("--baseline-dir", type=Path, default=BASELINES)
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/source")
    args = parser.parse_args()
    baselines = {m: pd.read_csv(args.baseline_dir / f"fig10_ccsd_{m}.csv").iloc[-1]
                 for m in SYSTEMS}
    if args.root is None:
        runs = pd.read_csv(ROOT / "data/sampling/fig10_metrics.csv",
                           float_precision="round_trip")
    else:
        runs = load_runs(args.root, baselines)
        runs.to_csv(args.root / "run_metrics.csv", index=False)
    expected = [(m, q, seed, config[1]) for m, config in SYSTEMS.items()
                for q in config[-1]
                for seed in (SEEDS[:1] if q in (0, 1) else SEEDS)]
    observed = list(runs[["Molecule", "Ratio", "Seed", "Steps"]].fillna(0).itertuples(index=False, name=None))
    check(sorted(expected) == sorted(observed), "Missing or duplicate sampling run")
    measures = ["GlobalL2AbsoluteFinal", "EnergyRelativeFinal"]
    check(np.isfinite(runs[measures].values).all(), "Nonfinite measurement")
    summary = runs.groupby(["Molecule", "Ratio"], sort=False)[measures].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    print(summary.to_string())
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10})
    figure = args.figure_dir / "L2_im_evo_sampled.pdf"
    render(runs, baselines, figure)
    print(figure)


if __name__ == "__main__":
    main()
