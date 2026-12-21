#!/usr/bin/env python3
"""Figure 4. Plot final sampling errors from archived metrics or a fresh run."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
SEEDS = (20260906, 20260907, 20260908)
SYSTEMS = {
    # label, steps, floor_eps, initialization rank, ratios
    "LiH": ("LiH", 900, 1.0e-3, 8, (0, .2, .4, .6, .8, 1)),
    "H2O": (r"H$_2$O", 420, 1.0e-3, 14, (0, .2, .4, .6, .8, 1)),
    "H4": (r"H$_4$", 600, 3.0e-2, 12, (0, .05, .1, .15, .2, .4, .6, .8, 1)),
}
FLOOR_TEX = {1.0e-3: r"10^{-3}", 3.0e-2: r"3\times10^{-2}"}


def ratio_tag(value: float) -> str:
    return f"{value:.6g}".replace(".", "p")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_baseline(directory: Path, molecule: str) -> pd.Series:
    path = directory / f"ccsd_{molecule}.csv"
    row = pd.read_csv(path).iloc[-1]
    check(row["StateErrorMetric"] == "CI_RMSE_per_excite", f"wrong state metric: {path}")
    check(float(row["CCSDProjectiveConsistencyError"]) < 1e-8, f"inconsistent CCSD energy: {path}")
    return row


def load_runs(root: Path, baselines: dict) -> pd.DataFrame:
    rows = []
    for molecule, (_, steps, floor, init_rank, ratios) in SYSTEMS.items():
        fci = float(baselines[molecule]["FCIGroundEnergy"])
        for ratio in ratios:
            if ratio == 0:
                folder = root / molecule / "analysis" / "q_0"
                stem = f"{molecule}_analysis"
                runs = [(None, folder / f"{stem}_trace.csv", folder / f"{stem}_config.csv")]
            else:
                runs = []
                for seed in SEEDS:
                    folder = root / molecule / "direct" / f"q_{ratio_tag(ratio)}" / f"seed_{seed}"
                    traces = sorted(folder.glob("*_trace.csv"))
                    configs = sorted(folder.glob("*_config.csv"))
                    runs.append((seed, traces[0] if traces else folder / "missing_trace.csv",
                                 configs[0] if configs else folder / "missing_config.csv"))
            for seed, trace_path, config_path in runs:
                done = trace_path.exists() and any(trace_path.parent.glob("*_final_res.csv"))
                if not done:
                    raise FileNotFoundError(f"missing run: {trace_path.parent}")
                config = pd.read_csv(config_path).iloc[-1]
                check(int(config["Steps"]) == steps, f"steps: {config_path}")
                check(np.isclose(float(config["StepSize"]), 0.05), f"step size: {config_path}")
                check(int(config["InitializationRank"]) == init_rank, f"init rank: {config_path}")
                check(abs(float(config["FCIGroundEnergy"]) - fci) < 1e-9, f"FCI energy: {config_path}")
                if ratio == 0:
                    check(config["Method"] == "CCSD analysis", f"method: {config_path}")
                else:
                    check(config["Parameterization"] == "direct", f"parameterization: {config_path}")
                    check(np.isclose(float(config["TQSampleRatio"]), ratio), f"ratio: {config_path}")
                    check(np.isclose(float(config["FloorEps"]), floor), f"floor: {config_path}")
                    check(config["Mode"] == "HF", f"mode: {config_path}")
                    check(config["SamplingStrategy"] == "resampled", f"strategy: {config_path}")
                    check(str(config["SamplingScaling"]).lower() == "true", f"scaling: {config_path}")
                    check(config["FullFitRegime"] == "controlled", f"regime: {config_path}")
                    check(int(config["SamplingSeed"]) == seed, f"seed: {config_path}")
                trace = pd.read_csv(trace_path)
                np.testing.assert_array_equal(trace.Iteration, np.arange(1, steps + 1))
                np.testing.assert_allclose(trace.EnergyError, np.abs(trace.Energy - fci),
                                           atol=1e-10, rtol=1e-8)
                rows.append({"Molecule": molecule, "Ratio": ratio, "Seed": seed,
                             "Steps": steps, "FloorEps": floor, "FCI_Total_Energy": fci,
                             "EnergyErrorFinal": trace.EnergyError.iloc[-1],
                             "PerRankFinal": trace.CI_RMSE_per_excite.iloc[-1]})
    return pd.DataFrame(rows)


def render(runs, baselines, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3))
    for axis, (molecule, (label, _, floor, _, _)) in zip(axes, SYSTEMS.items()):
        fci = abs(float(baselines[molecule]["FCIGroundEnergy"]))
        frame = runs.loc[runs.Molecule == molecule].copy()
        scale = 1.0 / fci
        frame["EnergyPlot"] = frame["EnergyErrorFinal"] * scale
        frame["StatePlot"] = frame["PerRankFinal"]
        group = frame.groupby("Ratio")[["StatePlot", "EnergyPlot"]]
        means, std = group.mean(), group.std(ddof=1).fillna(0)
        references = {"StatePlot": float(baselines[molecule]["CI_RMSE_per_excite"]),
                      "EnergyPlot": float(baselines[molecule]["CCSDEnergyError"]) * scale}
        energy_axis = axis.twinx()
        for ax, column, color in ((axis, "StatePlot", BLUE), (energy_axis, "EnergyPlot", ORANGE)):
            ax.errorbar(means.index, means[column], yerr=std[column], color=color,
                        marker="o", markersize=5.5, linewidth=2, capsize=2.5)
            ax.axhline(references[column], color=color, linestyle="--", linewidth=1.8)
            ax.tick_params(axis="y", colors=color)
            ax.ticklabel_format(axis="y", useOffset=False)
        energy_axis.margins(y=.09)
        axis.set_title(rf"{label} ($\lambda={FLOOR_TEX[floor]}$)")
        axis.set_xlabel("Sampling ratio")
        axis.set_ylabel("Per-Rank RMS Relative CI Error", color=BLUE)
        energy_axis.set_ylabel("Energy relative error",
                               color=ORANGE)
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
    ], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0))
    fig.subplots_adjust(left=.055, right=.95, bottom=.15, top=.85, wspace=.43)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="read complete Julia traces from this directory")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "data/evolution")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/source")
    args = parser.parse_args()
    baselines = {m: load_baseline(args.baseline_dir, m)
                 for m in SYSTEMS}
    if args.root is None:
        runs = pd.read_csv(ROOT / "data/sampling/fig04_metrics.csv",
                           float_precision="round_trip")
    else:
        runs = load_runs(args.root, baselines)
        runs.to_csv(args.root / "run_metrics.csv", index=False)
    expected = [(m, q, seed, config[1]) for m, config in SYSTEMS.items()
                for q in config[-1]
                for seed in ((0,) if q == 0 else SEEDS)]
    observed = list(runs[["Molecule", "Ratio", "Seed", "Steps"]].fillna(0).itertuples(index=False, name=None))
    check(sorted(expected) == sorted(observed), "Missing or duplicate sampling run")
    measures = ["PerRankFinal", "EnergyErrorFinal"]
    check(np.isfinite(runs[measures].values).all(), "Nonfinite measurement")
    summary = runs.groupby(["Molecule", "Ratio"], sort=False)[measures].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    print(summary.to_string())
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10})
    figure = args.figure_dir / "im_evo_sampled.pdf"
    render(runs, baselines, figure)
    print(figure)


if __name__ == "__main__":
    main()
