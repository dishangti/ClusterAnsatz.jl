"""Render Figures 5, 6, 11 and 12 from saved or recomputed trajectories."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/evolution"
FILES = {5: "im_one_evo.pdf", 6: "im_one_evo_combined.pdf",
         11: "L2_im_one_evo.pdf.pdf", 12: "L2_im_one_evo_combined.pdf"}
MOLECULES = {"LiH": r"$\mathrm{LiH}$", "H2O": r"$\mathrm{H_2O}$", "H4": r"$\mathrm{H_4}$"}
RANK_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
SAMPLING_STYLES = {
    1.0: ("#1f77b4", "-", 2.2, None, 7),
    0.6: ("#ff7f0e", "--", 2.1, "o", 6),
    0.4: ("#2ca02c", "-.", 2.0, "s", 5),
    0.2: ("#9467bd", ":", 2.1, "^", 4),
}


def load_reference(molecule, baseline_dir, l2_file):
    row, = pd.read_csv(baseline_dir / f"ccsd_{molecule}.csv").itertuples()
    if (row.Molecule != molecule or not row.PySCFConverged or not row.SourceDFHashMatches
            or not row.MP2ConventionCheckPassed or row.FCIResidual > 1e-10
            or row.CCSDProjectiveConsistencyError > 1e-8 or row.CCSDProjectedResidualNorm > 1e-7):
        raise ValueError(f"Invalid CCSD / FCI reference for {molecule}")
    l2 = pd.read_csv(l2_file).set_index("Molecule").loc[molecule]
    np.testing.assert_allclose(row.CI_RMSE_per_excite, l2.CI_RMSE_per_excite, atol=1e-12, rtol=0)
    np.testing.assert_allclose(abs(row.CCSD_Total_Energy - row.FCIGroundEnergy),
                               row.CCSDEnergyError, atol=2e-11, rtol=2e-9)
    return row, l2


def check_computed(row, directory, ref):
    path, = directory.glob("run_config*.csv")
    config, = pd.read_csv(path).itertuples()
    expected = "absolute" if row.Figure > 10 else "normed"
    if (config.Molecule != row.Molecule or config.Modes != row.Mode
            or config.Parameterization != row.Parameterization or config.ObjectiveMode != expected
            or config.Seed != row.Seed or config.Steps != row.Steps
            or config.StepSize != row.StepSize or config.FloorEps != row.FloorEps
            or config.EnergyTolerance != row.EnergyTolerance
            or config.FitMaxIter != row.FitMaxIter or config.CPDMaxIter != row.CPDMaxIter
            or config.DenseHamiltonian != row.DenseHamiltonian
            or config.EnableSubsampling != (row.Figure in (6, 12))
            or (row.Parameterization == "lowrank" and config.Ranks != row.Rank)
            or not 0 <= config.FCIResidual <= 1e-9):
        raise ValueError(f"Incorrect run settings or FCI residual in {path}")
    if config.EnableSubsampling:
        np.testing.assert_allclose(config.TQSampleRatios, row.TQSampleRatio)
    np.testing.assert_allclose(config.FCIGroundEnergy, ref.FCIGroundEnergy, rtol=0, atol=5e-10)
    if config.HamiltonianFingerprint != ref.HamiltonianFingerprint:
        raise ValueError(f"Unexpected Hamiltonian in {path}")


def read_traces(figure, runs, computed):
    if computed is None:
        data = pd.read_csv(DATA / f"fig{figure:02d}.csv.gz")
        if set(data.Job) != set(runs.Job):
            raise ValueError(f"Incomplete set of trajectories for Figure {figure}")
        traces = {job: frame for job, frame in data.groupby("Job")}
    else:
        traces = {}
        for job in runs.Job:
            path, = (computed / job).glob("*_trace.csv")
            traces[job] = pd.read_csv(path)
    for row in runs.itertuples():
        frame = traces[row.Job]
        n = len(frame)
        if (not 1 <= n <= row.Steps or (computed is None and n != row.Rows)
                or (figure != 5 and n != row.Steps)):
            raise ValueError(f"{row.Job} has {n} rows")
        if figure == 5 and n < row.Steps:
            step = frame.EnergyStep.iloc[-1] if computed else frame.Energy.diff().abs().iloc[-1]
            if not 0 <= step < row.EnergyTolerance:
                raise ValueError(f"{row.Job} stopped before convergence")
        np.testing.assert_array_equal(frame.Iteration, np.arange(1, n + 1))
    return traces


def metrics(row, frame, ref, l2):
    np.testing.assert_allclose(row.FCIGroundEnergy, ref.FCIGroundEnergy, rtol=0, atol=5e-10)
    if row.HamiltonianFingerprint != ref.HamiltonianFingerprint:
        raise ValueError(f"{row.Job} uses a different Hamiltonian")
    energy = np.abs(frame.Energy - row.FCIGroundEnergy)
    if row.Figure == 6:
        np.testing.assert_allclose(energy, frame.EnergyError, atol=2e-11, rtol=2e-9)
        energy = frame.EnergyError
    if row.Figure > 10:
        state = frame.GlobalL2Absolute
        np.testing.assert_allclose(frame.TargetIntermediateNorm, l2.TargetIntermediateNorm,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(state, frame.GlobalL2Relative * frame.TargetIntermediateNorm,
                                   rtol=1e-11, atol=1e-12)
    else:
        state = frame.CI_RMSE_per_excite
    for values in (energy, state):
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid values in {row.Job}")
    return energy.iloc[:row.Window], state.iloc[:row.Window]


def rank_style(row, index, length, full_rank):
    color = RANK_COLORS[index]
    df = row.Mode == "DF"
    interval = max(1, length // 9)
    offset = index * max(1, interval // 7) + (max(1, interval // 2) if df else 0)
    share = round(100 * row.Rank / full_rank, 2)
    return dict(label=f"Rank {row.Rank} ({share:g}%) {row.Mode}", color=color, linewidth=1.9,
                marker="os^D"[index], markevery=(offset % interval, interval), markersize=4.5,
                markeredgecolor=color if df else "white", markerfacecolor="white" if df else color,
                markeredgewidth=1.0 if df else 0.7, linestyle=(0, (5, 2)) if df else "-")


def sampling_style(row):
    if row.Parameterization == "direct":
        return dict(color="#333333", linestyle="-." if row.Figure == 12 else (0, (6, 2)),
                    linewidth=2.25, label=f"Full rank {row.Rank} with 100% sampling", zorder=8)
    color, line, width, marker, zorder = SAMPLING_STYLES[row.TQSampleRatio]
    return dict(label=f"Rank {row.Rank} with {100 * row.TQSampleRatio:g}% sampling",
                color=color, linestyle=line, linewidth=width, marker=marker, zorder=zorder,
                markevery=max(1, row.Window // 9) if marker else None,
                markersize=4.0, markerfacecolor="white", markeredgewidth=1.05)


def render(figure, args):
    runs = pd.read_csv(DATA / "runs.csv").query("Figure == @figure")
    traces = read_traces(figure, runs, args.computed)
    if figure == 5:
        # Both panels end at the last recorded iteration for this molecule.
        endpoints = runs.Job.map(lambda job: traces[job].Iteration.iloc[-1])
        runs["Window"] = endpoints.groupby(runs.Molecule).transform("max")
    l2_plot, sampled = figure > 10, figure in (6, 12)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), sharex="col",
                             gridspec_kw={"hspace": .12, "wspace": .26 if l2_plot else .24})
    for column, (molecule, latex) in enumerate(MOLECULES.items()):
        jobs = runs[runs.Molecule == molecule]
        ref, l2 = load_reference(molecule, args.baselines, args.l2)
        ranks = sorted(jobs.Rank.unique())
        energy, state = axes[:, column]
        for row in jobs.itertuples():
            if args.computed:
                check_computed(row, args.computed / row.Job, ref)
            frame = traces[row.Job]
            values = metrics(row, frame, ref, l2)
            style = (sampling_style(row) if sampled else
                     rank_style(row, ranks.index(row.Rank), len(values[0]), max(ranks)))
            for ax, data in zip((energy, state), values):
                ax.plot(frame.Iteration.iloc[:row.Window], data, **style)
        baseline = (abs(ref.CCSD_Total_Energy - ref.FCIGroundEnergy),
                    l2.GlobalL2Absolute if l2_plot else ref.CI_RMSE_per_excite)
        labels = ("Absolute Energy Error" if figure == 5 else "Absolute Energy Error (Ha)",
                  "State L2 Error" if l2_plot else "Per-Rank RMS Relative CI Error")
        for ax, label, value in zip((energy, state), labels, baseline):
            if figure == 5:
                ax.axhline(value, label="CCSD Error", color="red", linestyle="--")
            else:
                ax.axhline(value, label="CCSD", color="#d62728", linestyle=(0, (5, 2)),
                           linewidth=1.8, zorder=2)
                ax.tick_params(labelsize=10.2)
            ax.set_yscale("log")
            ax.set_ylabel(label, fontsize=12 if figure == 5 else 11.5)
            ax.set_xlim(0, jobs.Window.iloc[0])
            ax.grid(True, which="both", linestyle="--", linewidth=.8 if figure == 5 else .7, alpha=.3)
        state.set_xlabel("Iteration", fontsize=12 if figure == 5 else 11.5)
        floor = r"3\times10^{-2}" if molecule == "H4" else r"10^{-3}"
        if sampled:
            title = latex if l2_plot else rf"{latex} ($\lambda={floor}$)"
            energy.set_title(title, fontsize=13.5 if l2_plot else 12.8, pad=8)
            energy.legend(fontsize=7.7, loc="upper right", framealpha=.92, handlelength=2.8)
        else:
            suffix = "" if l2_plot else rf", $\lambda={floor}$"
            energy.set_title(f"{latex} (Full Rank = {max(ranks)}{suffix})", fontsize=14)
            handles, names = energy.get_legend_handles_labels()
            # Pair HF and DF by rank and leave dash gaps visible on both sides of each marker.
            handles = handles[::2] + handles[1::2]
            names = names[::2] + names[1::2]
            size = 7.8
            energy.legend(handles, names, fontsize=size, handlelength=36 / size,
                          loc="upper right", ncol=2, columnspacing=1)
    if figure == 5:
        fig.subplots_adjust(left=.07, right=.99, bottom=.08, top=.94)
    else:
        fig.subplots_adjust(left=.062, right=.992, bottom=.075, top=.94)
    output = args.output / FILES[figure]
    fig.savefig(output, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Figure {figure}: {len(runs)} trajectories -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=FILES)
    parser.add_argument("--computed", type=Path, help="Output directory from run_evolution.py")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/source")
    parser.add_argument("--baselines", type=Path, default=DATA)
    parser.add_argument("--l2", type=Path, default=DATA / "ccsd_l2.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for number in [args.figure] if args.figure else FILES:
        render(number, args)
