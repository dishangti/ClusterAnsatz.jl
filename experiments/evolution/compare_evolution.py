"""Compare a completed evolution job to the bundled trajectory at equal iterations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import plot_evolution as plot


def compare(directory, steps):
    manifest = pd.read_csv(plot.DATA / "runs.csv", float_precision="round_trip")
    selected = manifest[manifest.Job == directory.name]
    if len(selected) != 1:
        raise ValueError(f"Expected a directory named after one Job in runs.csv: {directory}")
    row, = selected.itertuples()
    if steps is not None and not 1 <= steps <= row.Steps:
        raise ValueError(f"Expected a step count from 1 to {row.Steps}")
    figure = row.Figure
    ref, l2 = plot.load_reference(row.Molecule, plot.DATA, plot.DATA / "ccsd_l2.csv")
    plot.check_computed(row._replace(Steps=steps or row.Steps), directory, ref)
    archive = pd.read_csv(plot.DATA / f"fig{figure:02d}.csv.gz", float_precision="round_trip")
    saved = archive[archive.Job == row.Job].reset_index(drop=True)
    path, = directory.glob("*_trace.csv")
    rerun = pd.read_csv(path, float_precision="round_trip")
    budget = steps or row.Steps
    if len(saved) != row.Rows or not 1 <= len(rerun) <= budget:
        raise ValueError(f"Unexpected trajectory lengths for {row.Job}")
    if len(rerun) < budget and (figure != 5 or not 0 <= rerun.EnergyStep.iloc[-1] < row.EnergyTolerance):
        raise ValueError(f"Incomplete calculation for {row.Job}")
    for frame in (saved, rerun):
        np.testing.assert_array_equal(frame.Iteration, np.arange(1, len(frame) + 1))
        plot.metrics(row, frame, ref, l2)

    # Include every common iteration, even beyond the paper's plotting window.
    n = min(len(saved), len(rerun))
    state = "CI_RMSE_per_excite" if figure < 10 else "GlobalL2Absolute"
    print(f"{row.Job}   archive {len(saved)}   rerun {len(rerun)}   paired {n}")
    for key in ["Energy", state]:
        left, right = (frame[key].to_numpy()[:n] for frame in (saved, rerun))
        delta = np.abs(right - left)
        print(f"{key}   step {n}   archive {left[-1]:.16g}   rerun {right[-1]:.16g}"
              f"   |difference| {delta[-1]:.8g}   max {delta.max():.8g} at step {delta.argmax()+1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Job directory containing the config and trace")
    parser.add_argument("--steps", type=int, help="Only for jobs launched with --steps N")
    args = parser.parse_args()
    compare(args.directory, args.steps)
