"""Run selected low-rank evolution jobs in a separate output directory."""

import argparse
import csv
import os
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/evolution"
INPUTS = ROOT / "data/inputs"


def job_settings(row, output):
    figure = int(row["Figure"])
    name = row["Molecule"]
    sampled = figure in (6, 12)
    run = output / row["Job"]
    settings = {
        "MOL_NAME": name,
        "OBJECTIVE_MODE": "normed" if figure < 10 else "absolute",
        "MODES": row["Mode"],
        "PARAMETERIZATION": row["Parameterization"],
        "RANKS": row["Rank"],
        "STEPS": row["Steps"],
        "STEP_SIZE": row["StepSize"],
        "ENERGY_TOL": row["EnergyTolerance"],
        "FIT_MAX_ITER": row["FitMaxIter"],
        "CPD_MAX_ITER": row["CPDMaxIter"],
        "FLOOR_EPS": row["FloorEps"],
        "SEED": row["Seed"],
        "INITIALIZATION_SEED": "20260813",
        "INITIALIZATION_RANK": row["InitializationRank"],
        "INITIALIZATION_CACHE_DIR": output / "_initialization",
        "DENSE_HAMILTONIAN": row["DenseHamiltonian"],
        "FCI_PATH": INPUTS / f"{name}_FCI.jld2",
        "RECORD_STATE_ERROR": "true",
        "STATE_ERROR_MAX_EXCITE": "4",
        "ENABLE_SUBSAMPLING": str(sampled).lower(),
        "RESULTS_DIR": run,
        "STATE_DIR": run / "state",
        "RESUME": "true",
        "CHECKPOINT_EVERY": "5",
    }
    if sampled or figure == 11:
        settings.update(
            SAMPLE_RATIOS=row["TQSampleRatio"],
            SAMPLING_STRATEGY="resampled",
            FULL_FIT_REGIME="controlled",
            SAMPLE_SCALING="true",
            SAMPLE_LEARN_RATE="0.1",
            SAMPLE_DECAY_RATE="0.004",
            SAMPLE_DECAY_ITER="10",
            SAMPLE_INNER_ITER="20",
            SAMPLE_MAX_OUTER_ITER=row["SampleMaxOuterIter"],
            SAMPLE_MIN_OUTER_ITER="3",
            SAMPLE_PATIENCE="5",
            SAMPLE_STOPPING_TOL="1e-6",
            WARMUP_FIT="true",
        )
    return {"IMEVO_" + k: str(v) for k, v in settings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--figure", choices=("5", "6", "11", "12"))
    which.add_argument("--job", help="One Job from data/evolution/runs.csv")
    parser.add_argument("--julia", default="julia", help="Julia 1.11 executable")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evolution")
    parser.add_argument("--steps", type=int, help="Short test for a single job in a separate directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with (DATA / "runs.csv").open() as stream:
        runs = [r for r in csv.DictReader(stream)
                if (not args.figure or r["Figure"] == args.figure)
                and (not args.job or r["Job"] == args.job)]
    if not runs:
        parser.error("Unknown job name. See data/evolution/runs.csv")
    if args.steps is not None:
        if not args.job or not 1 <= args.steps <= int(runs[0]["Steps"]):
            parser.error("Use --steps with --job and a step count within the run budget")
        runs[0]["Steps"] = str(args.steps)
        args.output /= f"check-{args.steps}"
    base = {k: v for k, v in os.environ.items() if not k.startswith("IMEVO_")}
    # Keep globally installed Julia packages out of the experiment environment.
    base.update(JULIA_LOAD_PATH="@:@stdlib", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")
    for row in runs:
        driver = "evolve_normalized.jl" if int(row["Figure"]) < 10 else "evolve_l2.jl"
        command = [args.julia, "--startup-file=no", "--project=experiments", "-t", row["JuliaThreads"],
                   str(HERE / driver)]
        settings = job_settings(row, args.output.resolve())
        print(row["Job"], flush=True)
        if args.dry_run:
            print(shlex.join(["env", "JULIA_LOAD_PATH=@:@stdlib",
                              *(f"{k}={v}" for k, v in settings.items()), *command]))
        else:
            subprocess.run(command, cwd=ROOT, env=base | settings, check=True)


if __name__ == "__main__":
    main()
