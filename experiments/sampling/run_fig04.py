#!/usr/bin/env python3
"""Recompute the Fig. 4 sampling-ratio grid with the Fig. 5/6 evolution protocol.

Each job uses HF initialization and full CCSD amplitudes. Positive sampling
ratios use resampling with M/m compensation. The three molecules run for
900/420/600 steps (LiH, H2O, H4), respectively.

* q = 0: cluster analysis after every step (cluster_analysis.jl),
  deterministic, one run per molecule;
* 0 < q <= 1: direct parameterization of
  evolve_normalized.jl, three seeds per ratio
  (q = 1 is deterministic; its seeds check reproducibility).

sampling_jobs.py defines the parameters. Use a single
worker when the shared Hamiltonian and initialization caches are empty.
Completed jobs (a *_final_res.csv exists) are skipped, so the command can be
rerun after an interruption.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_RUN_CHECKOUT = WORKSPACE
DEFAULT_JULIA = "julia"
SEEDS = (20260906, 20260907, 20260908)
STEP_SIZE = 0.05
# Sampling ratios of the current Fig. 4.
GRID = {
    "LiH": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "H2O": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "H4": (0.0, 0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8, 1.0),
}
# Longest jobs first keeps the pool busy until the end.
ORDER = ("H4", "H2O", "LiH")
FITTED_RUNNER = "experiments/evolution/evolve_normalized.jl"
ANALYSIS_RUNNER = "experiments/sampling/cluster_analysis.jl"


def load_base(run_checkout: Path):
    path = run_checkout / "experiments/sampling/sampling_jobs.py"
    spec = importlib.util.spec_from_file_location("ablation_base", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ablation_base"] = module  # needed by dataclasses
    spec.loader.exec_module(module)
    return module


def completed(results_dir: Path) -> bool:
    return any(results_dir.glob("*_final_res.csv"))


def make_job(base, molecule, ratio, seed, results_root, state_root, run_checkout, steps=None):
    config = base.MOLECULES[molecule]
    analysis = ratio == 0.0
    parameterization = "analysis" if analysis else "direct"
    relative = Path(molecule) / parameterization / f"q_{base.format_ratio_tag(ratio)}"
    if not analysis:
        relative /= f"seed_{seed}"
    return base.Job(
        molecule=molecule,
        parameterization=parameterization,
        rank=0 if analysis else config.full_rank,
        ratio=ratio,
        seed=seed,
        steps=steps or config.steps,
        floor_eps=config.floor_eps,
        max_outer_iter=config.max_outer_iter,
        results_dir=results_root / relative,
        state_dir=state_root / relative,
        fci_path=run_checkout / "data/inputs" / f"{molecule}_FCI.jld2",
        initialization_cache_dir=state_root / "_initialization",
        initialization_rank=config.lowrank_rank,
        full_fit_regime=base.FULL_FIT_REGIME,
    )


def analysis_environment(base, job) -> Dict[str, str]:
    """Environment of the matched cluster-analysis runs (q = 0)."""
    environment = base.job_environment(job)
    for key in [key for key in environment if key.startswith("IMEVO_")]:
        del environment[key]
    environment.update({
        "IMEVO_MOL_NAME": job.molecule,
        "IMEVO_MODE": "HF",
        "IMEVO_RESULTS_DIR": str(job.results_dir),
        "IMEVO_STATE_DIR": str(job.state_dir),
        "IMEVO_FCI_PATH": str(job.fci_path),
        "IMEVO_STEPS": str(job.steps),
        "IMEVO_STEP_SIZE": f"{STEP_SIZE:.17g}",
        "IMEVO_ENERGY_TOL": "0",
        "IMEVO_CHECKPOINT_EVERY": "5",
        "IMEVO_LOG_EVERY": "10",
        "IMEVO_RESUME": "true",
        "IMEVO_INITIALIZATION_SEED": str(base.INITIALIZATION_SEED),
        "IMEVO_INITIALIZATION_RANK": str(job.initialization_rank),
        "IMEVO_INITIALIZATION_CACHE_DIR": str(job.initialization_cache_dir),
        # Recorded only (ComparisonFloorEps); cluster analysis does not fit.
        "IMEVO_FLOOR_EPS": f"{job.floor_eps:.17g}",
    })
    return environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-checkout", type=Path, default=DEFAULT_RUN_CHECKOUT)
    parser.add_argument("--results-root", type=Path,
                        default=WORKSPACE / "results/sampling/fig04")
    parser.add_argument("--state-root", type=Path,
                        default=WORKSPACE / "build/sampling/fig04")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--julia", default=str(DEFAULT_JULIA), help="Julia executable")
    parser.add_argument("--molecules", nargs="+", default=list(ORDER), choices=ORDER)
    parser.add_argument("--job", action="append", default=[],
                        help="explicit MOL:Q:SEED (repeatable) instead of the grid")
    parser.add_argument("--steps", action="append", default=[], metavar="MOL=N",
                        help="override the number of steps of a molecule (convergence "
                             "checks; use separate --results-root/--state-root)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_checkout = args.run_checkout.resolve()
    base = load_base(run_checkout)
    results_root = args.results_root.resolve()
    state_root = args.state_root.resolve()

    if args.job:
        specs = [(m, float(q), int(s)) for m, q, s in (j.split(":") for j in args.job)]
    else:
        specs = [(m, q, s) for m in ORDER if m in args.molecules for q in GRID[m]
                 for s in (SEEDS[:1] if q == 0.0 else SEEDS)]
    steps = {m: int(n) for m, n in (item.split("=") for item in args.steps)}
    jobs = [make_job(base, m, q, s, results_root, state_root, run_checkout, steps.get(m))
            for m, q, s in specs]
    pending = [job for job in jobs if not completed(job.results_dir)]
    print(f"{len(jobs)} job(s) requested, {len(pending)} pending, "
          f"{args.workers} worker(s); results -> {results_root}", flush=True)
    for job in pending:
        print("  ", job.job_id, flush=True)
    if args.dry_run or not pending:
        return 0

    results_root.mkdir(parents=True, exist_ok=True)
    manifest_path = results_root / "driver_manifest.csv"
    manifest_rows: Dict[str, Dict[str, object]] = base.load_manifest(manifest_path)
    lock = threading.Lock()

    def run(job, index):
        job.results_dir.mkdir(parents=True, exist_ok=True)
        job.state_dir.mkdir(parents=True, exist_ok=True)
        analysis = job.parameterization == "analysis"
        environment = analysis_environment(base, job) if analysis else base.job_environment(job)
        if not analysis:
            environment["IMEVO_OBJECTIVE_MODE"] = "normed"
        runner = run_checkout / (ANALYSIS_RUNNER if analysis else FITTED_RUNNER)
        command = [args.julia, "--startup-file=no", "--project=experiments", "-t1", str(runner)]
        row = base.initial_manifest_row(
            job, {"IMEVO_FULL_FIT_REGIME": "n/a" if analysis else job.full_fit_regime,
                  **environment}, command)
        row["config_json"] = json.dumps(base.public_config(job, environment),
                                        sort_keys=True, separators=(",", ":"))
        row.update(status="running", started_at_utc=base.utc_now())
        with lock:
            manifest_rows[job.job_id] = row
            base.write_manifest(manifest_path, manifest_rows)
        print(f"[{index}/{len(pending)}] START {job.job_id}", flush=True)
        start = time.monotonic()
        with job.log_path.open("a", encoding="utf-8") as log:
            log.write("\n" + "=" * 78 + "\n")
            log.write(f"Driver start: {row['started_at_utc']}\n")
            log.write(f"Command: {shlex.join(command)} (cwd={run_checkout})\n")
            log.write(f"Configuration: {row['config_json']}\n")
            log.flush()
            exit_code = subprocess.call(command, cwd=run_checkout, env=environment,
                                        stdout=log, stderr=subprocess.STDOUT)
        duration = time.monotonic() - start
        status = "completed" if exit_code == 0 and completed(job.results_dir) else "failed"
        row.update(status=status, exit_code=exit_code, finished_at_utc=base.utc_now(),
                   duration_seconds=f"{duration:.6f}")
        with lock:
            manifest_rows[job.job_id] = row
            base.write_manifest(manifest_path, manifest_rows)
        print(f"[{index}/{len(pending)}] {status.upper()} {job.job_id} "
              f"exit={exit_code} elapsed={duration:.1f} s", flush=True)
        return status

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, job, i + 1) for i, job in enumerate(pending)]
        for future in as_completed(futures):
            failures += future.result() != "completed"
    print(f"done: {len(pending) - failures} completed, {failures} failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
