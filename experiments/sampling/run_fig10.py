#!/usr/bin/env python3
"""Recompute Figure 10 using the converged unweighted L2 sampling grid.

The saved configuration records each molecule's full-rank environment.
Run the endpoint ratios once per molecule and the intermediate ratios for
three seeds. Single-threaded jobs resume from their own checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
RUN_CHECKOUT = WORKSPACE
CONFIG = WORKSPACE / "data/sampling/fig10_config.json"
DRIVER = RUN_CHECKOUT / "experiments/evolution/evolve_l2.jl"
INPUTS = RUN_CHECKOUT / "data/inputs"
FULL_RANK = {"LiH": 32, "H2O": 40, "H4": 48}
SEEDS = (20260906, 20260907, 20260908)
GRID = {
    "H4": (0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8),
    "H2O": (0.2, 0.4, 0.6, 0.8),
    "LiH": (0.2, 0.4, 0.6, 0.8),
}
MANIFEST_FIELDS = ("job_id", "molecule", "tq_sample_ratio", "seed", "results_dir", "state_dir",
                   "config_json", "command", "status", "exit_code", "started_at_utc",
                   "finished_at_utc", "duration_seconds")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tag(value: float) -> str:
    return f"{value:.6g}".replace(".", "p")


def completed(results_dir: Path) -> bool:
    return any(results_dir.glob("*_final_res.csv"))


def write_manifest(path: Path, rows) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow({field: rows[key].get(field, "") for field in MANIFEST_FIELDS})
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path,
                        default=WORKSPACE / "results/sampling/fig10")
    parser.add_argument("--state-root", type=Path,
                        default=WORKSPACE / "build/sampling/fig10")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--julia", default="julia", help="Julia executable")
    parser.add_argument("--job", action="append", default=[],
                        help="explicit MOL:Q:SEED (repeatable) instead of the grid")
    parser.add_argument("--steps", action="append", default=[], metavar="MOL=N",
                        help="override IMEVO_STEPS of a molecule (use a separate --results-root)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    definitions = json.loads(CONFIG.read_text())
    if args.job:
        specs = [(m, float(q), int(s)) for m, q, s in (j.split(":") for j in args.job)]
    else:
        specs = [(m, q, s) for m in GRID for q in (0.0, *GRID[m], 1.0)
                 for s in (SEEDS[:1] if q in (0, 1) else SEEDS)]
    steps = {m: int(n) for m, n in (item.split("=") for item in args.steps)}
    jobs = []
    for molecule, ratio, seed in specs:
        environment = {**definitions["common"], **definitions[molecule]}
        assert environment["IMEVO_OBJECTIVE_MODE"] == "absolute"
        assert environment["IMEVO_PARAMETERIZATION"] == "direct"
        relative = Path(molecule) / "direct" / f"q_{tag(ratio)}" / f"seed_{seed}"
        environment.update({
            "IMEVO_FCI_PATH": str(INPUTS / f"{molecule}_FCI.jld2"),
            "IMEVO_INITIALIZATION_CACHE_DIR": str(args.state_root.resolve() / "_initialization"),
            "IMEVO_SAMPLE_RATIOS": f"{ratio:.17g}",
            "IMEVO_SEED": str(seed),
            "IMEVO_RESULTS_DIR": str(args.results_root.resolve() / relative),
            "IMEVO_STATE_DIR": str(args.state_root.resolve() / relative),
            "IMEVO_RESUME": "true",
        })
        if molecule in steps:
            environment["IMEVO_STEPS"] = str(steps[molecule])
        job_id = f"{molecule}__direct__rank_{FULL_RANK[molecule]}__q_{tag(ratio)}__seed_{seed}"
        jobs.append((job_id, molecule, ratio, seed, environment))
    pending = [job for job in jobs if not completed(Path(job[4]["IMEVO_RESULTS_DIR"]))]
    print(f"{len(jobs)} job(s) requested, {len(pending)} pending, {args.workers} worker(s)", flush=True)
    for job in pending:
        print("  ", job[0], flush=True)
    if args.dry_run or not pending:
        return 0

    command = [args.julia, "--startup-file=no", "--project=experiments", "-t1", str(DRIVER)]
    args.results_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results_root / "driver_manifest.csv"
    rows, lock = {}, threading.Lock()
    if manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            rows = {row["job_id"]: row for row in csv.DictReader(handle)}

    def run(job, index):
        job_id, molecule, ratio, seed, environment = job
        results_dir = Path(environment["IMEVO_RESULTS_DIR"])
        results_dir.mkdir(parents=True, exist_ok=True)
        Path(environment["IMEVO_STATE_DIR"]).mkdir(parents=True, exist_ok=True)
        config = {k: v for k, v in environment.items()
                  if k.startswith("IMEVO_") or k.endswith("_NUM_THREADS")}
        row = dict(job_id=job_id, molecule=molecule, tq_sample_ratio=f"{ratio:.17g}", seed=seed,
                   results_dir=str(results_dir), state_dir=environment["IMEVO_STATE_DIR"],
                   config_json=json.dumps(config, sort_keys=True, separators=(",", ":")),
                   command=shlex.join(command), status="running", started_at_utc=utc_now())
        with lock:
            rows[job_id] = row
            write_manifest(manifest_path, rows)
        print(f"[{index}/{len(pending)}] START {job_id}", flush=True)
        start = time.monotonic()
        with (results_dir / "julia.log").open("a", encoding="utf-8") as log:
            log.write("\n" + "=" * 78 + "\n")
            log.write(f"Driver start: {row['started_at_utc']}\n")
            log.write(f"Command: {shlex.join(command)} (cwd={RUN_CHECKOUT})\n")
            log.write(f"Configuration: {row['config_json']}\n")
            log.flush()
            full_environment = {k: v for k, v in os.environ.items() if not k.startswith("IMEVO_")}
            full_environment.update(environment)
            exit_code = subprocess.call(command, cwd=RUN_CHECKOUT, env=full_environment,
                                        stdout=log, stderr=subprocess.STDOUT)
        duration = time.monotonic() - start
        status = "completed" if exit_code == 0 and completed(results_dir) else "failed"
        row.update(status=status, exit_code=exit_code, finished_at_utc=utc_now(),
                   duration_seconds=f"{duration:.6f}")
        with lock:
            rows[job_id] = row
            write_manifest(manifest_path, rows)
        print(f"[{index}/{len(pending)}] {status.upper()} {job_id} exit={exit_code} "
              f"elapsed={duration:.1f} s", flush=True)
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
