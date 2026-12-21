#!/usr/bin/env python3
"""Run the low-rank/subsampling four-corner ablation serially.

Every Julia invocation contains exactly one job and uses one Julia/BLAS
thread.  This is deliberate: FitTime and wall-clock comparisons are much
easier to interpret when jobs do not compete for CPU or memory bandwidth.

The four corners for each molecule are

    direct + full T/Q,       low-rank + full T/Q,
    direct + sampled T/Q,    low-rank + sampled T/Q.

Every corner is repeated for every requested seed.  Although controlled
full-T/Q trajectories should be deterministic across seeds, keeping one
independent run per seed makes the four-corner design balanced and permits an
explicit reproducibility check.  ``--single-full-reference`` is available only
as a shorter debugging plan.  ``--include-legacy-reference`` additionally
runs the historical q=1 one-shot fits in a separate, non-factorial directory.

``--parameterizations`` can restrict a run to ``direct`` or ``lowrank`` while
screening sampling ratios.  Publication four-corner runs and their plotting
still require both parameterizations; the default therefore remains both.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Mapping, MutableMapping, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RUNNER = REPO_ROOT / "experiments/evolution/evolve_normalized.jl"


@dataclass(frozen=True)
class MoleculeConfig:
    lowrank_rank: int
    full_rank: int
    selected_ratio: float
    floor_eps: float
    steps: int
    max_outer_iter: int


MOLECULES: Mapping[str, MoleculeConfig] = {
    "LiH": MoleculeConfig(
        lowrank_rank=8,
        full_rank=32,
        selected_ratio=0.8,
        floor_eps=1.0e-3,
        steps=900,
        max_outer_iter=15,
    ),
    "H2O": MoleculeConfig(
        lowrank_rank=14,
        full_rank=40,
        selected_ratio=0.2,
        floor_eps=1.0e-3,
        steps=420,
        max_outer_iter=15,
    ),
    "H4": MoleculeConfig(
        lowrank_rank=12,
        full_rank=48,
        selected_ratio=0.8,
        floor_eps=3.0e-2,
        steps=600,
        max_outer_iter=30,
    ),
}

DEFAULT_SEEDS = (20260906, 20260907, 20260908)
INITIALIZATION_SEED = 20260813
FULL_FIT_REGIME = "controlled"
PARAMETERIZATIONS = ("direct", "lowrank")
MANIFEST_FIELDS = (
    "job_id",
    "molecule",
    "parameterization",
    "rank",
    "tq_sample_ratio",
    "seed",
    "initialization_seed",
    "steps",
    "floor_eps",
    "full_fit_regime",
    "results_dir",
    "state_dir",
    "fci_path",
    "log_path",
    "trace_glob",
    "config_json",
    "command",
    "status",
    "exit_code",
    "started_at_utc",
    "finished_at_utc",
    "duration_seconds",
)


@dataclass(frozen=True)
class Job:
    molecule: str
    parameterization: str
    rank: int
    ratio: float
    seed: int
    steps: int
    floor_eps: float
    max_outer_iter: int
    results_dir: Path
    state_dir: Path
    fci_path: Path
    initialization_cache_dir: Path
    initialization_rank: int
    full_fit_regime: str

    @property
    def ratio_tag(self) -> str:
        return format_ratio_tag(self.ratio)

    @property
    def job_id(self) -> str:
        regime = (
            "" if self.full_fit_regime == "controlled"
            else f"__regime_{self.full_fit_regime}"
        )
        return (
            f"{self.molecule}__{self.parameterization}__"
            f"rank_{self.rank}__q_{self.ratio_tag}__seed_{self.seed}{regime}"
        )

    @property
    def log_path(self) -> Path:
        return self.results_dir / "julia.log"

    @property
    def trace_glob(self) -> str:
        return str(self.results_dir / "*_trace.csv")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def format_ratio_tag(value: float) -> str:
    text = f"{value:.6g}"
    return text.replace(".", "p").replace("-", "m").replace("+", "")


def resolve_from_repo(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def parse_step_overrides(values: Sequence[str]) -> Dict[str, int]:
    overrides: Dict[str, int] = {}
    for value in values:
        try:
            molecule, raw_steps = value.split("=", 1)
            steps = int(raw_steps)
        except (ValueError, TypeError) as exc:
            raise argparse.ArgumentTypeError(
                f"invalid --steps-override {value!r}; expected MOL=N"
            ) from exc
        if molecule not in MOLECULES:
            raise argparse.ArgumentTypeError(
                f"unknown molecule {molecule!r} in --steps-override"
            )
        if steps < 1:
            raise argparse.ArgumentTypeError("step counts must be positive")
        overrides[molecule] = steps
    return overrides


def parse_ratio_overrides(values: Sequence[str]) -> Dict[str, float]:
    overrides: Dict[str, float] = {}
    for value in values:
        try:
            molecule, raw_ratio = value.split("=", 1)
            ratio = float(raw_ratio)
        except (ValueError, TypeError) as exc:
            raise argparse.ArgumentTypeError(
                f"invalid --ratio-override {value!r}; expected MOL=Q"
            ) from exc
        if molecule not in MOLECULES:
            raise argparse.ArgumentTypeError(
                f"unknown molecule {molecule!r} in --ratio-override"
            )
        if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
            raise argparse.ArgumentTypeError(
                "sampling-ratio overrides must satisfy 0 < Q < 1"
            )
        overrides[molecule] = ratio
    return overrides


def parse_rank_overrides(values: Sequence[str]) -> Dict[str, int]:
    """Parse molecule-specific low-rank values for sensitivity runs."""
    overrides: Dict[str, int] = {}
    for value in values:
        try:
            molecule, raw_rank = value.split("=", 1)
            rank = int(raw_rank)
        except (ValueError, TypeError) as exc:
            raise argparse.ArgumentTypeError(
                f"invalid --rank-override {value!r}; expected MOL=R"
            ) from exc
        if molecule not in MOLECULES:
            raise argparse.ArgumentTypeError(
                f"unknown molecule {molecule!r} in --rank-override"
            )
        full_rank = MOLECULES[molecule].full_rank
        if not 1 <= rank <= full_rank:
            raise argparse.ArgumentTypeError(
                f"rank for {molecule} must lie in 1:{full_rank}"
            )
        overrides[molecule] = rank
    return overrides


def build_jobs(
    molecules: Sequence[str],
    seeds: Sequence[int],
    results_root: Path,
    state_root: Path,
    quick_steps: Optional[int],
    step_overrides: Mapping[str, int],
    ratio_overrides: Mapping[str, float],
    rank_overrides: Mapping[str, int],
    parameterizations: Sequence[str] = PARAMETERIZATIONS,
    single_full_reference: bool = False,
    include_legacy_reference: bool = False,
    sampled_only: bool = False,
) -> List[Job]:
    if not parameterizations:
        raise ValueError("at least one parameterization is required")
    unknown_parameterizations = set(parameterizations) - set(PARAMETERIZATIONS)
    if unknown_parameterizations:
        raise ValueError(
            "unknown parameterization(s): "
            + ", ".join(sorted(unknown_parameterizations))
        )
    if len(set(parameterizations)) != len(parameterizations):
        raise ValueError("parameterizations must not contain duplicates")

    jobs: List[Job] = []
    first_seed = seeds[0]

    for molecule in molecules:
        config = MOLECULES[molecule]
        lowrank_rank = rank_overrides.get(molecule, config.lowrank_rank)
        selected_ratio = ratio_overrides.get(molecule, config.selected_ratio)
        steps = step_overrides.get(
            molecule,
            quick_steps if quick_steps is not None else config.steps,
        )
        fci_path = REPO_ROOT / "data/inputs" / f"{molecule}_FCI.jld2"

        specifications = []
        # A formal factorial design contains all four corners for every seed.
        # The opt-in debugging shortcut retains only one copy of each q=1
        # corner while preserving paired sampled seeds.
        for seed in seeds:
            if not sampled_only and (
                not single_full_reference or seed == first_seed
            ):
                for parameterization in parameterizations:
                    rank = (
                        config.full_rank
                        if parameterization == "direct"
                        else lowrank_rank
                    )
                    specifications.append(
                        (parameterization, rank, 1.0, seed, FULL_FIT_REGIME)
                    )
            for parameterization in parameterizations:
                rank = (
                    config.full_rank
                    if parameterization == "direct"
                    else lowrank_rank
                )
                specifications.append(
                    (
                        parameterization,
                        rank,
                        selected_ratio,
                        seed,
                        FULL_FIT_REGIME,
                    )
                )

        if include_legacy_reference:
            for parameterization in parameterizations:
                rank = (
                    config.full_rank
                    if parameterization == "direct"
                    else lowrank_rank
                )
                specifications.append(
                    (parameterization, rank, 1.0, first_seed, "legacy_one_shot")
                )

        for parameterization, rank, ratio, seed, full_fit_regime in specifications:
            relative_dir = Path(molecule)
            if full_fit_regime == "legacy_one_shot":
                relative_dir /= "legacy_reference"
            if parameterization == "lowrank" and molecule in rank_overrides:
                relative_dir /= f"rank_{rank}"
            relative_dir = (
                relative_dir
                / parameterization
                / f"q_{format_ratio_tag(ratio)}"
                / f"seed_{seed}"
            )
            jobs.append(
                Job(
                    molecule=molecule,
                    parameterization=parameterization,
                    rank=rank,
                    ratio=ratio,
                    seed=seed,
                    steps=steps,
                    floor_eps=config.floor_eps,
                    max_outer_iter=config.max_outer_iter,
                    results_dir=results_root / relative_dir,
                    state_dir=state_root / relative_dir,
                    fci_path=fci_path,
                    initialization_cache_dir=state_root / "_shared_initialization",
                    initialization_rank=config.lowrank_rank,
                    full_fit_regime=full_fit_regime,
                )
            )
    return jobs


def job_environment(job: Job) -> Dict[str, str]:
    values = {
        "IMEVO_MOL_NAME": job.molecule,
        "IMEVO_PARAMETERIZATION": job.parameterization,
        "IMEVO_RANKS": str(job.rank),
        "IMEVO_MODES": "HF",
        "IMEVO_ENABLE_SUBSAMPLING": "true",
        "IMEVO_SAMPLE_RATIOS": f"{job.ratio:.17g}",
        "IMEVO_SAMPLING_STRATEGY": "resampled",
        "IMEVO_RESULTS_DIR": str(job.results_dir),
        "IMEVO_STATE_DIR": str(job.state_dir),
        "IMEVO_FCI_PATH": str(job.fci_path),
        "IMEVO_STEPS": str(job.steps),
        "IMEVO_FLOOR_EPS": f"{job.floor_eps:.17g}",
        # Kept explicit for provenance.  In the controlled regime q=1 uses
        # the same restart/monitoring budget as q<1; it does not use this
        # legacy one-shot cap as its active budget.
        "IMEVO_FIT_MAX_ITER": "5000",
        "IMEVO_ENERGY_TOL": "0",
        "IMEVO_CHECKPOINT_EVERY": "5",
        "IMEVO_LOG_EVERY": "10",
        "IMEVO_RESUME": "true",
        "IMEVO_DENSE_HAMILTONIAN": "false",
        "IMEVO_RECORD_STATE_ERROR": "true",
        "IMEVO_SEED": str(job.seed),
        "IMEVO_INITIALIZATION_SEED": str(INITIALIZATION_SEED),
        "IMEVO_INITIALIZATION_CACHE_DIR": str(job.initialization_cache_dir),
        "IMEVO_INITIALIZATION_RANK": str(job.initialization_rank),
        "IMEVO_FULL_FIT_REGIME": job.full_fit_regime,
        "IMEVO_SAMPLE_SCALING": "true",
        "IMEVO_SAMPLE_INNER_ITER": "20",
        "IMEVO_SAMPLE_MAX_OUTER_ITER": str(job.max_outer_iter),
        "IMEVO_SAMPLE_MIN_OUTER_ITER": "3",
        "IMEVO_SAMPLE_PATIENCE": "5",
        "IMEVO_SAMPLE_STOPPING_TOL": "1e-6",
        "IMEVO_WARMUP_FIT": "true",
        # Keep Julia and common BLAS/OpenMP backends single threaded.  The
        # command also supplies -t1, making this explicit on both sides.
        "JULIA_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
    }
    environment = {k: v for k, v in os.environ.items() if not k.startswith("IMEVO_")}
    environment.update(values)
    return environment


def public_config(job: Job, environment: Mapping[str, str]) -> Dict[str, str]:
    return {
        key: value
        for key, value in environment.items()
        if key.startswith("IMEVO_") or key.endswith("_NUM_THREADS")
    }


def load_manifest(path: Path) -> MutableMapping[str, Dict[str, str]]:
    rows: MutableMapping[str, Dict[str, str]] = {}
    if not path.is_file():
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            job_id = row.get("job_id", "")
            if job_id:
                rows[job_id] = {field: row.get(field, "") for field in MANIFEST_FIELDS}
    return rows


def write_manifest(path: Path, rows: Mapping[str, Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for job_id in sorted(rows):
            row = rows[job_id]
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})
    os.replace(temporary, path)


def initial_manifest_row(
    job: Job,
    environment: Mapping[str, str],
    command: Sequence[str],
) -> Dict[str, object]:
    return {
        "job_id": job.job_id,
        "molecule": job.molecule,
        "parameterization": job.parameterization,
        "rank": job.rank,
        "tq_sample_ratio": f"{job.ratio:.17g}",
        "seed": job.seed,
        "initialization_seed": INITIALIZATION_SEED,
        "steps": job.steps,
        "floor_eps": f"{job.floor_eps:.17g}",
        "full_fit_regime": environment["IMEVO_FULL_FIT_REGIME"],
        "results_dir": str(job.results_dir),
        "state_dir": str(job.state_dir),
        "fci_path": str(job.fci_path),
        "log_path": str(job.log_path),
        "trace_glob": job.trace_glob,
        "config_json": json.dumps(
            public_config(job, environment), sort_keys=True, separators=(",", ":")
        ),
        "command": shlex.join(command),
        "status": "planned",
        "exit_code": "",
        "started_at_utc": "",
        "finished_at_utc": "",
        "duration_seconds": "",
    }


def stop_process(process: subprocess.Popen[bytes]) -> int:
    """Give an interrupted Julia process a chance to checkpoint and exit."""
    if process.poll() is not None:
        return int(process.returncode)
    try:
        process.send_signal(signal.SIGINT)
        return int(process.wait(timeout=15))
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            return int(process.wait(timeout=10))
        except subprocess.TimeoutExpired:
            process.kill()
            return int(process.wait())
    except ProcessLookupError:
        return int(process.poll() or 130)


def run_job(
    job: Job,
    command: Sequence[str],
    environment: Mapping[str, str],
    manifest_path: Path,
    manifest_rows: MutableMapping[str, Dict[str, object]],
    index: int,
    total: int,
) -> int:
    job.results_dir.mkdir(parents=True, exist_ok=True)
    job.state_dir.mkdir(parents=True, exist_ok=True)
    job.fci_path.parent.mkdir(parents=True, exist_ok=True)

    row = initial_manifest_row(job, environment, command)
    row["status"] = "running"
    row["started_at_utc"] = utc_now()
    manifest_rows[job.job_id] = row
    write_manifest(manifest_path, manifest_rows)

    print(
        f"[{index}/{total}] START {job.job_id} "
        f"(steps={job.steps}, log={job.log_path})",
        flush=True,
    )
    start = time.monotonic()
    with job.log_path.open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 78 + "\n")
        log.write(f"Driver start: {row['started_at_utc']}\n")
        log.write(f"Command: {shlex.join(command)}\n")
        log.write(f"Configuration: {row['config_json']}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=dict(environment),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            exit_code = int(process.wait())
            status = "completed" if exit_code == 0 else "failed"
        except KeyboardInterrupt:
            exit_code = stop_process(process)
            duration = time.monotonic() - start
            row.update(
                status="interrupted",
                exit_code=exit_code,
                finished_at_utc=utc_now(),
                duration_seconds=f"{duration:.6f}",
            )
            manifest_rows[job.job_id] = row
            write_manifest(manifest_path, manifest_rows)
            log.write(f"Driver interrupted after {duration:.3f} s\n")
            log.flush()
            print(
                f"[{index}/{total}] INTERRUPTED {job.job_id} "
                f"after {duration:.1f} s",
                flush=True,
            )
            raise

    duration = time.monotonic() - start
    row.update(
        status=status,
        exit_code=exit_code,
        finished_at_utc=utc_now(),
        duration_seconds=f"{duration:.6f}",
    )
    manifest_rows[job.job_id] = row
    write_manifest(manifest_path, manifest_rows)
    print(
        f"[{index}/{total}] {status.upper()} {job.job_id} "
        f"exit={exit_code} elapsed={duration:.1f} s",
        flush=True,
    )
    return exit_code


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the direct/low-rank x full/sampled-TQ imaginary-time "
            "ablation as strictly serial Julia jobs."
        )
    )
    parser.add_argument(
        "--molecules",
        nargs="+",
        choices=tuple(MOLECULES),
        default=list(MOLECULES),
        help="molecules to run (default: LiH H2O H4)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help=(
            "replicate seeds; with the default parameterizations, every seed "
            "runs all four corners "
            "(default: 20260906 20260907 20260908)"
        ),
    )
    parser.add_argument(
        "--parameterizations",
        nargs="+",
        choices=PARAMETERIZATIONS,
        default=list(PARAMETERIZATIONS),
        help=(
            "parameterizations to run (default: direct lowrank). Restricting "
            "this is intended only for sampling-ratio screening; formal "
            "four-corner figures require both"
        ),
    )
    parser.add_argument(
        "--single-full-reference",
        action="store_true",
        help=(
            "debugging shortcut: run q=1 only for the first seed; formal "
            "four-corner figures reject this unbalanced seed design"
        ),
    )
    parser.add_argument(
        "--include-legacy-reference",
        action="store_true",
        help=(
            "also run one q=1 legacy_one_shot reference per parameterization "
            "and molecule; these runs are stored separately and are rejected "
            "by the controlled four-corner plot"
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/sampling/fig04/ablation"),
    )
    parser.add_argument(
        "--state-root",
        type=Path,
        default=Path("build/sampling/fig04/ablation"),
    )
    parser.add_argument(
        "--steps-override",
        action="append",
        default=[],
        metavar="MOL=N",
        help="override one molecule's step count; may be repeated",
    )
    parser.add_argument(
        "--ratio-override",
        action="append",
        default=[],
        metavar="MOL=Q",
        help=(
            "override one molecule's sampled-T/Q ratio (0 < Q < 1); "
            "may be repeated"
        ),
    )
    parser.add_argument(
        "--rank-override",
        action="append",
        default=[],
        metavar="MOL=R",
        help=(
            "override one molecule's low-rank CP rank; may be repeated. "
            "The rank is also included in the output directory."
        ),
    )
    parser.add_argument(
        "--sampled-only",
        action="store_true",
        help="run only the selected q<1 jobs, omitting the q=1 reference",
    )
    parser.add_argument(
        "--quick-steps",
        type=int,
        help="use this positive step count for every selected molecule",
    )
    parser.add_argument(
        "--julia",
        default="julia",
        help="Julia executable (or a shlex-compatible launcher string)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print all jobs and effective configurations without executing Julia",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.quick_steps is not None and args.quick_steps < 1:
        parser.error("--quick-steps must be positive")
    if not args.seeds:
        parser.error("at least one seed is required")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if len(set(args.molecules)) != len(args.molecules):
        parser.error("--molecules must not contain duplicates")
    if len(set(args.parameterizations)) != len(args.parameterizations):
        parser.error("--parameterizations must not contain duplicates")
    try:
        step_overrides = parse_step_overrides(args.steps_override)
        ratio_overrides = parse_ratio_overrides(args.ratio_override)
        rank_overrides = parse_rank_overrides(args.rank_override)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    results_root = resolve_from_repo(args.results_root)
    state_root = resolve_from_repo(args.state_root)
    jobs = build_jobs(
        molecules=args.molecules,
        seeds=args.seeds,
        results_root=results_root,
        state_root=state_root,
        quick_steps=args.quick_steps,
        step_overrides=step_overrides,
        ratio_overrides=ratio_overrides,
        rank_overrides=rank_overrides,
        parameterizations=args.parameterizations,
        single_full_reference=args.single_full_reference,
        include_legacy_reference=args.include_legacy_reference,
        sampled_only=args.sampled_only,
    )
    julia_command = shlex.split(args.julia)
    if not julia_command:
        parser.error("--julia must not be empty")
    command = julia_command + ["--project=experiments", "-t1", str(RUNNER)]
    manifest_path = results_root / "driver_manifest.csv"

    if args.dry_run:
        print(f"Serial execution plan: {len(jobs)} jobs")
        print(f"Manifest: {manifest_path}")
        print(f"Command: {shlex.join(command)}")
        for index, job in enumerate(jobs, start=1):
            environment = job_environment(job)
            print(
                f"[{index}/{len(jobs)}] {job.job_id} steps={job.steps} "
                f"floor={job.floor_eps:g} results={job.results_dir}"
            )
            print(
                "  env "
                + " ".join(
                    f"{key}={shlex.quote(value)}"
                    for key, value in sorted(public_config(job, environment).items())
                )
            )
        return 0

    if not RUNNER.is_file():
        parser.error(f"Julia runner not found: {RUNNER}")

    manifest_rows: MutableMapping[str, Dict[str, object]] = dict(
        load_manifest(manifest_path)
    )
    failures = 0
    try:
        for index, job in enumerate(jobs, start=1):
            environment = job_environment(job)
            exit_code = run_job(
                job,
                command,
                environment,
                manifest_path,
                manifest_rows,
                index,
                len(jobs),
            )
            failures += exit_code != 0
    except KeyboardInterrupt:
        print(
            f"Stopped. Progress is recorded in {manifest_path}; rerun the same "
            "command to resume from the Julia checkpoints.",
            file=sys.stderr,
        )
        return 130

    if failures:
        print(
            f"Finished with {failures} failed job(s). See {manifest_path} and "
            "the per-job julia.log files.",
            file=sys.stderr,
        )
        return 1
    print(f"All {len(jobs)} serial jobs completed. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
