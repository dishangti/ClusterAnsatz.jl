"""Redraw all twelve paper figures from the archived numerical results."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "figures"
EXPERIMENTS = ROOT / "experiments"
SOURCE = PLOTS / "source"


def required_data():
    """Yield the input paths relative to data/ for the twelve figures."""
    for molecule in ("H4", "LiH", "H2O"):
        yield f"inputs/{molecule}_CCSD.h5"
        yield f"inputs/{molecule}_DF.h5"
        yield f"inputs/{molecule}_FCI.jld2"
        yield f"mp2/fig02_svd_{molecule}.csv"
        yield f"mp2/fig07_cpd_{molecule}.csv"
        yield f"sampling/fig10_ccsd_{molecule}.csv"
        yield f"sampling/fig10_ccsd_{molecule}.h5"
        yield f"evolution/ccsd_{molecule}.csv"
    yield "inputs/H4_6-31g_angle_3_DF.h5"
    yield "inputs/H4_excited_states.jld2"
    for figure in ("01", "08"):
        for q in ("0.0", "0.002", "0.02", "0.2", "0.4", "0.6", "0.8", "1.0"):
            yield f"fitting/fig{figure}_fixed_q{q}.csv"
            if q not in ("0.0", "1.0"):
                yield f"fitting/fig{figure}_resampled_q{q}.csv"
    yield "fitting/fig03_h4.csv"
    for table in ("all_results", "baselines", "target_norms"):
        yield f"fitting/fig09/{table}.csv"
    yield "sampling/fig04_metrics.csv"
    yield "sampling/fig10_metrics.csv"
    yield "sampling/fig10_config.json"
    yield "evolution/ccsd_l2.csv"
    yield "evolution/runs.csv"
    for figure in ("05", "06", "11", "12"):
        yield f"evolution/fig{figure}.csv.gz"


def verify():
    paths = [ROOT / "data" / name for name in required_data()]
    failures = [str(p.relative_to(ROOT)) for p in paths if not p.is_file() or not p.stat().st_size]
    if failures:
        raise SystemExit("Missing or empty data files\n" + "\n".join(failures))
    print(f"Found {len(paths)} nonempty data files.", flush=True)


def run(script, *args):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    env.pop("FITTING_OUTPUT_DIR", None)
    subprocess.run([sys.executable, "-B", script, *args], check=True, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="only check for missing or empty data files")
    mode.add_argument("--typeset", action="store_true", help="also generate the final pdfLaTeX layouts")
    args = parser.parse_args()
    verify()
    if args.verify:
        return
    if args.typeset and not shutil.which("pdflatex"):
        parser.error("The --typeset option requires pdflatex on PATH.")
    SOURCE.mkdir(parents=True, exist_ok=True)
    run(EXPERIMENTS / "fitting/plot_fig01_08.py")
    run(EXPERIMENTS / "mp2/plot_fig02_07.py", "--source-only")
    run(EXPERIMENTS / "fitting/plot_fig03.py")
    run(EXPERIMENTS / "fitting/plot_fig09.py")
    run(EXPERIMENTS / "sampling/plot_fig04.py")
    run(EXPERIMENTS / "sampling/plot_fig10.py")
    run(EXPERIMENTS / "evolution/plot_evolution.py", "--output", SOURCE)
    if args.typeset:
        run(PLOTS / "generate.py")
    print("Figure directory", PLOTS / "pdf" if args.typeset else SOURCE)


if __name__ == "__main__":
    main()
