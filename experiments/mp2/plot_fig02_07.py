"""Redraw Figures 2 and 7 from the six cc-pVTZ MP2 rank sweeps.

Run python experiments/mp2/plot_fig02_07.py --output DIR to create Matplotlib PDFs in DIR/source
and manuscript PDFs in DIR/pdf. Use --h2o-dir to override only the two water
CSVs. If pikepdf lives in a separate environment, pass its Python executable
with --typeset-python. The final typesetting uses generate.py and pdfLaTeX
(tested with Matplotlib 3.10.5 and pikepdf 10.18.2).
"""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CSV_DIR = ROOT / "data" / "mp2"
MOLECULES = {"LiH": (4, 84), "H2O": (10, 106), "H4": (4, 108)}
SWEEPS = {
    "lowrank_D.pdf": "fig02_svd",
    "DF_Laplace_CPD.pdf": "fig07_cpd",
}


def load(path, full_rank, step):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ranks = [int(row["Rank"]) for row in rows]
    if ranks != [*range(step, full_rank, step), full_rank]:
        raise ValueError(f"{path} does not cover the expected rank sweep through {full_rank}")
    errors = [[float(row[key]) for row in rows] for key in ("t2_err", "Energy_err")]
    if any(not math.isfinite(y) or y <= 0 for series in errors for y in series):
        raise ValueError(f"{path} needs finite positive errors for both log axes")
    return [r / full_rank for r in ranks], *errors


def draw(output, csv_dir, h2o_dir):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    svd = output.name == "lowrank_D.pdf"
    prefix = SWEEPS[output.name]
    # Preserve the source panel sizes in PDF points. generate.py rescales each
    # panel to the manuscript width, including the strokes and tick marks.
    if svd:
        size, linewidth, step = (18, 4.8), 1.8, 1
        left, bottom, width, height, pitch = 56.00024, 35.297115, 324.61484, 271.052645, 432.87984
        limits = (0, 1.05)
    else:
        size, linewidth, step = (14, 4), 1.5, 10
        left, bottom, width, height, pitch = (55.7790961426, 41.96, 228.4665289063,
                                              203.464, 333.8695144043)
        # The three CPD panels share the ratio limits, including the first water rank.
        first = step / max(o * v for o, v in MOLECULES.values())
        margin = 0.05 * (1 - first)
        limits = (first - margin, 1 + margin)
    plt.rcdefaults()
    fig = plt.figure(figsize=size)
    page_w, page_h = (72 * dim for dim in size)
    axes = [fig.add_axes([(left + index * pitch) / page_w, bottom / page_h,
                          width / page_w, height / page_h]) for index in range(len(MOLECULES))]
    for ax, (mol, (occ, vir)) in zip(axes, MOLECULES.items()):
        source = h2o_dir if mol == "H2O" and h2o_dir else csv_dir
        path = source / f"{prefix}_{mol}.csv"
        rank = occ * vir
        ratio, amplitude, energy = load(path, rank, step)
        twin = ax.twinx()
        lines = ax.semilogy(ratio, amplitude, color="C0", lw=linewidth, label=r"$t_{ij}^{ab}$ error")
        lines += twin.semilogy(ratio, energy, color="C1", lw=linewidth, label="Energy error")
        ax.set_ylabel(r"$t_{ij}^{ab}$ Relative Error" if svd else "t2 Relative Error", color="C0")
        twin.set_ylabel("Energy Relative Error", color="C1")
        ax.tick_params(axis="y", colors="C0")
        twin.tick_params(axis="y", colors="C1")
        ax.set_xlabel("Rank Ratio" if svd else "CPD Rank Ratio")
        ax.set_xticks([i / 5 for i in range(6)])
        ax.set_xlim(*limits)
        eq = " = " if svd else "="
        ax.set_title(f"MP2 errors for {mol} (cc-pVTZ)\n"
                     r"$N_{\mathrm{occ}}$" f"{eq}{occ}, "
                     r"$N_{\mathrm{vir}}$" f"{eq}{vir}, Full Rank={rank}")
        ax.grid(True)
        ax.legend(handles=lines, loc="upper right")
        print(f"{path}   full rank {rank}   t2_err {amplitude[-1]:.9g}   Energy_err {energy[-1]:.9g}")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def typeset(output):
    sys.path.insert(0, str(ROOT / "figures"))
    from generate import generate, manuscript_figures

    widths = manuscript_figures()
    (output / "pdf").mkdir(parents=True, exist_ok=True)
    for name in SWEEPS:
        generate(output / "source" / name, widths[name], output / "pdf" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    parser.add_argument("--h2o-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--typeset-python", type=Path)
    mode.add_argument("--typeset-only", action="store_true")
    mode.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    if not args.typeset_only:
        (args.output / "source").mkdir(parents=True, exist_ok=True)
        for name in SWEEPS:
            draw(args.output / "source" / name, args.csv_dir, args.h2o_dir)
    if args.typeset_python:
        subprocess.run([args.typeset_python, "-B", __file__, "--typeset-only",
                        "--output", args.output], check=True)
    elif not args.source_only:
        typeset(args.output)


if __name__ == "__main__":
    main()
