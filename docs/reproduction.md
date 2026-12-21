# Reproducing the paper figures

These experiments accompany *Compressed coupled-cluster representation for antisymmetric functions* by Fabian Faulstich, Jifeng Luo and Yuehaw Khoo. Figures 1–6 appear in the main text and Figures 7–12 in the appendices. Run all commands from the [repository root](../). For the Julia API and examples, see the [package README](../README.md).

**Figure 5 uses the revised trajectories.** LiH and H₂O were recomputed with the same orbital data as their CCSD reference lines. The six H₄ trajectories are unchanged. [The evolution guide](evolution.md) gives the stopping rules and numerical comparisons for Figures 5 and 6.

## Redraw all figures from the archived data

Use Python 3.12. The input check uses only the Python standard library. The plotting command reads the numerical tables and compressed trajectories directly. No Julia installation, manuscript files or precomputed PDFs are needed for this step.

```sh
python3 -m venv .venv
. .venv/bin/activate
python reproduce.py --verify
python -m pip install -r requirements.txt
python reproduce.py
```

`--verify` checks that all 67 required files exist and are nonempty. Each redraw repeats the check and writes 12 Matplotlib PDFs to `figures/source/`. To reproduce the paper layout, run the following command with `pdflatex` on the path. The TeX installation must provide Times (ptm) fonts, T1 encoding, AMS packages, bm, xcolor and glyphtounicode.

```sh
python reproduce.py --typeset
```

This command also draws the source PDFs and writes the final figures to `figures/pdf/`. The layout uses the manuscript's 6.5 inch text width. Figures 3 and 9 use 60% of that width. The repeated extension in Figure 11 is intentional.

The [GitHub Actions workflow](../.github/workflows/reproduce.yml) checks for missing or empty inputs, checks the job lists for Figures 4 and 10 (57 and 51 runs) and the 74 low-rank evolution runs, and redraws all 12 source figures. Numerical simulations and TeX typesetting run separately using the commands below and in the experiment guides.

## Find an experiment

[experiments/](../experiments/) contains the numerical drivers and plotting scripts. [data/](../data/) mirrors the same experiment groups. Shared molecular inputs live in [data/inputs/](../data/inputs/), with generators in [experiments/inputs/](../experiments/inputs/). The scripts in [figures/](../figures/) handle the final typesetting. New calculations write to `build/` or `results/` so that the archived inputs remain available for comparison.

A prefix such as `fig04` identifies the paper figure. Two numbers identify a shared script, for example `plot_fig01_08.py`. In the fitting tables, `q` is the fraction of triple and quadruple residuals sampled. For example, `fig01_resampled_q0.002.csv` contains the 0.2% resampled results for Figure 1.

| Figure | Experiment | Plotting script | Manuscript PDF | Recalculation guide |
|---|---|---|---|---|
| 1 | Rank-normalized fitting, fixed and resampled subsets | [plot_fig01_08.py](../experiments/fitting/plot_fig01_08.py) | `eps_T_CCSD_subsample.pdf` | [Fitting](fitting.md) |
| 2 | MP2 core SVD truncation | [plot_fig02_07.py](../experiments/mp2/plot_fig02_07.py) | `lowrank_D.pdf` | [MP2](mp2.md) |
| 3 | H₄ rank-normalized projection | [plot_fig03.py](../experiments/fitting/plot_fig03.py) | `ABD_eps_sweep.pdf` | [Fitting](fitting.md) |
| 4 | Full-rank evolution across sampling ratios | [plot_fig04.py](../experiments/sampling/plot_fig04.py) | `im_evo_sampled.pdf` | [Sampling](sampling.md) |
| 5 | Low-rank evolution from HF and DF initializations | [plot_evolution.py](../experiments/evolution/plot_evolution.py) | `im_one_evo.pdf` | [Evolution](evolution.md) |
| 6 | Low-rank evolution with sampling | [plot_evolution.py](../experiments/evolution/plot_evolution.py) | `im_one_evo_combined.pdf` | [Evolution](evolution.md) |
| 7 | MP2 refitted at each CP rank | [plot_fig02_07.py](../experiments/mp2/plot_fig02_07.py) | `DF_Laplace_CPD.pdf` | [MP2](mp2.md) |
| 8 | Unweighted fitting, fixed and resampled subsets | [plot_fig01_08.py](../experiments/fitting/plot_fig01_08.py) | `L2_eps_T_CCSD_subsample.pdf` | [Fitting](fitting.md) |
| 9 | Relative L² error of the unweighted H₄ fits (Figure SM3) | [plot_fig09.py](../experiments/fitting/plot_fig09.py) | `L2_ABD_eps_sweep.pdf` | [Fitting](fitting.md) |
| 10 | Unweighted full-rank evolution across sampling ratios | [plot_fig10.py](../experiments/sampling/plot_fig10.py) | `L2_im_evo_sampled.pdf` | [Sampling](sampling.md) |
| 11 | Unweighted low-rank evolution from HF and DF | [plot_evolution.py](../experiments/evolution/plot_evolution.py) | `L2_im_one_evo.pdf.pdf` | [Evolution](evolution.md) |
| 12 | Unweighted low-rank evolution with sampling | [plot_evolution.py](../experiments/evolution/plot_evolution.py) | `L2_im_one_evo_combined.pdf` | [Evolution](evolution.md) |

## Run the numerical experiments

First activate the Python environment from [the redraw instructions](#redraw-all-figures-from-the-archived-data). The paper uses Julia 1.11.9 and PySCF 2.10.0. Use a 64-bit machine and a POSIX shell for the examples. Make Julia 1.11.9 available as `julia` to the Python launchers. When using juliaup, `export JULIAUP_CHANNEL=1.11` selects the installed 1.11 channel for this shell. Check the version before proceeding. First-time installation requires package downloads.

```sh
julia --version
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=experiments -e 'using Pkg; Pkg.instantiate()'
python -m pip install -r requirements-compute.txt
julia --project=. -e 'using Pkg; Pkg.test()'
```

The Julia tests cover the package interface, normalized losses, full and partial sampling, low-rank factors and two BFGS solves. For a short numerical check of Figure 5, run one LiH step and compare it with the saved result.

```sh
python experiments/evolution/run_evolution.py --job f5_LiH_HF_r6 --steps 1
python experiments/evolution/compare_evolution.py results/evolution/check-1/f5_LiH_HF_r6 --steps 1
```

The experiment guides above contain full commands, seeds, output paths and comparison values. Full calculations are expensive. The MP2 integral generators alone write about 6 GiB. Work on one group of calculations at a time when memory is limited.

`src/` contains the coupled-cluster implementation. The root Julia project runs the optimized MP2 sweeps. The `experiments/` project loads the local package and adds the experiment dependencies. Keep both `Manifest.toml` files. They refer to the bundled runtime sources of [TensorFactors.jl](https://github.com/dishangti/TensorFactors.jl) at Git tree `72ddc758c6aab870c15361db2514abee3560c458`. This preserves the version used in the original environments. See the [project license](../LICENSE) and [TensorFactors license](../vendor/TensorFactors/LICENSE).

## Reproducibility notes

- Keep the bundled inputs, figure data and run configuration in their relative locations under `data/`. Paths for loading the matched CCSD and FCI references are relative to the repository root. The fields `AmplitudeRecordedSourceDFPath` and `OriginalCSV` record names from the original calculations for provenance.
- New CP fits can differ from the original runs. Historical initializations were not fully recorded for the LiH and H₄ MP2 fits and Figure 3. The supplied drivers fix seeds for future runs. Figures 3 and 9 start from the supplied fourth excited H₄ state because its original GHF orbital file was unavailable. [The fitting guide](fitting.md) explains the two orbital solutions and the optimizer limits.
- The launcher for Figures 5, 6, 11 and 12 uses the Julia experiment environment and standard libraries. It rebuilds derived Hamiltonians and checkpoints as needed. Optimizer trajectories and stopping times can differ across machines. The comparison script reports pointwise differences at equal iterations.
- Validation covered all 12 figures from the saved data, the full LiH and H₂O calculations for Figure 5, one full LiH trajectory for Figure 6, and selected short runs and reference values. The other production sweeps were not repeated during packaging. Rendering can vary with fonts and library versions.
