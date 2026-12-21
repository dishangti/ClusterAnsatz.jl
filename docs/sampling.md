# Figures 4 and 10 — sampling in full-rank imaginary-time evolution

Run these commands from the repository root. Python redraws both figures from the archived per-run measurements. Recomputing the trajectories requires the Julia experiment environment and the molecular inputs in `data/inputs/`.

## Redraw from the supplied measurements

```bash
python experiments/sampling/plot_fig04.py
python experiments/sampling/plot_fig10.py
```

| Figure | Measurements under `data/sampling/` | Source PDF under `figures/source/` |
|---|---|---|
| 4 | `fig04_metrics.csv` | `im_evo_sampled.pdf` |
| 10 | `fig10_metrics.csv` | `L2_im_evo_sampled.pdf` |

Use `--figure-dir` to choose another PDF destination. To typeset both source PDFs in the manuscript layout, run the following command after plotting to the default directory.

```bash
python figures/generate.py im_evo_sampled.pdf L2_im_evo_sampled.pdf
```

The programs check the full set of molecules, ratios, seeds and step counts. They use the **final** state of each run. The figure shows the mean and sample standard deviation across seeds 20260906, 20260907 and 20260908 at intermediate sampling ratios. Each ratio-zero endpoint uses one run. The deterministic ratio-one endpoint uses three runs in Figure 4 and one in Figure 10. Both figures compare variational evolution energies with projective CCSD energies, using absolute differences divided by the magnitude of the FCI energy. Figure 4 stores the numerator in Hartree in `EnergyErrorFinal`. Figure 10 stores the relative error directly.

| Figure | Number of runs | Steps for LiH, H₂O, H₄ | State metric | Ratio-zero implementation |
|---|---:|---|---|---|
| 4 | 57 | 900, 420, 600 | Per-rank RMS relative CI error | Explicit cluster analysis |
| 10 | 51 | 1800, 900, 1200 | Absolute global L² error with reference coefficients set to one | Numerical fit to singles and doubles only |

The Figure 10 endpoint implements the cluster-analysis limit through a numerical fit. Both grids use a time step of 0.05 and HF initialization. Figure 4 uses denominator regularizers 0.001, 0.001 and 0.03 in molecule order. Figure 10 uses the unweighted objective. Both resample the third- and fourth-order residuals with sampling compensation.

## Recompute the trajectories

Use Julia 1.11.9 as `julia` on the command path, or pass the path of the executable with `--julia`. Append `--dry-run` to either launcher to list the jobs before starting. Run one launcher at a time on a clean checkout so shared Hamiltonians and initializations are built serially. Both launchers default to one worker, run each job on one Julia thread, and skip completed jobs on restart.

```bash
python experiments/sampling/run_fig04.py
python experiments/sampling/plot_fig04.py --root results/sampling/fig04
python experiments/sampling/run_fig10.py
python experiments/sampling/plot_fig10.py --root results/sampling/fig10
```

The plotters check the complete traces and their configurations before writing fresh `run_metrics.csv` files under the respective `--root` directories. Checkpoints are stored separately in `build/sampling/fig04/` and `build/sampling/fig10/`. The archived measurements remain unchanged. The original runs took about 5.8 and 11.8 hours summed across jobs respectively, including startup and concurrent workloads. Allow for machine-dependent performance and small floating-point differences, especially in iterative fits.

Figure 4 uses `experiments/sampling/sampling_jobs.py` for the controlled job settings and `experiments/sampling/cluster_analysis.jl` at ratio zero. Figure 10 reads `data/sampling/fig10_config.json`, extracted from the completed run configurations, and uses the same Julia L² driver as Figures 11 and 12. This version accepts relocated initialization caches when resuming a run.

For a one-step check with separate output paths, run

```bash
python experiments/sampling/run_fig04.py --job LiH:0:20260906 --steps LiH=1 \
    --results-root build/sampling/fig04/check/csv --state-root build/sampling/fig04/check/state
```

The archived first step gives an energy of −7.864632554832629 Ha and a per-rank RMS relative error of 0.876670719682999. The check is too short for the figure plotter, which requires every trajectory to be complete.

## Recompute the CCSD reference lines

Figure 4 reads the shared matched CCSD baselines for Figures 5 and 6 in `data/evolution/ccsd_{mol}.csv`. See [the evolution instructions](evolution.md).

Figure 10 uses the original trajectory-basis reference values in `data/sampling/fig10_ccsd_{mol}.csv`. The files `data/sampling/fig10_ccsd_{mol}.h5` contain the integrals, solver settings and converged amplitudes for these references. LiH and H₄ use their stored GHF integrals. The H₂O integrals were recovered from the original trajectory Hamiltonian. The following optional calculation solves CCSD with PySCF, reconstructs each Hamiltonian, diagonalizes its fixed-electron sector, checks the FCI and CCSD residuals and produces new dashed lines.

```bash
python experiments/sampling/export_fig10_ccsd.py
julia --project=experiments -t1 experiments/sampling/export_fig10_baselines.jl build/sampling/fig10/amplitudes
python experiments/sampling/plot_fig10.py --baseline-dir results/sampling/fig10/baselines
```

Omit the input directory from the Julia command to use the supplied converged amplitudes. The CCSD global L² errors should be approximately 0.00194605, 0.00645238 and 0.01695501 for LiH, H₂O and H₄, respectively. Use both `--baseline-dir` and `--root` to draw the figure entirely from recomputed results.
