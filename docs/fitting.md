# Fitting experiments for Figures 1, 3, 8 and 9

Run these commands from the repository root after setting up the environments in the [reproduction guide](reproduction.md#run-the-numerical-experiments). The Python commands use the archived tables by default. The Julia commands write new tables to `build/fitting/` and leave the archive untouched.

## Redraw the four figures

```bash
fit=experiments/fitting
python "$fit/plot_fig03.py"
python "$fit/plot_fig01_08.py"
python "$fit/plot_fig09.py"
python figures/generate.py eps_T_CCSD_subsample.pdf ABD_eps_sweep.pdf \
    L2_eps_T_CCSD_subsample.pdf L2_ABD_eps_sweep.pdf
```

The first three scripts write Matplotlib PDFs in `figures/source/`. The last command typesets these four files into `figures/pdf/` in figure order 1, 3, 8, 9.

## Recompute Figures 1 and 8

The four drivers draw a common target with seed 42 and use trial seeds 43 through 62. They retain all single and double excitations. Only triple and quadruple residuals are sampled. Both panels reuse the fixed-sample endpoints at 0% and 100%. Figure 1 uses rank-normalized loss and per-rank RMS relative CI error. Figure 8 uses unweighted loss and relative state error.

```bash
set -e
for figure in 01 08; do
    for q in 0 0.002 0.02 0.2 0.4 0.6 0.8 1; do
        julia --project=experiments -t 4 "experiments/fitting/fig${figure}_fixed.jl" \
            --N_occ 5 --N_vir 8 --n_trials 20 --scaling false --rand_seed 42 \
            --sample_ratios 1 1 "$q" "$q"
    done
done

for q in 0.002 0.02 0.2 0.4 0.6 0.8; do
    julia --project=experiments -t 4 experiments/fitting/fig01_resampled.jl \
        --N_occ 5 --N_vir 8 --n_trials 20 --scaling false --rand_seed 42 \
        --sample_ratios 1 1 "$q" "$q" --inner_iter 20 --max_iter 2000 --decay_rate 0.004
    julia --project=experiments -t 4 experiments/fitting/fig08_resampled.jl \
        --N_occ 5 --N_vir 8 --n_trials 20 --scaling false --rand_seed 42 \
        --sample_ratios 1 1 "$q" "$q" --inner_iter 10 --max_iter 8000 --decay_rate 0.006
done
```

The 28 sampling tables under `data/fitting/` record the mean and sample standard deviation over 20 trials for 11 epsilon values each. The number after `q` is the sampling fraction. For example, `fig01_fixed_q0.002.csv` contains the fixed-sample results for Figure 1 at 0.2%. These commands write the corresponding files to `build/fitting/`. Figure 8 also saves individual resampled trials in `*_trials.csv`.

Keep the options above when reproducing the paper. In particular, the Figure 8 drivers have different defaults. Changing settings such as the seed, number of trials or optimizer parameters sends the results to `build/fitting/custom/<id>/`, alongside `parameters.toml`. The ID comes from the full set of parsed arguments.

At epsilon 1 and sampling fraction 0.2, the archived means are as follows.

| Figure | Fixed | Resampled |
| --- | ---: | ---: |
| 1 | 0.244030 | 0.219847 |
| 8 | 0.431031 | 0.334443 |

## Recompute Figures 3 and 9

Both sweeps use the fourth excited state of H₄ in the 6-31G basis at 2 Bohr and 3°. The target comes from column 5 (saved state index 4) of `data/inputs/H4_excited_states.jld2`. The original GHF orbital file for this state was unavailable. Keep the supplied state when reproducing the paper. The separate `data/inputs/H4_6-31g_angle_3_DF.h5` uses another GHF solution at the same geometry and provides only the low-rank initialization. Both figures measure CI errors without computing a Hamiltonian expectation value.

```bash
julia --project=experiments -t 4 experiments/fitting/fig03_h4.jl
julia --project=experiments -t 4 experiments/fitting/fig09_h4.jl
```

- **Figure 3** uses the rank-normalized objective with a denominator regularizer of 0.0001. `data/fitting/fig03_h4.csv` combines the original per-epsilon `anal_state_err`, `fit_state_err` and six `ABD_state_errs` values without rounding. The original driver logged a seed but did not set it for the random CP and singles initializations. The distributed driver uses Figure 9's deterministic seed rule for new runs. Low-rank fits can therefore differ from the archived values. The new table is `build/fitting/fig03_h4.csv`. Changing `--rand_seed` adds the seed to its filename unless you supply a path with `--output`.
- **Figure 9 (Figure SM3 in the SISC supplement)** shows the relative L² error. For each epsilon, divide the square root of the full unweighted loss by the L² norm of the corresponding target state. The fit itself still minimizes the unweighted loss. The plotting script reads `q0_final_absolute_loss` and `fit_final_absolute_loss` from `baselines.csv`, and `final_absolute_loss` from `all_results.csv`, under `data/fitting/fig09/`. The two baselines and all six ranks use the same `target_norm` for each epsilon from `target_norms.csv` in that directory. The target norm includes the reference coefficient, which is scaled to one. The auxiliary `state_error` column measures a different quantity. In the archived data, 51 of 84 low-rank fits reached the 20,000-iteration cap. The driver records checksums of its inputs and supports resuming an unchanged run. Use a fresh `--output_dir` for different settings.
- Both drivers use the base seed 42 for new runs. The CP seed is `42 + 100003 * round(1000 * epsilon) + 1009 * rank` and the singles seed is one higher. Floating-point differences across BLAS implementations can affect the nonlinear optimization.

The Figure 9 driver computes the target norms from the input state and writes `target_norms.csv` alongside the two result tables in `build/fitting/fig09/`. The checksums in the archived tables describe the original run. The renamed driver reads the inputs from `data/inputs/`, writes to the build directory and skips Git metadata collection when the repository has no `.git` entry. The experiment manifest now uses the bundled TensorFactors copy. These packaging changes alter the driver and manifest checksums, and therefore the configuration signature.

At epsilon 1, the archived cluster-analysis and unconstrained fit baseline errors are 1.881852 and 0.345307 for Figure 3, and 0.138677 and 0.091834 for Figure 9 (relative L² errors).

## Plot the recomputed tables

Run each command below after the corresponding sweep finishes. The output PDFs use the same filenames as the archived-data plots. To typeset them, repeat the `python figures/generate.py` command at the top.

```bash
fit=experiments/fitting
FITTING_OUTPUT_DIR=build/fitting python "$fit/plot_fig01_08.py"
FITTING_OUTPUT_DIR=build/fitting python "$fit/plot_fig03.py"
FITTING_OUTPUT_DIR=build/fitting python "$fit/plot_fig09.py"
```
