# Low-rank imaginary-time evolution for Figures 5, 6, 11 and 12

Run all commands from the repository root. The Python plotter uses the numerical trajectories and CCSD reference tables. The Julia drivers are needed for new simulations.

## Redraw the archived trajectories

```sh
python experiments/evolution/plot_evolution.py
python figures/generate.py im_one_evo.pdf im_one_evo_combined.pdf \
    L2_im_one_evo.pdf.pdf L2_im_one_evo_combined.pdf
```

The first command writes the four Matplotlib PDFs to `figures/source/`. The second typesets them in `figures/pdf/`. The double extension for Figure 11 follows the manuscript filename. Add `--figure 5` to the plotting command to isolate one figure.

| Figure | Curves | Fitting loss | State metric | Steps in plot, LiH / H₂O / H₄ |
| --- | ---: | --- | --- | --- |
| 5 | 22 | Rank-normalized | Per-rank relative RMS | 894 / 418 / 582, with early stopping |
| 6 | 15 | Rank-normalized | Per-rank relative RMS | 900 / 420 / 600 |
| 11 | 22 | Unweighted | Absolute global L² | 1600 / 600 / 800 |
| 12 | 15 | Unweighted | Absolute global L² | 1600 / 600 / 800 |

The `data/evolution/fig*.csv.gz` files contain every recorded step for the 74 plotted trajectories. Each record gives the job, iteration, variational energy and state metric. Figure 6 also stores energy error. The appendix data include relative L² and the target norm to check the absolute error. The plotter verifies consecutive steps, lengths, finite positive errors and reference consistency.

[`runs.csv`](../data/evolution/runs.csv) maps each `Job` to the molecule, rank, optimizer settings, seed, recorded length and plotting window. `OriginalCSV` and `OriginalSHA256` identify the source traces before column selection. Their hashes include timing fields and serve only as provenance. To validate the distributed files, use `python reproduce.py --verify`. The unabridged files, timing columns, optimization checkpoints and six unused zero-sampling control runs are omitted.

Figures 11 and 12 use the extended runs through step 2000 for LiH and 1000 for H₂O and H₄. Only the plotted window is shortened. The original runs continued from checkpoints on a second computer. Reruns here start from the initial state, using the same final budgets and step-dependent sampling seeds. Platform, thread and solver differences can affect individual iterates and stopping times.

## Recompute the trajectories

Use Julia 1.11.9 on the path and instantiate the `experiments` project as described in the [reproduction guide](reproduction.md#run-the-numerical-experiments). The launcher selects `evolve_normalized.jl` for Figures 5 and 6 and `evolve_l2.jl` for Figures 11 and 12. It sets `JULIA_LOAD_PATH=@:@stdlib`, limits BLAS to one thread, supplies the run-specific settings and runs jobs sequentially. Full sweeps are compute intensive. Use the first command to inspect the jobs without starting simulations.

```sh
python experiments/evolution/run_evolution.py --dry-run
python experiments/evolution/run_evolution.py --job f11_LiH_HF_r6 --steps 1
python experiments/evolution/compare_evolution.py results/evolution/check-1/f11_LiH_HF_r6 --steps 1
python experiments/evolution/run_evolution.py --figure 11
python experiments/evolution/plot_evolution.py --figure 11 --computed results/evolution --output build/evolution
```

Omit `--job`, `--steps` and `--figure` to run all four experiments, then omit `--figure` from the last command. Each job writes a trace, configuration and checkpoint under `results/evolution/<Job>/`. For example, the new trace for `f5_LiH_HF_r6` is `LiH_HF_normed_r6_trace.csv`. Sampled traces also identify the sampling fraction, seed and strategy. The historical names in `OriginalCSV` remain unchanged. Short checks with `--steps N` use a separate `check-N/` directory. Repeating a job resumes it when compatible checkpoints are present. The scripts create `build/evolution/cache/` for the Hamiltonians derived from the DF integrals in `data/inputs/`. For a different output location pass `--output DIR` to the launcher and `--computed DIR` to the plotter.

Figures 5 and 11 vary rank and HF or DF initialization without subsampling. Figures 6 and 12 start from HF with rank 12 for LiH and H₄ and rank 14 for H₂O. They retain every single and double excitation, with compensated sampling of triples and quadruples at 100%, 60%, 40% and 20%. The full-rank comparison optimizes unrestricted singles and doubles at 100%. The initialization seed is 20260813 and the sampling seed is 20260906.

### Figure 11 one-step check

The command above compares `f11_LiH_HF_r6` with the first archived iteration. A local run on macOS ARM64 with Julia 1.11.9 gave the following values.

| Quantity | Archive | Local run | Absolute difference |
|---|---:|---:|---:|
| Energy (Ha) | −7.864584649666212 | −7.864573374891401 | 1.13 × 10⁻⁵ |
| Global L² state error | 0.1538040618306313 | 0.1538184858504474 | 1.44 × 10⁻⁵ |

Running the same check with the earlier file layout (commit `a8ef30d`) gave identical numerical values to the local run. Only the fit time differed. The cause of the difference from the archived trajectory remains unresolved. These measurements cover one step only.

## Figure 5 orbital basis and stopping rule

Each molecule uses a single set of DF integrals, a Hamiltonian constructed from those integrals and the matching FCI ground state. HF and DF denote two different ways to initialize the amplitudes. They share the same Hamiltonian. The conventional CCSD reference lines use the same molecular inputs. The plotter checks the Hamiltonian fingerprint for each run against the corresponding reference.

The revised figure contains 16 LiH and H₂O trajectories recomputed on a Linux AArch64 Grace node with Julia 1.11.9. All 16 ran concurrently in 79 minutes on one node. Each used 2–4 Julia threads, as specified in `runs.csv`. The default sequential launcher takes longer. The six H₄ trajectories retain the earlier data, whose Hamiltonian agrees in the four-electron sector.

| Molecule | Ranks with both HF and DF | Maximum steps | Recorded final steps | Plot limit |
| --- | --- | ---: | ---: | ---: |
| LiH | 6, 8, 12, 32 | 1000 | 783–894 | 894 |
| H₂O | 8, 14, 16, 40 | 500 | 355–418 | 418 |
| H₄ | 10, 12, 48 | 800 | 541–582 | 582 |

The step size is 0.05. Each trajectory stops once the absolute change in energy between consecutive steps is below 10⁻⁹ Ha or the step budget is exhausted. All 22 saved trajectories met the energy criterion. For each molecule, both panels span zero through the last recorded iteration among its trajectories. The plotter recomputes this limit for new runs and retains every recorded point.

The inner fit has a separate 5,000-iteration cap. The 16 new trajectories reached this cap on 4,081 of 9,901 steps, mostly at LiH ranks 6 and 8 and H₂O rank 8. Reaching the outer energy threshold does not establish convergence of each inner optimization.

```sh
python experiments/evolution/run_evolution.py --figure 5
python experiments/evolution/plot_evolution.py --figure 5 --computed results/evolution --output build/evolution
```

For short numerical checks, run the following commands. The comparison reports absolute differences at the last common iteration and maxima over the common prefix. For a full run omit `--steps 1` in both commands and remove `check-1/` from the path.

```sh
for job in f5_LiH_HF_r6 f5_H2O_DF_r14
do
    python experiments/evolution/run_evolution.py --job "$job" --steps 1
    python experiments/evolution/compare_evolution.py "results/evolution/check-1/$job" --steps 1
done
```

On macOS ARM64 with Julia 1.11.9 and single-threaded OpenBLAS, the first LiH energy differed from the saved value by 1.25 × 10⁻⁸ Ha and the first H₂O energy by 2.65 × 10⁻¹⁰ Ha. The absolute differences in the state metric were 7.67 × 10⁻⁷ and 4.13 × 10⁻⁹, respectively. The test covers the first step only.

## Figure 6 numerical comparison

The figure uses the saved measurements from the paper. To repeat the complete 900-step LiH calculation at a 20% sampling ratio and compare it to the archive, run

```sh
python experiments/evolution/run_evolution.py --job f6_LiH_HF_r12_q0p2
python experiments/evolution/compare_evolution.py results/evolution/f6_LiH_HF_r12_q0p2
```

The following absolute differences were observed in one full run on macOS ARM64 with Julia 1.11.9 and single-threaded OpenBLAS.

| Quantity | Step 1 | Step 900 | Largest difference at equal iterations |
| --- | ---: | ---: | ---: |
| Variational energy (Ha) | 7.70 × 10⁻⁸ | 3.26 × 10⁻⁷ | 1.98 × 10⁻⁶ at step 38 |
| Per-rank relative CI RMS error | 3.89 × 10⁻⁷ | 2.69 × 10⁻⁴ | 1.13 × 10⁻³ at step 436 |

The initial factors matched in a separate check. The first observed difference arose in optimization. Its precise cause remains unresolved. These values describe a single comparison and are not universal error bounds. Repeated calculations can follow different optimizer paths even when the seed and sampling schedule match.

## Check the CCSD reference lines

All panels use absolute energy differences from FCI, with variational energies for the trajectories and projective energies for the conventional CCSD references. The CCSD lines use the `*_CCSD.h5` amplitudes and `*_FCI.jld2` ground states in `data/inputs/`. The following command checks the saved amplitudes and FCI state hashes, then recomputes the per-rank error and the L² norm with the reference coefficient set to one. Compare the printed values to `data/evolution/ccsd_l2.csv`.

```sh
julia --project=experiments -t 1 experiments/evolution/check_ccsd.jl \
    data/evolution/ccsd_LiH.csv data/evolution/ccsd_H2O.csv data/evolution/ccsd_H4.csv
```

The three reference tables use repository-relative paths for the current inputs. `AmplitudeRecordedSourceDFPath` preserves the path embedded in the original HDF5 file. The baseline exporter matches the original and current DF inputs by SHA-256.

To solve the CCSD references again using the supplied DF orbital files and PySCF, choose a fresh output directory. This keeps the archived references intact.

```sh
set -e
out=build/evolution/ccsd
mkdir -p "$out"
for mol in LiH H2O H4
do
    python experiments/evolution/export_ccsd.py "$mol" --output "$out/${mol}_CCSD.h5"
    julia --project=experiments -t 1 experiments/evolution/export_baseline.jl \
        "$mol" "$out/${mol}_CCSD.h5" "$out/ccsd_$mol.csv"
done
julia --project=experiments -t 1 experiments/evolution/check_ccsd.jl \
    "$out/ccsd_LiH.csv" "$out/ccsd_H2O.csv" "$out/ccsd_H4.csv" > "$out/ccsd_l2.csv"
python experiments/evolution/plot_evolution.py --baselines "$out" --l2 "$out/ccsd_l2.csv" --output "$out/figures"
```
