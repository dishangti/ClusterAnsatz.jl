# MP2 rank sweeps for Figures 2 and 7

Run from the repository root. The six archived tables in `data/mp2/` are enough to draw both figures. The plotting script checks the full rank grid and verifies that both errors are finite and positive.

```sh
python experiments/mp2/plot_fig02_07.py
```

The two sets of tables use `fig02_svd_<molecule>.csv` and `fig07_cpd_<molecule>.csv`. The plotter writes the original manuscript filenames under `figures/source/` and `figures/pdf/`. Add `--source-only` to skip pdfLaTeX. The SVD curves use every rank up to 336 (LiH), 1060 (H₂O) and 432 (H₄). The CP curves use ranks in increments of ten and include the full rank. The reference uses full-integral MP2 in GHF orbitals. Both approximations use cc-pVTZ-RI density fitting and Laplace quadrature. Amplitude errors are relative Frobenius norms. Energy errors use the absolute reference total energy, including nuclear repulsion, as denominator.

## Recompute the six tables

Install the compute dependencies described in the [reproduction guide](reproduction.md#run-the-numerical-experiments). The large cc-pVTZ HDF5 inputs need about 6 GiB of disk space together, plus scratch space and memory for several copies of the integral tensors. These sweeps are computationally expensive. Run the following in a POSIX shell with Julia 1.11.9 on the path. Reduce the number of threads if memory is limited.

```sh
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
mkdir -p build/mp2
for mol in LiH H4 H2O
do
    python "experiments/mp2/prepare_${mol}_ccpvtz.py"
done
for mol in LiH H4
do
    julia --project=experiments -t 6 experiments/mp2/fig02_svd.jl "$mol" build/mp2
    julia --project=experiments -t 6 experiments/mp2/fig07_cpd.jl "$mol" build/mp2
done
julia --project=. -t 6 experiments/mp2/fig02_07_h2o.jl
python experiments/mp2/plot_fig02_07.py --csv-dir build/mp2 --output build/mp2-redrawn
```

The Python generators and Julia drivers use `build/inputs/` for the cc-pVTZ integrals. To use a different directory, export `MP2_H5_DIR` before running both steps. The two LiH and H₄ drivers retain the independent CP fits. The distributed copies accept the molecule as an argument, use portable BLAS settings and write the table names read by the plotter. Their original random seeds were not recorded. New runs use `20261219 + rank` for each CP fit. The water driver uses this same seed rule from the paper run and shares its full-rank fit across the two figures. The CP iteration limit is 20,000. Platform, orbital and initialization differences can affect the fits. Compare the curves to the archived CSVs, allowing for variation in individual ranks.

## Small molecular inputs used by other figures

The H₄ cc-pVTZ system is a square. The H₄ 6-31G systems are trapezoids. The two geometries and their files must stay distinct. The small HDF5 files in `data/inputs` are the orbital data used for the paper. Keep them paired with the corresponding CCSD and FCI references. To generate independent inputs without overwriting the archived data, run

```sh
for mol in LiH H2O H4 H4_angle3
do
    python "experiments/inputs/prepare_${mol}.py"
done
```

These four scripts write to `build/inputs/` by default. Set `MP2_H5_DIR` to select another directory. `prepare_H4.py` generates the π/14 evolution system. `prepare_H4_angle3.py` generates the 3° initialization for Figures 3 and 9. A new GHF solve can rotate orbitals. See [fitting](fitting.md) for the archived excited-state vector `H4_excited_states.jld2` (states 0–9 at 2 Bohr and 3°) and [evolution](evolution.md) for matched ground-state references.
