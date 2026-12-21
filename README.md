# ClusterAnsatz.jl

ClusterAnsatz.jl is a Julia package for representing fermionic wavefunctions with the exponential ansatz $|\Psi\rangle = e^{T}|\Phi_0\rangle$. Use it to convert configuration interaction (CI) coefficients into coupled-cluster (CC) amplitudes, construct states, evaluate energies, or work with low-rank doubles tensors.

The [examples](examples/) run on small arrays you can replace with your own. They require only Julia and the package dependencies.

## Installation

Use Julia 1.11. The bundled environments were tested with Julia 1.11.9. To try the package, run these commands in the downloaded `ClusterAnsatz.jl` directory.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=.
```

To use the package in an existing Julia project, activate that project and run the following once, replacing the path with your local checkout.

```julia
using Pkg
Pkg.develop(path="/path/to/ClusterAnsatz.jl")
```

Keep the checkout in place. Julia loads the local code and the bundled [TensorFactors.jl](vendor/TensorFactors/) dependency from it.

## From CI coefficients to a coupled-cluster state

Consider two electrons in four spin orbitals. The reference determinant occupies the first two orbitals. Its CI coefficient is one.

```julia
using ClusterAnsatz

reference = reference_state(2, 2)
c1 = [0.1 0.0; 0.0 0.2]
c2 = zeros(2, 2, 2, 2)
c2[1, 2, 1, 2] = 0.05

t1, t2 = cluster_amplitudes(c1, c2)
@assert t2[1, 2, 1, 2] ≈ 0.03

psi = build_expT_state(reference, t1, t2)
@assert psi ≈ build_target_state(c1, c2)
```

The two single excitations contribute $0.1 \times 0.2 = 0.02$ to the double. Subtracting this contribution from the CI coefficient $0.05$ leaves a connected amplitude of $0.03$. With two electrons, singles and doubles span all possible excitations, so the two state vectors agree.

## Working with your own data

- **Orbital space.** Call `reference_state(nocc, nvir)` before building states. It initializes the orbital counts and returns a reference vector of length `2^(nocc + nvir)`. For tensor calculations that only use orbital counts, call `ClusterAnsatz.init_nmo!(nocc, nvir)` to skip the full Fock-space allocation.
- **Tensor layout.** A rank-$r$ coefficient tensor has $r$ occupied axes followed by $r$ virtual axes. For doubles, store independent coefficients in `c2[i, j, a, b]` with `i < j` and `a < b`. Virtual indices start at 1. Supply all coefficient tensors with the same numeric element type.
- **Normalization.** `cluster_amplitudes` expects a reference coefficient of one. To extract coefficients from a state with nonzero reference overlap, use `c0, c1, c2 = CI_extract_amps(psi, 2; inter_norm=true)`.
- **Multiple systems.** Orbital counts and operator caches are shared within a Julia process. Finish a calculation before switching systems. Use separate Julia processes for independent orbital spaces running concurrently.

| Task | Functions | Runnable example |
|---|---|---|
| Convert CI coefficients through doubles, triples or quadruples | `cluster_amplitudes`, `build_expT_state`, `CI_extract_amps` | [Amplitude conversion](examples/cluster_amplitudes.jl) |
| Build a Hamiltonian and lower the energy by imaginary-time evolution | `gen_Hamiltonian`, `im_evo`, `energy_Rayleigh` | [One-electron evolution](examples/imaginary_time.jl) |
| Reconstruct a doubles tensor from occupied and virtual factors and a core matrix | `t2_contract_A_B_D` | [Low-rank contraction](examples/low_rank.jl) |

Run the examples and package tests from the repository root.

```sh
julia --project=. examples/cluster_amplitudes.jl
julia --project=. examples/imaginary_time.jl
julia --project=. examples/low_rank.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Research and reproducibility

The [reproduction guide](docs/reproduction.md) maps all 12 figures in *Compressed coupled-cluster representation for antisymmetric functions* to their data, scripts and numerical settings. It covers [fitting](docs/fitting.md), [MP2 rank sweeps](docs/mp2.md), [residual sampling](docs/sampling.md) and [low-rank evolution](docs/evolution.md). The simulations have their own Julia environment under [experiments/](experiments/).

## License

[MIT](LICENSE). The bundled TensorFactors.jl code has its own [license](vendor/TensorFactors/LICENSE).
