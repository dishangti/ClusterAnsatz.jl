# Figure 10. Rebuild the Hamiltonian and diagonalize the fixed-electron sector
# in the orbital basis of each archived conventional CCSD reference.
using CSV, ClusterAnsatz, HDF5, LinearAlgebra

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const SYSTEMS = [
    ("LiH", "fig10_ccsd_LiH.h5", "original_GHF_integrals"),
    ("H2O", "fig10_ccsd_H2O.h5", "recovered_cached_H_integrals"),
    ("H4", "fig10_ccsd_H4.h5", "original_GHF_integrals"),
]

function export_reference(molecule, path, source, output)
    name, ne, nmo, e_nuc, t1, t2 = read_CCSD(path)
    string(name) == molecule || error("Molecule mismatch in $path")
    h_mo, g_mo, pyscf_total = h5open(path, "r") do f
        (permutedims(read(f["h_mo"]), (2, 1)), permutedims(read(f["g_mo"]), (4, 3, 2, 1)),
         read(f["ccsd_total_energy"]))
    end
    ref = last(ClusterAnsatz.init!(ne, nmo - ne))
    H = gen_Hamiltonian(h_mo, g_mo)
    indices = [i for i in eachindex(ref) if count_ones(i - 1) == ne]
    eig = eigen(Hermitian(Matrix(H[indices, indices])), 1:1)
    ground = zeros(ComplexF64, length(ref))
    ground[indices] .= eig.vectors[:, 1]
    fci_electronic = real(dot(ground, H * ground) / dot(ground, ground))
    norm(H * ground - fci_electronic * ground) < 1e-10 || error("FCI residual for $name")
    fci_total = fci_electronic + real(e_nuc)

    T = build_T(t1, t2)
    state = ComplexF64.(build_expT_state(T, ref))
    state ./= dot(ref, state)
    target = ground / dot(ref, ground)
    similarity = build_expT_state(-T, H * state)
    projective = real(dot(ref, similarity)) + real(e_nuc)
    _, singles, doubles = CI_extract_amps(similarity, 2; inter_norm=false)
    hypot(norm(singles), norm(doubles)) < 1e-7 || error("CCSD residual for $name")
    abs(projective - pyscf_total) < 1e-8 || error("CCSD energy mismatch for $name")

    row = (; Molecule=molecule, IntegralSourceKind=source, FCI_Total_Energy=fci_total,
           CCSD_Projective_Total_Energy=projective, GlobalL2Absolute=norm(state - target),
           ProjectiveEnergyRelativeError=abs(projective - fci_total) / abs(fci_total))
    CSV.write(joinpath(output, "fig10_ccsd_$(molecule).csv"), [row])
    println(row)
end

BLAS.set_num_threads(1)
inputs = isempty(ARGS) ? joinpath(ROOT, "data", "sampling") : ARGS[1]
output = length(ARGS) < 2 ? joinpath(ROOT, "results", "sampling", "fig10", "baselines") : ARGS[2]
mkpath(output)
for (molecule, file, source) in SYSTEMS
    export_reference(molecule, joinpath(inputs, file), source, output)
    GC.gc()
end
