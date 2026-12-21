"""
    ClusterAnsatz

Construct and fit coupled-cluster states in a fermionic orbital space.
Start with [`reference_state`](@ref) and [`cluster_amplitudes`](@ref).
For tensor-only work, use `ClusterAnsatz.init_nmo!(occupied, virtual)`.
"""
module ClusterAnsatz

include("CoupledCluster.jl")
using .CoupledCluster

# Keep the same function and array bindings for the numerical experiment drivers.
import .CoupledCluster: init!, init_nmo!, N_occ, N_vir, ref, build_MP2_t2,
    CC_fit_SDTQ_normed, CC_fit_SD_SDTQ_term_sampled_normed,
    CC_fit_sqrt_ABD_SD_SDTQ_normed, CC_loss_SD_SDTQ_term_sampled_normed,
    CC_loss_sqrt_ABD_SD_SDTQ, CC_loss_sqrt_ABD_SD_SDTQ_normed

# The underlying counters use uninitialized Ref{Int} storage. A zero value
# lets the public interface reject calls made before orbital setup.
function __init__()
    N_occ[] = 0
    N_vir[] = 0
    return nothing
end

export reference_state, cluster_amplitudes
export excite, excite_spinR, number, init_excite_cache, randn_amps,
    build_T, build_expT_state, build_target_state, CI_extract_amps, CI_RMSE_per_excite,
    CI_reverse_occ_vir, reverse_opr, im_evo, im_approx_evo
export CC_anal_SD, CC_anal_SDT, CC_anal_SDTQ, CC_fit_SDTQ,
    CC_fit_SDT_SDTQ_term_sampled, CC_fit_SD_SDTQ_CC_sampled,
    CC_fit_SD_SDTQ_CI_sampled, CC_fit_SD_SDTQ_term_sampled,
    CC_fit_sqrt_ABD_SD_SDTQ, CC_fit_sqrt_D_SD_SDTQ,
    CC_loss_SDT_SDTQ, CC_loss_SD_SDTQ, CC_loss_SD_SDTQ_normed,
    CC_loss_SD_SDTQ_term_sampled, CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed,
    gen_SDTQ_sampled_indices
export read_GHF, read_MP2, read_CCSD, read_DF, load_FCIJulia, gen_Hamiltonian,
    energy_Rayleigh, energy_bivar, energy_HF, energy_CC, energy_CCSD, energy_MP2,
    energy_gap, build_MP2_t2, Laplace_inv_x, LAPLACE_INV_X_PARAMS, t2_Laplace_denom,
    t2_Cholesky_Laplace_decomp, t2_DF_Laplace_decomp
export CPD_fit, CPD_als_fit, t2_CPD_fit_decomp, order4_Cholesky_decomp,
    t2_Cholesky_Cholesky_decomp, t2_DF_Cholesky_decomp, t2_EVD_CPD_decomp,
    t2_EVD_Tucker_CPD_decomp, t2_contract_AB_D, t2_contract_A_B, t2_contract_A_B_D,
    t2_opt_ABD_fit, t2_sqrt_CPD_SVD_decomp, t2_sqrt_CPD_decomp,
    t2_sqrt_g_contract, t2_sqrt_g_contract_AB_D, t2_sqrt_g_contract_A_B,
    t2_sqrt_g_contract_A_B_D, im_approx_evo_sqrt_CPD_decomp

"""
    reference_state(occupied, virtual)

Initialize a small spin-orbital system and return its Slater reference vector.
The first `occupied` spin orbitals are filled. The returned vector has length
`2^(occupied + virtual)` and can be modified independently of the stored reference.

Orbital counts and operator caches are shared within a Julia process. Finish
working with one system before initializing a different one.
"""
function reference_state(occupied::Int, virtual::Int)
    occupied > 0 && virtual > 0 ||
        throw(ArgumentError("occupied and virtual counts must both be positive"))
    occupied < 8 * sizeof(Int) - 1 - virtual ||
        throw(ArgumentError("Fock-space dimension exceeds the range of Int"))
    return copy(last(init!(occupied, virtual)))
end

"""
    cluster_amplitudes(c1, c2[, c3[, c4]])

Convert intermediate-normalized configuration-interaction coefficients to
connected cluster amplitudes through doubles, triples or quadruples. Supply
the tensors in ascending excitation rank, with a reference coefficient of one.
Each rank-r tensor has r occupied axes followed by r virtual axes. Within each
group, only strictly increasing index tuples contribute.

Initialize the orbital counts with [`reference_state`](@ref) or
`ClusterAnsatz.init_nmo!` first. The returned singles tensor aliases `c1`.
"""
function cluster_amplitudes(c1::AbstractMatrix{T}, c2::AbstractArray{T},
                            higher::AbstractArray{T}...) where {T<:Number}
    length(higher) <= 2 || throw(ArgumentError("supply two to four excitation tensors"))
    no, nv = N_occ[], N_vir[]
    no > 0 && nv > 0 || throw(ArgumentError("initialize the orbital counts first"))
    coeffs = (c1, c2, higher...)
    Base.require_one_based_indexing(coeffs...)
    for (r, c) in enumerate(coeffs)
        expected = (ntuple(_ -> no, r)..., ntuple(_ -> nv, r)...)
        size(c) == expected ||
            throw(DimensionMismatch("expected c$r to have size $expected, got $(size(c))"))
    end
    isempty(higher) && return CC_anal_SD(c1, c2)
    length(higher) == 1 && return CC_anal_SDT(coeffs...)
    return CC_anal_SDTQ(coeffs...)
end

end
