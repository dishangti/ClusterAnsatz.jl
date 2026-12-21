# Original independent CP fits for the LiH and H4 sweeps.
# Run from the repository root with --project=experiments. See docs/mp2.md.
using LinearAlgebra, Random, ClusterAnsatz, CSV, DataFrames
using Base.Threads
using ProgressLogging, TerminalLoggers
import Logging: global_logger

BLAS.set_num_threads(1)
global_logger(TerminalLogger())

length(ARGS) in (1, 2) || error("Usage: $(basename(@__FILE__)) LiH|H4 [output_dir]")
const MOL_NAME = ARGS[1]
MOL_NAME in ("LiH", "H4") || error("Choose LiH or H4")
const SEED = 20261219  # The original runs did not record the seed.

function main()
    input_dir = get(ENV, "MP2_H5_DIR", joinpath(@__DIR__, "..", "..", "build", "inputs"))
    h5_file_path = joinpath(input_dir, "$(MOL_NAME)_ccpvtz_DF.h5")
    @info "Loading MP2 data from $h5_file_path ..."
    name, ne, h_mo, g_mo, mo_energy, e_nuc, t_d, df = read_DF(h5_file_path)
    N_occ = ne
    N_vir = size(h_mo, 1) - ne
    nmo = size(h_mo, 1)
    @info "Molecule name: $name"
    @info "Number of electrons: $ne"
    @info "Number of molecular orbitals: $nmo"
    @info "Nuclear repulsion energy: $e_nuc Ha"

    ClusterAnsatz.init_nmo!(N_occ, N_vir)
    full_rank = round(Int, N_occ * N_vir)
    ranks = vcat(collect(10:10:full_rank), full_rank)
    ranks = unique(ranks)
    t2_errs = Vector{Float64}(undef, length(ranks))
    MP2_energy_errs = Vector{Float64}(undef, length(ranks))
    MP2_energies = Vector{Float64}(undef, length(ranks))
    MP2_energy = energy_MP2(h_mo, g_mo, t_d) + e_nuc
    @info "MP2 Energy: $MP2_energy Ha"

    L_t2 = t2_DF_Laplace_decomp(df, mo_energy)
    t2_approx = t2_sqrt_g_contract(L_t2)
    energy_approx = energy_MP2(h_mo, g_mo, t2_approx) + e_nuc
    @info "DF-Laplace-CPD t2 approximation:"
    @info "L matrix rank: $(size(L_t2, 2))"
    @info "Best Max Abs Err: $(maximum(abs.(t_d - t2_approx)))"
    @info "Best Max Rel Err: $(maximum(abs.(t_d - t2_approx)) / maximum(abs.(t_d)))"
    @info "Best L2 Rel Err: $(norm(t_d - t2_approx) / norm(t_d))"
    @info "Best MP2 Energy Err: $(abs(energy_approx - MP2_energy) / abs(MP2_energy))"

    work_total = length(ranks)
    work_done = Threads.Atomic{Int}(0)
    @withprogress name="CPD test" begin
        @threads for i in eachindex(ranks)
            rank = ranks[i]
            Random.seed!(SEED + rank)

            @info "T $(threadid()) Testing CPD rank = $rank ..."
            A, B, D = t2_sqrt_CPD_decomp(L_t2, rank; show_trace=true, show_every=1000, max_iter=20000, dloss_rtol=1e-6, loss_rtol=1e-8)
            @info "T $(threadid()) Decomposition done."
            local t2_approx = t2_sqrt_g_contract_A_B_D(A, B, D)
            @info "T $(threadid()) t2 contraction done."

            t2_err = norm(t_d - t2_approx) / norm(t_d)

            MP2_energy_rec = energy_MP2(h_mo, g_mo, t2_approx) + e_nuc
            MP2_energy_err = abs(MP2_energy_rec - MP2_energy) / abs(MP2_energy)
            @info "T $(threadid()) MP2 Energy error rank $rank: $MP2_energy_err"

            @info "T $(threadid()) t2 error rank $rank: $t2_err"
            t2_errs[i] = t2_err
            MP2_energy_errs[i] = MP2_energy_err
            MP2_energies[i] = MP2_energy_rec

            old = Threads.atomic_add!(work_done, 1)
            @logprogress (old + 1) / work_total
        end
    end
    df = DataFrame(Rank=ranks, t2_err=t2_errs, Energy=MP2_energies, Energy_err=MP2_energy_errs)

    outdir = mkpath(get(ARGS, 2, joinpath(@__DIR__, "..", "..", "build", "mp2")))
    CSV.write(joinpath(outdir, "fig07_cpd_$(MOL_NAME).csv"), df)
end

main()
