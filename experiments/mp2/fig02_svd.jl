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

    L_t2 = t2_DF_Laplace_decomp(df, mo_energy)

    Random.seed!(SEED + N_occ * N_vir)
    A, B, D = t2_sqrt_CPD_decomp(L_t2, N_occ * N_vir; show_trace=true, show_every=1000, max_iter=20000, dloss_rtol=1e-6, loss_rtol=1e-8)
    U, S, V = svd(D)
    ranks = collect(1:size(D, 2))

    t2_errs = Vector{Float64}(undef, length(ranks))
    D_errs = Vector{Float64}(undef, length(ranks))
    MP2_energy_errs = Vector{Float64}(undef, length(ranks))
    MP2_energies = Vector{Float64}(undef, length(ranks))
    MP2_energy = energy_MP2(h_mo, g_mo, t_d) + e_nuc
    @info "MP2 Energy: $MP2_energy Ha"


    work_total = length(ranks)
    work_done = Threads.Atomic{Int}(0)
    @withprogress name="CPD test" begin
        @threads for i in eachindex(ranks)
            rank = ranks[i]
            U_loc = U[:, 1:rank]
            S_loc = S[1:rank]
            V_loc = V[:, 1:rank]
            D_loc = U_loc * Diagonal(S_loc) * V_loc'

            @info "T $(threadid()) Decomposition done."
            t2_approx = t2_sqrt_g_contract_A_B_D(A, B, D_loc)
            @info "T $(threadid()) t2 contraction done."

            t2_err = norm(t_d - t2_approx) / norm(t_d)
            D_err = norm(D - D_loc) / norm(D)

            MP2_energy_rec = energy_MP2(h_mo, g_mo, t2_approx) + e_nuc
            MP2_energy_err = abs(MP2_energy_rec - MP2_energy) / abs(MP2_energy)
            @info "T $(threadid()) MP2 Energy error rank $rank: $MP2_energy_err"

            @info "T $(threadid()) t2 error rank $rank: $t2_err"
            t2_errs[i] = t2_err
            D_errs[i] = D_err
            MP2_energy_errs[i] = MP2_energy_err
            MP2_energies[i] = MP2_energy_rec

            old = Threads.atomic_add!(work_done, 1)
            @logprogress (old + 1) / work_total
        end
    end
    df = DataFrame(Rank=ranks, t2_err=t2_errs, D_err=D_errs, Energy=MP2_energies, Energy_err=MP2_energy_errs)

    outdir = mkpath(get(ARGS, 2, joinpath(@__DIR__, "..", "..", "build", "mp2")))
    CSV.write(joinpath(outdir, "fig02_svd_$(MOL_NAME).csv"), df)
end

main()
