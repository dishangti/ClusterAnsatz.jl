# Figure 3. Use the same input checks, epsilon grid and ranks as the
# unweighted sweep. Its main() runs only when invoked as a separate script.
include("fig09_h4.jl")

function normalized_sweep()
    settings = ArgParseSettings(description="H4 rank-normalized CCSD fit for Figure 3.")
    @add_arg_table! settings begin
        "--rand_seed"
            help = "Base seed for CP-ALS and initial singles in new runs."
            arg_type = Int
            default = 42
        "--output"
            help = "Table of baseline and rank-constrained CI errors."
            arg_type = String
            default = ""
    end
    args = parse_args(settings)
    output = args["output"]
    if isempty(output)
        seed = args["rand_seed"]
        name = seed == 42 ? "fig03_h4.csv" : "fig03_h4_seed$(seed).csv"
        output = joinpath(FITTING_OUTPUT_DIR, name)
    end
    _, ne, h_mo, _, mo_energy, e_nuc, _, df_tensor = read_DF(H4_DF_FILE)
    nmo = size(h_mo, 1)
    n_occ, n_vir, _, _, _, dim, _, _, ref = ClusterAnsatz.init!(ne, nmo - ne)
    n_occ * n_vir == EXPECTED_FULL_RANK || error("Expected full rank 48")
    init_excite_cache(4)

    # The DF orbitals are only for low-rank initialization. This panel uses
    # CI errors for the saved state, so it needs no Hamiltonian or energies.
    source = load_source_state(H4_STATE_FILE, 3, 5, n_occ, nmo)
    source.saved_rank == 4 && length(source.state) == dim || error("Wrong FCI state")
    isapprox(source.e_nuc, e_nuc; atol=1e-8) || error("Nuclear-energy mismatch")
    c0, c_s, c_d, c_t, c_q = CI_extract_amps(source.state, 4; inter_norm=true)
    abs(c0) >= C0_SKIP_TOL || error("Source reference coefficient too small")
    ex_t_s, ex_t_d, ex_t_t, ex_t_q = CC_anal_SDTQ(c_s, c_d, c_t, c_q)
    T_SD = build_T(ex_t_s, ex_t_d)
    T_TQ = build_T(ex_t_t) + build_T(ex_t_q)
    L_ERI = df_tensor[1:n_occ, n_occ+1:nmo, :]

    table = DataFrame(epsilon=DEFAULT_EPS, anal_state_err=similar(DEFAULT_EPS),
                      fit_state_err=similar(DEFAULT_EPS))
    for rank in DEFAULT_RANKS
        table[!, Symbol("rank_$rank")] = similar(DEFAULT_EPS)
    end
    for (index, eps) in enumerate(DEFAULT_EPS)
        @info "Rank-normalized fit" epsilon=eps
        target = build_expT_state(T_SD + T_TQ * eps, ref)
        _, cs, cd, ct, cq = CI_extract_amps(target, 4; inter_norm=true)
        target_ci = (cs, cd, ct, cq)
        anal_s, anal_d = CC_anal_SD(cs, cd)
        anal_state = build_expT_state(build_T(anal_s, anal_d), ref)
        _, (fit_s, fit_d) = ClusterAnsatz.CC_fit_SDTQ_normed(
            BFGS(), 2, target_ci; auto_diff=AutoEnzyme(), max_iter=10_000,
            loss_weights=(1.0, 1.0, 1.0, 1.0), floor_eps=1e-4,
        )
        fit_state = build_expT_state(build_T(fit_s, fit_d), ref)
        table[index, :anal_state_err] = CI_RMSE_per_excite(target, anal_state)
        table[index, :fit_state_err] = CI_RMSE_per_excite(target, fit_state)

        errors = Vector{Float64}(undef, length(DEFAULT_RANKS))
        Threads.@threads :static for idx in eachindex(DEFAULT_RANKS)
            rank = DEFAULT_RANKS[idx]
            # The historical driver reported a seed but never applied it.
            # Seed future runs per (epsilon, rank) as in Figure 9.
            seed = derived_seed(args["rand_seed"], eps, rank)
            Random.seed!(seed)
            A, B, D = im_approx_evo_sqrt_CPD_decomp(L_ERI, h_mo, mo_energy, 0.05, rank)
            Random.seed!(seed + 1)
            ts = randn(Float64, n_occ, n_vir)
            _, (ts, A, B, D) = ClusterAnsatz.CC_fit_sqrt_ABD_SD_SDTQ_normed(
                BFGS(), ts, A, B, D, target_ci; auto_diff=AutoEnzyme(),
                max_iter=5_000, loss_weights=(1.0, 1.0, 1.0, 1.0), floor_eps=1e-4,
            )
            td = t2_sqrt_g_contract_A_B_D(A, B, D)
            state = build_expT_state(build_T(ts, td), ref)
            errors[idx] = CI_RMSE_per_excite(target, state)
        end
        for (rank, error_value) in zip(DEFAULT_RANKS, errors)
            table[index, Symbol("rank_$rank")] = error_value
        end
    end
    atomic_csv_write(output, table)
end

abspath(PROGRAM_FILE) == (@__FILE__) && normalized_sweep()
