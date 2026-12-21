"""Matched CCSD-analysis trajectory for the rank/sampling comparison.

This is the categorical ``0% sampling`` endpoint requested for the figure: no
sampled fitting loss is optimized.  After every imaginary-time step, singles
and doubles are obtained by CCSD analysis of the propagated CI coefficients.
The Hamiltonian, FCI reference, initial physical state, and dense fixed-particle
sector exponential are shared with the controlled low-rank/subsampling runs.
"""

include(joinpath(@__DIR__, "..", "evolution", "evolve_normalized.jl"))


function atomic_csv_write(path, frame)
    mkpath(dirname(path))
    temporary = tempname(dirname(path))
    CSV.write(temporary, frame)
    mv(temporary, path; force=true)
    return nothing
end


function write_analysis_checkpoint(
    trace_path,
    checkpoint_path,
    trace_df,
    state,
    last_energy,
    completed_iteration,
    cumulative_analysis_time,
    molecule,
    mode,
    step_size,
    hamiltonian_fingerprint,
    initialization_fingerprint,
)
    atomic_csv_write(trace_path, trace_df)
    mkpath(dirname(checkpoint_path))
    temporary = tempname(dirname(checkpoint_path))
    jldsave(
        temporary;
        state,
        last_energy,
        completed_iteration,
        cumulative_analysis_time,
        molecule,
        mode,
        step_size,
        hamiltonian_fingerprint,
        initialization_fingerprint,
        method="CCSD analysis",
    )
    mv(temporary, checkpoint_path; force=true)
    return nothing
end


function analysis_main()
    molecule = get(ENV, "IMEVO_MOL_NAME", "LiH")
    haskey(DEFAULT_RANKS, molecule) ||
        error("IMEVO_MOL_NAME must be LiH, H2O, or H4; got $molecule")
    mode = uppercase(strip(get(ENV, "IMEVO_MODE", "HF")))
    mode == "HF" || error("Matched CCSD analysis currently requires IMEVO_MODE=HF")

    postfix = get(ENV, "IMEVO_MOL_POSTFIX", "")
    results_dir = abspath(normpath(get(
        ENV,
        "IMEVO_RESULTS_DIR",
        joinpath(EVOLUTION_ROOT, "results", "sampling", "fig04", molecule, "analysis", "q_0"),
    )))
    state_dir = abspath(normpath(get(
        ENV,
        "IMEVO_STATE_DIR",
        joinpath(EVOLUTION_ROOT, "build", "sampling", "fig04", molecule, "analysis", "q_0"),
    )))
    steps = env_int("IMEVO_STEPS", DEFAULT_STEPS[molecule])
    step_size = env_float("IMEVO_STEP_SIZE", 0.05)
    energy_tolerance = env_float("IMEVO_ENERGY_TOL", 0.0)
    checkpoint_every = env_int("IMEVO_CHECKPOINT_EVERY", 5)
    log_every = env_int("IMEVO_LOG_EVERY", 10)
    resume = env_bool("IMEVO_RESUME", true)
    cpd_max_iter = env_int("IMEVO_CPD_MAX_ITER", 20000)
    initialization_seed = env_int("IMEVO_INITIALIZATION_SEED", DEFAULT_SEED)
    initialization_rank = env_int(
        "IMEVO_INITIALIZATION_RANK",
        DEFAULT_SELECTED_RANKS[molecule],
    )
    initialization_cache_dir = abspath(normpath(get(
        ENV,
        "IMEVO_INITIALIZATION_CACHE_DIR",
        joinpath(state_dir, "_shared_initialization"),
    )))
    comparison_floor_eps = env_float("IMEVO_FLOOR_EPS", 0.0)
    steps >= 1 || error("IMEVO_STEPS must be positive")
    step_size > 0 || error("IMEVO_STEP_SIZE must be positive")
    energy_tolerance >= 0 || error("IMEVO_ENERGY_TOL must be nonnegative")

    h5_path = joinpath(EVOLUTION_INPUTS, "$(molecule)_DF$(postfix).h5")
    _, ne, h_mo, g_mo, mo_energy, e_nuc, t2, df_tensor = read_DF(h5_path)
    nmo = size(h_mo, 1)
    n_occ = ne
    n_vir = nmo - ne
    _, _, _, _, _, _, _, _, ref = ClusterAnsatz.init!(n_occ, n_vir)
    full_rank = n_occ * n_vir
    1 <= initialization_rank <= full_rank ||
        error("IMEVO_INITIALIZATION_RANK must lie in 1:$full_rank")

    hamiltonian_path = joinpath(
        EVOLUTION_CACHE_DIR,
        "$(molecule)_GHF_DF_H_fingerprinted$(postfix).jld2",
    )
    H, hamiltonian_fingerprint = load_or_build_hamiltonian(
        h_mo,
        g_mo,
        e_nuc,
        ne,
        h5_path,
        hamiltonian_path,
    )
    # Match the formal comparison runs: H may remain sparse, but exp(T)*v is
    # evaluated with a dense matrix/vector in the fixed-electron sector.
    H = sparse(H)
    rref = Vector{Float64}(real.(ref))
    sector_indices = electron_sector_indices(H, ne)

    fci_path = abspath(normpath(get(
        ENV,
        "IMEVO_FCI_PATH",
        joinpath(EVOLUTION_INPUTS, "$(molecule)_FCI.jld2"),
    )))
    ground_state, fci_ground_energy, fci_residual =
        load_or_build_ground_state(H, e_nuc, ne, sector_indices, fci_path)
    state_error_cache = CIRMSERankCache(ground_state; max_excite=min(4, n_occ, n_vir))
    isapprox(
        fci_ground_energy,
        EXPECTED_FCI_ENERGIES[molecule];
        atol=1.0e-8,
        rtol=1.0e-10,
    ) || error(
        "FCI energy $fci_ground_energy does not match the expected geometry for $molecule",
    )

    L_ERI = df_tensor[1:n_occ, (n_occ + 1):(n_occ + n_vir), :]
    L_t2 = t2_DF_Laplace_decomp(df_tensor, mo_energy)
    initialization_config = (;
        initialization_seed,
        step_size,
        cpd_max_iter,
        initialization_cache_dir,
    )
    initialization_fingerprint = lowrank_initialization_fingerprint(
        initialization_config,
        molecule,
        mode,
        initialization_rank,
        hamiltonian_fingerprint,
    )

    stem = "$(molecule)_analysis"
    trace_path = joinpath(results_dir, stem * "_trace.csv")
    config_path = joinpath(results_dir, stem * "_config.csv")
    checkpoint_path = joinpath(state_dir, stem * "_checkpoint.jld2")

    if resume && isfile(trace_path) && isfile(checkpoint_path)
        saved = load(checkpoint_path)
        for (key, expected) in (
            "molecule" => molecule,
            "mode" => mode,
            "step_size" => step_size,
            "hamiltonian_fingerprint" => hamiltonian_fingerprint,
            "initialization_fingerprint" => initialization_fingerprint,
            "method" => "CCSD analysis",
        )
            haskey(saved, key) || error("Checkpoint lacks $key: $checkpoint_path")
            saved[key] == expected || error("Checkpoint $key mismatch: $checkpoint_path")
        end
        state = Vector{Float64}(real.(saved["state"]))
        last_energy = Float64(saved["last_energy"])
        completed_iteration = Int(saved["completed_iteration"])
        cumulative_analysis_time = Float64(saved["cumulative_analysis_time"])
        trace_df = CSV.read(trace_path, DataFrame)
        nrow(trace_df) == completed_iteration ||
            error("Trace/checkpoint iteration mismatch for $trace_path")
    else
        initialization_cache = Dict{Tuple{String,Int},Any}()
        initialization_lock = ReentrantLock()
        initialization = load_or_build_lowrank_initialization(
            molecule,
            mode,
            initialization_rank,
            initialization_config,
            rref,
            H,
            t2,
            L_t2,
            L_ERI,
            h_mo,
            mo_energy,
            sector_indices,
            hamiltonian_fingerprint,
            initialization_cache,
            initialization_lock,
        )
        state = Vector{Float64}(real.(initialization[1]))
        last_energy = Float64(real(dot(state, H * state) / dot(state, state)) + e_nuc)
        completed_iteration = 0
        cumulative_analysis_time = 0.0
        trace_df = DataFrame(
            Iteration=Int[],
            Energy=Float64[],
            EnergyError=Float64[],
            EnergyStep=Float64[],
            CI_RMSE_per_excite=Float64[],
            AnalysisTime=Float64[],
            CumulativeAnalysisTime=Float64[],
            Method=String[],
            SamplingPercentLabel=Float64[],
        )
    end

    config_df = DataFrame([(
        Molecule=molecule,
        Method="CCSD analysis",
        DisplayLabel="0% sampling",
        SamplingSemantics="no sampled fitting objective; CCSD analysis of CI singles/doubles",
        PerformsFitting=false,
        Parameterization="analysis",
        FullRank=full_rank,
        Rank=missing,
        Steps=steps,
        StepSize=step_size,
        ComparisonFloorEps=comparison_floor_eps,
        InitializationRank=initialization_rank,
        InitializationSeed=initialization_seed,
        InitializationFingerprint=initialization_fingerprint,
        InitializationCacheDir=initialization_cache_dir,
        HamiltonianPath=hamiltonian_path,
        HamiltonianFingerprint=hamiltonian_fingerprint,
        HamiltonianStorage=string(typeof(H)),
        ExpMatrixStorage="dense fixed-electron-number sector",
        ExpSectorDimension=length(sector_indices),
        FCIStatePath=fci_path,
        FCIGroundEnergy=fci_ground_energy,
        FCIResidual=fci_residual,
        StateErrorMetric="CI_RMSE_per_excite",
        JuliaThreads=nthreads(),
        BLASThreads=BLAS.get_num_threads(),
    )])
    atomic_csv_write(config_path, config_df)

    for iteration in (completed_iteration + 1):steps
        analysis_start = time_ns()
        state = im_approx_evo(step_size, H, state)
        reference_coefficient = Float64(real(dot(rref, state)))
        propagated_norm = norm(state)
        abs(reference_coefficient) > sqrt(eps(Float64)) * propagated_norm ||
            error("CCSD analysis encountered a near-zero reference coefficient")
        _, c_s, c_d = CI_extract_amps(state, 2; inter_norm=true)
        t_s, t_d = CC_anal_SD(c_s, c_d)
        state = build_expT_state_dense_sector(rref, sector_indices, t_s, t_d)
        analysis_time = (time_ns() - analysis_start) / 1.0e9
        cumulative_analysis_time += analysis_time

        state_norm2 = Float64(real(dot(state, state)))
        isfinite(state_norm2) && state_norm2 > 0.0 ||
            error("CCSD analysis produced an invalid state norm")
        energy = Float64(real(dot(state, H * state)) / state_norm2 + e_nuc)
        energy_step = abs(energy - last_energy)
        energy_error = abs(energy - fci_ground_energy)
        ci_rmse = ClusterAnsatz.CI_RMSE_per_excite(state_error_cache, state)
        push!(
            trace_df,
            (
                iteration,
                energy,
                energy_error,
                energy_step,
                ci_rmse,
                analysis_time,
                cumulative_analysis_time,
                "CCSD analysis",
                0.0,
            ),
        )
        last_energy = energy

        if iteration == 1 || iteration % log_every == 0
            @info "Matched CCSD-analysis progress" molecule iteration energy energy_error ci_rmse analysis_time
        end
        converged = energy_step < energy_tolerance
        if iteration % checkpoint_every == 0 || iteration == steps || converged
            write_analysis_checkpoint(
                trace_path,
                checkpoint_path,
                trace_df,
                state,
                last_energy,
                iteration,
                cumulative_analysis_time,
                molecule,
                mode,
                step_size,
                hamiltonian_fingerprint,
                initialization_fingerprint,
            )
        end
        if converged
            break
        end
    end

    final_iteration = Int(trace_df[end, "Iteration"])
    final_df = DataFrame([(
        Molecule=molecule,
        Method="CCSD analysis",
        DisplayLabel="0% sampling",
        Iteration=final_iteration,
        Energy=Float64(trace_df[end, "Energy"]),
        EnergyError=Float64(trace_df[end, "EnergyError"]),
        CI_RMSE_per_excite=Float64(trace_df[end, "CI_RMSE_per_excite"]),
        CumulativeAnalysisTime=Float64(trace_df[end, "CumulativeAnalysisTime"]),
    )])
    atomic_csv_write(joinpath(results_dir, stem * "_final_res.csv"), final_df)
    @info "Completed matched CCSD analysis" molecule final_iteration trace_path
end


abspath(PROGRAM_FILE) == (@__FILE__) && analysis_main()
