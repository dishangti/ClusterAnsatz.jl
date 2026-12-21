using Pkg
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
Pkg.activate(joinpath(ROOT, "experiments"))
include("sampling_paths.jl")
using SparseArrays, LinearAlgebra
BLAS.set_num_threads(1)
using ClusterAnsatz
using OptimizationOptimJL
using Base.Threads
using Random
using Statistics, DataFrames, CSV, JLD2
using ProgressLogging, TerminalLoggers
using Dates
using ArgParse
using Crayons, Printf
import Logging: global_logger

global_logger(TerminalLogger())

function parse_commandline()
    s = ArgParseSettings(description="Run Coupled Cluster simulations with configurable parameters.")

    @add_arg_table! s begin
        "--n_trials"
            help = "The number of trials to execute."
            arg_type = Int
            default = 20
        "--eps_step"
            help = "The step size for the epsilon values, from 0 to 1."
            arg_type = Float64
            default = 0.1
        "--eps_min"
            help = "The minimum epsilon value."
            arg_type = Float64
            default = 0.0
        "--eps_max"
            help = "The maximum epsilon value."
            arg_type = Float64
            default = 1.0
        "--sample_ratios"
            help = "A list of four floating-point numbers for sample ratios."
            arg_type = Float64
            nargs = 4 # Expect exactly 4 values
            default = [1.0, 1.0, 0.8, 0.8]
        "--N_occ"
            help = "Number of occupied orbitals."
            arg_type = Int
            default = 5
        "--N_vir"
            help = "Number of virtual orbitals."
            arg_type = Int
            default = 8
        "--scaling"
            help = "Whether to apply unbiased scaling."
            arg_type = Bool
            default = false
        "--rand_seed"
            help = "Random seed for reproducibility."
            arg_type = Int
            default = 42
    end

    return parse_args(s)
end

@inline function format_elapsed(start_time)
    elapsed = now() - start_time
    total_seconds = Dates.value(elapsed) ÷ 1000
    days  = total_seconds ÷ 86400
    hours = (total_seconds % 86400) ÷ 3600
    mins  = (total_seconds % 3600) ÷ 60
    secs  = total_seconds % 60

    if days == 0
        return @sprintf("%02d:%02d:%02d", hours, mins, secs)
    else
        return @sprintf("%d:%02d:%02d:%02d", days, hours, mins, secs)
    end
end

function main()
    # Parse command line arguments
    parsed_args = parse_commandline()
    N_TRIAL = parsed_args["n_trials"]
    EPS_STEP = parsed_args["eps_step"]
    EPS_MIN = parsed_args["eps_min"]
    EPS_MAX = parsed_args["eps_max"]
    N_occ = parsed_args["N_occ"]
    N_vir = parsed_args["N_vir"]
    IS_SCALING = parsed_args["scaling"]
    RANDOM_SEED = parsed_args["rand_seed"]
    SAMPLE_RATIOS = Tuple(parsed_args["sample_ratios"])
    T_EPS_VALS = collect(EPS_MIN:EPS_STEP:EPS_MAX)
    @info "Starting with the following parameters:"
    @info "Occ num: $N_occ, Vir num: $N_vir"
    @info "Trials: $N_TRIAL"
    @info "Random seed: $RANDOM_SEED"
    @info "eps min: $EPS_MIN, eps max: $EPS_MAX, eps step: $EPS_STEP"
    @info "Sample ratios: $SAMPLE_RATIOS"
    @info "Unbiased scaling: $IS_SCALING"
    @info "Number of threads: $(nthreads())"

    N_occ, N_vir, N_space, N, spinR, dim, opr, vac, ref = ClusterAnsatz.init!(N_occ, N_vir)
    @info "Quantum system initialized."

    # Preheat for cache
    init_excite_cache(4)
    @info "Preheat complete."

    target_states = Vector{SparseVector{ComplexF64}}(undef, length(T_EPS_VALS))
    # rec_states = Matrix{SparseVector{ComplexF64}}(undef, N_TRIAL, length(T_EPS_VALS))
    # t_s_tensors = Matrix{Array{ComplexF64,2}}(undef, N_TRIAL, length(T_EPS_VALS))
    # t_d_tensors = Matrix{Array{ComplexF64,4}}(undef, N_TRIAL, length(T_EPS_VALS))
    sample_errors = Matrix{Float64}(undef, N_TRIAL, length(T_EPS_VALS))
    mean_sample_error = zeros(Float64, length(T_EPS_VALS))
    std_sample_error = zeros(Float64, length(T_EPS_VALS))


    yellow = Crayon(foreground = :yellow)

    Random.seed!(RANDOM_SEED)
    t_s, t_d, t_t = randn_amps(3)
    T1T2 = build_T(t_s, t_d)
    work_total = length(T_EPS_VALS)
    work_done = Threads.Atomic{Int}(0)
    @withprogress name="Prep." begin
        @threads for idx in eachindex(T_EPS_VALS)
            T_eps = T_EPS_VALS[idx]
            t_t_eps = t_t * T_eps
            T3 = build_T(t_t_eps)
            target_state = build_expT_state(T1T2+T3, ref)
            target_states[idx] = sparse(target_state)
            old = Threads.atomic_add!(work_done, 1)
            @logprogress (old + 1) / work_total
        end
    end

    work_total = N_TRIAL * length(T_EPS_VALS)
    work_done = Threads.Atomic{Int}(0)
    start_time = now()
    @withprogress name="Fitting" begin
        for trial in 1:N_TRIAL
            Random.seed!(RANDOM_SEED+trial)
            sampled_indices = gen_SDTQ_sampled_indices(SAMPLE_RATIOS)
            @info "Random amplitudes generated."

            @threads for idx in eachindex(T_EPS_VALS)
                T_eps = T_EPS_VALS[idx]
                @info "Thread=$(threadid()) trial=$trial eps=$T_eps started."

                target_state = Array(target_states[idx])
                c0, c_s, c_d, c_t, c_q = CI_extract_amps(target_state, 4)
                @info "Thread=$(threadid()) trial=$trial eps=$T_eps target built."

                _, (r2_s, r2_d)= ClusterAnsatz.CC_fit_SD_SDTQ_term_sampled_normed(BFGS, sampled_indices, (c_s, c_d, c_t, c_q); scaling = IS_SCALING)
                @info "Thread=$(threadid()) eps=$T_eps trial=$trial fitted."

                rec2_state = build_expT_state(ref, r2_s, r2_d)
                @info "Thread=$(threadid()) eps=$T_eps trial=$trial recovered."

                # rec_states[trial, idx] = sparse(rec2_state)
                # t_s_tensors[trial, idx] = r2_s
                # t_d_tensors[trial, idx] = r2_d
                sample_errors[trial, idx] = CI_RMSE_per_excite(target_state, rec2_state)
                @info "Thread=$(threadid()) eps=$T_eps trial=$trial finished."

                if isodd(threadid())
                    elapsed_time = format_elapsed(start_time)
                    @info yellow("Elapsed time: $elapsed_time")
                end

                old = Threads.atomic_add!(work_done, 1)
                @logprogress (old + 1) / work_total
                @info "Thread=$(threadid()) eps=$T_eps done"
            end
            @info "Trial=$trial completed."
        end
    end

    for idx in eachindex(T_EPS_VALS)
        mean_sample_error[idx] = mean(sample_errors[:, idx])
        std_sample_error[idx] = std(sample_errors[:, idx])
    end
    avg_df = DataFrame(eps = T_EPS_VALS, mean_sample_error = mean_sample_error,
                   std_sample_error = std_sample_error)

    println("Results:\n", avg_df)

    path = sampling_output(@__FILE__, parsed_args)
    CSV.write(path, avg_df)
    @info "Saved subsampling summary" path
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
