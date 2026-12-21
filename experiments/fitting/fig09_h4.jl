using Pkg
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
Pkg.activate(joinpath(ROOT, "experiments"))

using ArgParse
using CSV
using ClusterAnsatz
using DataFrames
using Dates
using JLD2
using LinearAlgebra
using Optimization: OptimizationFunction, OptimizationProblem, solve
using OptimizationOptimJL
using Printf
using Random
using SHA
using SparseArrays
using TOML
using Base.Threads

const C0_SKIP_TOL = 1e-8
const DEFAULT_EPS = sort(unique(round.(vcat(collect(0.0:0.1:1.0), [0.75, 0.85, 0.95]); digits=12)))
const DEFAULT_RANKS = [6, 12, 20, 30, 40, 48]
const EXPECTED_FULL_RANK = 48
const FITTING_OUTPUT_DIR = get(ENV, "FITTING_OUTPUT_DIR", joinpath(ROOT, "build", "fitting"))
const H4_DF_FILE = joinpath(ROOT, "data", "inputs", "H4_6-31g_angle_3_DF.h5")
const H4_STATE_FILE = joinpath(ROOT, "data", "inputs", "H4_excited_states.jld2")
const RECORD_SCHEMA_VERSION = 4
const LOCK_STALE_GRACE_SECONDS = 30.0
const RETCODE_UNAVAILABLE = "unavailable_from_CC_fit_API"
const LOCKED_FILE_LABELS = (
    "state", "h5", "driver", "fit", "sketch", "utils", "tensor", "project", "manifest",
)

BLAS.set_num_threads(1)

function parse_number_list(::Type{T}, raw::String) where {T<:Number}
    isempty(strip(raw)) && return T[]
    return [parse(T, strip(x)) for x in split(raw, ',')]
end

function parse_commandline()
    settings = ArgParseSettings(
        description="Absolute-loss H4 low-rank CCSD fit used for the paper epsilon sweep.",
    )
    @add_arg_table! settings begin
        "--rand_seed"
            help = "Base random seed. Each (epsilon, rank) has a deterministic derived seed."
            arg_type = Int
            default = 42
        "--objective_mode"
            help = "Fit objective. This paper driver requires absolute."
            arg_type = String
            default = "absolute"
        "--floor_eps"
            help = "Denominator floor for normed validation; ignored for absolute."
            arg_type = Float64
            default = 1e-4
        "--eps_values"
            help = "Comma-separated epsilon values; empty uses 0:0.1:1 plus 0.75,0.85,0.95."
            arg_type = String
            default = ""
        "--ranks"
            help = "Comma-separated CPD ranks; empty uses 6,12,20,30,40,48."
            arg_type = String
            default = ""
        "--fit_max_iter"
            help = "Maximum iterations for each low-rank absolute-loss fit."
            arg_type = Int
            default = 20000
        "--baseline_max_iter"
            help = "Maximum iterations for the unconstrained CCSD absolute-loss fit."
            arg_type = Int
            default = 40000
        "--q0_max_iter"
            help = "Maximum iterations for the actual 0% T/Q-sampling S/D fit."
            arg_type = Int
            default = 40000
        "--output_dir"
            help = "Independent result directory."
            arg_type = String
            default = joinpath(FITTING_OUTPUT_DIR, "fig09")
        "--force"
            help = "Recompute and replace records for the same locked configuration."
            action = :store_true
        "--no_resume"
            help = "Fail if a matching record exists instead of resuming from it."
            action = :store_true
    end
    return parse_args(settings)
end

eps_tag(eps::Real) = replace(string(Float64(eps)), "." => "p", "-" => "m", "+" => "")

function atomic_csv_write(path::String, table)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    CSV.write(tmp, table)
    mv(tmp, path; force=true)
end

function atomic_toml_write(path::String, data::Dict{String,Any})
    mkpath(dirname(path))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        TOML.print(io, data; sorted=true)
    end
    mv(tmp, path; force=true)
end

file_sha256(path::String) = open(path, "r") do io
    bytes2hex(sha256(io))
end

function locked_file_paths(state_path::String, h5_path::String)
    paths = Dict{String,String}(
        "state" => state_path,
        "h5" => h5_path,
        "driver" => @__FILE__,
        "fit" => joinpath(ROOT, "src", "fit.jl"),
        "sketch" => joinpath(ROOT, "src", "sketch.jl"),
        "utils" => joinpath(ROOT, "src", "utils.jl"),
        "tensor" => joinpath(ROOT, "src", "tensor.jl"),
        # Both H4 sweeps use the experiment environment.
        "project" => joinpath(ROOT, "experiments", "Project.toml"),
        "manifest" => joinpath(ROOT, "experiments", "Manifest.toml"),
    )
    for label in LOCKED_FILE_LABELS
        isfile(paths[label]) || error("Missing locked $label input: $(paths[label])")
    end
    return paths
end

locked_file_hashes(paths::Dict{String,String}) =
    Dict(label => file_sha256(paths[label]) for label in LOCKED_FILE_LABELS)

function signature_payload(args, eps_values, ranks, hashes::Dict{String,String})
    float_string(x) = @sprintf("%.17g", Float64(x))
    fields = [
        "schema_version=$RECORD_SCHEMA_VERSION",
        "objective=absolute",
        "molecule=H4",
        "basis=6-31g",
        "r=2",
        "angle=3",
        "state_rank=5",
        "saved_rank=4",
        "full_rank=$EXPECTED_FULL_RANK",
        "eps=$(join(float_string.(eps_values), ','))",
        "ranks=$(join(ranks, ','))",
        "fit_max_iter=$(args["fit_max_iter"])",
        "baseline_max_iter=$(args["baseline_max_iter"])",
        "q0_max_iter=$(args["q0_max_iter"])",
        "q0_baseline=sampled_SD_BFGS_from_zero",
        "sampling_scaling=true",
        "seed=$(args["rand_seed"])",
        "step_size=0.050000000000000003",
    ]
    append!(fields, ["$(label)_sha256=$(hashes[label])" for label in LOCKED_FILE_LABELS])
    return join(fields, ";")
end

function lock_owner(lock_dir::String)
    owner_path = joinpath(lock_dir, "owner.toml")
    isfile(owner_path) || return nothing
    try
        owner = TOML.parsefile(owner_path)
        haskey(owner, "pid") && haskey(owner, "token") || return nothing
        return owner
    catch
        return nothing
    end
end

function process_is_alive(pid::Int)
    pid > 0 || return false
    Sys.isunix() || error("The output-directory lock currently requires a Unix host")
    return ccall(:kill, Cint, (Cint, Cint), Cint(pid), Cint(0)) == 0
end

function acquire_output_lock(output_dir::String, config_signature::String,
                             driver_sha256::String)
    mkpath(output_dir)
    lock_dir = joinpath(output_dir, ".run_lock")
    for _ in 1:16
        acquired = false
        try
            mkdir(lock_dir)
            acquired = true
        catch error
            isdir(lock_dir) || rethrow(error)
        end

        if acquired
            token = "$(getpid())-$(time_ns())"
            owner = Dict{String,Any}(
                "pid" => getpid(),
                "token" => token,
                "created_at" => string(now()),
                "created_unix" => time(),
                "config_signature" => config_signature,
                "driver_sha256" => driver_sha256,
            )
            try
                atomic_toml_write(joinpath(lock_dir, "owner.toml"), owner)
            catch
                isdir(lock_dir) && rm(lock_dir; recursive=true, force=true)
                rethrow()
            end
            return (path=lock_dir, token=token)
        end

        owner = lock_owner(lock_dir)
        lock_age = max(0.0, time() - stat(lock_dir).mtime)
        if owner !== nothing
            owner_pid = try
                Int(owner["pid"])
            catch
                -1
            end
            if process_is_alive(owner_pid)
                error(
                    "Output directory is locked by live pid=$owner_pid " *
                    "(created_at=$(get(owner, "created_at", "unknown"))): $output_dir",
                )
            end
        elseif lock_age < LOCK_STALE_GRACE_SECONDS
            error("Output-directory lock is still being initialized: $lock_dir")
        end

        # The recorded process is gone (or an incomplete lock exceeded the
        # grace period). Rename atomically before deletion so two would-be
        # recoverers cannot both believe they own the same stale directory.
        quarantine = lock_dir * ".stale.$(getpid()).$(time_ns())"
        try
            mv(lock_dir, quarantine; force=false)
            rm(quarantine; recursive=true, force=true)
        catch error
            isdir(lock_dir) || continue
            rethrow(error)
        end
    end
    error("Could not acquire output-directory lock after repeated races: $output_dir")
end

function release_output_lock(lock)
    isdir(lock.path) || return
    owner = lock_owner(lock.path)
    if owner === nothing || get(owner, "token", nothing) != lock.token
        @warn "Refusing to release an output lock not owned by this process" path=lock.path
        return
    end
    rm(lock.path; recursive=true, force=true)
end

function optimizer_iterations(stats, max_iter::Int)
    hasproperty(stats, :iterations) || error("CC fit API returned stats without iterations")
    iterations = Int(getproperty(stats, :iterations))
    0 <= iterations <= max_iter ||
        error("Optimizer reported invalid iteration count $iterations for max_iter=$max_iter")
    return iterations
end

"""Optimize the actual q=0 objective from zero unrestricted S/D amplitudes.

All S/D equations are retained and T/Q equation sets are empty. Sampling
compensation is enabled; empty blocks never evaluate a total/sample ratio.
The analytic cluster decomposition is not used as an initializer or result.
"""
function fit_zero_sampling_baseline(target_ci; max_iter::Int)
    n_occ, n_vir = ClusterAnsatz.N_occ[], ClusterAnsatz.N_vir[]
    singles = [(i, a) for a in 1:n_vir for i in 1:n_occ]
    doubles = [(i, j, a, b) for i in 1:n_occ for j in (i + 1):n_occ
               for a in 1:n_vir for b in (a + 1):n_vir]
    totals = ntuple(r -> binomial(n_occ, r) * binomial(n_vir, r), 4)
    sampled_indices = (
        (singles, doubles, NTuple{6,Int}[], NTuple{8,Int}[]), totals,
    )
    parameters = zeros(Float64, totals[1] + totals[2])
    objective = (u, p) -> ClusterAnsatz.CC_loss_SD_SDTQ_term_sampled(
        u, p.c, p.indices; scaling=true, weights=(1.0, 1.0, 1.0, 1.0),
    )
    loss_parameters = (; c=target_ci, indices=sampled_indices)
    initial_sd_loss = Float64(objective(parameters, loss_parameters))
    problem = OptimizationProblem(
        OptimizationFunction(objective, AutoEnzyme()), parameters, loss_parameters,
    )
    solution = solve(problem, BFGS(); maxiters=max_iter)
    fitted = Vector{Float64}(solution.u)
    t_s = copy(reshape(fitted[1:totals[1]], n_occ, n_vir))
    t_d = zeros(Float64, n_occ, n_occ, n_vir, n_vir)
    for (index, (i, j, a, b)) in enumerate(doubles)
        t_d[i, j, a, b] = fitted[totals[1] + index]
    end
    final_sd_loss = Float64(objective(fitted, loss_parameters))
    full_absolute_loss = Float64(ClusterAnsatz.CC_loss_SD_SDTQ(
        (t_s, t_d), target_ci; weights=(1.0, 1.0, 1.0, 1.0),
    ))
    all(isfinite, (initial_sd_loss, final_sd_loss, full_absolute_loss)) ||
        error("The 0% sampling fit returned a non-finite loss")
    final_sd_loss <= initial_sd_loss + 1e-12 * max(1.0, initial_sd_loss) ||
        error("The 0% sampling fit increased its S/D objective")
    diagnostics = (;
        initial_sd_loss, final_sd_loss, full_absolute_loss,
        actual_iterations=optimizer_iterations(solution.stats, max_iter),
        retcode=string(solution.retcode),
    )
    return diagnostics, (t_s, t_d)
end

function git_value(args...)
    ispath(joinpath(ROOT, ".git")) || return "unavailable"
    try
        return readchomp(Cmd(vcat(["git", "-C", ROOT], collect(String, args))))
    catch
        return "unavailable"
    end
end

function load_source_state(state_path::String, expected_angle::Int, expected_rank::Int,
                           expected_ne::Int, expected_nmo::Int)
    data = JLD2.load(state_path)
    required = ["name", "ne", "nmo", "angle", "e_nuc", "state_ranks",
                "state_energies", "state_total_energies", "state_vectors"]
    missing = filter(k -> !haskey(data, k), required)
    isempty(missing) || error("Missing keys in $state_path: $(join(missing, ", "))")
    data["angle"] == expected_angle || error("State angle mismatch: $(data["angle"]) != $expected_angle")
    data["ne"] == expected_ne || error("State electron-count mismatch: $(data["ne"]) != $expected_ne")
    data["nmo"] == expected_nmo || error("State orbital-count mismatch: $(data["nmo"]) != $expected_nmo")
    1 <= expected_rank <= size(data["state_vectors"], 2) ||
        error("Requested state rank $expected_rank is unavailable")

    state = Vector{Float64}(data["state_vectors"][:, expected_rank])
    return (
        state=state,
        saved_rank=Int(data["state_ranks"][expected_rank]),
        electronic_energy=Float64(data["state_energies"][expected_rank]),
        total_energy=Float64(data["state_total_energies"][expected_rank]),
        e_nuc=Float64(data["e_nuc"]),
        name=String(data["name"]),
    )
end

function build_config(args, eps_values, ranks, output_dir,
                      paths::Dict{String,String}, hashes::Dict{String,String})
    stable = signature_payload(args, eps_values, ranks, hashes)
    signature = bytes2hex(sha256(stable))
    config = Dict{String,Any}(
        "record_schema_version" => RECORD_SCHEMA_VERSION,
        "experiment" => "fig09_h4",
        "objective_mode" => "absolute",
        "loss_definition" => "unweighted sum of squared S/D/T/Q CI residuals",
        "evaluation_metric" => "CI_RMSE_per_excite",
        "plot_metric" => "sqrt(final_absolute_loss) / target_norm",
        "molecule" => "H4",
        "basis" => "6-31g",
        "program2_r" => 2.0,
        "program2_angle" => 3,
        "program2_state_rank" => 5,
        "expected_saved_rank" => 4,
        "full_rank" => EXPECTED_FULL_RANK,
        "eps_values" => Float64.(eps_values),
        "ranks" => Int.(ranks),
        "fit_max_iter" => args["fit_max_iter"],
        "baseline_max_iter" => args["baseline_max_iter"],
        "q0_max_iter" => args["q0_max_iter"],
        "q0_baseline" => "sampled_SD_BFGS_from_zero",
        "sampling_scaling" => true,
        "rand_seed" => args["rand_seed"],
        "floor_eps" => args["floor_eps"],
        "step_size" => 0.05,
        "loss_weights" => [1.0, 1.0, 1.0, 1.0],
        "randomness" => "task-local RNG is reseeded before CP-ALS and singles initialization for every (epsilon, rank)",
        "seed_formula" => "decomposition_seed = rand_seed + 100003*round(Int,1000*epsilon) + 1009*rank; singles_seed = decomposition_seed + 1",
        "hamiltonian_storage" => "not constructed (the paper panel is CI-only)",
        "h5_usage" => "DF/Laplace low-rank initialization only",
        "expv_input" => "dense Vector",
        "optimizer_stats" => "actual iterations are recorded from OptimizationStats",
        "optimizer_retcode" => "unavailable because the current CC_fit APIs return OptimizationStats and amplitudes, not the SciML solution retcode",
        "final_loss_validation" => "full unweighted absolute S/D/T/Q loss independently recomputed from returned amplitudes",
        "output_dir" => output_dir,
        "signature_payload" => stable,
        "signature" => signature,
    )
    for label in LOCKED_FILE_LABELS
        config["$(label)_file"] = relpath(paths[label], ROOT)
        config["$(label)_sha256"] = hashes[label]
    end
    return config
end

function prepare_metadata(output_dir::String, config::Dict{String,Any},
                          paths::Dict{String,String})
    mkpath(output_dir)
    config_path = joinpath(output_dir, "config.toml")
    resumed = isfile(config_path)
    if isfile(config_path)
        old = TOML.parsefile(config_path)
        if old != config
            changed = sort(collect(union(
                Set(keys(old)), Set(keys(config)),
            )))
            changed = filter(key -> get(old, key, nothing) != get(config, key, nothing), changed)
            error(
                "Existing output is locked to a different configuration (changed: " *
                join(changed, ", ") * "). Use a new --output_dir; --force only " *
                "recomputes records under the identical locked configuration.",
            )
        end
    else
        atomic_toml_write(config_path, config)
    end

    timestamp = Dates.format(now(), dateformat"yyyymmdd_HHMMSS")
    provenance = Dict{String,Any}(
        "created_at" => string(now()),
        "resume" => resumed,
        "julia_version" => string(VERSION),
        "julia_threads" => nthreads(),
        "script" => basename(@__FILE__),
        "script_sha256" => file_sha256(@__FILE__),
        "objective_mode" => config["objective_mode"],
        "full_rank" => config["full_rank"],
        "rand_seed" => config["rand_seed"],
        "git_commit" => git_value("rev-parse", "HEAD"),
        "git_tracked_changes" => git_value("status", "--porcelain", "--untracked-files=no"),
        "config_signature" => config["signature"],
    )
    for label in LOCKED_FILE_LABELS
        provenance["$(label)_file"] = config["$(label)_file"]
        provenance["$(label)_sha256"] = file_sha256(paths[label])
    end
    atomic_toml_write(
        joinpath(output_dir, "provenance_$(timestamp)_pid$(getpid()).toml"), provenance,
    )
end

function verify_locked_files(config::Dict{String,Any}, paths::Dict{String,String})
    for label in LOCKED_FILE_LABELS
        current_sha = file_sha256(paths[label])
        current_sha == config["$(label)_sha256"] ||
            error("Locked $label file changed during/resumed after setup: $(paths[label])")
    end
end

function derived_seed(base_seed::Int, eps::Real, rank::Int)
    eps_code = round(Int, 1000 * Float64(eps))
    return base_seed + 100_003 * eps_code + 1_009 * rank
end

function rank_path(output_dir::String, eps::Float64, rank::Int)
    return joinpath(output_dir, "records", "epsilon_$(eps_tag(eps))_rank_$(rank).csv")
end

function baseline_path(output_dir::String, eps::Float64)
    return joinpath(output_dir, "records", "epsilon_$(eps_tag(eps))_baselines.csv")
end

function require_columns(frame::DataFrame, required, path::String)
    wanted = Set(Symbol.(required))
    actual = Set(propertynames(frame))
    missing = sort(collect(setdiff(wanted, actual)))
    extra = sort(collect(setdiff(actual, wanted)))
    isempty(missing) && isempty(extra) || error(
        "Record schema mismatch in $path: missing=$(join(missing, ", ")), " *
        "extra=$(join(extra, ", "))",
    )
end

same_float(x, y) = isapprox(Float64(x), Float64(y); atol=1e-12, rtol=0.0)

function validate_record_hashes(row, config::Dict{String,Any}, path::String)
    for label in LOCKED_FILE_LABELS
        column = Symbol("$(label)_sha256")
        String(row[column]) == config[String(column)] ||
            error("$(uppercase(label)) hash mismatch in $path")
    end
end

function validate_baseline_record(path::String, eps::Float64, config::Dict{String,Any})
    frame = CSV.read(path, DataFrame)
    required = [
        :record_schema_version, :epsilon, :objective_mode, :full_rank,
        :q0_state_error, :fit_state_error, :baseline_max_iter, :rand_seed,
        :q0_final_absolute_loss, :fit_final_absolute_loss,
        :q0_sample_ratio, :q0_scaling, :q0_max_iter,
        :q0_initial_sd_loss, :q0_final_sd_loss, :q0_actual_iterations, :q0_retcode,
        :fit_actual_iterations, :fit_retcode, :config_signature,
    ]
    append!(required, [Symbol("$(label)_sha256") for label in LOCKED_FILE_LABELS])
    require_columns(frame, required, path)
    nrow(frame) == 1 || error("Baseline record must contain exactly one row: $path")
    row = frame[1, :]
    row.record_schema_version == RECORD_SCHEMA_VERSION || error("Record schema mismatch: $path")
    same_float(row.epsilon, eps) || error("Baseline epsilon mismatch in $path")
    lowercase(String(row.objective_mode)) == "absolute" || error("Non-absolute record: $path")
    row.full_rank == config["full_rank"] || error("Full-rank mismatch in $path")
    row.baseline_max_iter == config["baseline_max_iter"] || error("Iteration mismatch in $path")
    row.q0_max_iter == config["q0_max_iter"] || error("0% budget mismatch in $path")
    row.q0_sample_ratio == 0.0 && row.q0_scaling == true ||
        error("Invalid 0% sampling policy in $path")
    row.rand_seed == config["rand_seed"] || error("Seed mismatch in $path")
    String(row.config_signature) == config["signature"] || error("Signature mismatch in $path")
    validate_record_hashes(row, config, path)
    all(isfinite, [row.q0_state_error, row.fit_state_error]) ||
        error("Non-finite baseline error in $path")
    all(x -> x >= 0, [row.q0_state_error, row.fit_state_error]) ||
        error("Negative baseline error in $path")
    losses = [row.q0_final_absolute_loss, row.fit_final_absolute_loss,
              row.q0_initial_sd_loss, row.q0_final_sd_loss]
    all(isfinite, losses) ||
        error("Non-finite baseline final loss in $path")
    all(x -> x >= 0, losses) ||
        error("Negative baseline final loss in $path")
    row.q0_final_sd_loss <= row.q0_initial_sd_loss +
        1e-12 * max(1.0, row.q0_initial_sd_loss) ||
        error("0% sampling fit increased the S/D objective in $path")
    row.q0_final_sd_loss <= row.q0_final_absolute_loss + 1e-12 ||
        error("0% S/D monitor exceeds full loss in $path")
    0 <= row.q0_actual_iterations <= config["q0_max_iter"] ||
        error("Invalid 0% sampling iteration count in $path")
    !isempty(String(row.q0_retcode)) && String(row.q0_retcode) != RETCODE_UNAVAILABLE ||
        error("Missing 0% optimizer retcode in $path")
    0 <= row.fit_actual_iterations <= config["baseline_max_iter"] ||
        error("Invalid baseline iteration count in $path")
    String(row.fit_retcode) == RETCODE_UNAVAILABLE ||
        error("Unexpected baseline retcode marker in $path")
    return frame
end

function validate_rank_record(path::String, eps::Float64, rank::Int,
                              config::Dict{String,Any})
    frame = CSV.read(path, DataFrame)
    required = [
        :record_schema_version, :epsilon, :rank, :full_rank, :rank_fraction,
        :objective_mode, :state_error, :fit_max_iter, :rand_seed,
        :decomposition_seed, :singles_seed, :config_signature,
        :final_absolute_loss, :fit_actual_iterations, :fit_retcode,
    ]
    append!(required, [Symbol("$(label)_sha256") for label in LOCKED_FILE_LABELS])
    require_columns(frame, required, path)
    nrow(frame) == 1 || error("Rank record must contain exactly one row: $path")
    row = frame[1, :]
    row.record_schema_version == RECORD_SCHEMA_VERSION || error("Record schema mismatch: $path")
    same_float(row.epsilon, eps) || error("Rank-record epsilon mismatch in $path")
    row.rank == rank || error("Rank mismatch in $path")
    row.full_rank == config["full_rank"] || error("Full-rank mismatch in $path")
    same_float(row.rank_fraction, rank / config["full_rank"]) ||
        error("Rank fraction mismatch in $path")
    lowercase(String(row.objective_mode)) == "absolute" || error("Non-absolute record: $path")
    row.fit_max_iter == config["fit_max_iter"] || error("Iteration mismatch in $path")
    row.rand_seed == config["rand_seed"] || error("Base-seed mismatch in $path")
    expected_seed = derived_seed(config["rand_seed"], eps, rank)
    row.decomposition_seed == expected_seed || error("Decomposition-seed mismatch in $path")
    row.singles_seed == expected_seed + 1 || error("Singles-seed mismatch in $path")
    String(row.config_signature) == config["signature"] || error("Signature mismatch in $path")
    validate_record_hashes(row, config, path)
    isfinite(row.state_error) && row.state_error >= 0 || error("Invalid state error in $path")
    isfinite(row.final_absolute_loss) && row.final_absolute_loss >= 0 ||
        error("Invalid final absolute loss in $path")
    0 <= row.fit_actual_iterations <= config["fit_max_iter"] ||
        error("Invalid optimizer iteration count in $path")
    String(row.fit_retcode) == RETCODE_UNAVAILABLE ||
        error("Unexpected optimizer retcode marker in $path")
    return frame
end

function audit_record_directory(output_dir::String, eps_values, ranks,
                                config::Dict{String,Any}; require_complete::Bool=false)
    record_dir = joinpath(output_dir, "records")
    mkpath(record_dir)
    expected = Set{String}()
    for eps in eps_values
        push!(expected, basename(baseline_path(output_dir, Float64(eps))))
        for rank in ranks
            push!(expected, basename(rank_path(output_dir, Float64(eps), rank)))
        end
    end
    actual = Set(filter(name -> endswith(name, ".csv"), readdir(record_dir)))
    extra = sort(collect(setdiff(actual, expected)))
    isempty(extra) || error("Unexpected record files in $record_dir: $(join(extra, ", "))")
    missing = sort(collect(setdiff(expected, actual)))
    if require_complete && !isempty(missing)
        error("Incomplete paper grid: $(length(missing)) record files are missing")
    end

    rank_frames = DataFrame[]
    baseline_frames = DataFrame[]
    for eps_raw in eps_values
        eps = Float64(eps_raw)
        bp = baseline_path(output_dir, eps)
        isfile(bp) && push!(baseline_frames, validate_baseline_record(bp, eps, config))
        for rank in ranks
            rp = rank_path(output_dir, eps, rank)
            isfile(rp) && push!(rank_frames, validate_rank_record(rp, eps, rank, config))
        end
    end
    return rank_frames, baseline_frames
end

function collect_summaries(output_dir::String, eps_values, ranks,
                           config::Dict{String,Any}; require_complete::Bool=false)
    rank_frames, baseline_frames = audit_record_directory(
        output_dir, eps_values, ranks, config; require_complete=require_complete,
    )
    if !isempty(rank_frames)
        result = vcat(rank_frames...)
        nrow(unique(result[:, [:epsilon, :rank]])) == nrow(result) ||
            error("Duplicate logical (epsilon, rank) rows detected")
        sort!(result, [:epsilon, :rank])
        atomic_csv_write(joinpath(output_dir, "all_results.csv"), result)
    end
    if !isempty(baseline_frames)
        result = vcat(baseline_frames...)
        nrow(unique(result[:, [:epsilon]])) == nrow(result) ||
            error("Duplicate logical baseline epsilon rows detected")
        sort!(result, :epsilon)
        atomic_csv_write(joinpath(output_dir, "baselines.csv"), result)
    end
end

function main()
    args = parse_commandline()
    objective_mode = lowercase(args["objective_mode"])
    objective_mode == "absolute" ||
        error("This paper counterpart requires --objective_mode=absolute, got $(args["objective_mode"])")
    nthreads() <= 6 || error("This experiment is capped at 6 Julia threads; got $(nthreads()).")
    nthreads() > 1 && @warn "This H4 fit is memory-heavy; one thread is safest while other ITE jobs are active." threads=nthreads()
    args["fit_max_iter"] > 0 || error("--fit_max_iter must be positive")
    args["baseline_max_iter"] > 0 || error("--baseline_max_iter must be positive")
    args["q0_max_iter"] > 0 || error("--q0_max_iter must be positive")

    eps_values = isempty(args["eps_values"]) ? DEFAULT_EPS :
        sort(unique(parse_number_list(Float64, args["eps_values"])))
    ranks = isempty(args["ranks"]) ? DEFAULT_RANKS :
        sort(unique(parse_number_list(Int, args["ranks"])))
    isempty(eps_values) && error("No epsilon values requested")
    isempty(ranks) && error("No ranks requested")
    all(eps -> 0.0 <= eps <= 1.0, eps_values) || error("Paper epsilon values must lie in [0,1]")

    output_dir = abspath(args["output_dir"])
    h5_path = H4_DF_FILE
    state_path = H4_STATE_FILE
    isfile(h5_path) || error("Missing DF/Laplace initialization input: $h5_path")
    isfile(state_path) || error("Missing source-state input: $state_path")

    locked_paths = locked_file_paths(state_path, h5_path)
    locked_hashes = locked_file_hashes(locked_paths)
    config = build_config(args, eps_values, ranks, output_dir, locked_paths, locked_hashes)
    run_lock = acquire_output_lock(output_dir, config["signature"], config["driver_sha256"])
    try
    prepare_metadata(output_dir, config, locked_paths)
    verify_locked_files(config, locked_paths)

    _, ne, h_mo, g_mo, mo_energy, e_nuc, _, df_tensor = read_DF(h5_path)
    n_occ = ne
    n_vir = size(h_mo, 1) - n_occ
    n_occ, n_vir, _, _, _, dim, _, _, ref_sparse = ClusterAnsatz.init!(n_occ, n_vir)
    init_excite_cache(4)
    full_rank = n_occ * n_vir
    full_rank == EXPECTED_FULL_RANK ||
        error("Unexpected full rank for the locked H4 setup: $full_rank != $EXPECTED_FULL_RANK")
    all(rank -> 1 <= rank <= full_rank, ranks) || error("Ranks must lie in 1:$full_rank")

    # The saved state and the DF file use different GHF orbitals at the same
    # geometry. Use the DF file only for low-rank initialization. Figure 9
    # plots the relative L2 error, which needs no Hamiltonian.
    ref = Vector{Float64}(ref_sparse)

    source = load_source_state(state_path, 3, 5, n_occ, size(h_mo, 1))
    source.saved_rank == 4 || error("Expected savedRank4, got $(source.saved_rank)")
    length(source.state) == dim || error("Source-state dimension mismatch")
    isapprox(source.e_nuc, e_nuc; atol=1e-8) || error("Nuclear-energy mismatch")
    verify_locked_files(config, locked_paths)

    # Validate every existing record before any resume skip.  In particular, do
    # not silently mix records from another seed, source state, driver, or grid.
    audit_record_directory(output_dir, eps_values, ranks, config)

    c0, c_s, c_d, c_t, c_q = CI_extract_amps(source.state, 4; inter_norm=true)
    abs(c0) >= C0_SKIP_TOL || error("Source reference coefficient is too small: abs(c0)=$(abs(c0))")
    ex_t_s, ex_t_d, ex_t_t, ex_t_q = CC_anal_SDTQ(c_s, c_d, c_t, c_q)
    T_SD = build_T(ex_t_s, ex_t_d)
    T_TQ = build_T(ex_t_t) + build_T(ex_t_q)
    L_ERI = df_tensor[1:n_occ, n_occ+1:n_occ+n_vir, :]

    @info "Starting H4 epsilon sweep" objective_mode eps_values ranks threads=nthreads() output_dir
    target_norms = Float64[]
    for eps_raw in eps_values
        eps = Float64(eps_raw)
        @info "Preparing target" epsilon=eps
        target_T = T_SD + eps * T_TQ
        target_state = build_expT_state(target_T, ref)
        target_c0, tc_s, tc_d, tc_t, tc_q = CI_extract_amps(target_state, 4; inter_norm=true)
        # Use the same reference coefficient of one as in the CI residual.
        target_norm = norm(target_state) / abs(target_c0)
        isfinite(target_norm) && target_norm >= 1 || error("Invalid target norm at epsilon=$eps")
        push!(target_norms, target_norm)
        target_ci = (tc_s, tc_d, tc_t, tc_q)

        bp = baseline_path(output_dir, eps)
        if isfile(bp) && !args["force"]
            args["no_resume"] && error("Existing record blocks --no_resume: $bp")
            validate_baseline_record(bp, eps, config)
            @info "Resuming existing baselines" epsilon=eps
        else
            q0_stats, (q0_t_s, q0_t_d) = fit_zero_sampling_baseline(
                target_ci; max_iter=args["q0_max_iter"],
            )
            q0_state = build_expT_state(build_T(q0_t_s, q0_t_d), ref)

            # This is deliberately the unnormalized/absolute CC loss.
            fit_stats, (fit_t_s, fit_t_d) = ClusterAnsatz.CC_fit_SDTQ(
                BFGS(), 2, target_ci;
                auto_diff=AutoEnzyme(),
                max_iter=args["baseline_max_iter"],
                loss_weights=(1.0, 1.0, 1.0, 1.0),
            )
            fit_T = build_T(fit_t_s, fit_t_d)
            fit_state = build_expT_state(fit_T, ref)
            fit_final_loss = ClusterAnsatz.CC_loss_SD_SDTQ(
                (fit_t_s, fit_t_d), target_ci;
                weights=(1.0, 1.0, 1.0, 1.0),
            )

            baseline = DataFrame(
                record_schema_version=[RECORD_SCHEMA_VERSION],
                epsilon=[eps], objective_mode=[objective_mode], full_rank=[full_rank],
                q0_state_error=[CI_RMSE_per_excite(target_state, q0_state)],
                fit_state_error=[CI_RMSE_per_excite(target_state, fit_state)],
                baseline_max_iter=[args["baseline_max_iter"]],
                rand_seed=[args["rand_seed"]],
                q0_final_absolute_loss=[q0_stats.full_absolute_loss],
                q0_sample_ratio=[0.0], q0_scaling=[true],
                q0_max_iter=[args["q0_max_iter"]],
                q0_initial_sd_loss=[q0_stats.initial_sd_loss],
                q0_final_sd_loss=[q0_stats.final_sd_loss],
                q0_actual_iterations=[q0_stats.actual_iterations],
                q0_retcode=[q0_stats.retcode],
                fit_final_absolute_loss=[fit_final_loss],
                fit_actual_iterations=[optimizer_iterations(fit_stats, args["baseline_max_iter"])],
                fit_retcode=[RETCODE_UNAVAILABLE],
                config_signature=[config["signature"]],
            )
            for label in LOCKED_FILE_LABELS
                baseline[!, Symbol("$(label)_sha256")] = [config["$(label)_sha256"]]
            end
            atomic_csv_write(bp, baseline)
            validate_baseline_record(bp, eps, config)
        end

        pending = [rank for rank in ranks if args["force"] || !isfile(rank_path(output_dir, eps, rank))]
        if args["no_resume"] && length(pending) != length(ranks)
            error("Existing rank records block --no_resume for epsilon=$eps")
        end
        @info "Low-rank fits" epsilon=eps pending=length(pending) total=length(ranks)
        Threads.@threads :static for index in eachindex(pending)
            rank = pending[index]
            decomp_seed = derived_seed(args["rand_seed"], eps, rank)
            singles_seed = decomp_seed + 1
            # TensorFactors.cp_als does not accept an RNG. Random.seed! seeds the
            # current task-local default RNG, making its initialization reproducible.
            Random.seed!(decomp_seed)
            A, B, D = im_approx_evo_sqrt_CPD_decomp(L_ERI, h_mo, mo_energy, 0.05, rank)
            Random.seed!(singles_seed)
            t_s = randn(Float64, n_occ, n_vir)

            # This is deliberately the unnormalized/absolute low-rank CC loss.
            fit_stats, (t_s, A, B, D) = ClusterAnsatz.CC_fit_sqrt_ABD_SD_SDTQ(
                BFGS(), t_s, A, B, D, target_ci;
                auto_diff=AutoEnzyme(),
                max_iter=args["fit_max_iter"],
                loss_weights=(1.0, 1.0, 1.0, 1.0),
            )
            t_d = t2_sqrt_g_contract_A_B_D(A, B, D)
            T = build_T(t_s, t_d)
            state = build_expT_state(T, ref)
            final_loss = ClusterAnsatz.CC_loss_SD_SDTQ(
                (t_s, t_d), target_ci;
                weights=(1.0, 1.0, 1.0, 1.0),
            )
            result = DataFrame(
                record_schema_version=[RECORD_SCHEMA_VERSION],
                epsilon=[eps], rank=[rank], full_rank=[full_rank],
                rank_fraction=[rank / full_rank], objective_mode=[objective_mode],
                state_error=[CI_RMSE_per_excite(target_state, state)],
                fit_max_iter=[args["fit_max_iter"]],
                rand_seed=[args["rand_seed"]],
                decomposition_seed=[decomp_seed],
                singles_seed=[singles_seed],
                final_absolute_loss=[final_loss],
                fit_actual_iterations=[optimizer_iterations(fit_stats, args["fit_max_iter"])],
                fit_retcode=[RETCODE_UNAVAILABLE],
                config_signature=[config["signature"]],
            )
            for label in LOCKED_FILE_LABELS
                result[!, Symbol("$(label)_sha256")] = [config["$(label)_sha256"]]
            end
            atomic_csv_write(rank_path(output_dir, eps, rank), result)
            validate_rank_record(rank_path(output_dir, eps, rank), eps, rank, config)
            @info "Completed low-rank fit" epsilon=eps rank=rank state_error=result.state_error[1]
        end
        collect_summaries(output_dir, eps_values, ranks, config)
    end

    verify_locked_files(config, locked_paths)
    collect_summaries(output_dir, eps_values, ranks, config; require_complete=true)
    atomic_csv_write(joinpath(output_dir, "target_norms.csv"),
                     DataFrame(epsilon=eps_values, target_norm=target_norms))
    @info "H4 epsilon sweep complete" objective_mode output_dir
    finally
        release_output_lock(run_lock)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
