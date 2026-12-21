# Copy of the global L2 driver used on 2026-12-14
# to continue the 43 unweighted L2-history trajectories on Alpha (Empire AI)
# from their final Mac checkpoints to longer step budgets.  The only change is
# in validate_sampled_checkpoint: initialization_cache_path is compared by file
# name, because the cache directory moved; the name carries the content
# fingerprint, which is checked separately.  Numerics are unchanged.
#
# Diagnostic-only extension of evolve_normalized.jl.
# The evolution, objective, gradients, initialization and stopping rules are unchanged.
# Fresh isolated outputs record complete-vector L2 errors at every iteration.
using Pkg
const EVOLUTION_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const EVOLUTION_INPUTS = joinpath(EVOLUTION_ROOT, "data", "inputs")
const EVOLUTION_CACHE_DIR = joinpath(EVOLUTION_ROOT, "build", "evolution", "cache")
Pkg.activate(joinpath(EVOLUTION_ROOT, "experiments"))

using CSV
using Combinatorics: combinations
using ClusterAnsatz
using DataFrames
using Enzyme
using ExponentialUtilities: expv
using Fermionic
using JLD2
using LineSearches
using LinearAlgebra
using Optimization: OptimizationFunction, OptimizationProblem, solve
using OptimizationOptimJL
using Printf
using Random
using SHA
using SparseArrays
using Base.Threads

const MAX_ALLOWED_THREADS = 16
nthreads() <= MAX_ALLOWED_THREADS ||
    error("At most $MAX_ALLOWED_THREADS Julia threads are allowed.")
if Base.find_package("AppleAccelerate") !== nothing
    @eval using AppleAccelerate
    AppleAccelerate.set_num_threads(1)
end
BLAS.set_num_threads(1)

const DEFAULT_RANKS = Dict(
    "LiH" => [6, 7, 8, 32],
    "H2O" => [8, 14, 16, 40],
    "H4" => [10, 12, 48],
)
const DEFAULT_STEPS = Dict("LiH" => 1000, "H2O" => 500, "H4" => 800)
const DEFAULT_SEED = 20260813
const DEFAULT_SAMPLE_RATIOS = [0.25, 0.5, 0.75, 1.0]
const LOSS_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
const EXPECTED_FCI_ENERGIES = Dict(
    "LiH" => -7.882401932290171,
    "H2O" => -75.01243743249401,
    "H4" => -2.116256706507,
)
const DEFAULT_SELECTED_RANKS = Dict("LiH" => 8, "H2O" => 14, "H4" => 12)

struct CIRMSERankCache{T<:Number}
    state_length::Int
    reference_index::Int
    rank_indices::Vector{Vector{Int}}
    target_amplitudes::Vector{Vector{T}}
    target_norm2::Vector{Float64}
    full_target::Vector{T}
    full_target_norm::Float64
end

function CIRMSERankCache(
    target::AbstractVector{T};
    max_excite::Int=min(ClusterAnsatz.N_occ[], ClusterAnsatz.N_vir[]),
) where {T<:Number}
    n_occ = ClusterAnsatz.N_occ[]
    n_vir = ClusterAnsatz.N_vir[]
    n_space = n_occ + n_vir
    0 <= max_excite <= min(n_occ, n_vir) ||
        error("Invalid max_excite=$max_excite")
    length(target) == 1 << n_space ||
        error("Target state has the wrong Fock-space dimension")
    n_space <= 8 * sizeof(UInt) ||
        error("CI index cache requires at most $(8 * sizeof(UInt)) orbitals")

    reference_nonzeros = findall(!iszero, ClusterAnsatz.ref[])
    length(reference_nonzeros) == 1 ||
        error("Reference must contain exactly one determinant")
    reference_index = only(reference_nonzeros)
    reference_mask = UInt(reference_index - 1)
    target_c0 = target[reference_index]
    iszero(target_c0) && error("FCI target has zero reference coefficient")

    rank_indices = Vector{Vector{Int}}(undef, max_excite)
    target_amplitudes = Vector{Vector{T}}(undef, max_excite)
    target_norm2 = Vector{Float64}(undef, max_excite)
    for rank in 1:max_excite
        indices = Int[]
        for vir in combinations(1:n_vir, rank),
            occ in combinations(1:n_occ, rank)
            mask = reference_mask
            @inbounds for occupied in occ
                mask = xor(mask, UInt(1) << (n_space - occupied))
            end
            @inbounds for virtual in vir
                mask = xor(
                    mask,
                    UInt(1) << (n_space - (n_occ + virtual)),
                )
            end
            push!(indices, Int(mask) + 1)
        end
        target_rank = T[target[index] / target_c0 for index in indices]
        rank_indices[rank] = indices
        target_amplitudes[rank] = target_rank
        target_norm2[rank] = Float64(sum(abs2, target_rank))
    end
    return CIRMSERankCache{T}(
        length(target),
        reference_index,
        rank_indices,
        target_amplitudes,
        target_norm2,
        Vector{T}(target ./ target_c0),
        Float64(norm(target ./ target_c0)),
    )
end

function ClusterAnsatz.CI_RMSE_per_excite(
    cache::CIRMSERankCache,
    state::AbstractVector{S},
)::Float64 where {S<:Number}
    length(state) == cache.state_length || error("State length mismatch")
    state_c0 = state[cache.reference_index]
    iszero(state_c0) && error("State has zero reference coefficient")

    rel_err2 = 0.0
    @inbounds for rank in eachindex(cache.rank_indices)
        indices = cache.rank_indices[rank]
        target_rank = cache.target_amplitudes[rank]
        diff_norm2 = 0.0
        for index in eachindex(indices)
            diff_norm2 += abs2(
                state[indices[index]] / state_c0 - target_rank[index],
            )
        end
        target_norm2 = cache.target_norm2[rank]
        rel_err2 += if iszero(target_norm2)
            iszero(diff_norm2) ? 0.0 : Inf
        else
            Float64(diff_norm2 / target_norm2)
        end
    end

    # Preserve the existing CI_RMSE_per_excite convention exactly: ranks
    # 1:max_excite are accumulated but divided by max_excite + 1.
    return sqrt(rel_err2 / (length(cache.rank_indices) + 1))
end

"""Complete-vector L2 diagnostics after intermediate normalization (including ranks > 4)."""
function global_l2_errors(cache::CIRMSERankCache, state::AbstractVector)
    length(state) == cache.state_length || error("State length mismatch")
    c0 = state[cache.reference_index]
    iszero(c0) && error("State has zero reference coefficient")
    difference2 = 0.0
    @inbounds for index in eachindex(state, cache.full_target)
        difference2 += abs2(state[index] / c0 - cache.full_target[index])
    end
    absolute = sqrt(difference2)
    relative = absolute / cache.full_target_norm
    isfinite(absolute) && isfinite(relative) && cache.full_target_norm > 0 ||
        error("Invalid global L2 diagnostic")
    return absolute, relative, cache.full_target_norm
end

# Commit the authoritative checkpoint before publishing the CSV. A crash between
# the two atomic renames can be recovered from trace_history without losing rows.
function save_l2_checkpoint(trace_path, checkpoint_path, trace_df; kwargs...)
    csv_temporary = trace_path * ".tmp"
    checkpoint_temporary = checkpoint_path * ".tmp"
    CSV.write(csv_temporary, trace_df)
    jldsave(
        checkpoint_temporary;
        l2_history_version=1,
        global_state_error_metric="global_L2",
        global_state_normalization="reference_coefficient_one",
        global_l2_absolute=Float64(trace_df[end, "GlobalL2Absolute"]),
        global_l2_relative=Float64(trace_df[end, "GlobalL2Relative"]),
        target_intermediate_norm=Float64(trace_df[end, "TargetIntermediateNorm"]),
        trace_csv_sha256=bytes2hex(sha256(read(csv_temporary))),
        trace_history=trace_df,
        kwargs...,
    )
    mv(checkpoint_temporary, checkpoint_path; force=true)
    mv(csv_temporary, trace_path; force=true)
end

function read_l2_checkpoint_trace(saved, trace_path)
    get(saved, "l2_history_version", 0) == 1 || error("Missing global L2 history in checkpoint")
    frame = DataFrame(saved["trace_history"])
    for column in ("GlobalL2Absolute", "GlobalL2Relative", "TargetIntermediateNorm")
        column in names(frame) || error("Missing $column in checkpoint history")
        all(isfinite, frame[!, column]) || error("Nonfinite $column in checkpoint history")
    end
    all(>=(0), frame.GlobalL2Absolute) || error("Negative global L2 errors")
    all(>(0), frame.TargetIntermediateNorm) || error("Invalid intermediate target norm")
    if !isfile(trace_path) || bytes2hex(sha256(read(trace_path))) != saved["trace_csv_sha256"]
        temporary = trace_path * ".tmp"
        CSV.write(temporary, frame)
        mv(temporary, trace_path; force=true)
        @info "Recovered trace from committed checkpoint" trace_path rows=nrow(frame)
    end
    return frame
end

env_int(name, default) = parse(Int, get(ENV, name, string(default)))
env_float(name, default) = parse(Float64, get(ENV, name, string(default)))

function env_bool(name, default)
    value = lowercase(strip(get(ENV, name, string(default))))
    value in ("true", "1", "yes") && return true
    value in ("false", "0", "no") && return false
    error("$name must be true or false; got $value")
end

function env_list(name, default, parser)
    raw = get(ENV, name, join(default, ","))
    return parser.(strip.(split(raw, ",")))
end

function ratio_tag(ratio::Real)
    text = @sprintf("%.6g", Float64(ratio))
    return replace(text, "." => "p", "-" => "m", "+" => "")
end

function sampling_job_seed(base_seed, mode, ratio)
    mode_offset = mode == "DF" ? 1_000_000_007 : 0
    # Reuse the same random permutation for every q so that smaller T/Q
    # samples are nested subsets of larger ones.  The ratio is retained in
    # the signature because it is part of the job identity/file name.
    0.0 <= ratio <= 1.0 || error("Sampling ratio must lie in [0,1]")
    return base_seed + mode_offset
end

include("output_names.jl")

function sampled_kernel_weights(objective_mode, norms, floor_eps)
    objective_mode == "normed" && return LOSS_WEIGHTS
    objective_mode == "absolute" ||
        error("Unknown objective mode $objective_mode")
    # The low-rank sampled implementation currently exposes the normalized
    # kernel only.  Multiplying each rank contribution by its denominator
    # makes its effective objective exactly the unnormalized squared-residual
    # sum, including when a target rank norm is zero.
    return ntuple(
        index -> LOSS_WEIGHTS[index] * (norms[index]^2 + floor_eps),
        4,
    )
end

function require_run_signature(config, molecule, ranks, modes, hamiltonian_fingerprint)
    root = EVOLUTION_ROOT
    locked_files = [
        @__FILE__,
        joinpath(@__DIR__, "output_names.jl"),
        (joinpath(root, "src", name) for name in
            ("ClusterAnsatz.jl", "CoupledCluster.jl", "fit.jl", "sketch.jl", "utils.jl", "tensor.jl", "trans.jl"))...,
        joinpath(root, "experiments", "Project.toml"),
        joinpath(root, "experiments", "Manifest.toml"),
    ]
    fields = [(key, getproperty(config, key)) for key in keys(config)
              if key ∉ (:resume, :log_every, :checkpoint_every)]
    payload = repr((molecule, ranks, modes, fields, hamiltonian_fingerprint, VERSION)) *
        join([bytes2hex(sha256(read(path))) for path in locked_files], ";")
    signature = bytes2hex(sha256(payload))
    path = joinpath(config.results_dir, "run_signature.sha256")
    if isfile(path)
        strip(read(path, String)) == signature ||
            error("Run configuration/source signature changed in $(config.results_dir); use a new results directory")
    else
        any(endswith(name, "_trace.csv") for name in readdir(config.results_dir)) &&
            error("Existing trajectories have no source/configuration signature; use a new results directory")
        temporary = path * ".tmp.$(getpid())"
        write(temporary, signature * "\n")
        mv(temporary, path; force=false)
    end
    return signature
end


function update_fingerprint!(context, label, value::Number)
    SHA.update!(context, collect(codeunits("$label:$(typeof(value)):")))
    data = [value]
    SHA.update!(context, reinterpret(UInt8, data))
    return context
end


function update_fingerprint!(context, label, value::AbstractArray)
    data = collect(value)
    isbitstype(eltype(data)) ||
        error("Cannot fingerprint non-bits array with element type $(eltype(data))")
    header = "$label:$(eltype(data)):$(join(size(data), 'x')):"
    SHA.update!(context, collect(codeunits(header)))
    SHA.update!(context, reinterpret(UInt8, vec(data)))
    return context
end


function integral_fingerprint(ne, e_nuc, h_mo, g_mo)
    context = SHA.SHA2_256_CTX()
    update_fingerprint!(context, "electron_count", Int64(ne))
    update_fingerprint!(context, "nuclear_energy", Float64(real(e_nuc)))
    update_fingerprint!(context, "one_body", h_mo)
    update_fingerprint!(context, "two_body", g_mo)
    return bytes2hex(SHA.digest!(context))
end


function load_or_build_hamiltonian(
    h_mo,
    g_mo,
    e_nuc,
    ne,
    h5_path,
    cache_path,
)
    mkpath(dirname(cache_path))
    fingerprint = integral_fingerprint(ne, e_nuc, h_mo, g_mo)
    if isfile(cache_path)
        saved = load(cache_path)
        if haskey(saved, "H") &&
           haskey(saved, "e_nuc") &&
           haskey(saved, "integral_fingerprint") &&
           saved["integral_fingerprint"] == fingerprint &&
           isapprox(
               Float64(real(saved["e_nuc"])),
               Float64(real(e_nuc));
               atol=0.0,
               rtol=0.0,
           )
            @info "Loaded Hamiltonian validated against current DF integrals" cache_path fingerprint
            return saved["H"], fingerprint
        end
        @warn "Hamiltonian cache is missing or has a different DF-integral fingerprint; rebuilding" cache_path fingerprint
    end

    @info "Building Hamiltonian from current DF h/g tensors" cache_path fingerprint
    H = real.(gen_Hamiltonian(h_mo, g_mo))
    jldsave(
        cache_path;
        e_nuc,
        H,
        integral_fingerprint=fingerprint,
        source_df_path=abspath(h5_path),
        electron_count=ne,
    )
    return H, fingerprint
end

function electron_sector_indices(H, ne)
    indices = [
        index for index in axes(H, 1) if
        count_ones(index - firstindex(H, 1)) == ne
    ]
    isempty(indices) && error("Empty $ne-electron sector for Hamiltonian")
    return indices
end

function build_expT_state_dense_sector(vec, sector_indices, T_amps...)
    full_T = build_T(T_amps...)
    sector_T = Matrix(full_T[sector_indices, sector_indices])
    sector_vec = Vector{eltype(sector_T)}(vec[sector_indices])
    sector_state = expv(
        1.0,
        sector_T,
        sector_vec;
        ishermitian=false,
    )
    state = zeros(eltype(sector_state), length(vec))
    state[sector_indices] .= sector_state
    return state
end


function select_sample(rng::Xoshiro, values::Vector{T}, ratio::Float64) where {T}
    0.0 <= ratio <= 1.0 || error("Sampling ratio must lie in [0,1]")
    sample_count = clamp(ceil(Int, length(values) * ratio), 0, length(values))
    sample_count == 0 && return T[]
    sample_count == length(values) && return values
    permutation = randperm(rng, length(values))
    return values[permutation[1:sample_count]]
end


"""Generate full S/D and Xoshiro-sampled T/Q residual-equation indices."""
function gen_tq_sampled_indices(rng::Xoshiro, tq_ratio::Float64)
    n_occ = ClusterAnsatz.N_occ[]
    n_vir = ClusterAnsatz.N_vir[]

    singles = Tuple{Int,Int}[]
    for a in 1:n_vir, i in 1:n_occ
        push!(singles, (i, a))
    end

    doubles = Tuple{Int,Int,Int,Int}[]
    for i in 1:n_occ, j in (i + 1):n_occ,
        a in 1:n_vir, b in (a + 1):n_vir
        push!(doubles, (i, j, a, b))
    end

    triples = Tuple{Int,Int,Int,Int,Int,Int}[]
    for i in 1:n_occ, j in (i + 1):n_occ, k in (j + 1):n_occ,
        a in 1:n_vir, b in (a + 1):n_vir, c in (b + 1):n_vir
        push!(triples, (i, j, k, a, b, c))
    end

    quadruples = Tuple{Int,Int,Int,Int,Int,Int,Int,Int}[]
    for i in 1:n_occ, j in (i + 1):n_occ, k in (j + 1):n_occ,
        l in (k + 1):n_occ, a in 1:n_vir, b in (a + 1):n_vir,
        c in (b + 1):n_vir, d in (c + 1):n_vir
        push!(quadruples, (i, j, k, l, a, b, c, d))
    end

    totals = (
        length(singles),
        length(doubles),
        length(triples),
        length(quadruples),
    )
    indices = (
        singles,
        doubles,
        select_sample(rng, triples, tq_ratio),
        select_sample(rng, quadruples, tq_ratio),
    )
    return indices, totals
end


function sample_counts(sample_indices)
    indices, totals = sample_indices
    counts = ntuple(index -> length(indices[index]), 4)
    return (;
        singles=counts[1],
        doubles=counts[2],
        triples=counts[3],
        quadruples=counts[4],
        sampled_total=sum(counts),
        full_total=sum(totals),
        effective_ratio=sum(counts) / sum(totals),
    )
end


pack_lowrank_parameters(t_s, A, B, D) =
    vcat(vec(t_s), vec(A), vec(B), vec(D))


function direct_parameter_count()
    return ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[] +
           binomial(ClusterAnsatz.N_occ[], 2) *
           binomial(ClusterAnsatz.N_vir[], 2)
end


function pack_direct_parameters(t_s, t_d)
    parameters = Vector{promote_type(eltype(t_s), eltype(t_d))}(
        undef,
        direct_parameter_count(),
    )
    singles_count = ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[]
    parameters[1:singles_count] .= vec(t_s)
    index = singles_count
    for i in 1:ClusterAnsatz.N_occ[],
        j in (i + 1):ClusterAnsatz.N_occ[],
        a in 1:ClusterAnsatz.N_vir[],
        b in (a + 1):ClusterAnsatz.N_vir[]
        index += 1
        @inbounds parameters[index] = t_d[i, j, a, b]
    end
    index == length(parameters) || error("Direct parameter packing failed")
    return parameters
end


function unpack_direct_parameters(parameters)
    length(parameters) == direct_parameter_count() ||
        error("Direct parameter vector has the wrong length")
    singles_count = ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[]
    t_s = copy(reshape(
        @view(parameters[1:singles_count]),
        ClusterAnsatz.N_occ[],
        ClusterAnsatz.N_vir[],
    ))
    t_d = zeros(
        eltype(parameters),
        ClusterAnsatz.N_occ[],
        ClusterAnsatz.N_occ[],
        ClusterAnsatz.N_vir[],
        ClusterAnsatz.N_vir[],
    )
    index = singles_count
    for i in 1:ClusterAnsatz.N_occ[],
        j in (i + 1):ClusterAnsatz.N_occ[],
        a in 1:ClusterAnsatz.N_vir[],
        b in (a + 1):ClusterAnsatz.N_vir[]
        index += 1
        @inbounds t_d[i, j, a, b] = parameters[index]
    end
    return t_s, t_d
end


function unpack_lowrank_parameters(parameters, rank)
    index = 1
    offset = ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[]
    t_s = copy(reshape(
        @view(parameters[index:(index + offset - 1)]),
        ClusterAnsatz.N_occ[],
        ClusterAnsatz.N_vir[],
    ))
    index += offset
    offset = rank * ClusterAnsatz.N_occ[]
    A = copy(reshape(
        @view(parameters[index:(index + offset - 1)]),
        ClusterAnsatz.N_occ[],
        rank,
    ))
    index += offset
    offset = rank * ClusterAnsatz.N_vir[]
    B = copy(reshape(
        @view(parameters[index:(index + offset - 1)]),
        ClusterAnsatz.N_vir[],
        rank,
    ))
    index += offset
    offset = rank * rank
    index + offset - 1 == length(parameters) ||
        error("Low-rank parameter vector has the wrong length")
    D = copy(reshape(
        @view(parameters[index:(index + offset - 1)]),
        rank,
        rank,
    ))
    return t_s, A, B, D
end


function sampled_fit_seed(job_seed, evolution_iteration, outer_iteration)
    return job_seed +
           10_000_019 * evolution_iteration +
           1_000_003 * outer_iteration
end


function optimizer_stat_count(stats, field::Symbol)
    hasproperty(stats, field) || return 0
    value = getproperty(stats, field)
    return value === nothing || value === missing ? 0 : Int(value)
end


"""Run one warm-started BFGS solve of the configured complete objective.

This is the deterministic q=1 fitting regime.  In particular, it does not
split the optimizer into sampled outer batches or reset the BFGS inverse
Hessian every `sample_inner_iter` iterations.  `fit_max_iter` is used on
purpose: it reproduces the corresponding pre-subsampling full-fit baseline.

The terminal BFGS parameters are returned exactly as in that baseline.  Do not
replace them by the lowest-loss accepted intermediate iterate: low-rank ABD
has gauge freedom, and an equivalent intermediate factorization can be a much
worse warm start for the next imaginary-time step.
"""
function fit_complete_bfgs(
    initial_parameters,
    full_objective,
    loss_parameters,
    config,
    counts,
    fit_started,
)
    parameters = Vector{Float64}(initial_parameters)
    parameter_count = length(parameters)
    initial_full_loss = Float64(
        full_objective(parameters, loss_parameters),
    )
    optimization_function = OptimizationFunction(
        full_objective,
        AutoEnzyme(),
    )
    problem = OptimizationProblem(
        optimization_function,
        parameters,
        loss_parameters,
    )
    solution = solve(
        problem,
        BFGS();
        maxiters=config.fit_max_iter,
    )
    final_parameters = Vector{Float64}(solution.u)
    final_full_loss = Float64(
        full_objective(final_parameters, loss_parameters),
    )
    isfinite(final_full_loss) ||
        error("Complete BFGS returned a non-finite objective")

    inner_iterations = Int(solution.stats.iterations)
    objective_evaluations = optimizer_stat_count(solution.stats, :fevals)
    gradient_evaluations = optimizer_stat_count(solution.stats, :gevals)
    # Optimizer objective/gradient counts are recorded separately; these are
    # the two explicit complete-loss checks outside BFGS.
    full_loss_evaluations = 2
    fit_time = (time_ns() - fit_started) / 1.0e9
    statistics = (;
        fit_time,
        optimizer_time=Float64(solution.stats.time),
        outer_iterations=1,
        inner_iterations,
        objective_evaluations,
        gradient_evaluations,
        full_loss_evaluations,
        initial_full_loss,
        best_full_loss=final_full_loss,
        # This legacy trace field is also used for sampled fits.  For q=1 it
        # is the terminal complete-objective value, not a sampled batch loss.
        last_sampled_loss=final_full_loss,
        best_outer_iteration=1,
        patience_counter=0,
        patience_exhausted=false,
        parameter_count,
        sample_counts=counts,
        sample_equation_batch_count=counts.full_total,
        nominal_sample_equation_evaluations=
            counts.full_total * objective_evaluations,
        full_monitor_equation_evaluations=
            counts.full_total * full_loss_evaluations,
    )
    return statistics, final_parameters
end


function fit_lowrank_with_tq_subsampling(
    t_s,
    A,
    B,
    D,
    ci_target,
    rank,
    tq_ratio,
    strategy,
    job_seed,
    evolution_iteration,
    config,
    fixed_sample_indices,
)
    fit_started = time_ns()
    parameters = pack_lowrank_parameters(t_s, A, B, D)
    parameter_count = length(parameters)
    norms = ntuple(index -> Float64(norm(ci_target[index])), 4)
    sampled_weights = sampled_kernel_weights(
        config.objective_mode,
        norms,
        config.floor_eps,
    )
    full_loss = if config.objective_mode == "normed"
        parameters -> ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_normed(
            parameters,
            rank,
            ci_target,
            norms;
            weights=LOSS_WEIGHTS,
            floor_eps=config.floor_eps,
        )
    else
        parameters -> ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ(
            parameters,
            rank,
            ci_target;
            weights=LOSS_WEIGHTS,
        )
    end

    if tq_ratio == 1.0 && config.full_fit_regime == "legacy_one_shot"
        full_objective, loss_parameters = if config.objective_mode == "normed"
            ((u, p) -> ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_normed(
                u,
                p.rank,
                p.c,
                p.norms;
                weights=LOSS_WEIGHTS,
                floor_eps=p.floor_eps,
            ), (; rank, c=ci_target, norms, floor_eps=config.floor_eps))
        else
            ((u, p) -> ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ(
                u,
                p.rank,
                p.c;
                weights=LOSS_WEIGHTS,
            ), (; rank, c=ci_target))
        end
        counts = sample_counts(
            gen_tq_sampled_indices(Xoshiro(job_seed), 1.0),
        )
        statistics, best_parameters = fit_complete_bfgs(
            parameters,
            full_objective,
            loss_parameters,
            config,
            counts,
            fit_started,
        )
        return statistics, unpack_lowrank_parameters(best_parameters, rank)
    end

    initial_full_loss = Float64(full_loss(parameters))
    best_full_loss = initial_full_loss
    best_parameters = copy(parameters)
    best_outer_iteration = 0
    patience_counter = 0
    patience_exhausted = false
    outer_iterations = 0
    inner_iterations = 0
    objective_evaluations = 0
    gradient_evaluations = 0
    optimizer_time = 0.0
    last_sampled_loss = NaN
    last_counts = nothing

    for outer_iteration in 1:config.sample_max_outer_iter
        sample_indices = if strategy == "fixed"
            fixed_sample_indices
        else
            batch_seed = sampled_fit_seed(
                job_seed,
                evolution_iteration,
                outer_iteration,
            )
            gen_tq_sampled_indices(Xoshiro(batch_seed), tq_ratio)
        end
        last_counts = sample_counts(sample_indices)
        learning_rate = config.sample_learn_rate *
            (1.0 - config.sample_decay_rate)^(
                fld(outer_iteration - 1, config.sample_decay_iter)
            )
        optimizer = BFGS(
            alphaguess=LineSearches.InitialStatic(alpha=learning_rate),
            linesearch=LineSearches.BackTracking(),
        )
        sampled_loss = (u, p) ->
            ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
                u,
                p.rank,
                p.c,
                p.norms,
                p.sample_indices;
                scaling=p.scaling,
                weights=p.loss_weights,
                floor_eps=p.floor_eps,
            )
        loss_parameters = (;
            rank,
            c=ci_target,
            norms,
            sample_indices,
            scaling=config.sample_scaling,
            loss_weights=sampled_weights,
            floor_eps=config.floor_eps,
        )
        optimization_function = OptimizationFunction(
            sampled_loss,
            AutoEnzyme(),
        )
        problem = OptimizationProblem(
            optimization_function,
            parameters,
            loss_parameters,
        )
        solution = solve(
            problem,
            optimizer;
            maxiters=config.sample_inner_iter,
        )
        parameters = Vector{Float64}(solution.u)
        outer_iterations = outer_iteration
        inner_iterations += Int(solution.stats.iterations)
        objective_evaluations += optimizer_stat_count(solution.stats, :fevals)
        gradient_evaluations += optimizer_stat_count(solution.stats, :gevals)
        optimizer_time += Float64(solution.stats.time)
        last_sampled_loss = Float64(sampled_loss(parameters, loss_parameters))

        monitored_full_loss = Float64(full_loss(parameters))
        previous_best = best_full_loss
        if isfinite(monitored_full_loss) &&
           monitored_full_loss < best_full_loss
            best_full_loss = monitored_full_loss
            best_parameters = copy(parameters)
            best_outer_iteration = outer_iteration
        end
        significant_improvement =
            isfinite(best_full_loss) &&
            (!isfinite(previous_best) ||
             previous_best - best_full_loss >
             config.sample_stopping_tol *
             max(abs(previous_best), eps(Float64)))
        patience_counter = significant_improvement ? 0 : patience_counter + 1

        if outer_iteration >= config.sample_min_outer_iter &&
           patience_counter >= config.sample_patience
            patience_exhausted = true
            break
        end
    end

    fit_time = (time_ns() - fit_started) / 1.0e9
    last_counts === nothing && error("Sampled fit did not execute any batches")
    fitted = unpack_lowrank_parameters(best_parameters, rank)
    statistics = (;
        fit_time,
        optimizer_time,
        outer_iterations,
        inner_iterations,
        objective_evaluations,
        gradient_evaluations,
        full_loss_evaluations=outer_iterations + 1,
        initial_full_loss,
        best_full_loss,
        last_sampled_loss,
        best_outer_iteration,
        patience_counter,
        patience_exhausted,
        parameter_count,
        sample_counts=last_counts,
        sample_equation_batch_count=
            last_counts.sampled_total * outer_iterations,
        nominal_sample_equation_evaluations=
            last_counts.sampled_total * objective_evaluations,
        full_monitor_equation_evaluations=
            last_counts.full_total * (outer_iterations + 1),
    )
    return statistics, fitted
end


"""Fit independent CCSD amplitudes using the same sampled optimizer policy.

Only the antisymmetry-independent doubles entries are optimized.  The sample
stream, configured objective, unbiased T/Q scaling, full-loss monitoring,
patience, and best-iterate selection are deliberately identical to the
low-rank path so the two parameterizations form a controlled ablation.
"""
function fit_direct_with_tq_subsampling(
    t_s,
    t_d,
    ci_target,
    tq_ratio,
    strategy,
    job_seed,
    evolution_iteration,
    config,
    fixed_sample_indices,
)
    fit_started = time_ns()
    parameters = pack_direct_parameters(t_s, t_d)
    parameter_count = length(parameters)
    norms = ntuple(index -> Float64(norm(ci_target[index])), 4)
    # q=0 is the explicit S/D-only reference, not an estimator of T/Q loss.
    # Select its best iterate with that same objective.
    monitor_weights = tq_ratio == 0.0 ? (1.0, 1.0, 0.0, 0.0) : LOSS_WEIGHTS
    full_loss = if config.objective_mode == "normed"
        parameters -> ClusterAnsatz.CC_loss_SD_SDTQ_normed(
            parameters,
            ci_target,
            norms;
            weights=monitor_weights,
            floor_eps=config.floor_eps,
        )
    else
        parameters -> ClusterAnsatz.CC_loss_SD_SDTQ(
            parameters,
            ci_target;
            weights=monitor_weights,
        )
    end

    if tq_ratio == 1.0 && config.full_fit_regime == "legacy_one_shot"
        full_objective, loss_parameters = if config.objective_mode == "normed"
            ((u, p) -> ClusterAnsatz.CC_loss_SD_SDTQ_normed(
                u,
                p.c,
                p.norms;
                weights=LOSS_WEIGHTS,
                floor_eps=p.floor_eps,
            ), (; c=ci_target, norms, floor_eps=config.floor_eps))
        else
            ((u, p) -> ClusterAnsatz.CC_loss_SD_SDTQ(
                u,
                p.c;
                weights=LOSS_WEIGHTS,
            ), (; c=ci_target))
        end
        counts = sample_counts(
            gen_tq_sampled_indices(Xoshiro(job_seed), 1.0),
        )
        statistics, best_parameters = fit_complete_bfgs(
            parameters,
            full_objective,
            loss_parameters,
            config,
            counts,
            fit_started,
        )
        return statistics, unpack_direct_parameters(best_parameters)
    end

    initial_full_loss = Float64(full_loss(parameters))
    best_full_loss = initial_full_loss
    best_parameters = copy(parameters)
    best_outer_iteration = 0
    patience_counter = 0
    patience_exhausted = false
    outer_iterations = 0
    inner_iterations = 0
    objective_evaluations = 0
    gradient_evaluations = 0
    optimizer_time = 0.0
    last_sampled_loss = NaN
    last_counts = nothing

    for outer_iteration in 1:config.sample_max_outer_iter
        sample_indices = if strategy == "fixed"
            fixed_sample_indices
        else
            batch_seed = sampled_fit_seed(
                job_seed,
                evolution_iteration,
                outer_iteration,
            )
            gen_tq_sampled_indices(Xoshiro(batch_seed), tq_ratio)
        end
        last_counts = sample_counts(sample_indices)
        learning_rate = config.sample_learn_rate *
            (1.0 - config.sample_decay_rate)^(
                fld(outer_iteration - 1, config.sample_decay_iter)
            )
        optimizer = BFGS(
            alphaguess=LineSearches.InitialStatic(alpha=learning_rate),
            linesearch=LineSearches.BackTracking(),
        )
        sampled_loss, loss_parameters = if config.objective_mode == "normed"
            ((u, p) -> ClusterAnsatz.CC_loss_SD_SDTQ_term_sampled_normed(
                u,
                p.c,
                p.norms,
                p.sample_indices;
                scaling=p.scaling,
                weights=LOSS_WEIGHTS,
                floor_eps=p.floor_eps,
            ), (;
                c=ci_target,
                norms,
                sample_indices,
                scaling=config.sample_scaling,
                floor_eps=config.floor_eps,
            ))
        else
            ((u, p) -> ClusterAnsatz.CC_loss_SD_SDTQ_term_sampled(
                u,
                p.c,
                p.sample_indices;
                scaling=p.scaling,
                weights=LOSS_WEIGHTS,
            ), (;
                c=ci_target,
                sample_indices,
                scaling=config.sample_scaling,
            ))
        end
        optimization_function = OptimizationFunction(
            sampled_loss,
            AutoEnzyme(),
        )
        problem = OptimizationProblem(
            optimization_function,
            parameters,
            loss_parameters,
        )
        solution = solve(
            problem,
            optimizer;
            maxiters=config.sample_inner_iter,
        )
        parameters = Vector{Float64}(solution.u)
        outer_iterations = outer_iteration
        inner_iterations += Int(solution.stats.iterations)
        objective_evaluations += optimizer_stat_count(solution.stats, :fevals)
        gradient_evaluations += optimizer_stat_count(solution.stats, :gevals)
        optimizer_time += Float64(solution.stats.time)
        last_sampled_loss = Float64(sampled_loss(parameters, loss_parameters))

        monitored_full_loss = Float64(full_loss(parameters))
        previous_best = best_full_loss
        if isfinite(monitored_full_loss) && monitored_full_loss < best_full_loss
            best_full_loss = monitored_full_loss
            best_parameters = copy(parameters)
            best_outer_iteration = outer_iteration
        end
        significant_improvement =
            isfinite(best_full_loss) &&
            (!isfinite(previous_best) ||
             previous_best - best_full_loss >
             config.sample_stopping_tol *
             max(abs(previous_best), eps(Float64)))
        patience_counter = significant_improvement ? 0 : patience_counter + 1

        if outer_iteration >= config.sample_min_outer_iter &&
           patience_counter >= config.sample_patience
            patience_exhausted = true
            break
        end
    end

    fit_time = (time_ns() - fit_started) / 1.0e9
    last_counts === nothing && error("Sampled fit did not execute any batches")
    fitted = unpack_direct_parameters(best_parameters)
    statistics = (;
        fit_time,
        optimizer_time,
        outer_iterations,
        inner_iterations,
        objective_evaluations,
        gradient_evaluations,
        full_loss_evaluations=outer_iterations + 1,
        initial_full_loss,
        best_full_loss,
        last_sampled_loss,
        best_outer_iteration,
        patience_counter,
        patience_exhausted,
        parameter_count,
        sample_counts=last_counts,
        sample_equation_batch_count=
            last_counts.sampled_total * outer_iterations,
        nominal_sample_equation_evaluations=
            last_counts.sampled_total * objective_evaluations,
        full_monitor_equation_evaluations=
            last_counts.full_total * (outer_iterations + 1),
    )
    return statistics, fitted
end

function load_or_build_ground_state(
    H,
    e_nuc,
    ne,
    sector_indices,
    cache_path,
)
    residual_tolerance = 1.0e-9
    if isfile(cache_path)
        saved = load(cache_path)
        required = ("ground_state", "electronic_energy", "electron_count")
        if all(key -> haskey(saved, key), required) &&
           saved["electron_count"] == ne &&
           length(saved["ground_state"]) == size(H, 1)
            ground_state = saved["ground_state"]
            electronic_energy = Float64(real(saved["electronic_energy"]))
            residual = norm(H * ground_state - electronic_energy * ground_state)
            if isfinite(residual) && residual <= residual_tolerance
                ground_energy = electronic_energy + e_nuc
                @info "Loaded validated FCI reference" cache_path ground_energy residual
                return ground_state, ground_energy, residual
            end
            @warn "Cached FCI reference does not match Hamiltonian; rebuilding" cache_path residual
        else
            @warn "Cached FCI reference metadata is incomplete; rebuilding" cache_path
        end
    end

    # Never overwrite the archived input if it is missing or fails validation.
    dirname(abspath(cache_path)) == EVOLUTION_INPUTS &&
        error("Missing or invalid archived FCI reference: $cache_path")
    @info "Diagonalizing fixed-electron-number Hamiltonian sector" ne sector_dimension=length(sector_indices)
    sector_hamiltonian = Hermitian(Matrix(H[sector_indices, sector_indices]))
    eig = eigen(sector_hamiltonian)
    electronic_energy = Float64(real(eig.values[1]))
    ground_state = zeros(eltype(eig.vectors), size(H, 1))
    ground_state[sector_indices] .= eig.vectors[:, 1]
    residual = norm(H * ground_state - electronic_energy * ground_state)
    residual <= residual_tolerance ||
        error("Constructed FCI state residual $residual exceeds $residual_tolerance")
    ground_energy = electronic_energy + e_nuc
    mkpath(dirname(cache_path))
    jldsave(
        cache_path;
        ground_state,
        electronic_energy,
        ground_energy,
        electron_count=ne,
        residual,
    )
    @info "Built and cached matching FCI reference" cache_path ground_energy residual
    return ground_state, ground_energy, residual
end

function write_checkpoint(
    trace_path,
    checkpoint_path,
    trace_df,
    state,
    t_s,
    A,
    B,
    D,
    last_energy,
    completed_iteration,
    molecule,
    mode,
    rank,
    objective_mode,
    floor_eps,
    step_size,
    record_state_error,
    state_error_max_excite,
    hamiltonian_fingerprint,
)
    save_l2_checkpoint(
        trace_path, checkpoint_path, trace_df;
        state,
        t_s,
        A,
        B,
        D,
        last_energy,
        completed_iteration,
        molecule,
        mode,
        rank,
        objective_mode,
        floor_eps,
        step_size,
        record_state_error,
        state_error_max_excite,
        hamiltonian_fingerprint,
    )
end


function write_sampled_checkpoint(
    trace_path,
    checkpoint_path,
    trace_df,
    state,
    t_s,
    A,
    B,
    D,
    last_energy,
    completed_iteration,
    cumulative_fit_time,
    cumulative_sample_equation_batches,
    molecule,
    mode,
    rank,
    sample_ratio,
    sampling_seed,
    config,
    hamiltonian_fingerprint,
)
    save_l2_checkpoint(
        trace_path, checkpoint_path, trace_df;
        state,
        t_s,
        A,
        B,
        D,
        last_energy,
        completed_iteration,
        cumulative_fit_time,
        cumulative_sample_equation_batches,
        molecule,
        mode,
        rank,
        sample_ratio,
        sampling_seed,
        objective_mode=config.objective_mode,
        parameterization=config.parameterization,
        sampling_strategy=config.sampling_strategy,
        sampling_scaling=config.sample_scaling,
        sample_inner_iter=config.sample_inner_iter,
        sample_max_outer_iter=config.sample_max_outer_iter,
        sample_min_outer_iter=config.sample_min_outer_iter,
        sample_patience=config.sample_patience,
        sample_stopping_tol=config.sample_stopping_tol,
        sample_learn_rate=config.sample_learn_rate,
        sample_decay_rate=config.sample_decay_rate,
        sample_decay_iter=config.sample_decay_iter,
        full_fit_max_iter=config.fit_max_iter,
        full_fit_regime=config.full_fit_regime,
        initialization_seed=config.initialization_seed,
        initialization_rank=rank,
        initialization_cpd_max_iter=config.cpd_max_iter,
        initialization_fingerprint=lowrank_initialization_fingerprint(
            config, molecule, mode, rank, hamiltonian_fingerprint,
        ),
        initialization_cache_path=lowrank_initialization_cache_path(
            config, molecule, mode, rank, hamiltonian_fingerprint,
        ),
        floor_eps=config.floor_eps,
        step_size=config.step_size,
        state_error_max_excite=config.state_error_max_excite,
        hamiltonian_fingerprint,
    )
end


function write_sampled_direct_checkpoint(
    trace_path,
    checkpoint_path,
    trace_df,
    state,
    t_s,
    t_d,
    last_energy,
    completed_iteration,
    cumulative_fit_time,
    cumulative_sample_equation_batches,
    molecule,
    mode,
    sample_ratio,
    sampling_seed,
    config,
    hamiltonian_fingerprint,
)
    save_l2_checkpoint(
        trace_path, checkpoint_path, trace_df;
        state,
        t_s,
        t_d,
        last_energy,
        completed_iteration,
        cumulative_fit_time,
        cumulative_sample_equation_batches,
        molecule,
        mode,
        rank=0,
        sample_ratio,
        sampling_seed,
        objective_mode=config.objective_mode,
        parameterization=config.parameterization,
        sampling_strategy=config.sampling_strategy,
        sampling_scaling=config.sample_scaling,
        sample_inner_iter=config.sample_inner_iter,
        sample_max_outer_iter=config.sample_max_outer_iter,
        sample_min_outer_iter=config.sample_min_outer_iter,
        sample_patience=config.sample_patience,
        sample_stopping_tol=config.sample_stopping_tol,
        sample_learn_rate=config.sample_learn_rate,
        sample_decay_rate=config.sample_decay_rate,
        sample_decay_iter=config.sample_decay_iter,
        full_fit_max_iter=config.fit_max_iter,
        full_fit_regime=config.full_fit_regime,
        initialization_seed=config.initialization_seed,
        initialization_rank=config.initialization_rank,
        initialization_cpd_max_iter=config.cpd_max_iter,
        initialization_fingerprint=lowrank_initialization_fingerprint(
            config,
            molecule,
            mode,
            config.initialization_rank,
            hamiltonian_fingerprint,
        ),
        initialization_cache_path=lowrank_initialization_cache_path(
            config,
            molecule,
            mode,
            config.initialization_rank,
            hamiltonian_fingerprint,
        ),
        floor_eps=config.floor_eps,
        step_size=config.step_size,
        state_error_max_excite=config.state_error_max_excite,
        hamiltonian_fingerprint,
    )
end


function validate_sampled_checkpoint(
    saved,
    checkpoint_path,
    molecule,
    mode,
    rank,
    sample_ratio,
    sampling_seed,
    config,
    hamiltonian_fingerprint,
)
    expected = Dict{String,Any}(
        "molecule" => molecule,
        "mode" => mode,
        "rank" => rank,
        "sample_ratio" => sample_ratio,
        "sampling_seed" => sampling_seed,
        "objective_mode" => config.objective_mode,
        "parameterization" => config.parameterization,
        "sampling_strategy" => config.sampling_strategy,
        "sampling_scaling" => config.sample_scaling,
        "sample_inner_iter" => config.sample_inner_iter,
        "sample_max_outer_iter" => config.sample_max_outer_iter,
        "sample_min_outer_iter" => config.sample_min_outer_iter,
        "sample_patience" => config.sample_patience,
        "sample_stopping_tol" => config.sample_stopping_tol,
        "sample_learn_rate" => config.sample_learn_rate,
        "sample_decay_rate" => config.sample_decay_rate,
        "sample_decay_iter" => config.sample_decay_iter,
        "full_fit_regime" => config.full_fit_regime,
        "initialization_seed" => config.initialization_seed,
        "initialization_cpd_max_iter" => config.cpd_max_iter,
        "initialization_rank" => config.parameterization == "direct" ?
            config.initialization_rank : rank,
        "floor_eps" => config.floor_eps,
        "step_size" => config.step_size,
        "state_error_max_excite" => config.state_error_max_excite,
        "hamiltonian_fingerprint" => hamiltonian_fingerprint,
    )
    initialization_rank = config.parameterization == "direct" ?
        config.initialization_rank : rank
    expected["initialization_fingerprint"] =
        lowrank_initialization_fingerprint(
            config,
            molecule,
            mode,
            initialization_rank,
            hamiltonian_fingerprint,
        )
    expected["initialization_cache_path"] =
        lowrank_initialization_cache_path(
            config,
            molecule,
            mode,
            initialization_rank,
            hamiltonian_fingerprint,
        )
    if sample_ratio == 1.0 && config.full_fit_regime == "legacy_one_shot"
        expected["full_fit_max_iter"] = config.fit_max_iter
    end
    for (key, expected_value) in expected
        if key == "objective_mode" &&
           !haskey(saved, key) &&
           config.objective_mode == "normed"
            # Compatibility with normalized checkpoints created before the
            # objective mode became explicit.  Absolute stems are distinct,
            # so this inference cannot accept an absolute checkpoint.
            @warn "Inferring normed objective for a legacy checkpoint" checkpoint_path
            continue
        end
        if key == "parameterization" &&
           !haskey(saved, key) &&
           config.parameterization == "lowrank"
            # Compatibility for pilots started before parameterization became
            # explicit.  Their legacy filename is unique to the low-rank path;
            # the next checkpoint write upgrades the metadata permanently.
            @warn "Inferring lowrank for a legacy checkpoint without parameterization metadata" checkpoint_path
            continue
        end
        haskey(saved, key) ||
            error("Checkpoint lacks $key metadata: $checkpoint_path")
        if key == "initialization_cache_path"
            # Extension runs resume on another machine, so the cache
            # directory differs.  The file name carries the content
            # fingerprint, which is also checked as its own key.
            basename(saved[key]) == basename(expected_value) ||
                error(
                    "Checkpoint $key mismatch in $checkpoint_path: " *
                    "found $(saved[key]), expected $expected_value",
                )
            continue
        end
        saved[key] == expected_value ||
            error(
                "Checkpoint $key mismatch in $checkpoint_path: " *
                "found $(saved[key]), expected $expected_value",
            )
    end
    return nothing
end


function write_sampled_job_config(
    path,
    molecule,
    mode,
    rank,
    sample_ratio,
    sampling_seed,
    config,
    hamiltonian_path,
    hamiltonian_fingerprint,
    fci_path,
    fci_ground_energy,
    sector_dimension,
)
    totals = gen_tq_sampled_indices(Xoshiro(sampling_seed), 1.0)[2]
    sampled = gen_tq_sampled_indices(Xoshiro(sampling_seed), sample_ratio)
    counts = sample_counts(sampled)
    parameter_count = if config.parameterization == "direct"
        direct_parameter_count()
    else
        ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[] +
        rank * ClusterAnsatz.N_occ[] +
        rank * ClusterAnsatz.N_vir[] + rank^2
    end
    initialization_rank = config.parameterization == "direct" ?
        config.initialization_rank : rank
    initialization_fingerprint = lowrank_initialization_fingerprint(
        config,
        molecule,
        mode,
        initialization_rank,
        hamiltonian_fingerprint,
    )
    is_complete_fit = sample_ratio == 1.0
    is_legacy_one_shot = is_complete_fit &&
        config.full_fit_regime == "legacy_one_shot"
    loss_name = if is_legacy_one_shot
        if config.objective_mode == "normed"
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ_normed" :
                "CC_loss_sqrt_ABD_SD_SDTQ_normed"
        else
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ" :
                "CC_loss_sqrt_ABD_SD_SDTQ"
        end
    else
        if config.objective_mode == "normed"
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ_term_sampled_normed" :
                "CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed"
        else
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ_term_sampled" :
                "absolute-equivalent CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed"
        end
    end
    loss_kernel = if !is_legacy_one_shot &&
                     config.objective_mode == "absolute" &&
                     config.parameterization == "lowrank"
        "CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed with denominator-cancelling weights"
    else
        loss_name
    end
    monitor_name = if config.objective_mode == "normed"
        config.parameterization == "direct" ?
            "CC_loss_SD_SDTQ_normed" :
            "CC_loss_sqrt_ABD_SD_SDTQ_normed"
    else
        config.parameterization == "direct" ?
            "CC_loss_SD_SDTQ" :
            "CC_loss_sqrt_ABD_SD_SDTQ"
    end
    frame = DataFrame([(
        Molecule=molecule,
        Mode=mode,
        ObjectiveMode=config.objective_mode,
        Parameterization=config.parameterization,
        Rank=config.parameterization == "direct" ? missing : rank,
        FullRank=ClusterAnsatz.N_occ[] * ClusterAnsatz.N_vir[],
        EnableSubsampling=true,
        SamplingStrategy=config.sampling_strategy,
        TQSampleRatio=sample_ratio,
        SDSampleRatio=1.0,
        SamplingScaling=config.sample_scaling,
        BaseSeed=config.seed,
        InitializationSeed=config.initialization_seed,
        InitializationRank=initialization_rank,
        InitializationCacheDir=config.initialization_cache_dir,
        InitializationCachePath=lowrank_initialization_cache_path(
            config,
            molecule,
            mode,
            initialization_rank,
            hamiltonian_fingerprint,
        ),
        InitializationFingerprint=initialization_fingerprint,
        InitializationCPDMaxIter=config.cpd_max_iter,
        SamplingSeed=sampling_seed,
        Steps=config.steps,
        StepSize=config.step_size,
        FloorEps=config.floor_eps,
        FloorEpsRole=config.objective_mode == "normed" ?
            "additive floor in each per-rank normalization denominator" :
            (config.parameterization == "lowrank" && !is_legacy_one_shot ?
                "internal sampled-kernel denominator, cancelled exactly by rank weights" :
                "unused by the absolute objective"),
        Normalization=config.objective_mode == "normed" ?
            "per-rank squared CI norm plus floor_eps" :
            "none; unnormalized sum of squared SDTQ residuals",
        SampleLearnRate=config.sample_learn_rate,
        SampleDecayRate=config.sample_decay_rate,
        SampleDecayIter=config.sample_decay_iter,
        SampleInnerIter=config.sample_inner_iter,
        SampleMaxOuterIter=config.sample_max_outer_iter,
        SampleMinOuterIter=config.sample_min_outer_iter,
        SamplePatience=config.sample_patience,
        SampleStoppingTolerance=config.sample_stopping_tol,
        FullFitRegime=config.full_fit_regime,
        FitRegime=is_legacy_one_shot ?
            "single complete $(config.objective_mode)-loss BFGS (terminal iterate)" :
            (is_complete_fit ?
                "controlled full-T/Q BFGS restarts with full-loss monitoring" :
                "T/Q-sampled BFGS restarts with full-loss monitoring"),
        ActiveMaxIterationBudget=is_legacy_one_shot ?
            config.fit_max_iter :
            config.sample_inner_iter * config.sample_max_outer_iter,
        FullFitMaxIter=config.fit_max_iter,
        SampledMaxInnerIterationBudget=
            config.sample_inner_iter * config.sample_max_outer_iter,
        StoppingRule=is_legacy_one_shot ?
            "BFGS native convergence or FullFitMaxIter" :
            "full-loss patience or SampledMaxInnerIterationBudget",
        ResamplingActive=!is_complete_fit &&
            config.sampling_strategy == "resampled",
        WarmupFit=config.warmup_fit,
        Loss=loss_name,
        LossKernel=loss_kernel,
        FullLossMonitor=monitor_name,
        FullLossMonitorWeights=sample_ratio == 0.0 ? "1;1;0;0" : "1;1;1;1",
        BaselineDefinition=sample_ratio == 0.0 ? "zero T/Q sampling; numerical S/D fit" : "none",
        WarmStartAcrossEvolutionSteps=true,
        BestIterateCriterion=is_legacy_one_shot ?
            "terminal single-BFGS iterate" :
            "minimum full $(config.objective_mode) loss across controlled batches",
        ParameterCount=parameter_count,
        SampleSingles=counts.singles,
        SampleDoubles=counts.doubles,
        SampleTriples=counts.triples,
        SampleQuadruples=counts.quadruples,
        SampleEquationsPerBatch=counts.sampled_total,
        FullEquationCount=sum(totals),
        EffectiveSampleRatio=counts.effective_ratio,
        HamiltonianPath=hamiltonian_path,
        HamiltonianFingerprint=hamiltonian_fingerprint,
        HamiltonianStorage=config.dense_hamiltonian ? "dense" : "sparse",
        ExpMatrixStorage="dense fixed-electron-number sector",
        ExpSectorDimension=sector_dimension,
        RecordStateError=true,
        StateErrorMetric="CI_RMSE_per_excite",
        GlobalStateErrorMetric="global_L2",
        GlobalStateNormalization="reference_coefficient_one",
        FCIStatePath=fci_path,
        FCIGroundEnergy=fci_ground_energy,
        JuliaThreads=nthreads(),
        BLASThreads=BLAS.get_num_threads(),
    )])
    CSV.write(path, frame)
    return nothing
end

function initial_state_and_factors(
    mode,
    rank,
    rref,
    H,
    t2,
    L_t2,
    L_ERI,
    h_mo,
    mo_energy,
    step_size,
    cpd_max_iter,
    sector_indices,
)
    if mode == "HF"
        state = im_approx_evo(step_size, H, rref)
        A, B, D = im_approx_evo_sqrt_CPD_decomp(
            L_ERI,
            h_mo,
            mo_energy,
            step_size,
            rank,
        )
    elseif mode == "DF"
        state = build_expT_state_dense_sector(rref, sector_indices, t2)
        A, B, D = t2_sqrt_CPD_decomp(L_t2, rank; max_iter=cpd_max_iter)
    else
        error("Unknown initialization mode $mode")
    end
    t_s = zeros(Float64, size(L_ERI, 1), size(L_ERI, 2))
    return state, t_s, A, B, D
end


function lowrank_initialization_fingerprint(
    config,
    molecule,
    mode,
    rank,
    hamiltonian_fingerprint,
)
    identity = join(
        (
            "format=1",
            "molecule=$molecule",
            "mode=$mode",
            "rank=$rank",
            "seed=$(config.initialization_seed)",
            "step=$(config.step_size)",
            "cpd=$(config.cpd_max_iter)",
            "hamiltonian=$hamiltonian_fingerprint",
        ),
        ";",
    )
    return bytes2hex(SHA.sha256(identity))
end


function lowrank_initialization_cache_path(
    config,
    molecule,
    mode,
    rank,
    hamiltonian_fingerprint,
)
    digest = lowrank_initialization_fingerprint(
        config,
        molecule,
        mode,
        rank,
        hamiltonian_fingerprint,
    )[1:20]
    return joinpath(
        config.initialization_cache_dir,
        "lowrank_initialization_$(molecule)_$(mode)_rank_$(rank)_$(digest).jld2",
    )
end


"""Load/build the one canonical low-rank initialization for an ablation.

Both parameterizations call this routine. Direct therefore starts from the
same physical state, singles, and reconstructed doubles as Low-rank, even
when the serial driver executes the four corners in separate Julia processes.
"""
function load_or_build_lowrank_initialization(
    molecule,
    mode,
    rank,
    config,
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
    initialization_key = (mode, rank)
    return lock(initialization_lock) do
        if !haskey(initialization_cache, initialization_key)
            cache_path = lowrank_initialization_cache_path(
                config,
                molecule,
                mode,
                rank,
                hamiltonian_fingerprint,
            )
            initialization_fingerprint = lowrank_initialization_fingerprint(
                config,
                molecule,
                mode,
                rank,
                hamiltonian_fingerprint,
            )
            expected = Dict{String,Any}(
                "initialization_format_version" => 1,
                "molecule" => molecule,
                "mode" => mode,
                "rank" => rank,
                "initialization_seed" => config.initialization_seed,
                "step_size" => config.step_size,
                "cpd_max_iter" => config.cpd_max_iter,
                "hamiltonian_fingerprint" => hamiltonian_fingerprint,
                "initialization_fingerprint" => initialization_fingerprint,
            )
            initialization = if isfile(cache_path)
                saved = load(cache_path)
                for (key, value) in expected
                    haskey(saved, key) ||
                        error("Initialization cache lacks $key: $cache_path")
                    saved[key] == value || error(
                        "Initialization cache $key mismatch in $cache_path",
                    )
                end
                required = ("state", "t_s", "A", "B", "D")
                all(key -> haskey(saved, key), required) || error(
                    "Initialization cache arrays are incomplete: $cache_path",
                )
                @info "Loaded shared low-rank initialization" molecule mode rank cache_path
                (saved["state"], saved["t_s"], saved["A"], saved["B"], saved["D"])
            else
                Random.seed!(
                    config.initialization_seed + rank +
                    (mode == "DF" ? 10000 : 0),
                )
                built = initial_state_and_factors(
                    mode,
                    rank,
                    rref,
                    H,
                    t2,
                    L_t2,
                    L_ERI,
                    h_mo,
                    mo_energy,
                    config.step_size,
                    config.cpd_max_iter,
                    sector_indices,
                )
                state, t_s, A, B, D = built
                mkpath(config.initialization_cache_dir)
                temporary_path = tempname(config.initialization_cache_dir)
                jldsave(
                    temporary_path;
                    state,
                    t_s,
                    A,
                    B,
                    D,
                    initialization_format_version=1,
                    molecule,
                    mode,
                    rank,
                    initialization_seed=config.initialization_seed,
                    step_size=config.step_size,
                    cpd_max_iter=config.cpd_max_iter,
                    hamiltonian_fingerprint,
                    initialization_fingerprint,
                )
                mv(temporary_path, cache_path; force=false)
                @info "Built shared low-rank initialization" molecule mode rank cache_path
                built
            end
            initialization_cache[initialization_key] = initialization
        end
        deepcopy(initialization_cache[initialization_key])
    end
end


function direct_from_lowrank_initialization(initialization)
    state, t_s, A, B, D = initialization
    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)
    return copy(state), copy(t_s), Float64.(real.(t_d))
end


function run_rank(
    molecule,
    mode,
    rank,
    config,
    rref,
    H,
    e_nuc,
    t2,
    L_t2,
    L_ERI,
    h_mo,
    mo_energy,
    state_error_cache,
    sector_indices,
    hamiltonian_fingerprint,
)
    stem = trace_stem(
        mode,
        molecule,
        rank;
        objective_mode=config.objective_mode,
    )
    trace_path = joinpath(config.results_dir, stem * "_trace.csv")
    checkpoint_path = joinpath(config.state_dir, stem * "_checkpoint.jld2")

    if config.resume && isfile(checkpoint_path)
        saved = load(checkpoint_path)
        saved["molecule"] == molecule || error("Molecule mismatch in $checkpoint_path")
        saved["mode"] == mode || error("Mode mismatch in $checkpoint_path")
        saved["rank"] == rank || error("Rank mismatch in $checkpoint_path")
        if haskey(saved, "objective_mode")
            saved["objective_mode"] == config.objective_mode ||
                error("objective_mode mismatch in $checkpoint_path")
        elseif config.objective_mode == "normed"
            @warn "Inferring normed objective for a legacy checkpoint" checkpoint_path
        else
            error("Checkpoint lacks objective_mode metadata: $checkpoint_path")
        end
        haskey(saved, "floor_eps") ||
            error("Checkpoint lacks floor_eps metadata: $checkpoint_path")
        saved["floor_eps"] == config.floor_eps ||
            error("floor_eps mismatch in $checkpoint_path")
        haskey(saved, "step_size") && saved["step_size"] == config.step_size ||
            error("step_size metadata mismatch in $checkpoint_path")
        haskey(saved, "hamiltonian_fingerprint") &&
            saved["hamiltonian_fingerprint"] == hamiltonian_fingerprint ||
            error(
                "Hamiltonian fingerprint mismatch in $checkpoint_path. " *
                "The current DF h/g tensors cannot resume this trajectory.",
            )
        if config.record_state_error
            haskey(saved, "record_state_error") && saved["record_state_error"] ||
                error(
                    "Checkpoint lacks per-iteration state errors: $checkpoint_path. " *
                    "Use fresh IMEVO_RESULTS_DIR and IMEVO_STATE_DIR directories.",
                )
            saved["state_error_max_excite"] == config.state_error_max_excite ||
                error("state_error_max_excite mismatch in $checkpoint_path")
        end
        state = saved["state"]
        t_s = saved["t_s"]
        A = saved["A"]
        B = saved["B"]
        D = saved["D"]
        last_energy = saved["last_energy"]
        completed_iteration = saved["completed_iteration"]
        trace_df = read_l2_checkpoint_trace(saved, trace_path)
        nrow(trace_df) == completed_iteration ||
            error("Trace/checkpoint iteration mismatch for $stem")
        if config.record_state_error &&
           !("CI_RMSE_per_excite" in names(trace_df))
            error(
                "Trace lacks CI_RMSE_per_excite history: $trace_path. " *
                "Use fresh IMEVO_RESULTS_DIR and IMEVO_STATE_DIR directories.",
            )
        end
        @info "Resuming low-rank job" objective_mode=config.objective_mode molecule mode rank completed_iteration target=config.steps
    else
        Random.seed!(config.seed + rank + (mode == "DF" ? 10000 : 0))
        state, t_s, A, B, D = initial_state_and_factors(
            mode,
            rank,
            rref,
            H,
            t2,
            L_t2,
            L_ERI,
            h_mo,
            mo_energy,
            config.step_size,
            config.cpd_max_iter,
            sector_indices,
        )
        last_energy =
            real(dot(state, H * state) / dot(state, state)) + e_nuc
        completed_iteration = 0
        trace_df = if config.record_state_error
            DataFrame(
                Iteration=Int[],
                Energy=Float64[],
                EnergyStep=Float64[],
                FitIterations=Int[],
                FitTime=Float64[],
                CI_RMSE_per_excite=Float64[],
                GlobalL2Absolute=Float64[],
                GlobalL2Relative=Float64[],
                TargetIntermediateNorm=Float64[],
            )
        else
            DataFrame(
                Iteration=Int[],
                Energy=Float64[],
                EnergyStep=Float64[],
                FitIterations=Int[],
                FitTime=Float64[],
            )
        end
    end

    if completed_iteration >= config.steps
        @info "Low-rank job already complete" objective_mode=config.objective_mode molecule mode rank completed_iteration
        return last_energy
    end

    for iteration in (completed_iteration + 1):config.steps
        state = im_approx_evo(config.step_size, H, state)
        _, c_s, c_d, c_t, c_q =
            CI_extract_amps(state, 4; inter_norm=true)
        fit_stats, (t_s, A, B, D) = if config.objective_mode == "normed"
            ClusterAnsatz.CC_fit_sqrt_ABD_SD_SDTQ_normed(
                BFGS(),
                t_s,
                A,
                B,
                D,
                (c_s, c_d, c_t, c_q);
                auto_diff=AutoEnzyme(),
                max_iter=config.fit_max_iter,
                loss_weights=(1.0, 1.0, 1.0, 1.0),
                floor_eps=config.floor_eps,
            )
        else
            ClusterAnsatz.CC_fit_sqrt_ABD_SD_SDTQ(
                BFGS(),
                t_s,
                A,
                B,
                D,
                (c_s, c_d, c_t, c_q);
                auto_diff=AutoEnzyme(),
                max_iter=config.fit_max_iter,
                loss_weights=LOSS_WEIGHTS,
            )
        end
        t_d = t2_sqrt_g_contract_A_B_D(A, B, D)
        state = build_expT_state_dense_sector(
            rref,
            sector_indices,
            t_s,
            t_d,
        )
        energy = real(dot(state, H * state) / dot(state, state)) + e_nuc
        energy_step = abs(energy - last_energy)
        state_error = if config.record_state_error
            ClusterAnsatz.CI_RMSE_per_excite(state_error_cache, state)
        else
            NaN
        end
        if config.record_state_error
            l2_absolute, l2_relative, target_norm = global_l2_errors(state_error_cache, state)
            push!(
                trace_df,
                (
                    iteration,
                    energy,
                    energy_step,
                    fit_stats.iterations,
                    fit_stats.time,
                    state_error,
                    l2_absolute,
                    l2_relative,
                    target_norm,
                ),
            )
        else
            push!(
                trace_df,
                (
                    iteration,
                    energy,
                    energy_step,
                    fit_stats.iterations,
                    fit_stats.time,
                ),
            )
        end
        last_energy = energy

        if iteration == 1 || iteration % config.log_every == 0
            if config.record_state_error
                @info "Low-rank progress" thread=threadid() objective_mode=config.objective_mode molecule mode rank iteration energy energy_step state_error fit_iterations=fit_stats.iterations
            else
                @info "Low-rank progress" thread=threadid() objective_mode=config.objective_mode molecule mode rank iteration energy energy_step fit_iterations=fit_stats.iterations
            end
        end
        converged = energy_step < config.energy_tolerance
        if iteration % config.checkpoint_every == 0 ||
           iteration == config.steps || converged
            write_checkpoint(
                trace_path,
                checkpoint_path,
                trace_df,
                state,
                t_s,
                A,
                B,
                D,
                last_energy,
                iteration,
                molecule,
                mode,
                rank,
                config.objective_mode,
                config.floor_eps,
                config.step_size,
                config.record_state_error,
                config.state_error_max_excite,
                hamiltonian_fingerprint,
            )
        end
        if converged
            @info "Low-rank job converged" objective_mode=config.objective_mode molecule mode rank iteration energy energy_step
            return energy
        end
    end
    return last_energy
end


function run_sampled_rank(
    molecule,
    mode,
    rank,
    sample_ratio,
    sampling_seed,
    config,
    rref,
    H,
    e_nuc,
    t2,
    L_t2,
    L_ERI,
    h_mo,
    mo_energy,
    state_error_cache,
    sector_indices,
    fci_ground_energy,
    fci_path,
    hamiltonian_path,
    hamiltonian_fingerprint,
    initialization_cache,
    initialization_lock,
)
    state_error_cache === nothing &&
        error("Combined low-rank/subsampling runs require an FCI state-error cache")
    stem = trace_stem(
        mode,
        molecule,
        rank;
        enable_subsampling=true,
        sample_ratio,
        sampling_seed,
        sampling_strategy=config.sampling_strategy,
        parameterization=config.parameterization,
        full_fit_regime=config.full_fit_regime,
        objective_mode=config.objective_mode,
    )
    trace_path = joinpath(config.results_dir, stem * "_trace.csv")
    checkpoint_path = joinpath(config.state_dir, stem * "_checkpoint.jld2")
    config_path = joinpath(config.results_dir, stem * "_config.csv")
    if config.resume && isfile(checkpoint_path)
        saved = load(checkpoint_path)
        validate_sampled_checkpoint(
            saved,
            checkpoint_path,
            molecule,
            mode,
            rank,
            sample_ratio,
            sampling_seed,
            config,
            hamiltonian_fingerprint,
        )
        state = saved["state"]
        t_s = saved["t_s"]
        A = saved["A"]
        B = saved["B"]
        D = saved["D"]
        last_energy = Float64(saved["last_energy"])
        completed_iteration = Int(saved["completed_iteration"])
        cumulative_fit_time = Float64(saved["cumulative_fit_time"])
        cumulative_sample_equation_batches =
            Int(saved["cumulative_sample_equation_batches"])
        trace_df = read_l2_checkpoint_trace(saved, trace_path)
        nrow(trace_df) == completed_iteration ||
            error("Trace/checkpoint iteration mismatch for $stem")
        required_columns = (
            "EnergyError",
            "CI_RMSE",
            "FitTime",
            "CumulativeFitTime",
            "OuterIterations",
            "InnerIterations",
            "FullLossMonitor",
            "SampleEquationCount",
            "ParameterCount",
            "FullFitRegime",
        )
        all(column -> column in names(trace_df), required_columns) ||
            error("Combined trace schema is incomplete: $trace_path")
        if !("ObjectiveEvaluations" in names(trace_df))
            inner_column = findfirst(==("InnerIterations"), names(trace_df))
            insertcols!(
                trace_df,
                inner_column + 1,
                :ObjectiveEvaluations => zeros(Int, nrow(trace_df)),
                :GradientEvaluations => zeros(Int, nrow(trace_df)),
            )
        end
        if "Parameterization" in names(trace_df)
            all(==("lowrank"), trace_df.Parameterization) ||
                error("Trace parameterization mismatch: $trace_path")
        else
            trace_df[!, "Parameterization"] = fill("lowrank", nrow(trace_df))
        end
        @info "Resuming combined low-rank/subsampling job" objective_mode=config.objective_mode molecule mode rank sample_ratio sampling_seed strategy=config.sampling_strategy completed_iteration target=config.steps
    else
        state, t_s, A, B, D = load_or_build_lowrank_initialization(
            molecule,
            mode,
            rank,
            config,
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
        last_energy =
            Float64(real(dot(state, H * state) / dot(state, state)) + e_nuc)
        completed_iteration = 0
        cumulative_fit_time = 0.0
        cumulative_sample_equation_batches = 0
        trace_df = DataFrame(
            Iteration=Int[],
            Energy=Float64[],
            EnergyError=Float64[],
            EnergyStep=Float64[],
            CI_RMSE=Float64[],
            CI_RMSE_per_excite=Float64[],
            GlobalL2Absolute=Float64[],
            GlobalL2Relative=Float64[],
            TargetIntermediateNorm=Float64[],
            FitTime=Float64[],
            CumulativeFitTime=Float64[],
            OptimizerTime=Float64[],
            FitIterations=Int[],
            OuterIterations=Int[],
            InnerIterations=Int[],
            ObjectiveEvaluations=Int[],
            GradientEvaluations=Int[],
            InitialFullNormedLoss=Float64[],
            FullLossMonitor=Float64[],
            LastBatchSampledLoss=Float64[],
            FullLossMonitorEvaluations=Int[],
            BestOuterIteration=Int[],
            PatienceCounter=Int[],
            PatienceExhausted=Bool[],
            SampleSingles=Int[],
            SampleDoubles=Int[],
            SampleTriples=Int[],
            SampleQuadruples=Int[],
            SampleEquationCount=Int[],
            FullEquationCount=Int[],
            EffectiveSampleRatio=Float64[],
            SampleEquationBatchCount=Int[],
            CumulativeSampleEquationBatchCount=Int[],
            NominalSampleEquationEvaluations=Int[],
            FullMonitorEquationEvaluations=Int[],
            ParameterCount=Int[],
            TQSampleRatio=Float64[],
            SamplingSeed=Int[],
            SamplingStrategy=String[],
            Parameterization=String[],
            FullFitRegime=String[],
        )
        if config.objective_mode == "absolute"
            rename!(
                trace_df,
                :InitialFullNormedLoss => :InitialFullAbsoluteLoss,
            )
        end
    end

    # Write metadata only after an existing checkpoint has passed every
    # compatibility check.  A failed resume must never relabel an old trace
    # with the newly requested floor/optimizer settings.
    write_sampled_job_config(
        config_path,
        molecule,
        mode,
        rank,
        sample_ratio,
        sampling_seed,
        config,
        hamiltonian_path,
        hamiltonian_fingerprint,
        fci_path,
        fci_ground_energy,
        length(sector_indices),
    )

    if completed_iteration >= config.steps
        @info "Combined low-rank/subsampling job already complete" objective_mode=config.objective_mode molecule mode rank sample_ratio completed_iteration
        return (;
            energy=last_energy,
            energy_error=abs(last_energy - fci_ground_energy),
            ci_rmse=Float64(trace_df[end, "CI_RMSE"]),
            cumulative_fit_time,
        )
    end

    fixed_sample_indices = config.sampling_strategy == "fixed" ?
        gen_tq_sampled_indices(Xoshiro(sampling_seed), sample_ratio) : nothing

    if completed_iteration == 0 && config.warmup_fit
        # Compile the exact sampled objective/AD/optimizer path before timing
        # the physical trajectory.  The fitted copy is deliberately discarded,
        # so every configuration still starts from the identical initialization.
        _, warm_c_s, warm_c_d, warm_c_t, warm_c_q =
            CI_extract_amps(state, 4; inter_norm=true)
        warm_started = time_ns()
        fit_lowrank_with_tq_subsampling(
            copy(t_s),
            copy(A),
            copy(B),
            copy(D),
            (warm_c_s, warm_c_d, warm_c_t, warm_c_q),
            rank,
            sample_ratio,
            config.sampling_strategy,
            sampling_seed,
            0,
            config,
            fixed_sample_indices,
        )
        @info "Completed unmeasured sampled-fit warm-up" objective_mode=config.objective_mode molecule mode rank sample_ratio elapsed_seconds=(time_ns() - warm_started) / 1.0e9
    end

    for iteration in (completed_iteration + 1):config.steps
        state = im_approx_evo(config.step_size, H, state)
        _, c_s, c_d, c_t, c_q =
            CI_extract_amps(state, 4; inter_norm=true)
        fit_statistics, (t_s, A, B, D) =
            fit_lowrank_with_tq_subsampling(
                t_s,
                A,
                B,
                D,
                (c_s, c_d, c_t, c_q),
                rank,
                sample_ratio,
                config.sampling_strategy,
                sampling_seed,
                iteration,
                config,
                fixed_sample_indices,
            )
        t_d = t2_sqrt_g_contract_A_B_D(A, B, D)
        state = build_expT_state_dense_sector(
            rref,
            sector_indices,
            t_s,
            t_d,
        )
        energy =
            Float64(real(dot(state, H * state) / dot(state, state)) + e_nuc)
        energy_step = abs(energy - last_energy)
        energy_error = abs(energy - fci_ground_energy)
        ci_rmse = ClusterAnsatz.CI_RMSE_per_excite(
            state_error_cache,
            state,
        )
        l2_absolute, l2_relative, target_norm = global_l2_errors(state_error_cache, state)
        cumulative_fit_time += fit_statistics.fit_time
        cumulative_sample_equation_batches +=
            fit_statistics.sample_equation_batch_count
        counts = fit_statistics.sample_counts
        push!(
            trace_df,
            (
                iteration,
                energy,
                energy_error,
                energy_step,
                ci_rmse,
                ci_rmse,
                l2_absolute,
                l2_relative,
                target_norm,
                fit_statistics.fit_time,
                cumulative_fit_time,
                fit_statistics.optimizer_time,
                fit_statistics.inner_iterations,
                fit_statistics.outer_iterations,
                fit_statistics.inner_iterations,
                fit_statistics.objective_evaluations,
                fit_statistics.gradient_evaluations,
                fit_statistics.initial_full_loss,
                fit_statistics.best_full_loss,
                fit_statistics.last_sampled_loss,
                fit_statistics.full_loss_evaluations,
                fit_statistics.best_outer_iteration,
                fit_statistics.patience_counter,
                fit_statistics.patience_exhausted,
                counts.singles,
                counts.doubles,
                counts.triples,
                counts.quadruples,
                counts.sampled_total,
                counts.full_total,
                counts.effective_ratio,
                fit_statistics.sample_equation_batch_count,
                cumulative_sample_equation_batches,
                fit_statistics.nominal_sample_equation_evaluations,
                fit_statistics.full_monitor_equation_evaluations,
                fit_statistics.parameter_count,
                sample_ratio,
                sampling_seed,
                config.sampling_strategy,
                config.parameterization,
                config.full_fit_regime,
            ),
        )
        last_energy = energy

        if iteration == 1 || iteration % config.log_every == 0
            @info "Combined low-rank/subsampling progress" thread=threadid() objective_mode=config.objective_mode molecule mode rank sample_ratio sampling_seed strategy=config.sampling_strategy iteration energy energy_error energy_step ci_rmse full_loss=fit_statistics.best_full_loss outer_iterations=fit_statistics.outer_iterations inner_iterations=fit_statistics.inner_iterations fit_time=fit_statistics.fit_time
        end
        converged = energy_step < config.energy_tolerance
        if iteration % config.checkpoint_every == 0 ||
           iteration == config.steps || converged
            write_sampled_checkpoint(
                trace_path,
                checkpoint_path,
                trace_df,
                state,
                t_s,
                A,
                B,
                D,
                last_energy,
                iteration,
                cumulative_fit_time,
                cumulative_sample_equation_batches,
                molecule,
                mode,
                rank,
                sample_ratio,
                sampling_seed,
                config,
                hamiltonian_fingerprint,
            )
        end
        if converged
            @info "Combined low-rank/subsampling job converged" objective_mode=config.objective_mode molecule mode rank sample_ratio iteration energy energy_error ci_rmse
            return (;
                energy,
                energy_error,
                ci_rmse,
                cumulative_fit_time,
            )
        end
    end
    return (;
        energy=last_energy,
        energy_error=abs(last_energy - fci_ground_energy),
        ci_rmse=Float64(trace_df[end, "CI_RMSE"]),
        cumulative_fit_time,
    )
end


function run_sampled_direct(
    molecule,
    mode,
    sample_ratio,
    sampling_seed,
    config,
    rref,
    H,
    e_nuc,
    t2,
    L_t2,
    L_ERI,
    h_mo,
    mo_energy,
    state_error_cache,
    sector_indices,
    fci_ground_energy,
    fci_path,
    hamiltonian_path,
    hamiltonian_fingerprint,
    initialization_cache,
    initialization_lock,
)
    state_error_cache === nothing &&
        error("Combined direct/subsampling runs require an FCI state-error cache")
    config.parameterization == "direct" ||
        error("run_sampled_direct requires parameterization=direct")
    rank = 0 # metadata sentinel only; direct SD has no CPD rank parameter.
    stem = trace_stem(
        mode,
        molecule,
        rank;
        enable_subsampling=true,
        sample_ratio,
        sampling_seed,
        sampling_strategy=config.sampling_strategy,
        parameterization=config.parameterization,
        full_fit_regime=config.full_fit_regime,
        objective_mode=config.objective_mode,
    )
    trace_path = joinpath(config.results_dir, stem * "_trace.csv")
    checkpoint_path = joinpath(config.state_dir, stem * "_checkpoint.jld2")
    config_path = joinpath(config.results_dir, stem * "_config.csv")

    if config.resume && isfile(checkpoint_path)
        saved = load(checkpoint_path)
        validate_sampled_checkpoint(
            saved,
            checkpoint_path,
            molecule,
            mode,
            rank,
            sample_ratio,
            sampling_seed,
            config,
            hamiltonian_fingerprint,
        )
        state = saved["state"]
        t_s = saved["t_s"]
        t_d = saved["t_d"]
        last_energy = Float64(saved["last_energy"])
        completed_iteration = Int(saved["completed_iteration"])
        cumulative_fit_time = Float64(saved["cumulative_fit_time"])
        cumulative_sample_equation_batches =
            Int(saved["cumulative_sample_equation_batches"])
        trace_df = read_l2_checkpoint_trace(saved, trace_path)
        nrow(trace_df) == completed_iteration ||
            error("Trace/checkpoint iteration mismatch for $stem")
        required_columns = (
            "EnergyError",
            "CI_RMSE",
            "FitTime",
            "CumulativeFitTime",
            "OuterIterations",
            "InnerIterations",
            "ObjectiveEvaluations",
            "GradientEvaluations",
            "FullLossMonitor",
            "SampleEquationCount",
            "ParameterCount",
            "Parameterization",
            "FullFitRegime",
        )
        all(column -> column in names(trace_df), required_columns) ||
            error("Combined direct trace schema is incomplete: $trace_path")
        all(==("direct"), trace_df.Parameterization) ||
            error("Trace parameterization mismatch: $trace_path")
        @info "Resuming combined direct/subsampling job" objective_mode=config.objective_mode molecule mode sample_ratio sampling_seed strategy=config.sampling_strategy completed_iteration target=config.steps
    else
        lowrank_initialization = load_or_build_lowrank_initialization(
            molecule,
            mode,
            config.initialization_rank,
            config,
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
        state, t_s, t_d = direct_from_lowrank_initialization(
            lowrank_initialization,
        )
        last_energy =
            Float64(real(dot(state, H * state) / dot(state, state)) + e_nuc)
        completed_iteration = 0
        cumulative_fit_time = 0.0
        cumulative_sample_equation_batches = 0
        trace_df = DataFrame(
            Iteration=Int[],
            Energy=Float64[],
            EnergyError=Float64[],
            EnergyStep=Float64[],
            CI_RMSE=Float64[],
            CI_RMSE_per_excite=Float64[],
            GlobalL2Absolute=Float64[],
            GlobalL2Relative=Float64[],
            TargetIntermediateNorm=Float64[],
            FitTime=Float64[],
            CumulativeFitTime=Float64[],
            OptimizerTime=Float64[],
            FitIterations=Int[],
            OuterIterations=Int[],
            InnerIterations=Int[],
            ObjectiveEvaluations=Int[],
            GradientEvaluations=Int[],
            InitialFullNormedLoss=Float64[],
            FullLossMonitor=Float64[],
            LastBatchSampledLoss=Float64[],
            FullLossMonitorEvaluations=Int[],
            BestOuterIteration=Int[],
            PatienceCounter=Int[],
            PatienceExhausted=Bool[],
            SampleSingles=Int[],
            SampleDoubles=Int[],
            SampleTriples=Int[],
            SampleQuadruples=Int[],
            SampleEquationCount=Int[],
            FullEquationCount=Int[],
            EffectiveSampleRatio=Float64[],
            SampleEquationBatchCount=Int[],
            CumulativeSampleEquationBatchCount=Int[],
            NominalSampleEquationEvaluations=Int[],
            FullMonitorEquationEvaluations=Int[],
            ParameterCount=Int[],
            TQSampleRatio=Float64[],
            SamplingSeed=Int[],
            SamplingStrategy=String[],
            Parameterization=String[],
            FullFitRegime=String[],
        )
        if config.objective_mode == "absolute"
            rename!(
                trace_df,
                :InitialFullNormedLoss => :InitialFullAbsoluteLoss,
            )
        end
    end

    # As for the low-rank path, metadata is written only after resume
    # validation so a rejected checkpoint cannot relabel an old trace.
    write_sampled_job_config(
        config_path,
        molecule,
        mode,
        rank,
        sample_ratio,
        sampling_seed,
        config,
        hamiltonian_path,
        hamiltonian_fingerprint,
        fci_path,
        fci_ground_energy,
        length(sector_indices),
    )

    if completed_iteration >= config.steps
        @info "Combined direct/subsampling job already complete" objective_mode=config.objective_mode molecule mode sample_ratio completed_iteration
        return (;
            energy=last_energy,
            energy_error=abs(last_energy - fci_ground_energy),
            ci_rmse=Float64(trace_df[end, "CI_RMSE"]),
            cumulative_fit_time,
        )
    end

    fixed_sample_indices = config.sampling_strategy == "fixed" ?
        gen_tq_sampled_indices(Xoshiro(sampling_seed), sample_ratio) : nothing

    if completed_iteration == 0 && config.warmup_fit
        _, warm_c_s, warm_c_d, warm_c_t, warm_c_q =
            CI_extract_amps(state, 4; inter_norm=true)
        warm_started = time_ns()
        fit_direct_with_tq_subsampling(
            copy(t_s),
            copy(t_d),
            (warm_c_s, warm_c_d, warm_c_t, warm_c_q),
            sample_ratio,
            config.sampling_strategy,
            sampling_seed,
            0,
            config,
            fixed_sample_indices,
        )
        @info "Completed unmeasured direct sampled-fit warm-up" objective_mode=config.objective_mode molecule mode sample_ratio elapsed_seconds=(time_ns() - warm_started) / 1.0e9
    end

    for iteration in (completed_iteration + 1):config.steps
        state = im_approx_evo(config.step_size, H, state)
        _, c_s, c_d, c_t, c_q =
            CI_extract_amps(state, 4; inter_norm=true)
        fit_statistics, (t_s, t_d) = fit_direct_with_tq_subsampling(
            t_s,
            t_d,
            (c_s, c_d, c_t, c_q),
            sample_ratio,
            config.sampling_strategy,
            sampling_seed,
            iteration,
            config,
            fixed_sample_indices,
        )
        state = build_expT_state_dense_sector(
            rref,
            sector_indices,
            t_s,
            t_d,
        )
        energy =
            Float64(real(dot(state, H * state) / dot(state, state)) + e_nuc)
        energy_step = abs(energy - last_energy)
        energy_error = abs(energy - fci_ground_energy)
        ci_rmse = ClusterAnsatz.CI_RMSE_per_excite(
            state_error_cache,
            state,
        )
        l2_absolute, l2_relative, target_norm = global_l2_errors(state_error_cache, state)
        cumulative_fit_time += fit_statistics.fit_time
        cumulative_sample_equation_batches +=
            fit_statistics.sample_equation_batch_count
        counts = fit_statistics.sample_counts
        push!(
            trace_df,
            (
                iteration,
                energy,
                energy_error,
                energy_step,
                ci_rmse,
                ci_rmse,
                l2_absolute,
                l2_relative,
                target_norm,
                fit_statistics.fit_time,
                cumulative_fit_time,
                fit_statistics.optimizer_time,
                fit_statistics.inner_iterations,
                fit_statistics.outer_iterations,
                fit_statistics.inner_iterations,
                fit_statistics.objective_evaluations,
                fit_statistics.gradient_evaluations,
                fit_statistics.initial_full_loss,
                fit_statistics.best_full_loss,
                fit_statistics.last_sampled_loss,
                fit_statistics.full_loss_evaluations,
                fit_statistics.best_outer_iteration,
                fit_statistics.patience_counter,
                fit_statistics.patience_exhausted,
                counts.singles,
                counts.doubles,
                counts.triples,
                counts.quadruples,
                counts.sampled_total,
                counts.full_total,
                counts.effective_ratio,
                fit_statistics.sample_equation_batch_count,
                cumulative_sample_equation_batches,
                fit_statistics.nominal_sample_equation_evaluations,
                fit_statistics.full_monitor_equation_evaluations,
                fit_statistics.parameter_count,
                sample_ratio,
                sampling_seed,
                config.sampling_strategy,
                config.parameterization,
                config.full_fit_regime,
            ),
        )
        last_energy = energy

        if iteration == 1 || iteration % config.log_every == 0
            @info "Combined direct/subsampling progress" thread=threadid() objective_mode=config.objective_mode molecule mode sample_ratio sampling_seed strategy=config.sampling_strategy iteration energy energy_error energy_step ci_rmse full_loss=fit_statistics.best_full_loss outer_iterations=fit_statistics.outer_iterations inner_iterations=fit_statistics.inner_iterations fit_time=fit_statistics.fit_time
        end
        converged = energy_step < config.energy_tolerance
        if iteration % config.checkpoint_every == 0 ||
           iteration == config.steps || converged
            write_sampled_direct_checkpoint(
                trace_path,
                checkpoint_path,
                trace_df,
                state,
                t_s,
                t_d,
                last_energy,
                iteration,
                cumulative_fit_time,
                cumulative_sample_equation_batches,
                molecule,
                mode,
                sample_ratio,
                sampling_seed,
                config,
                hamiltonian_fingerprint,
            )
        end
        if converged
            @info "Combined direct/subsampling job converged" objective_mode=config.objective_mode molecule mode sample_ratio iteration energy energy_error ci_rmse
            return (;
                energy,
                energy_error,
                ci_rmse,
                cumulative_fit_time,
            )
        end
    end
    return (;
        energy=last_energy,
        energy_error=abs(last_energy - fci_ground_energy),
        ci_rmse=Float64(trace_df[end, "CI_RMSE"]),
        cumulative_fit_time,
    )
end

function main()
    molecule = get(ENV, "IMEVO_MOL_NAME", "LiH")
    haskey(DEFAULT_RANKS, molecule) ||
        error("IMEVO_MOL_NAME must be LiH, H2O, or H4; got $molecule")
    objective_mode = lowercase(strip(
        get(ENV, "IMEVO_OBJECTIVE_MODE", "absolute"),
    ))
    objective_mode in ("normed", "absolute") ||
        error("IMEVO_OBJECTIVE_MODE must be normed or absolute")
    parameterization = lowercase(strip(
        get(ENV, "IMEVO_PARAMETERIZATION", "lowrank"),
    ))
    parameterization in ("lowrank", "direct") ||
        error("IMEVO_PARAMETERIZATION must be lowrank or direct")
    ranks = parameterization == "lowrank" ?
        env_list("IMEVO_RANKS", DEFAULT_RANKS[molecule], x -> parse(Int, x)) :
        [0]
    modes = uppercase.(env_list("IMEVO_MODES", ["HF", "DF"], identity))
    all(mode -> mode in ("HF", "DF"), modes) ||
        error("IMEVO_MODES may contain only HF and DF")
    enable_subsampling = env_bool("IMEVO_ENABLE_SUBSAMPLING", false)
    sample_ratios = env_list(
        "IMEVO_SAMPLE_RATIOS",
        DEFAULT_SAMPLE_RATIOS,
        x -> parse(Float64, x),
    )
    all(ratio -> 0.0 <= ratio <= 1.0, sample_ratios) ||
        error(
            "IMEVO_SAMPLE_RATIOS values must lie in [0,1]; q=0 is the S/D-only baseline",
        )
    enable_subsampling && any(iszero, sample_ratios) && parameterization != "direct" &&
        error("The zero-sampling baseline requires unconstrained direct S/D amplitudes")
    length(unique(sample_ratios)) == length(sample_ratios) ||
        error("IMEVO_SAMPLE_RATIOS values must be unique")
    sampling_strategy = lowercase(strip(
        get(ENV, "IMEVO_SAMPLING_STRATEGY", "resampled"),
    ))
    sampling_strategy in ("fixed", "resampled") ||
        error("IMEVO_SAMPLING_STRATEGY must be fixed or resampled")
    full_fit_regime = lowercase(strip(
        get(ENV, "IMEVO_FULL_FIT_REGIME", "controlled"),
    ))
    full_fit_regime in ("controlled", "legacy_one_shot") ||
        error(
            "IMEVO_FULL_FIT_REGIME must be controlled or legacy_one_shot",
        )

    postfix = get(ENV, "IMEVO_MOL_POSTFIX", "")
    parameterization == "direct" && !enable_subsampling &&
        error(
            "IMEVO_PARAMETERIZATION=direct currently requires " *
            "IMEVO_ENABLE_SUBSAMPLING=true (use q=1 for a full-T/Q direct fit)",
        )
    objective_dir_prefix = objective_mode == "normed" ?
        "normed_loss" : "absolute_loss"
    default_results_subdir = if enable_subsampling
        parameterization == "direct" ?
            "$(objective_dir_prefix)_direct_subsampling" :
            "$(objective_dir_prefix)_lowrank_subsampling"
    else
        objective_dir_prefix
    end
    results_dir = normpath(
        get(
            ENV,
            "IMEVO_RESULTS_DIR",
            joinpath(EVOLUTION_ROOT, "results", "evolution", default_results_subdir),
        ),
    )
    state_dir = normpath(
        get(
            ENV,
            "IMEVO_STATE_DIR",
            joinpath(results_dir, "state"),
        ),
    )
    mkpath(results_dir)
    mkpath(state_dir)
    initialization_cache_dir = normpath(get(
        ENV,
        "IMEVO_INITIALIZATION_CACHE_DIR",
        joinpath(state_dir, "_shared_initialization"),
    ))
    mkpath(initialization_cache_dir)

    config = (;
        results_dir,
        state_dir,
        steps=env_int("IMEVO_STEPS", DEFAULT_STEPS[molecule]),
        step_size=env_float("IMEVO_STEP_SIZE", 0.05),
        fit_max_iter=env_int("IMEVO_FIT_MAX_ITER", 20000),
        floor_eps=env_float("IMEVO_FLOOR_EPS", 1e-4),
        cpd_max_iter=env_int("IMEVO_CPD_MAX_ITER", 20000),
        energy_tolerance=env_float("IMEVO_ENERGY_TOL", 1.0e-9),
        checkpoint_every=env_int("IMEVO_CHECKPOINT_EVERY", 10),
        log_every=env_int("IMEVO_LOG_EVERY", 10),
        resume=env_bool("IMEVO_RESUME", true),
        dense_hamiltonian=env_bool(
            "IMEVO_DENSE_HAMILTONIAN",
            molecule != "H4",
        ),
        record_state_error=env_bool("IMEVO_RECORD_STATE_ERROR", true),
        state_error_max_excite=env_int("IMEVO_STATE_ERROR_MAX_EXCITE", 4),
        seed=env_int("IMEVO_SEED", DEFAULT_SEED),
        initialization_seed=env_int("IMEVO_INITIALIZATION_SEED", DEFAULT_SEED),
        initialization_rank=env_int(
            "IMEVO_INITIALIZATION_RANK",
            DEFAULT_SELECTED_RANKS[molecule],
        ),
        initialization_cache_dir,
        objective_mode,
        parameterization,
        enable_subsampling,
        sample_ratios,
        sampling_strategy,
        full_fit_regime,
        sample_scaling=env_bool("IMEVO_SAMPLE_SCALING", true),
        sample_learn_rate=env_float("IMEVO_SAMPLE_LEARN_RATE", 0.1),
        sample_decay_rate=env_float("IMEVO_SAMPLE_DECAY_RATE", 0.004),
        sample_decay_iter=env_int("IMEVO_SAMPLE_DECAY_ITER", 10),
        sample_inner_iter=env_int("IMEVO_SAMPLE_INNER_ITER", 20),
        sample_max_outer_iter=env_int("IMEVO_SAMPLE_MAX_OUTER_ITER", 50),
        sample_min_outer_iter=env_int("IMEVO_SAMPLE_MIN_OUTER_ITER", 3),
        sample_patience=env_int("IMEVO_SAMPLE_PATIENCE", 8),
        sample_stopping_tol=env_float("IMEVO_SAMPLE_STOPPING_TOL", 1.0e-8),
        warmup_fit=env_bool("IMEVO_WARMUP_FIT", false),
    )
    config.objective_mode == "absolute" || error("This L2-history driver requires unweighted absolute fitting")
    config.record_state_error || error("This driver requires IMEVO_RECORD_STATE_ERROR=true")
    config.floor_eps >= 0 || error("IMEVO_FLOOR_EPS must be nonnegative")
    config.enable_subsampling && config.parameterization == "lowrank" &&
        config.floor_eps == 0 &&
        error("Sampled low-rank kernels require a positive floor to avoid zero-block 0/0")
    config.energy_tolerance >= 0 ||
        error("IMEVO_ENERGY_TOL must be nonnegative")
    config.sample_learn_rate > 0 ||
        error("IMEVO_SAMPLE_LEARN_RATE must be positive")
    0 <= config.sample_decay_rate < 1 ||
        error("IMEVO_SAMPLE_DECAY_RATE must lie in [0,1)")
    config.sample_decay_iter >= 1 ||
        error("IMEVO_SAMPLE_DECAY_ITER must be positive")
    config.sample_inner_iter >= 1 ||
        error("IMEVO_SAMPLE_INNER_ITER must be positive")
    config.sample_max_outer_iter >= 1 ||
        error("IMEVO_SAMPLE_MAX_OUTER_ITER must be positive")
    1 <= config.sample_min_outer_iter <= config.sample_max_outer_iter ||
        error(
            "IMEVO_SAMPLE_MIN_OUTER_ITER must lie between 1 and " *
            "IMEVO_SAMPLE_MAX_OUTER_ITER",
        )
    config.sample_patience >= 1 ||
        error("IMEVO_SAMPLE_PATIENCE must be positive")
    config.sample_stopping_tol >= 0 ||
        error("IMEVO_SAMPLE_STOPPING_TOL must be nonnegative")

    h5_path = joinpath(EVOLUTION_INPUTS, "$(molecule)_DF$(postfix).h5")
    @info "Loading DF data" molecule h5_path
    _, ne, h_mo, g_mo, mo_energy, e_nuc, t2, df_tensor = read_DF(h5_path)
    nmo = size(h_mo, 1)
    n_occ = ne
    n_vir = nmo - ne
    _, _, _, _, _, _, _, _, ref = ClusterAnsatz.init!(n_occ, n_vir)
    full_rank = n_occ * n_vir
    if config.parameterization == "lowrank"
        all(rank -> 1 <= rank <= full_rank, ranks) ||
            error("Ranks must lie in 1:$full_rank; got $ranks")
    end
    1 <= config.initialization_rank <= full_rank ||
        error(
            "IMEVO_INITIALIZATION_RANK must lie in 1:$full_rank; " *
            "got $(config.initialization_rank)",
        )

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
    H = config.dense_hamiltonian ? Matrix(H) : sparse(H)
    @info "Hamiltonian storage selected" molecule storage=typeof(H)

    # build_expT_state/expv must receive a dense vector; sparse vectors are
    # orders of magnitude slower even when the excitation operator is sparse.
    rref = Vector{Float64}(real.(ref))
    @info "CC exponential vector storage selected" storage=typeof(rref)
    sector_indices = electron_sector_indices(H, ne)
    @info "CC exponential matrix storage selected" storage="dense fixed-electron sector" sector_dimension=length(sector_indices)
    config.state_error_max_excite in 0:min(n_occ, n_vir) ||
        error(
            "IMEVO_STATE_ERROR_MAX_EXCITE must lie in 0:$(min(n_occ, n_vir)); " *
            "got $(config.state_error_max_excite)",
        )
    fci_path = normpath(
        get(
            ENV,
            "IMEVO_FCI_PATH",
            joinpath(EVOLUTION_INPUTS, "$(molecule)_FCI$(postfix).jld2"),
        ),
    )
    ground_state = nothing
    state_error_cache = nothing
    fci_ground_energy = NaN
    fci_residual = NaN
    need_fci_reference = config.record_state_error || config.enable_subsampling
    if need_fci_reference
        ground_state, fci_ground_energy, fci_residual =
            load_or_build_ground_state(
                H,
                e_nuc,
                ne,
                sector_indices,
                fci_path,
            )
        state_error_cache = CIRMSERankCache(
            ground_state;
            max_excite=config.state_error_max_excite,
        )
        isapprox(fci_ground_energy, EXPECTED_FCI_ENERGIES[molecule];
            atol=1.0e-8, rtol=1.0e-10) || error(
            "FCI energy $fci_ground_energy does not match the expected geometry for $molecule",
        )
    end
    L_ERI = df_tensor[1:n_occ, (n_occ + 1):(n_occ + n_vir), :]
    L_t2 = t2_DF_Laplace_decomp(df_tensor, mo_energy)

    uses_lowrank_sampled_kernel =
        config.enable_subsampling &&
        config.parameterization == "lowrank" &&
        any(
            ratio -> ratio < 1.0 ||
                config.full_fit_regime != "legacy_one_shot",
            config.sample_ratios,
        )
    only_legacy_complete_fits =
        config.enable_subsampling &&
        config.full_fit_regime == "legacy_one_shot" &&
        all(==(1.0), config.sample_ratios)
    mixes_legacy_complete_and_sampled_fits =
        config.enable_subsampling &&
        config.full_fit_regime == "legacy_one_shot" &&
        any(==(1.0), config.sample_ratios) &&
        any(ratio -> ratio < 1.0, config.sample_ratios)
    configured_loss_name = if config.enable_subsampling
        if mixes_legacy_complete_and_sampled_fits
            if config.objective_mode == "normed"
                config.parameterization == "direct" ?
                    "CC_loss_SD_SDTQ_normed (q=1); CC_loss_SD_SDTQ_term_sampled_normed (q<1)" :
                    "CC_loss_sqrt_ABD_SD_SDTQ_normed (q=1); CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed (q<1)"
            else
                config.parameterization == "direct" ?
                    "CC_loss_SD_SDTQ (q=1); CC_loss_SD_SDTQ_term_sampled (q<1)" :
                    "CC_loss_sqrt_ABD_SD_SDTQ (q=1); absolute-equivalent CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed (q<1)"
            end
        elseif only_legacy_complete_fits
            if config.objective_mode == "normed"
                config.parameterization == "direct" ?
                    "CC_loss_SD_SDTQ_normed" :
                    "CC_loss_sqrt_ABD_SD_SDTQ_normed"
            else
                config.parameterization == "direct" ?
                    "CC_loss_SD_SDTQ" :
                    "CC_loss_sqrt_ABD_SD_SDTQ"
            end
        elseif config.objective_mode == "normed"
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ_term_sampled_normed" :
                "CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed"
        else
            config.parameterization == "direct" ?
                "CC_loss_SD_SDTQ_term_sampled" :
                "absolute-equivalent CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed"
        end
    else
        config.objective_mode == "normed" ?
            "CC_fit_sqrt_ABD_SD_SDTQ_normed" :
            "CC_fit_sqrt_ABD_SD_SDTQ"
    end

    run_signature = require_run_signature(config, molecule, ranks, modes, hamiltonian_fingerprint)
    config_df = DataFrame([
        (;
            Molecule=molecule,
            RunSignature=run_signature,
            ObjectiveMode=config.objective_mode,
            Parameterization=config.parameterization,
            FullRank=full_rank,
            Ranks=config.parameterization == "lowrank" ? join(ranks, ";") : "",
            Modes=join(modes, ";"),
            Steps=config.steps,
            StepSize=config.step_size,
            FitMaxIter=config.fit_max_iter,
            FloorEps=config.floor_eps,
            FloorEpsRole=config.objective_mode == "normed" ?
                "additive floor in each per-rank normalization denominator" :
                (uses_lowrank_sampled_kernel ?
                    "internal sampled-kernel denominator, cancelled exactly by rank weights" :
                    "unused by the absolute objective"),
            CPDMaxIter=config.cpd_max_iter,
            EnergyTolerance=config.energy_tolerance,
            Loss=configured_loss_name,
            Normalization=config.objective_mode == "normed" ?
                "per-rank squared CI norm plus floor_eps" :
                "none; unnormalized sum of squared SDTQ residuals",
            EnableSubsampling=config.enable_subsampling,
            TQSampleRatios=join(config.sample_ratios, ";"),
            SDSampleRatio=1.0,
            SamplingStrategy=config.sampling_strategy,
            SamplingScaling=config.sample_scaling,
            SampleLearnRate=config.sample_learn_rate,
            SampleDecayRate=config.sample_decay_rate,
            SampleDecayIter=config.sample_decay_iter,
            SampleInnerIter=config.sample_inner_iter,
            SampleMaxOuterIter=config.sample_max_outer_iter,
            SampleMinOuterIter=config.sample_min_outer_iter,
            SamplePatience=config.sample_patience,
            SampleStoppingTolerance=config.sample_stopping_tol,
            FullFitRegime=config.full_fit_regime,
            QOneFitRegime=config.full_fit_regime == "controlled" ?
                "controlled full-T/Q BFGS restarts with full-loss monitoring" :
                "single complete $(config.objective_mode)-loss BFGS",
            QOneFullFitMaxIter=config.fit_max_iter,
            QOneStoppingRule=config.full_fit_regime == "controlled" ?
                "full-loss patience or SampledMaxInnerIterationBudget" :
                "BFGS native convergence or QOneFullFitMaxIter",
            SampledFitRegime=
                "T/Q-sampled BFGS restarts with full-loss monitoring",
            SampledMaxInnerIterationBudget=
                config.sample_inner_iter * config.sample_max_outer_iter,
            SampledStoppingRule=
                "full-loss patience or SampledMaxInnerIterationBudget",
            WarmupFit=config.warmup_fit,
            WarmStartAcrossEvolutionSteps=true,
            DenseHamiltonian=config.dense_hamiltonian,
            HamiltonianPath=hamiltonian_path,
            HamiltonianFingerprint=hamiltonian_fingerprint,
            HamiltonianStorage=string(typeof(H)),
            ExpVectorStorage=string(typeof(rref)),
            ExpMatrixStorage="Matrix in fixed-electron-number sector",
            ExpSectorDimension=length(sector_indices),
            RecordStateError=
                config.record_state_error || config.enable_subsampling,
            StateErrorMetric="CI_RMSE_per_excite",
            GlobalStateErrorMetric="global_L2",
            GlobalStateNormalization="reference_coefficient_one",
            StateErrorMaxExcite=config.state_error_max_excite,
            FCIStatePath=need_fci_reference ? fci_path : "",
            FCIGroundEnergy=fci_ground_energy,
            FCIResidual=fci_residual,
            JuliaThreads=nthreads(),
            BLASThreads=BLAS.get_num_threads(),
            Seed=config.seed,
            InitializationSeed=config.initialization_seed,
            InitializationRank=config.parameterization == "direct" ?
                config.initialization_rank :
                (length(ranks) == 1 ? only(ranks) : missing),
            InitializationCacheDir=config.initialization_cache_dir,
        ),
    ])
    master_config_name = if config.enable_subsampling
        parameterization_tag = config.parameterization == "direct" ?
            "_direct" : ""
        objective_tag = config.objective_mode == "normed" ? "" : "_absolute"
        "run_config_$(molecule)_combined$(parameterization_tag)_$(config.sampling_strategy)_base_seed_$(config.seed)$(objective_tag).csv"
    else
        config.objective_mode == "normed" ?
            "run_config_$(molecule).csv" :
            "run_config_$(molecule)_absolute.csv"
    end
    CSV.write(joinpath(results_dir, master_config_name), config_df)

    initialization_cache = Dict{Tuple{String,Int},Any}()
    initialization_lock = ReentrantLock()
    for mode in modes
        if config.enable_subsampling
            jobs = if config.parameterization == "direct"
                # Direct SD has no rank axis: exactly one job per q prevents
                # multiple threads from targeting the same direct stem.
                [(0, ratio) for ratio in config.sample_ratios]
            else
                [
                    (rank, ratio)
                    for rank in ranks for ratio in config.sample_ratios
                ]
            end
            final_results = Vector{NamedTuple}(undef, length(jobs))
            job_seeds = [
                sampling_job_seed(config.seed, mode, ratio)
                for (rank, ratio) in jobs
            ]
            @threads for index in eachindex(jobs)
                rank, ratio = jobs[index]
                final_results[index] = if config.parameterization == "direct"
                    run_sampled_direct(
                        molecule,
                        mode,
                        ratio,
                        job_seeds[index],
                        config,
                        rref,
                        H,
                        e_nuc,
                        t2,
                        L_t2,
                        L_ERI,
                        h_mo,
                        mo_energy,
                        state_error_cache,
                        sector_indices,
                        fci_ground_energy,
                        fci_path,
                        hamiltonian_path,
                        hamiltonian_fingerprint,
                        initialization_cache,
                        initialization_lock,
                    )
                else
                    run_sampled_rank(
                        molecule,
                        mode,
                        rank,
                        ratio,
                        job_seeds[index],
                        config,
                        rref,
                        H,
                        e_nuc,
                        t2,
                        L_t2,
                        L_ERI,
                        h_mo,
                        mo_energy,
                        state_error_cache,
                        sector_indices,
                        fci_ground_energy,
                        fci_path,
                        hamiltonian_path,
                        hamiltonian_fingerprint,
                        initialization_cache,
                        initialization_lock,
                    )
                end
            end
            for index in eachindex(jobs)
                rank, ratio = jobs[index]
                job_seed = job_seeds[index]
                result = final_results[index]
                stem = trace_stem(
                    mode,
                    molecule,
                    rank;
                    enable_subsampling=true,
                    sample_ratio=ratio,
                    sampling_seed=job_seed,
                    sampling_strategy=config.sampling_strategy,
                    parameterization=config.parameterization,
                    full_fit_regime=config.full_fit_regime,
                    objective_mode=config.objective_mode,
                )
                CSV.write(
                    joinpath(results_dir, stem * "_final_res.csv"),
                    DataFrame([(
                        ObjectiveMode=config.objective_mode,
                        Parameterization=config.parameterization,
                        Rank=config.parameterization == "direct" ? missing : rank,
                        TQSampleRatio=ratio,
                        SamplingSeed=job_seed,
                        SamplingStrategy=config.sampling_strategy,
                        FullFitRegime=config.full_fit_regime,
                        Energy=result.energy,
                        EnergyError=result.energy_error,
                        CI_RMSE=result.ci_rmse,
                        CumulativeFitTime=result.cumulative_fit_time,
                    )]),
                )
            end
        else
            final_energies = Vector{Float64}(undef, length(ranks))
            @threads for index in eachindex(ranks)
                rank = ranks[index]
                final_energies[index] = run_rank(
                    molecule,
                    mode,
                    rank,
                    config,
                    rref,
                    H,
                    e_nuc,
                    t2,
                    L_t2,
                    L_ERI,
                    h_mo,
                    mo_energy,
                    state_error_cache,
                    sector_indices,
                    hamiltonian_fingerprint,
                )
            end
            summary = DataFrame(
                ObjectiveMode=fill(config.objective_mode, length(ranks)),
                Rank=ranks,
                Energy=final_energies,
            )
            summary_path = joinpath(
                results_dir,
                "$(trace_stem(mode, molecule, nothing; objective_mode=config.objective_mode))_final_res.csv",
            )
            CSV.write(summary_path, summary)
        end
    end
    @info "Process peak resident memory" peak_rss_bytes=Sys.maxrss()
    @info "Completed imaginary-time experiment" objective_mode=config.objective_mode molecule parameterization ranks modes enable_subsampling sample_ratios sampling_strategy full_fit_regime results_dir
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
