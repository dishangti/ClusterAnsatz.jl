using StatsBase
using Random
using Optimization
using OptimizationOptimJL
using ForwardDiff
using ReverseDiff
using Enzyme
using LineSearches

export CC_fit_SDT_SDTQ_term_sampled, CC_fit_SD_SDTQ_term_sampled,
    CC_fit_SD_SDTQ_CC_sampled, CC_fit_SD_SDTQ_CI_sampled,
    gen_SDTQ_sampled_indices, CC_loss_SD_SDTQ_term_sampled,
    CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed

function gen_SDTQ_sampled_indices(sample_ratios::NTuple{4,Real})
    ratio_s, ratio_d, ratio_t, ratio_q = sample_ratios
    occ_indices = 1:N_occ[]
    vir_indices = 1:N_vir[]

    # singles
    total_s = N_occ[] * N_vir[]
    n_samples = ceil(Int, total_s * ratio_s)
    # sampling from 1:total_s
    lin = sample(1:total_s, n_samples; replace=false)
    # convert linear indices to (i, a) pairs
    indices_s = Vector{Tuple{Int,Int}}(undef, n_samples)
    @inbounds for k in eachindex(lin)
        t = lin[k] - 1
        io = (t % N_occ[]) + 1
        iv = (t ÷ N_occ[]) + 1
        indices_s[k] = (occ_indices[io], vir_indices[iv])
    end

    # doubles
    total_d = binomial(N_occ[], 2) * binomial(N_vir[], 2)
    indices_d = Tuple{Int, Int, Int, Int}[]
    # full calculation
    sizehint!(indices_d, total_d)
    for i in occ_indices, j in (i+1):N_occ[], a in vir_indices, b in (a+1):N_vir[]
        push!(indices_d, (i, j, a, b))
    end
    n_samples = ceil(Int, total_d * ratio_d)
    indices_d = sample(indices_d, n_samples, replace=false)
    
    # triples
    total_t = binomial(N_occ[], 3) * binomial(N_vir[], 3)
    indices_t = Tuple{Int, Int, Int, Int, Int, Int}[]
    # full calculation
    sizehint!(indices_t, total_t)
    for i in occ_indices, j in (i+1):N_occ[], k in (j+1):N_occ[], a in vir_indices, b in (a+1):N_vir[], c in (b+1):N_vir[]
        push!(indices_t, (i, j, k, a, b, c))
    end
    n_samples = ceil(Int, total_t * ratio_t)
    indices_t = sample(indices_t, n_samples, replace=false)

    # quadruples
    total_q = binomial(N_occ[], 4) * binomial(N_vir[], 4)
    indices_q = Tuple{Int, Int, Int, Int, Int, Int, Int, Int}[]
    # full calculation
    sizehint!(indices_q, total_q)
    for i in occ_indices, j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in vir_indices, b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        push!(indices_q, (i, j, k, l, a, b, c, d))
    end
    n_samples = ceil(Int, total_q * ratio_q)
    indices_q = sample(indices_q, n_samples, replace=false)

    return ((indices_s, indices_d, indices_t, indices_q), (total_s, total_d, total_t, total_q))
end

"""
    CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
        p, rank, c, norms, sample_indices;
        scaling=false, weights=(1.0, 1.0, 1.0, 1.0), floor_eps=1e-4,
    )

Evaluate the rank-normalized SDTQ fitting loss on sampled residual equations
while keeping the doubles amplitudes in the low-rank square-root ABD
parametrization. With all equations selected this is numerically identical to
`CC_loss_sqrt_ABD_SD_SDTQ_normed`.
"""
function CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
    p::AbstractVector{T},
    rank::Int,
    c::Tuple{
        AbstractArray{U,2},
        AbstractArray{U,4},
        AbstractArray{U,6},
        AbstractArray{U,8},
    },
    norms::NTuple{4,Float64},
    sample_indices::Tuple;
    scaling::Bool=false,
    weights::NTuple{4,Float64}=(1.0, 1.0, 1.0, 1.0),
    floor_eps::Float64=1e-4,
) where {T<:Real,U<:Real}
    floor_eps >= 0 || throw(ArgumentError("floor_eps must be nonnegative"))
    rank > 0 || throw(ArgumentError("rank must be positive"))

    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    index = 1
    offset = N_occ[] * N_vir[]
    t_s = reshape(@view(p[index:(index + offset - 1)]), N_occ[], N_vir[])
    index += offset
    offset = rank * N_occ[]
    A = reshape(@view(p[index:(index + offset - 1)]), N_occ[], rank)
    index += offset
    offset = rank * N_vir[]
    B = reshape(@view(p[index:(index + offset - 1)]), N_vir[], rank)
    index += offset
    offset = rank * rank
    D = reshape(@view(p[index:(index + offset - 1)]), rank, rank)
    index + offset - 1 == length(p) ||
        throw(ArgumentError("low-rank parameter vector has the wrong length"))

    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)
    res_s, res_d, res_t, res_q =
        gen_CC_SD_SDTQ_res(c..., t_s, t_d)

    L_s = zero(T)
    for (i, a) in indices_s
        L_s += abs2(res_s(i, a))
    end
    if scaling && !isempty(indices_s)
        L_s *= total_s / length(indices_s)
    end
    L_s /= norms[1]^2 + floor_eps

    L_d = zero(T)
    for (i, j, a, b) in indices_d
        L_d += abs2(res_d(i, j, a, b))
    end
    if scaling && !isempty(indices_d)
        L_d *= total_d / length(indices_d)
    end
    L_d /= norms[2]^2 + floor_eps

    L_t = zero(T)
    for (i, j, k, a, b, c_index) in indices_t
        L_t += abs2(res_t(i, j, k, a, b, c_index))
    end
    if scaling && !isempty(indices_t)
        L_t *= total_t / length(indices_t)
    end
    L_t /= norms[3]^2 + floor_eps

    L_q = zero(T)
    for (i, j, k, l, a, b, c_index, d) in indices_q
        L_q += abs2(res_q(i, j, k, l, a, b, c_index, d))
    end
    if scaling && !isempty(indices_q)
        L_q *= total_q / length(indices_q)
    end
    L_q /= norms[4]^2 + floor_eps

    return weights[1] * L_s + weights[2] * L_d +
           weights[3] * L_t + weights[4] * L_q
end

function CC_loss_SD_SDTQ_term_sampled(p::AbstractVector{T},
                                c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where {T<:Real, U<:Complex}
    c_s, c_d, c_t, c_q = c
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    p = real_to_complex(p)
    t_s_vec = @view p[1:total_s]
    t_d_vec = @view p[total_s+1:end]

    t_s = reshape(t_s_vec, N_occ[], N_vir[])
    t_d = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = t_d_vec[n]
        n += 1
    end
    
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)
    
    # Singles Loss
    L_s_sum = zero(T)
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        # Unbiased estimator scaling
        if scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end

    # Doubles Loss
    L_d_sum = zero(T)
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end

    # Triples Loss
    L_t_sum = zero(T)
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling
            L_t_sum *= (total_t / length(indices_t))
        end
    end

    # Quadruples Loss
    L_q_sum = zero(T)
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling
            L_q_sum *= (total_q / length(indices_q))
        end
    end

    return L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
end
function CC_loss_SD_SDTQ_term_sampled(p::AbstractVector{T},
                                c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where {T<:Real, U<:Real}
    c_s, c_d, c_t, c_q = c
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    t_s_vec = @view p[1:total_s]
    t_d_vec = @view p[total_s+1:end]

    t_s = reshape(t_s_vec, N_occ[], N_vir[])
    t_d = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = t_d_vec[n]
        n += 1
    end
    
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)
    
    # Singles Loss
    L_s_sum = zero(T)
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        # Unbiased estimator scaling
        if scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end

    # Doubles Loss
    L_d_sum = zero(T)
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end

    # Triples Loss
    L_t_sum = zero(T)
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling
            L_t_sum *= (total_t / length(indices_t))
        end
    end

    # Quadruples Loss
    L_q_sum = zero(T)
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling
            L_q_sum *= (total_q / length(indices_q))
        end
    end

    return L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
end
function CC_loss_SD_SDTQ_term_sampled(
                                t::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}},
                                c::Tuple{AbstractArray{V, 2}, AbstractArray{V, 4}, AbstractArray{V, 6}, AbstractArray{V, 8}},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where {U<:Number, V<:Number}
    c_s, c_d, c_t, c_q = c
    t_s, t_d = t
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)
    
    # Singles Loss
    L_s_sum = 0
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        if scaling
            # Unbiased estimator scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end

    # Doubles Loss
    L_d_sum = 0
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end

    # Triples Loss
    L_t_sum = 0
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling 
            L_t_sum *= (total_t / length(indices_t))
        end
    end

    # Quadruples Loss
    L_q_sum = 0
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling  
            L_q_sum *= (total_q / length(indices_q))
        end
    end

    L = L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
    return L
end

function CC_loss_SD_SDTQ_term_sampled_normed(p::AbstractVector{T},
                                c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                norms::NTuple{4, Float64},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                floor_eps::Float64 = 1e-4) where {T<:Real, U<:Complex}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    p = real_to_complex(p)
    t_s_vec = @view p[1:total_s]
    t_d_vec = @view p[total_s+1:end]

    t_s = reshape(t_s_vec, N_occ[], N_vir[])
    t_d = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = t_d_vec[n]
        n += 1
    end
    
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    # Singles Loss
    L_s_sum = zero(T)
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        # Unbiased estimator scaling
        if scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end
    L_s_sum /= (norm_s^2 + floor_eps)

    # Doubles Loss
    L_d_sum = zero(T)
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end
    L_d_sum /= (norm_d^2 + floor_eps)

    # Triples Loss
    L_t_sum = zero(T)
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling
            L_t_sum *= (total_t / length(indices_t))
        end
    end
    L_t_sum /= (norm_t^2 + floor_eps)

    # Quadruples Loss
    L_q_sum = zero(T)
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling
            L_q_sum *= (total_q / length(indices_q))
        end
    end
    L_q_sum /= (norm_q^2 + floor_eps)

    return L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
end
function CC_loss_SD_SDTQ_term_sampled_normed(p::AbstractVector{T},
                                c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                norms::NTuple{4, Float64},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                floor_eps::Float64 = 1e-4) where {T<:Real, U<:Real}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    t_s_vec = @view p[1:total_s]
    t_d_vec = @view p[total_s+1:end]

    t_s = reshape(t_s_vec, N_occ[], N_vir[])
    t_d = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = t_d_vec[n]
        n += 1
    end
    
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)
    
    # Singles Loss
    L_s_sum = zero(T)
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        # Unbiased estimator scaling
        if scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end
    L_s_sum /= (norm_s^2 + floor_eps)

    # Doubles Loss
    L_d_sum = zero(T)
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end
    L_d_sum /= (norm_d^2 + floor_eps)

    # Triples Loss
    L_t_sum = zero(T)
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling
            L_t_sum *= (total_t / length(indices_t))
        end
    end
    L_t_sum /= (norm_t^2 + floor_eps)

    # Quadruples Loss
    L_q_sum = zero(T)
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling
            L_q_sum *= (total_q / length(indices_q))
        end
    end
    L_q_sum /= (norm_q^2 + floor_eps)

    return L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
end

function CC_fit_SD_SDTQ_term_sampled_normed(method::Type{<:Optim.AbstractOptimizer},
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int),
                                loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                floor_eps::Float64 = 1e-4,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Complex
    """
    Subsampling with only one subset.
    """
    c_s, c_d, c_t, c_q = c
    norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q))

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(real(U), p_len << 1)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    
    loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled_normed(
        u,
        p.c,
        p.norms,
        p.sampled_indices;
        scaling=scaling,
        weights=loss_weights,
        floor_eps=p.floor_eps,
    )
    params = (;
        c = c,
        norms = norms,
        sampled_indices = sampled_indices,
        floor_eps = floor_eps,
    )
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method(); maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled_normed(method::Type{<:Optim.AbstractOptimizer},
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int),
                                loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                floor_eps::Float64 = 1e-4,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Real
    """
    Subsampling with only one subset.
    """
    c_s, c_d, c_t, c_q = c
    norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q))

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(U, p_len)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    
    loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled_normed(
        u,
        p.c,
        p.norms,
        p.sampled_indices;
        scaling=scaling,
        weights=loss_weights,
        floor_eps=p.floor_eps,
    )
    params = (;
        c = c,
        norms = norms,
        sampled_indices = sampled_indices,
        floor_eps = floor_eps,
    )
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method(); maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end

function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4,Real},
                                max_outer_iter::Int, max_inner_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false, init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Complex
    """
    Subsampling with different subset every iteration, with linesearch but without decay or early stopping.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(real(U), p_len << 1)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    for _ in 1:max_outer_iter
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4, Float64}, loss_weights::NTuple{4, Float64}, lr::Float64,
                                decay::Float64, max_outer_iter::Int, max_inner_iter::Int, decay_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                stopping_tol::Float64 = 1e-8,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Complex
    """
    Resubsampling with new subset every few iterations, with early stopping based on loss change and learning rate decay.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(real(U), p_len << 1)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0

    decay_cnt = 0
    last_loss = 0.0
    for _ in 1:max_outer_iter
        loc_method = method(
            alphaguess =  LineSearches.InitialStatic(alpha = lr),
            linesearch = LineSearches.BackTracking()
        )
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling, weights = loss_weights)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, loc_method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations

        loss = CC_loss_SD_SDTQ(minimizer, c; weights = loss_weights)
        if abs(last_loss - loss) < stopping_tol
            break
        end
        last_loss = loss

        decay_cnt += 1
        if decay_cnt % decay_iter == 0
            decay_cnt = 0
            lr *= (1 - decay)
        end
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int),
                                loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Complex
    """
    Subsampling with only one subset.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(real(U), p_len << 1)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    
    loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices;
                                                    scaling = scaling, weights = loss_weights)
    params = (; c = c, sampled_indices = sampled_indices)
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method(); maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4,Real},
                                max_outer_iter::Int, max_inner_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false, init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Real
    """
    Subsampling with different subset every iteration, with linesearch but without decay or early stopping.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
    else
        minimizer = zeros(U, p_len)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    for _ in 1:max_outer_iter
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations
    end

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4, Float64}, loss_weights::NTuple{4, Float64}, lr::Float64,
                                decay::Float64, max_outer_iter::Int, max_inner_iter::Int, decay_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                stopping_tol::Float64 = 1e-8,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Real
    """
    Resubsampling with new subset every few iterations, with early stopping based on loss change and learning rate decay.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
    else
        minimizer = zeros(U, p_len)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0

    decay_cnt = 0
    last_loss = 0.0
    for _ in 1:max_outer_iter
        loc_method = method(
            alphaguess =  LineSearches.InitialStatic(alpha = lr),
            linesearch = LineSearches.BackTracking()
        )
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling, weights = loss_weights)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, loc_method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations

        loss = CC_loss_SD_SDTQ(minimizer, c; weights = loss_weights)
        if abs(last_loss - loss) < stopping_tol
            break
        end
        last_loss = loss

        decay_cnt += 1
        if decay_cnt % decay_iter == 0
            decay_cnt = 0
            lr *= (1 - decay)
        end
    end

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int),
                                loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Real
    """
    Subsampling with only one subset.
    """
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(U, p_len)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    
    loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled(u, p.c, p.sampled_indices;
                                                    scaling = scaling, weights = loss_weights)
    params = (; c = c, sampled_indices = sampled_indices)
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method(); maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end

function CC_fit_SD_SDTQ_term_sampled_normed(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4, Float64}, loss_weights::NTuple{4, Float64}, lr::Float64,
                                decay::Float64, max_outer_iter::Int, max_inner_iter::Int, decay_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                stopping_tol::Float64 = 1e-8,
                                floor_eps::Float64 = 1e-4,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Complex
    """
    Resubsampling with new subset every few iterations, with early stopping based on loss change and learning rate decay.
    """
    c_s, c_d, c_t, c_q = c
    norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q))

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
        minimizer = complex_to_real(minimizer)
    else
        minimizer = zeros(real(U), p_len << 1)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0

    decay_cnt = 0
    last_loss = 0.0
    for _ in 1:max_outer_iter
        loc_method = method(
            alphaguess =  LineSearches.InitialStatic(alpha = lr),
            linesearch = LineSearches.BackTracking()
        )
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled_normed(
            u,
            p.c,
            p.norms,
            p.sampled_indices;
            scaling=scaling,
            weights=loss_weights,
            floor_eps=p.floor_eps,
        )
        params = (;
            c = c,
            norms = norms,
            sampled_indices = sampled_indices,
            floor_eps = floor_eps,
        )
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, loc_method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations

        loss = CC_loss_SD_SDTQ_normed(
            minimizer,
            c,
            norms;
            weights=loss_weights,
            floor_eps=floor_eps,
        )
        if abs(last_loss - loss) < stopping_tol
            break
        end
        last_loss = loss

        decay_cnt += 1
        if decay_cnt % decay_iter == 0
            decay_cnt = 0
            lr *= (1 - decay)
        end
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end
function CC_fit_SD_SDTQ_term_sampled_normed(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{U, 2},AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                                sample_ratios::NTuple{4, Float64}, loss_weights::NTuple{4, Float64}, lr::Float64,
                                decay::Float64, max_outer_iter::Int, max_inner_iter::Int, decay_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                stopping_tol::Float64 = 1e-8,
                                floor_eps::Float64 = 1e-4,
                                init_t::Union{Nothing, Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}}} = nothing)::Tuple where U<:Real
    """
    Resubsampling with new subset every few iterations, with early stopping based on loss change and learning rate decay.
    """
    c_s, c_d, c_t, c_q = c
    norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q))

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    if init_t !== nothing
        minimizer = Vector{U}(undef, p_len)
        init_t_s, init_t_d = init_t
        minimizer[1:t_lens_acc[1]] = vec(init_t_s)
        n = 1
        for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
            @inbounds minimizer[t_lens_acc[1] + n] = init_t_d[i,j,a,b]
            n += 1
        end
    else
        minimizer = zeros(U, p_len)
    end

    ad = auto_diff
    total_iter = 0
    total_time = 0.0

    decay_cnt = 0
    last_loss = 0.0
    for _ in 1:max_outer_iter
        loc_method = method(
            alphaguess =  LineSearches.InitialStatic(alpha = lr),
            linesearch = LineSearches.BackTracking()
        )
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_term_sampled_normed(
            u,
            p.c,
            p.norms,
            p.sampled_indices;
            scaling=scaling,
            weights=loss_weights,
            floor_eps=p.floor_eps,
        )
        params = (;
            c = c,
            norms = norms,
            sampled_indices = sampled_indices,
            floor_eps = floor_eps,
        )
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, loc_method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations

        loss = CC_loss_SD_SDTQ_normed(
            minimizer,
            c,
            norms;
            weights=loss_weights,
            floor_eps=floor_eps,
        )
        if abs(last_loss - loss) < stopping_tol
            break
        end
        last_loss = loss

        decay_cnt += 1
        if decay_cnt % decay_iter == 0
            decay_cnt = 0
            lr *= (1 - decay)
        end
    end

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end

@inline sample_array(p::AbstractArray, mask::AbstractArray{Bool}) = p .* mask

@inline function CC_loss_SD_SDTQ_CC_sampled(p::AbstractVector,
                                c::Tuple,
                                sample_func)
    p = sample_func(p)
    return CC_loss_SD_SDTQ(p, c)
end

function CC_fit_SD_SDTQ_CC_sampled(method::Optim.AbstractOptimizer,
                                c::Tuple{ComplexF64, AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                drop_ratio::Float64;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                max_outer_iter::Int = 4,
                                max_inner_iter::Int = 500)::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(ComplexF64, N_occ[], N_vir[])
    t_d = zeros(ComplexF64, N_occ[], N_occ[], N_vir[], N_vir[])

    minimizer = zeros(Float64, p_len << 1)
    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    for _ in 1:max_outer_iter
        sample_func = gen_sample_func(size(minimizer), drop_ratio)
        loss_func = (u, p) -> CC_loss_SD_SDTQ_CC_sampled(u, p.c, p.sample_func)
        params = (; c = c, sample_func = sample_func)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end

function CC_fit_SD_SDTQ_CI_sampled(method::Optim.AbstractOptimizer,
                                c::Tuple{AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                sample_ratio::Float64;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                max_outer_iter::Int = 4,
                                max_inner_iter::Int = 500)::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(ComplexF64, N_occ[], N_vir[])
    t_d = zeros(ComplexF64, N_occ[], N_occ[], N_vir[], N_vir[])

    minimizer = zeros(Float64, p_len << 1)
    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    for _ in 1:max_outer_iter
        sample_funcs = ntuple(i -> gen_sample_func(size(c[i]), sample_ratio), length(c))
        c_sampled = ntuple(i -> sample_funcs[i](c[i]), length(c))
        loss_func = (u, p) -> CC_loss_SD_SDTQ(u, p.c)
        params = (; c = c_sampled)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    return ((total_time, total_iter), (t_s, t_d))
end

function CC_loss_SDT_SDTQ_term_sampled(p::AbstractVector{T},
                                c::Tuple{AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where T <: Real
    c_s, c_d, c_t, c_q = c
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals

    p = real_to_complex(p)
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):(N_occ[] * N_vir[] + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2)]
    t_t = @view p[(N_occ[] * N_vir[] + 1 + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2):(N_occ[] * N_vir[] + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2 + N_occ[]*(N_occ[]-1)÷2*(N_occ[]-2)÷3*N_vir[]*(N_vir[]-1)÷2*(N_vir[]-2)÷3)]

    t_s = reshape(t_s, N_occ[], N_vir[])   
    tmp = zeros(Complex{T}, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds tmp[i,j,a,b] = t_d[n]
        n += 1
    end
    t_d = tmp
    tmp = zeros(Complex{T}, N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        @inbounds tmp[i,j,k,a,b,c] = t_t[n]
        n += 1
    end
    t_t = tmp
    
    res_s, res_d, res_t, res_q = gen_CC_SDT_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d, t_t)
    
    # Singles Loss
    L_s_sum = zero(T)
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        # Unbiased estimator scaling
        if scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end

    # Doubles Loss
    L_d_sum = zero(T)
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end

    # Triples Loss
    L_t_sum = zero(T)
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling
            L_t_sum *= (total_t / length(indices_t))
        end
    end

    # Quadruples Loss
    L_q_sum = zero(T)
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling
            L_q_sum *= (total_q / length(indices_q))
        end
    end

    return L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
end
function CC_loss_SDT_SDTQ_term_sampled(
                                t::Tuple{AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}},
                                c::Tuple{AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                sample_indices::Tuple;
                                scaling::Bool = false,
                                weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))
    c_s, c_d, c_t, c_q = c
    t_s, t_d = t
    indices, totals = sample_indices
    indices_s, indices_d, indices_t, indices_q = indices
    total_s, total_d, total_t, total_q = totals
    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)
    
    # Singles Loss
    L_s_sum = 0
    if length(indices_s) > 0
        for (i, a) in indices_s
            L_s_sum += abs2(res_s(i, a))
        end
        if scaling
            # Unbiased estimator scaling
            L_s_sum *= (total_s / length(indices_s))
        end
    end

    # Doubles Loss
    L_d_sum = 0
    if length(indices_d) > 0
        for (i, j, a, b) in indices_d
            L_d_sum += abs2(res_d(i, j, a, b))
        end
        if scaling
            L_d_sum *= (total_d / length(indices_d))
        end
    end

    # Triples Loss
    L_t_sum = 0
    if length(indices_t) > 0
        for (i, j, k, a, b, c) in indices_t
            L_t_sum += abs2(res_t(i, j, k, a, b, c))
        end
        if scaling 
            L_t_sum *= (total_t / length(indices_t))
        end
    end

    # Quadruples Loss
    L_q_sum = 0
    if length(indices_q) > 0
        for (i, j, k, l, a, b, c, d) in indices_q
            L_q_sum += abs2(res_q(i, j, k, l, a, b, c, d))
        end
        if scaling  
            L_q_sum *= (total_q / length(indices_q))
        end
    end

    L = L_s_sum * weights[1] + L_d_sum * weights[2] + L_t_sum * weights[3] + L_q_sum * weights[4]
    return L
end

function CC_fit_SDT_SDTQ_term_sampled(method::Optim.AbstractOptimizer,
                                c::Tuple{AbstractArray{ComplexF64, 2},AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                sample_ratios::NTuple{4,Real},
                                max_outer_iter::Int, max_inner_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false)::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 3
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(ComplexF64, N_occ[], N_vir[])
    t_d = zeros(ComplexF64, N_occ[], N_occ[], N_vir[], N_vir[])
    t_t = zeros(ComplexF64, N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[])

    minimizer = zeros(Float64, p_len << 1)
    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    for _ in 1:max_outer_iter
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SDT_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    return ((total_time, total_iter), (t_s, t_d, t_t))
end
function CC_fit_SDT_SDTQ_term_sampled(method::Type{<:Optim.AbstractOptimizer},
                                c::Tuple{AbstractArray{ComplexF64, 2},AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                sample_ratios::NTuple{4, Float64}, loss_weights::NTuple{4, Float64}, lr::Float64,
                                decay::Float64, max_outer_iter::Int, max_inner_iter::Int, decay_iter::Int;
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                stopping_tol::Float64 = 1e-8)::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 3
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(ComplexF64, N_occ[], N_vir[])
    t_d = zeros(ComplexF64, N_occ[], N_occ[], N_vir[], N_vir[])
    t_t = zeros(ComplexF64, N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[])

    minimizer = zeros(Float64, p_len << 1)
    ad = auto_diff
    total_iter = 0
    total_time = 0.0

    decay_cnt = 0
    last_loss = 0.0
    for i in 1:max_outer_iter
        loc_method = method(
            alphaguess =  LineSearches.InitialStatic(alpha = lr),
            linesearch = LineSearches.BackTracking()
        )
        sampled_indices = gen_SDTQ_sampled_indices(sample_ratios)
        loss_func = (u, p) -> CC_loss_SDT_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling, weights = loss_weights)
        params = (; c = c, sampled_indices = sampled_indices)
        opt_func = OptimizationFunction(loss_func, ad)
        prob = OptimizationProblem(opt_func, minimizer, params)
        sol = solve(prob, loc_method; maxiters = max_inner_iter)
        minimizer = sol.u
        total_time += sol.stats.time
        total_iter += sol.stats.iterations

        loss = CC_loss_SDT_SDTQ(minimizer, c; weights = loss_weights)
        if abs(last_loss - loss) < stopping_tol
            break
        end
        last_loss = loss

        decay_cnt += 1
        if decay_cnt % decay_iter == 0
            decay_cnt = 0
            lr *= (1 - decay)
        end
    end
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    return ((total_time, total_iter), (t_s, t_d, t_t))
end
function CC_fit_SDT_SDTQ_term_sampled(method::Optim.AbstractOptimizer,
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{ComplexF64, 2},AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int),
                                loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 3
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(ComplexF64, N_occ[], N_vir[])
    t_d = zeros(ComplexF64, N_occ[], N_occ[], N_vir[], N_vir[])
    t_t = zeros(ComplexF64, N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[])

    minimizer = zeros(Float64, p_len << 1)
    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    
    loss_func = (u, p) -> CC_loss_SDT_SDTQ_term_sampled(u, p.c, p.sampled_indices;
                                                    scaling = scaling, weights = loss_weights)
    params = (; c = c, sampled_indices = sampled_indices)
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method; maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    return ((total_time, total_iter), (t_s, t_d, t_t))
end
function CC_fit_SDT_SDTQ_term_sampled(method::Optim.AbstractOptimizer,
                                sampled_indices::Tuple{Tuple, Tuple{Int, Int, Int, Int}},
                                c::Tuple{AbstractArray{ComplexF64, 2},AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}},
                                t_s::AbstractArray{ComplexF64, 2},
                                t_d::AbstractArray{ComplexF64, 4};
                                auto_diff::AbstractADType = AutoEnzyme(),
                                scaling::Bool = false,
                                max_iter::Int = typemax(Int))::Tuple
    c_s, c_d, c_t, c_q = c

    # Inital vector
    max_T_excite = 2
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = copy(t_s)
    t_d = copy(t_d)
    t_t = copy(t_t)

    minimizer = zeros(ComplexF64, p_len)
    idx = tensor_to_flat!(t_s, minimizer, 0, 1)
    idx = tensor_to_flat!(t_d, minimizer, idx, 2)
    idx = tensor_to_flat!(t_t, minimizer, idx, 3)
    minimizer = complex_to_real(minimizer)
    
    ad = auto_diff
    total_iter = 0
    total_time = 0.0
    loss_func = (u, p) -> CC_loss_SDT_SDTQ_term_sampled(u, p.c, p.sampled_indices; scaling = scaling)
    params = (; c = c, sampled_indices = sampled_indices)
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, minimizer, params)
    sol = solve(prob, method; maxiters = max_iter)
    minimizer = sol.u
    total_time += sol.stats.time
    total_iter += sol.stats.iterations
    minimizer = real_to_complex(minimizer)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    return ((total_time, total_iter), (t_s, t_d, t_t))
end
