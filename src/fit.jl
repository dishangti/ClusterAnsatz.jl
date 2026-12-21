using Combinatorics
using Optimization
using OptimizationOptimJL
using ForwardDiff
using ReverseDiff
using Enzyme

export CC_anal_SD, CC_anal_SDT, CC_anal_SDTQ, CC_fit_SDTQ,
    CC_loss_SD_SDTQ, CC_loss_SDT_SDTQ, CC_fit_sqrt_D_SD_SDTQ,
    CPD_fit, CPD_als_fit, t2_CPD_fit_decomp, CC_fit_sqrt_ABD_SD_SDTQ,
    CC_loss_SD_SDTQ_normed


function CC_anal_SD(c_s::AbstractArray{T, 2},
                    c_d::AbstractArray{T, 4}) where T<:Number
    t_s = zeros(T, (N_occ[], N_vir[]))
    t_d = zeros(T, (N_occ[], N_occ[], N_vir[], N_vir[]))

    t_s = c_s
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = c_d[i,j,a,b] + t_s[i,b] * t_s[j,a] - t_s[i,a] * t_s[j,b]
    end
    return (t_s, t_d)
end

function CC_anal_SDT(c_s::AbstractArray{T, 2},
                    c_d::AbstractArray{T, 4},
                    c_t::AbstractArray{T, 6}) where T<:Number
    t_s = zeros(T, (N_occ[], N_vir[]))
    t_d = zeros(T, (N_occ[], N_occ[], N_vir[], N_vir[]))
    t_t = zeros(T, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))

    t_s = c_s
    ss = reshape(t_s, N_occ[], N_vir[], 1, 1) .* reshape(t_s, 1, 1, N_occ[], N_vir[])   # Non-mutating version

    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d[i,j,a,b] = c_d[i,j,a,b] + t_s[i,b] * t_s[j,a] - t_s[i,a] * t_s[j,b]
    end
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        @inbounds t_t[i,j,k,a,b,c] = c_t[i,j,k,a,b,c] + (-t_d[i, j, b, c] - ss[i,b,j,c] + ss[i,c,j,b])*t_s[k, a] + (t_d[i, k, b, c] + ss[i,b,k,c] - ss[i,c,k,b])*t_s[j, a] + (-t_d[j, k, b, c] - ss[j,b,k,c] + ss[j,c,k,b])*t_s[i, a] - t_d[i, j, a, b]*t_s[k, c] + t_d[i, j, a, c]*t_s[k, b] + t_d[i, k, a, b]*t_s[j, c] - t_d[i, k, a, c]*t_s[j, b] - t_d[j, k, a, b]*t_s[i, c] + t_d[j, k, a, c]*t_s[i, b]
    end
    return (t_s, t_d, t_t)
end

function CC_anal_SDTQ(c_s::AbstractArray{T, 2},
                    c_d::AbstractArray{T, 4},
                    c_t::AbstractArray{T, 6},
                    c_q::AbstractArray{T, 8}) where T<:Number
    # Analysis of the CCSDTQ amplitudes
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(T, (N_occ[], N_vir[]))
    t_d = zeros(T, (N_occ[], N_occ[], N_vir[], N_vir[]))
    t_t = zeros(T, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))
    t_q = zeros(T, (N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[]))

    t_s = c_s
    ss = reshape(t_s, N_occ[], N_vir[], 1, 1) .* reshape(t_s, 1, 1, N_occ[], N_vir[])   # Non-mutating version

    @inbounds for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        t_d[i,j,a,b] = c_d[i,j,a,b] + ss[i,b,j,a] - ss[i,a,j,b]
    end

    @inbounds for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        t_t[i,j,k,a,b,c] = c_t[i,j,k,a,b,c] + (-t_d[i, j, b, c] - ss[i,b,j,c] + ss[i,c,j,b])*t_s[k, a] + (t_d[i, k, b, c] + ss[i,b,k,c] - ss[i,c,k,b])*t_s[j, a] + (-t_d[j, k, b, c] - ss[j,b,k,c] + ss[j,c,k,b])*t_s[i, a] - t_d[i, j, a, b]*t_s[k, c] + t_d[i, j, a, c]*t_s[k, b] + t_d[i, k, a, b]*t_s[j, c] - t_d[i, k, a, c]*t_s[j, b] - t_d[j, k, a, b]*t_s[i, c] + t_d[j, k, a, c]*t_s[i, b]
    end

    @inbounds for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        t_q[i,j,k,l,a,b,c,d] = c_q[i,j,k,l,a,b,c,d] + (-t_d[i, j, b, c] - ss[i,b,j,c] + ss[i,c,j,b])*t_d[k, l, a, d] + (t_d[i, j, b, d] + ss[i,b,j,d] - ss[i,d,j,b])*t_d[k, l, a, c] + (-t_d[i, j, c, d] - ss[i,c,j,d] + ss[i,d,j,c])*t_d[k, l, a, b] + (t_d[i, k, b, c] + ss[i,b,k,c] - ss[i,c,k,b])*t_d[j, l, a, d] + (-t_d[i, k, b, d] - ss[i,b,k,d] + ss[i,d,k,b])*t_d[j, l, a, c] + (t_d[i, k, c, d] + ss[i,c,k,d] - ss[i,d,k,c])*t_d[j, l, a, b] + (-t_d[i, l, b, c] - ss[i,b,l,c] + ss[i,c,l,b])*t_d[j, k, a, d] + (t_d[i, l, b, d] + ss[i,b,l,d] - ss[i,d,l,b])*t_d[j, k, a, c] + (-t_d[i, l, c, d] - ss[i,c,l,d] + ss[i,d,l,c])*t_d[j, k, a, b] + (-t_d[j, k, b, c] - ss[j,b,k,c] + ss[j,c,k,b])*t_d[i, l, a, d] + (t_d[j, k, b, d] + ss[j,b,k,d] - ss[j,d,k,b])*t_d[i, l, a, c] + (-t_d[j, k, c, d] - ss[j,c,k,d] + ss[j,d,k,c])*t_d[i, l, a, b] + (t_d[j, l, b, c] + ss[j,b,l,c] - ss[j,c,l,b])*t_d[i, k, a, d] + (-t_d[j, l, b, d] - ss[j,b,l,d] + ss[j,d,l,b])*t_d[i, k, a, c] + (t_d[j, l, c, d] + ss[j,c,l,d] - ss[j,d,l,c])*t_d[i, k, a, b] + (-t_d[k, l, b, c] - ss[k,b,l,c] + ss[k,c,l,b])*t_d[i, j, a, d] + (t_d[k, l, b, d] + ss[k,b,l,d] - ss[k,d,l,b])*t_d[i, j, a, c] + (-t_d[k, l, c, d] - ss[k,c,l,d] + ss[k,d,l,c])*t_d[i, j, a, b] + (t_d[i, j, b, c]*t_s[k, d] - t_d[i, j, b, d]*t_s[k, c] + t_d[i, j, c, d]*t_s[k, b] - t_d[i, k, b, c]*t_s[j, d] + t_d[i, k, b, d]*t_s[j, c] - t_d[i, k, c, d]*t_s[j, b] + t_d[j, k, b, c]*t_s[i, d] - t_d[j, k, b, d]*t_s[i, c] + t_d[j, k, c, d]*t_s[i, b] + ss[i,b,j,c]*t_s[k, d] - ss[i,b,j,d]*t_s[k, c] - ss[i,c,j,b]*t_s[k, d] + ss[i,c,j,d]*t_s[k, b] + ss[i,d,j,b]*t_s[k, c] - ss[i,d,j,c]*t_s[k, b] + t_t[i, j, k, b, c, d])*t_s[l, a] + (-t_d[i, j, b, c]*t_s[l, d] + t_d[i, j, b, d]*t_s[l, c] - t_d[i, j, c, d]*t_s[l, b] + t_d[i, l, b, c]*t_s[j, d] - t_d[i, l, b, d]*t_s[j, c] + t_d[i, l, c, d]*t_s[j, b] - t_d[j, l, b, c]*t_s[i, d] + t_d[j, l, b, d]*t_s[i, c] - t_d[j, l, c, d]*t_s[i, b] - ss[i,b,j,c]*t_s[l, d] + ss[i,b,j,d]*t_s[l, c] + ss[i,c,j,b]*t_s[l, d] - ss[i,c,j,d]*t_s[l, b] - ss[i,d,j,b]*t_s[l, c] + ss[i,d,j,c]*t_s[l, b] - t_t[i, j, l, b, c, d])*t_s[k, a] + (t_d[i, k, b, c]*t_s[l, d] - t_d[i, k, b, d]*t_s[l, c] + t_d[i, k, c, d]*t_s[l, b] - t_d[i, l, b, c]*t_s[k, d] + t_d[i, l, b, d]*t_s[k, c] - t_d[i, l, c, d]*t_s[k, b] + t_d[k, l, b, c]*t_s[i, d] - t_d[k, l, b, d]*t_s[i, c] + t_d[k, l, c, d]*t_s[i, b] + ss[i,b,k,c]*t_s[l, d] - ss[i,b,k,d]*t_s[l, c] - ss[i,c,k,b]*t_s[l, d] + ss[i,c,k,d]*t_s[l, b] + ss[i,d,k,b]*t_s[l, c] - ss[i,d,k,c]*t_s[l, b] + t_t[i, k, l, b, c, d])*t_s[j, a] + (-t_d[j, k, b, c]*t_s[l, d] + t_d[j, k, b, d]*t_s[l, c] - t_d[j, k, c, d]*t_s[l, b] + t_d[j, l, b, c]*t_s[k, d] - t_d[j, l, b, d]*t_s[k, c] + t_d[j, l, c, d]*t_s[k, b] - t_d[k, l, b, c]*t_s[j, d] + t_d[k, l, b, d]*t_s[j, c] - t_d[k, l, c, d]*t_s[j, b] - ss[j,b,k,c]*t_s[l, d] + ss[j,b,k,d]*t_s[l, c] + ss[j,c,k,b]*t_s[l, d] - ss[j,c,k,d]*t_s[l, b] - ss[j,d,k,b]*t_s[l, c] + ss[j,d,k,c]*t_s[l, b] - t_t[j, k, l, b, c, d])*t_s[i, a] + t_s[i, b]*t_t[j, k, l, a, c, d] - t_s[i, c]*t_t[j, k, l, a, b, d] + t_s[i, d]*t_t[j, k, l, a, b, c] - t_s[j, b]*t_t[i, k, l, a, c, d] + t_s[j, c]*t_t[i, k, l, a, b, d] - t_s[j, d]*t_t[i, k, l, a, b, c] + t_s[k, b]*t_t[i, j, l, a, c, d] - t_s[k, c]*t_t[i, j, l, a, b, d] + t_s[k, d]*t_t[i, j, l, a, b, c] - t_s[l, b]*t_t[i, j, k, a, c, d] + t_s[l, c]*t_t[i, j, k, a, b, d] - t_s[l, d]*t_t[i, j, k, a, b, c]
    end

    return (t_s, t_d, t_t, t_q)
end

@inline function gen_CC_SD_SDTQ_res(c_s::AbstractArray{<: Number, 2},
                                    c_d::AbstractArray{<: Number, 4},
                                    c_t::AbstractArray{<: Number, 6},
                                    c_q::AbstractArray{<: Number, 8},
                                    t_s::AbstractArray{<: Number, 2},
                                    t_d::AbstractArray{<: Number, 4})::NTuple{4, Function}
    # Precompute tensors
    # ss = Array{T}(undef, N_occ[], N_vir[], N_occ[], N_vir[])
    # @inbounds for b in 1:N_vir[], j in 1:N_occ[]
    #     ts_jb = t_s[j,b]
    #     for a in 1:N_vir[], i in 1:N_occ[]
    #         ss[i,a,j,b] = t_s[i,a] * ts_jb
    #     end
    # end
    # @tullio ss[i,a,j,b] = t_s[i,a] * t_s[j,b]  # Not supported by Enzyme


    # dss = Array{T}(undef, N_occ[], N_occ[], N_vir[], N_vir[]) # No significant improvement
    # @inbounds for b in 2:N_vir[], a in 1:b-1, j in 2:N_occ[], i in 1:j-1
    #     dss[i,j,a,b] = t_d[i,j,a,b] - ss[i,a,j,b] + ss[i,b,j,a]
    # end

    ss = reshape(t_s, N_occ[], N_vir[], 1, 1) .* reshape(t_s, 1, 1, N_occ[], N_vir[])   # Non-mutating version

    res_s = let c_s = c_s, t_s = t_s
        @inline ((i::Int,a::Int) -> @inbounds ((- c_s[i,a]) + t_s[i,a]))
    end
    res_d = let c_d = c_d, t_s = t_s, t_d = t_d, ss = ss
        @inline ((i::Int,j::Int,a::Int,b::Int) -> @inbounds ((-c_d[i,j,a,b]) + t_d[i,j,a,b] + ss[i,a,j,b] - ss[i,b,j,a]))
    end
    res_t = let c_t = c_t, t_s = t_s, t_d = t_d, ss = ss
        @inline ((i::Int,j::Int,k::Int,a::Int,b::Int,c::Int) -> @inbounds ((-c_t[i,j,k,a,b,c]) + (t_d[i, j, b, c] + ss[i,b,j,c] - ss[i,c,j,b])*t_s[k, a] + (-t_d[i, k, b, c] - ss[i,b,k,c] + ss[i,c,k,b])*t_s[j, a] + (t_d[j, k, b, c] + ss[j,b,k,c] - ss[j,c,k,b])*t_s[i, a] + t_d[i, j, a, b]*t_s[k, c] - t_d[i, j, a, c]*t_s[k, b] - t_d[i, k, a, b]*t_s[j, c] + t_d[i, k, a, c]*t_s[j, b] + t_d[j, k, a, b]*t_s[i, c] - t_d[j, k, a, c]*t_s[i, b]))
    end
    res_q = let c_q = c_q, t_s = t_s, t_d = t_d, ss = ss
        @inline  ((i::Int,j::Int,k::Int,l::Int,a::Int,b::Int,c::Int,d::Int) -> @inbounds ((-c_q[i,j,k,l,a,b,c,d]) + (t_d[i, j, b, c] + ss[i,b,j,c] - ss[i,c,j,b])*t_d[k, l, a, d] + (-t_d[i, j, b, d] - ss[i,b,j,d] + ss[i,d,j,b])*t_d[k, l, a, c] + (t_d[i, j, c, d] + ss[i,c,j,d] - ss[i,d,j,c])*t_d[k, l, a, b] + (-t_d[i, k, b, c] - ss[i,b,k,c] + ss[i,c,k,b])*t_d[j, l, a, d] + (t_d[i, k, b, d] + ss[i,b,k,d] - ss[i,d,k,b])*t_d[j, l, a, c] + (-t_d[i, k, c, d] - ss[i,c,k,d] + ss[i,d,k,c])*t_d[j, l, a, b] + (t_d[i, l, b, c] + ss[i,b,l,c] - ss[i,c,l,b])*t_d[j, k, a, d] + (-t_d[i, l, b, d] - ss[i,b,l,d] + ss[i,d,l,b])*t_d[j, k, a, c] + (t_d[i, l, c, d] + ss[i,c,l,d] - ss[i,d,l,c])*t_d[j, k, a, b] + (t_d[j, k, b, c] + ss[j,b,k,c] - ss[j,c,k,b])*t_d[i, l, a, d] + (-t_d[j, k, b, d] - ss[j,b,k,d] + ss[j,d,k,b])*t_d[i, l, a, c] + (t_d[j, k, c, d] + ss[j,c,k,d] - ss[j,d,k,c])*t_d[i, l, a, b] + (-t_d[j, l, b, c] - ss[j,b,l,c] + ss[j,c,l,b])*t_d[i, k, a, d] + (t_d[j, l, b, d] + ss[j,b,l,d] - ss[j,d,l,b])*t_d[i, k, a, c] + (-t_d[j, l, c, d] - ss[j,c,l,d] + ss[j,d,l,c])*t_d[i, k, a, b] + (t_d[k, l, b, c] + ss[k,b,l,c] - ss[k,c,l,b])*t_d[i, j, a, d] + (-t_d[k, l, b, d] - ss[k,b,l,d] + ss[k,d,l,b])*t_d[i, j, a, c] + (t_d[k, l, c, d] + ss[k,c,l,d] - ss[k,d,l,c])*t_d[i, j, a, b] + (-t_d[i, j, b, c]*t_s[k, d] + t_d[i, j, b, d]*t_s[k, c] - t_d[i, j, c, d]*t_s[k, b] + t_d[i, k, b, c]*t_s[j, d] - t_d[i, k, b, d]*t_s[j, c] + t_d[i, k, c, d]*t_s[j, b] - t_d[j, k, b, c]*t_s[i, d] + t_d[j, k, b, d]*t_s[i, c] - t_d[j, k, c, d]*t_s[i, b] - ss[i,b,j,c]*t_s[k, d] + ss[i,b,j,d]*t_s[k, c] + ss[i,c,j,b]*t_s[k, d] - ss[i,c,j,d]*t_s[k, b] - ss[i,d,j,b]*t_s[k, c] + ss[i,d,j,c]*t_s[k, b])*t_s[l, a] + (t_d[i, j, b, c]*t_s[l, d] - t_d[i, j, b, d]*t_s[l, c] + t_d[i, j, c, d]*t_s[l, b] - t_d[i, l, b, c]*t_s[j, d] + t_d[i, l, b, d]*t_s[j, c] - t_d[i, l, c, d]*t_s[j, b] + t_d[j, l, b, c]*t_s[i, d] - t_d[j, l, b, d]*t_s[i, c] + t_d[j, l, c, d]*t_s[i, b] + ss[i,b,j,c]*t_s[l, d] - ss[i,b,j,d]*t_s[l, c] - ss[i,c,j,b]*t_s[l, d] + ss[i,c,j,d]*t_s[l, b] + ss[i,d,j,b]*t_s[l, c] - ss[i,d,j,c]*t_s[l, b])*t_s[k, a] + (-t_d[i, k, b, c]*t_s[l, d] + t_d[i, k, b, d]*t_s[l, c] - t_d[i, k, c, d]*t_s[l, b] + t_d[i, l, b, c]*t_s[k, d] - t_d[i, l, b, d]*t_s[k, c] + t_d[i, l, c, d]*t_s[k, b] - t_d[k, l, b, c]*t_s[i, d] + t_d[k, l, b, d]*t_s[i, c] - t_d[k, l, c, d]*t_s[i, b] - ss[i,b,k,c]*t_s[l, d] + ss[i,b,k,d]*t_s[l, c] + ss[i,c,k,b]*t_s[l, d] - ss[i,c,k,d]*t_s[l, b] - ss[i,d,k,b]*t_s[l, c] + ss[i,d,k,c]*t_s[l, b])*t_s[j, a] + (t_d[j, k, b, c]*t_s[l, d] - t_d[j, k, b, d]*t_s[l, c] + t_d[j, k, c, d]*t_s[l, b] - t_d[j, l, b, c]*t_s[k, d] + t_d[j, l, b, d]*t_s[k, c] - t_d[j, l, c, d]*t_s[k, b] + t_d[k, l, b, c]*t_s[j, d] - t_d[k, l, b, d]*t_s[j, c] + t_d[k, l, c, d]*t_s[j, b] + ss[j,b,k,c]*t_s[l, d] - ss[j,b,k,d]*t_s[l, c] - ss[j,c,k,b]*t_s[l, d] + ss[j,c,k,d]*t_s[l, b] + ss[j,d,k,b]*t_s[l, c] - ss[j,d,k,c]*t_s[l, b])*t_s[i, a]))
    end
    return (res_s, res_d, res_t, res_q)
end

function CC_loss_SD_SDTQ(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):end]

    t_s = reshape(t_s, N_occ[], N_vir[])   
    t_d_buff = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d_buff[i,j,a,b] = t_d[n]
        n += 1
    end
    t_d = t_d_buff

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_SD_SDTQ(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c
    p = real_to_complex(p)
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):end]

    t_s = reshape(t_s, N_occ[], N_vir[])   
    t_d_buff = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d_buff[i,j,a,b] = t_d[n]
        n += 1
    end
    t_d = t_d_buff

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_SD_SDTQ(t::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}},
                        c::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}, AbstractArray{T, 6}, AbstractArray{T, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where {T <: Number}
    c_s, c_d, c_t, c_q = c
    t_s, t_d = t

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = 0
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = 0
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = 0
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = 0
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

function CC_loss_SD_SDTQ_normed(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                        norms::NTuple{4, Float64};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                        floor_eps::Float64 = 1e-4)::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):end]

    t_s = reshape(t_s, N_occ[], N_vir[])   
    t_d_buff = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d_buff[i,j,a,b] = t_d[n]
        n += 1
    end
    t_d = t_d_buff

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end
    L_s /= (norm_s^2 + floor_eps)

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end
    L_d /= (norm_d^2 + floor_eps)

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end
    L_t /= (norm_t^2 + floor_eps)

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end
    L_q /= (norm_q^2 + floor_eps)

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_SD_SDTQ_normed(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}},
                        norms::NTuple{4, Float64};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                        floor_eps::Float64 = 1e-4)::T  where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms
    p = real_to_complex(p)
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):end]

    t_s = reshape(t_s, N_occ[], N_vir[])   
    t_d_buff = Array{U}(undef, N_occ[], N_occ[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        @inbounds t_d_buff[i,j,a,b] = t_d[n]
        n += 1
    end
    t_d = t_d_buff

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end
    L_s /= (norm_s^2 + floor_eps)

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end
    L_d /= (norm_d^2 + floor_eps)

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end
    L_t /= (norm_t^2 + floor_eps)

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end
    L_q /= (norm_q^2 + floor_eps)

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_SD_SDTQ_normed(t::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}},
                        c::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}, AbstractArray{T, 6}, AbstractArray{T, 8}},
                        norms::NTuple{4, Float64};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                        floor_eps::Float64 = 1e-4) where {T <: Number}
    c_s, c_d, c_t, c_q = c
    t_s, t_d = t
    norm_s, norm_d, norm_t, norm_q = norms

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = 0
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end
    L_s /= (norm_s^2 + floor_eps)

    L_d = 0
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end
    L_d /= (norm_d^2 + floor_eps)

    L_t = 0
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end
    L_t /= (norm_t^2 + floor_eps)

    L_q = 0
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end
    L_q /= (norm_q^2 + floor_eps)

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

@inline function gen_CC_SDT_SDTQ_res(c_s::AbstractArray{ComplexF64, 2},
                                    c_d::AbstractArray{ComplexF64, 4},
                                    c_t::AbstractArray{ComplexF64, 6},
                                    c_q::AbstractArray{ComplexF64, 8},
                                    t_s::AbstractArray{<:Complex, 2},
                                    t_d::AbstractArray{<:Complex, 4},
                                    t_t::AbstractArray{<:Complex, 6})::Tuple
    ss = reshape(t_s, N_occ[], N_vir[], 1, 1) .* reshape(t_s, 1, 1, N_occ[], N_vir[])   # Non-mutating version

    res_s = let c_s = c_s, t_s = t_s
        @inline ((i::Int,a::Int) -> @inbounds ((- c_s[i,a]) + t_s[i,a]))
    end
    res_d = let c_d = c_d, t_s = t_s, t_d = t_d, ss = ss
        @inline ((i::Int,j::Int,a::Int,b::Int) -> @inbounds (-c_d[i,j,a,b] + t_d[i,j,a,b] + ss[i,a,j,b] - ss[i,b,j,a]))
    end
    res_t = let c_t = c_t, t_s = t_s, t_d = t_d, t_t = t_t, ss = ss
         @inline ((i::Int,j::Int,k::Int,a::Int,b::Int,c::Int) -> @inbounds (-c_t[i,j,k,a,b,c] + (t_d[i, j, b, c] + ss[i,b,j,c] - ss[i,c,j,b])*t_s[k, a] + (-t_d[i, k, b, c] - ss[i,b,k,c] + ss[i,c,k,b])*t_s[j, a] + (t_d[j, k, b, c] + ss[j,b,k,c] - ss[j,c,k,b])*t_s[i, a] + t_d[i, j, a, b]*t_s[k, c] - t_d[i, j, a, c]*t_s[k, b] - t_d[i, k, a, b]*t_s[j, c] + t_d[i, k, a, c]*t_s[j, b] + t_d[j, k, a, b]*t_s[i, c] - t_d[j, k, a, c]*t_s[i, b] + t_t[i, j, k, a, b, c]))
    end
    res_q = let c_q = c_q, t_s = t_s, t_d = t_d, t_t = t_t, ss = ss
        @inline ((i::Int,j::Int,k::Int,l::Int,a::Int,b::Int,c::Int,d::Int) -> @inbounds (-c_q[i,j,k,l,a,b,c,d] + (t_d[i, j, b, c] + ss[i,b,j,c] - ss[i,c,j,b])*t_d[k, l, a, d] + (-t_d[i, j, b, d] - ss[i,b,j,d] + ss[i,d,j,b])*t_d[k, l, a, c] + (t_d[i, j, c, d] + ss[i,c,j,d] - ss[i,d,j,c])*t_d[k, l, a, b] + (-t_d[i, k, b, c] - ss[i,b,k,c] + ss[i,c,k,b])*t_d[j, l, a, d] + (t_d[i, k, b, d] + ss[i,b,k,d] - ss[i,d,k,b])*t_d[j, l, a, c] + (-t_d[i, k, c, d] - ss[i,c,k,d] + ss[i,d,k,c])*t_d[j, l, a, b] + (t_d[i, l, b, c] + ss[i,b,l,c] - ss[i,c,l,b])*t_d[j, k, a, d] + (-t_d[i, l, b, d] - ss[i,b,l,d] + ss[i,d,l,b])*t_d[j, k, a, c] + (t_d[i, l, c, d] + ss[i,c,l,d] - ss[i,d,l,c])*t_d[j, k, a, b] + (t_d[j, k, b, c] + ss[j,b,k,c] - ss[j,c,k,b])*t_d[i, l, a, d] + (-t_d[j, k, b, d] - ss[j,b,k,d] + ss[j,d,k,b])*t_d[i, l, a, c] + (t_d[j, k, c, d] + ss[j,c,k,d] - ss[j,d,k,c])*t_d[i, l, a, b] + (-t_d[j, l, b, c] - ss[j,b,l,c] + ss[j,c,l,b])*t_d[i, k, a, d] + (t_d[j, l, b, d] + ss[j,b,l,d] - ss[j,d,l,b])*t_d[i, k, a, c] + (-t_d[j, l, c, d] - ss[j,c,l,d] + ss[j,d,l,c])*t_d[i, k, a, b] + (t_d[k, l, b, c] + ss[k,b,l,c] - ss[k,c,l,b])*t_d[i, j, a, d] + (-t_d[k, l, b, d] - ss[k,b,l,d] + ss[k,d,l,b])*t_d[i, j, a, c] + (t_d[k, l, c, d] + ss[k,c,l,d] - ss[k,d,l,c])*t_d[i, j, a, b] + (-t_d[i, j, b, c]*t_s[k, d] + t_d[i, j, b, d]*t_s[k, c] - t_d[i, j, c, d]*t_s[k, b] + t_d[i, k, b, c]*t_s[j, d] - t_d[i, k, b, d]*t_s[j, c] + t_d[i, k, c, d]*t_s[j, b] - t_d[j, k, b, c]*t_s[i, d] + t_d[j, k, b, d]*t_s[i, c] - t_d[j, k, c, d]*t_s[i, b] - ss[i,b,j,c]*t_s[k, d] + ss[i,b,j,d]*t_s[k, c] + ss[i,c,j,b]*t_s[k, d] - ss[i,c,j,d]*t_s[k, b] - ss[i,d,j,b]*t_s[k, c] + ss[i,d,j,c]*t_s[k, b] - t_t[i, j, k, b, c, d])*t_s[l, a] + (t_d[i, j, b, c]*t_s[l, d] - t_d[i, j, b, d]*t_s[l, c] + t_d[i, j, c, d]*t_s[l, b] - t_d[i, l, b, c]*t_s[j, d] + t_d[i, l, b, d]*t_s[j, c] - t_d[i, l, c, d]*t_s[j, b] + t_d[j, l, b, c]*t_s[i, d] - t_d[j, l, b, d]*t_s[i, c] + t_d[j, l, c, d]*t_s[i, b] + ss[i,b,j,c]*t_s[l, d] - ss[i,b,j,d]*t_s[l, c] - ss[i,c,j,b]*t_s[l, d] + ss[i,c,j,d]*t_s[l, b] + ss[i,d,j,b]*t_s[l, c] - ss[i,d,j,c]*t_s[l, b] + t_t[i, j, l, b, c, d])*t_s[k, a] + (-t_d[i, k, b, c]*t_s[l, d] + t_d[i, k, b, d]*t_s[l, c] - t_d[i, k, c, d]*t_s[l, b] + t_d[i, l, b, c]*t_s[k, d] - t_d[i, l, b, d]*t_s[k, c] + t_d[i, l, c, d]*t_s[k, b] - t_d[k, l, b, c]*t_s[i, d] + t_d[k, l, b, d]*t_s[i, c] - t_d[k, l, c, d]*t_s[i, b] - ss[i,b,k,c]*t_s[l, d] + ss[i,b,k,d]*t_s[l, c] + ss[i,c,k,b]*t_s[l, d] - ss[i,c,k,d]*t_s[l, b] - ss[i,d,k,b]*t_s[l, c] + ss[i,d,k,c]*t_s[l, b] - t_t[i, k, l, b, c, d])*t_s[j, a] + (t_d[j, k, b, c]*t_s[l, d] - t_d[j, k, b, d]*t_s[l, c] + t_d[j, k, c, d]*t_s[l, b] - t_d[j, l, b, c]*t_s[k, d] + t_d[j, l, b, d]*t_s[k, c] - t_d[j, l, c, d]*t_s[k, b] + t_d[k, l, b, c]*t_s[j, d] - t_d[k, l, b, d]*t_s[j, c] + t_d[k, l, c, d]*t_s[j, b] + ss[j,b,k,c]*t_s[l, d] - ss[j,b,k,d]*t_s[l, c] - ss[j,c,k,b]*t_s[l, d] + ss[j,c,k,d]*t_s[l, b] + ss[j,d,k,b]*t_s[l, c] - ss[j,d,k,c]*t_s[l, b] + t_t[j, k, l, b, c, d])*t_s[i, a] - t_s[i, b]*t_t[j, k, l, a, c, d] + t_s[i, c]*t_t[j, k, l, a, b, d] - t_s[i, d]*t_t[j, k, l, a, b, c] + t_s[j, b]*t_t[i, k, l, a, c, d] - t_s[j, c]*t_t[i, k, l, a, b, d] + t_s[j, d]*t_t[i, k, l, a, b, c] - t_s[k, b]*t_t[i, j, l, a, c, d] + t_s[k, c]*t_t[i, j, l, a, b, d] - t_s[k, d]*t_t[i, j, l, a, b, c] + t_s[l, b]*t_t[i, j, k, a, c, d] - t_s[l, c]*t_t[i, j, k, a, b, d] + t_s[l, d]*t_t[i, j, k, a, b, c]))
    end
    return (res_s, res_d, res_t, res_q)
end

function CC_loss_SDT_SDTQ(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c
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

    L_s = zero(T)
    for i in 1:N_occ[], a in 1:N_vir[]
        L_s += abs2(res_s(i, a))
    end

    L_d = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        L_d += abs2(res_d(i, j, a, b))
    end

    L_t = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        L_t += abs2(res_t(i, j, k, a, b, c))
    end

    L_q = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        L_q += abs2(res_q(i, j, k, l, a, b, c, d))
    end
    return L_s * weights[1] + L_d * weights[2] + L_t * weights[3] + L_q * weights[4]
end
function CC_loss_SDT_SDTQ(p::AbstractVector{T},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}}; weights::NTuple{4, Float64})::T where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c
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

    L_s = zero(T)
    for i in 1:N_occ[], a in 1:N_vir[]
        L_s += abs2(res_s(i, a))
    end

    L_d = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        L_d += abs2(res_d(i, j, a, b))
    end

    L_t = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        L_t += abs2(res_t(i, j, k, a, b, c))
    end

    L_q = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        L_q += abs2(res_q(i, j, k, l, a, b, c, d))
    end
    return L_s * weights[1] + L_d * weights[2] + L_t * weights[3] + L_q * weights[4]
end
function CC_loss_SDT_SDTQ(t::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}, AbstractArray{T, 6}},
                        c::Tuple{AbstractArray{T, 2}, AbstractArray{T, 4}, AbstractArray{T, 6}, AbstractArray{T, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0)) where {T <: Number}
    c_s, c_d, c_t, c_q = c
    t_s, t_d, t_t = t

    res_s, res_d, res_t, res_q = gen_CC_SDT_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d, t_t)

    L_s = zero(T)
    for i in 1:N_occ[], a in 1:N_vir[]
        L_s += abs2(res_s(i, a))
    end

    L_d = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        L_d += abs2(res_d(i, j, a, b))
    end

    L_t = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        L_t += abs2(res_t(i, j, k, a, b, c))
    end

    L_q = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        L_q += abs2(res_q(i, j, k, l, a, b, c, d))
    end
    return L_s * weights[1] + L_d * weights[2] + L_t * weights[3] + L_q * weights[4]
end

@inline function gen_CC_SDTQ_SDTQ_loss(c_s::AbstractArray{ComplexF64, 2},
                                    c_d::AbstractArray{ComplexF64, 4},
                                    c_t::AbstractArray{ComplexF64, 6},
                                    c_q::AbstractArray{ComplexF64, 8},
                                    t_s::AbstractArray{<:Complex, 2},
                                    t_d::AbstractArray{<:Complex, 4},
                                    t_t::AbstractArray{<:Complex, 6},
                                    t_q::AbstractArray{<:Complex, 8})::Tuple
    s_loss = @inline (i::Int,a::Int) -> @inbounds abs2(-c_s[i,a] + t_s[i,a])
    d_loss = @inline (i::Int,j::Int,a::Int,b::Int) -> @inbounds abs2(-c_d[i,j,a,b] + t_d[i,j,a,b] + t_s[i,a]*t_s[j,b] - t_s[i,b]*t_s[j,a])
    t_loss = @inline (i::Int,j::Int,k::Int,a::Int,b::Int,c::Int) -> @inbounds abs2(-c_t[i,j,k,a,b,c] + t_t[i,j,k,a,b,c] + t_d[i,j,a,b]*t_s[k,c] - t_d[i,j,a,c]*t_s[k,b] + t_d[i,j,b,c]*t_s[k,a] - t_d[i,k,a,b]*t_s[j,c] + t_d[i,k,a,c]*t_s[j,b] - t_d[i,k,b,c]*t_s[j,a] + t_d[j,k,a,b]*t_s[i,c] - t_d[j,k,a,c]*t_s[i,b] + t_d[j,k,b,c]*t_s[i,a] + t_s[i,a]*t_s[j,b]*t_s[k,c] - t_s[i,a]*t_s[j,c]*t_s[k,b] - t_s[i,b]*t_s[j,a]*t_s[k,c] + t_s[i,b]*t_s[j,c]*t_s[k,a] + t_s[i,c]*t_s[j,a]*t_s[k,b] - t_s[i,c]*t_s[j,b]*t_s[k,a])
    q_loss = @inline (i::Int,j::Int,k::Int,l::Int,a::Int,b::Int,c::Int,d::Int) -> @inbounds abs2(-c_q[i,j,k,l,a,b,c,d] + t_q[i,j,k,l,a,b,c,d] + t_d[i,j,a,b]*t_d[k,l,c,d] - t_d[i,j,a,c]*t_d[k,l,b,d] + t_d[i,j,a,d]*t_d[k,l,b,c] + t_d[i,j,b,c]*t_d[k,l,a,d] - t_d[i,j,b,d]*t_d[k,l,a,c] + t_d[i,j,c,d]*t_d[k,l,a,b] - t_d[i,k,a,b]*t_d[j,l,c,d] + t_d[i,k,a,c]*t_d[j,l,b,d] - t_d[i,k,a,d]*t_d[j,l,b,c] - t_d[i,k,b,c]*t_d[j,l,a,d] + t_d[i,k,b,d]*t_d[j,l,a,c] - t_d[i,k,c,d]*t_d[j,l,a,b] + t_d[i,l,a,b]*t_d[j,k,c,d] - t_d[i,l,a,c]*t_d[j,k,b,d] + t_d[i,l,a,d]*t_d[j,k,b,c] + t_d[i,l,b,c]*t_d[j,k,a,d] - t_d[i,l,b,d]*t_d[j,k,a,c] + t_d[i,l,c,d]*t_d[j,k,a,b] + t_s[i,a]*t_t[j,k,l,b,c,d] - t_s[i,b]*t_t[j,k,l,a,c,d] + t_s[i,c]*t_t[j,k,l,a,b,d] - t_s[i,d]*t_t[j,k,l,a,b,c] - t_s[j,a]*t_t[i,k,l,b,c,d] + t_s[j,b]*t_t[i,k,l,a,c,d] - t_s[j,c]*t_t[i,k,l,a,b,d] + t_s[j,d]*t_t[i,k,l,a,b,c] + t_s[k,a]*t_t[i,j,l,b,c,d] - t_s[k,b]*t_t[i,j,l,a,c,d] + t_s[k,c]*t_t[i,j,l,a,b,d] - t_s[k,d]*t_t[i,j,l,a,b,c] - t_s[l,a]*t_t[i,j,k,b,c,d] + t_s[l,b]*t_t[i,j,k,a,c,d] - t_s[l,c]*t_t[i,j,k,a,b,d] + t_s[l,d]*t_t[i,j,k,a,b,c] + t_d[i,j,a,b]*t_s[k,c]*t_s[l,d] - t_d[i,j,a,b]*t_s[k,d]*t_s[l,c] - t_d[i,j,a,c]*t_s[k,b]*t_s[l,d] + t_d[i,j,a,c]*t_s[k,d]*t_s[l,b] + t_d[i,j,a,d]*t_s[k,b]*t_s[l,c] - t_d[i,j,a,d]*t_s[k,c]*t_s[l,b] + t_d[i,j,b,c]*t_s[k,a]*t_s[l,d] - t_d[i,j,b,c]*t_s[k,d]*t_s[l,a] - t_d[i,j,b,d]*t_s[k,a]*t_s[l,c] + t_d[i,j,b,d]*t_s[k,c]*t_s[l,a] + t_d[i,j,c,d]*t_s[k,a]*t_s[l,b] - t_d[i,j,c,d]*t_s[k,b]*t_s[l,a] - t_d[i,k,a,b]*t_s[j,c]*t_s[l,d] + t_d[i,k,a,b]*t_s[j,d]*t_s[l,c] + t_d[i,k,a,c]*t_s[j,b]*t_s[l,d] - t_d[i,k,a,c]*t_s[j,d]*t_s[l,b] - t_d[i,k,a,d]*t_s[j,b]*t_s[l,c] + t_d[i,k,a,d]*t_s[j,c]*t_s[l,b] - t_d[i,k,b,c]*t_s[j,a]*t_s[l,d] + t_d[i,k,b,c]*t_s[j,d]*t_s[l,a] + t_d[i,k,b,d]*t_s[j,a]*t_s[l,c] - t_d[i,k,b,d]*t_s[j,c]*t_s[l,a] - t_d[i,k,c,d]*t_s[j,a]*t_s[l,b] + t_d[i,k,c,d]*t_s[j,b]*t_s[l,a] + t_d[i,l,a,b]*t_s[j,c]*t_s[k,d] - t_d[i,l,a,b]*t_s[j,d]*t_s[k,c] - t_d[i,l,a,c]*t_s[j,b]*t_s[k,d] + t_d[i,l,a,c]*t_s[j,d]*t_s[k,b] + t_d[i,l,a,d]*t_s[j,b]*t_s[k,c] - t_d[i,l,a,d]*t_s[j,c]*t_s[k,b] + t_d[i,l,b,c]*t_s[j,a]*t_s[k,d] - t_d[i,l,b,c]*t_s[j,d]*t_s[k,a] - t_d[i,l,b,d]*t_s[j,a]*t_s[k,c] + t_d[i,l,b,d]*t_s[j,c]*t_s[k,a] + t_d[i,l,c,d]*t_s[j,a]*t_s[k,b] - t_d[i,l,c,d]*t_s[j,b]*t_s[k,a] + t_d[j,k,a,b]*t_s[i,c]*t_s[l,d] - t_d[j,k,a,b]*t_s[i,d]*t_s[l,c] - t_d[j,k,a,c]*t_s[i,b]*t_s[l,d] + t_d[j,k,a,c]*t_s[i,d]*t_s[l,b] + t_d[j,k,a,d]*t_s[i,b]*t_s[l,c] - t_d[j,k,a,d]*t_s[i,c]*t_s[l,b] + t_d[j,k,b,c]*t_s[i,a]*t_s[l,d] - t_d[j,k,b,c]*t_s[i,d]*t_s[l,a] - t_d[j,k,b,d]*t_s[i,a]*t_s[l,c] + t_d[j,k,b,d]*t_s[i,c]*t_s[l,a] + t_d[j,k,c,d]*t_s[i,a]*t_s[l,b] - t_d[j,k,c,d]*t_s[i,b]*t_s[l,a] - t_d[j,l,a,b]*t_s[i,c]*t_s[k,d] + t_d[j,l,a,b]*t_s[i,d]*t_s[k,c] + t_d[j,l,a,c]*t_s[i,b]*t_s[k,d] - t_d[j,l,a,c]*t_s[i,d]*t_s[k,b] - t_d[j,l,a,d]*t_s[i,b]*t_s[k,c] + t_d[j,l,a,d]*t_s[i,c]*t_s[k,b] - t_d[j,l,b,c]*t_s[i,a]*t_s[k,d] + t_d[j,l,b,c]*t_s[i,d]*t_s[k,a] + t_d[j,l,b,d]*t_s[i,a]*t_s[k,c] - t_d[j,l,b,d]*t_s[i,c]*t_s[k,a] - t_d[j,l,c,d]*t_s[i,a]*t_s[k,b] + t_d[j,l,c,d]*t_s[i,b]*t_s[k,a] + t_d[k,l,a,b]*t_s[i,c]*t_s[j,d] - t_d[k,l,a,b]*t_s[i,d]*t_s[j,c] - t_d[k,l,a,c]*t_s[i,b]*t_s[j,d] + t_d[k,l,a,c]*t_s[i,d]*t_s[j,b] + t_d[k,l,a,d]*t_s[i,b]*t_s[j,c] - t_d[k,l,a,d]*t_s[i,c]*t_s[j,b] + t_d[k,l,b,c]*t_s[i,a]*t_s[j,d] - t_d[k,l,b,c]*t_s[i,d]*t_s[j,a] - t_d[k,l,b,d]*t_s[i,a]*t_s[j,c] + t_d[k,l,b,d]*t_s[i,c]*t_s[j,a] + t_d[k,l,c,d]*t_s[i,a]*t_s[j,b] - t_d[k,l,c,d]*t_s[i,b]*t_s[j,a] + t_s[i,a]*t_s[j,b]*t_s[k,c]*t_s[l,d] - t_s[i,a]*t_s[j,b]*t_s[k,d]*t_s[l,c] - t_s[i,a]*t_s[j,c]*t_s[k,b]*t_s[l,d] + t_s[i,a]*t_s[j,c]*t_s[k,d]*t_s[l,b] + t_s[i,a]*t_s[j,d]*t_s[k,b]*t_s[l,c] - t_s[i,a]*t_s[j,d]*t_s[k,c]*t_s[l,b] - t_s[i,b]*t_s[j,a]*t_s[k,c]*t_s[l,d] + t_s[i,b]*t_s[j,a]*t_s[k,d]*t_s[l,c] + t_s[i,b]*t_s[j,c]*t_s[k,a]*t_s[l,d] - t_s[i,b]*t_s[j,c]*t_s[k,d]*t_s[l,a] - t_s[i,b]*t_s[j,d]*t_s[k,a]*t_s[l,c] + t_s[i,b]*t_s[j,d]*t_s[k,c]*t_s[l,a] + t_s[i,c]*t_s[j,a]*t_s[k,b]*t_s[l,d] - t_s[i,c]*t_s[j,a]*t_s[k,d]*t_s[l,b] - t_s[i,c]*t_s[j,b]*t_s[k,a]*t_s[l,d] + t_s[i,c]*t_s[j,b]*t_s[k,d]*t_s[l,a] + t_s[i,c]*t_s[j,d]*t_s[k,a]*t_s[l,b] - t_s[i,c]*t_s[j,d]*t_s[k,b]*t_s[l,a] - t_s[i,d]*t_s[j,a]*t_s[k,b]*t_s[l,c] + t_s[i,d]*t_s[j,a]*t_s[k,c]*t_s[l,b] + t_s[i,d]*t_s[j,b]*t_s[k,a]*t_s[l,c] - t_s[i,d]*t_s[j,b]*t_s[k,c]*t_s[l,a] - t_s[i,d]*t_s[j,c]*t_s[k,a]*t_s[l,b] + t_s[i,d]*t_s[j,c]*t_s[k,b]*t_s[l,a])
    return (s_loss, d_loss, t_loss, q_loss)
end

function CC_loss_SDTQ_SDTQ(p::AbstractVector{T},
                        c::Tuple{AbstractArray{ComplexF64, 2}, AbstractArray{ComplexF64, 4}, AbstractArray{ComplexF64, 6}, AbstractArray{ComplexF64, 8}}; weights::NTuple{4, Float64})::T where T <: Number
    c_s, c_d, c_t, c_q = c
    p = real_to_complex(p)
    t_s = @view p[1:(N_occ[] * N_vir[])]
    t_d = @view p[(N_occ[] * N_vir[] + 1):(N_occ[] * N_vir[] + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2)]
    t_t = @view p[(N_occ[] * N_vir[] + 1 + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2):(N_occ[] * N_vir[] + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2 + N_occ[]*(N_occ[]-1)÷2*(N_occ[]-2)÷3*N_vir[]*(N_vir[]-1)÷2*(N_vir[]-2)÷3)]
    t_q = @view p[(N_occ[] * N_vir[] + 1 + N_occ[] * (N_occ[] - 1) ÷ 2 * N_vir[] * (N_vir[] - 1) ÷ 2 + N_occ[]*(N_occ[]-1)÷2*(N_occ[]-2)÷3*N_vir[]*(N_vir[]-1)÷2*(N_vir[]-2)÷3):end]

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

    tmp = zeros(Complex{T}, N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[])
    n = 1
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        @inbounds tmp[i,j,k,l,a,b,c,d] = t_q[n]
        n += 1
    end
    t_q = tmp

    s_loss, d_loss, t_loss, q_loss = gen_CC_SDTQ_SDTQ_loss(c_s, c_d, c_t, c_q, t_s, t_d, t_t, t_q)

    L_s = zero(T)
    for i in 1:N_occ[], a in 1:N_vir[]
        L_s += s_loss(i, a)
    end
    L_d = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[]
        L_d += d_loss(i, j, a, b)
    end
    L_t = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[]
        L_t += t_loss(i, j, k, a, b, c)
    end
    L_q = zero(T)
    for i in 1:N_occ[], j in (i+1):N_occ[], k in (j+1):N_occ[], l in (k+1):N_occ[], a in 1:N_vir[], b in (a+1):N_vir[], c in (b+1):N_vir[], d in (c+1):N_vir[]
        L_q += q_loss(i, j, k, l, a, b, c, d)
    end
    return L_s * weights[1] + L_d * weights[2] + L_t * weights[3] + L_q * weights[4]
end

function CC_fit_SDTQ(method::Optim.AbstractOptimizer,
                    max_T_excite::Int,
                    c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple where U <: Complex
    c_s, c_d, c_t, c_q = c

    # Inital vector
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]
    p0 = zeros(Float64, p_len << 1) # Init as a double real vector to store half complex numbers

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(U, N_occ[], N_vir[])
    if max_T_excite >= 2
        t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    end
    if max_T_excite >= 3
        t_t = zeros(U, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))
    end
    if max_T_excite >= 4
        t_q = zeros(U, (N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[]))
    end

    # Optim.jl API
    # loss_func = if max_T_excite == 4
    #     let c = c
    #         x -> CC_loss_SDTQ_SDTQ(x, c)
    #     end
    # elseif max_T_excite == 2
    #     let c = c
    #         x -> CC_loss_SD_SDTQ(x, c)
    #     end
    # end

    # len_p0 = length(p0)
    # if len_p0 >= REVERSE_DIFF_THRESH
    #     diff = OnceDifferentiable(loss_func, p0; autodiff = :reverse)
    # else
    #     #chunk_size = max(FORWARD_DIFF_CHUNK, ForwardDiff.structural_length(p0))
    #     diff = OnceDifferentiable(loss_func, p0; autodiff = :forward)
    # end

    # result = optimize(diff, p0, method, Optim.Options(iterations = MAX_ITER))
    # minimizer = real_to_complex(result.minimizer)

    # Optimization.jl API
    loss_func = if max_T_excite == 4
        (u, p) -> CC_loss_SDTQ_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 3
        (u, p) -> CC_loss_SDT_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 2
        (u, p) -> CC_loss_SD_SDTQ(u, p.c; weights = loss_weights)
    end
    params = (; c = c)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)
    minimizer = real_to_complex(sol.u)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    if max_T_excite == 2
        return (sol.stats, (t_s, t_d))
    end
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    if max_T_excite == 3
        return (sol.stats, (t_s, t_d, t_t))
    end
    idx = flat_to_tensor!(t_q, minimizer, idx, 4)
    return (sol.stats, (t_s, t_d, t_t, t_q))
end
function CC_fit_SDTQ(method::Optim.AbstractOptimizer,
                    max_T_excite::Int,
                    c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple where U <: Real
    c_s, c_d, c_t, c_q = c

    # Inital vector
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]
    p0 = zeros(Float64, p_len << 1) # Init as a double real vector to store half complex numbers

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(U, N_occ[], N_vir[])
    if max_T_excite >= 2
        t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    end
    if max_T_excite >= 3
        t_t = zeros(U, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))
    end
    if max_T_excite >= 4
        t_q = zeros(U, (N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[]))
    end

    # Optimization.jl API
    loss_func = if max_T_excite == 4
        (u, p) -> CC_loss_SDTQ_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 3
        (u, p) -> CC_loss_SDT_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 2
        (u, p) -> CC_loss_SD_SDTQ(u, p.c; weights = loss_weights)
    end
    params = (; c = c)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)

    minimizer = sol.u

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    if max_T_excite == 2
        return (sol.stats, (t_s, t_d))
    end
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    if max_T_excite == 3
        return (sol.stats, (t_s, t_d, t_t))
    end
    idx = flat_to_tensor!(t_q, minimizer, idx, 4)
    return (sol.stats, (t_s, t_d, t_t, t_q))
end

function CC_fit_SDTQ_normed(method::Optim.AbstractOptimizer,
                    max_T_excite::Int,
                    c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                    floor_eps::Float64 = 1e-4)::Tuple where U <: Complex
    c_s, c_d, c_t, c_q = c

    # Inital vector
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]
    p0 = zeros(Float64, p_len << 1) # Init as a double real vector to store half complex numbers

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(U, N_occ[], N_vir[])
    if max_T_excite >= 2
        t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    end
    if max_T_excite >= 3
        t_t = zeros(U, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))
    end
    if max_T_excite >= 4
        t_q = zeros(U, (N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[]))
    end

    # Optim.jl API
    # loss_func = if max_T_excite == 4
    #     let c = c
    #         x -> CC_loss_SDTQ_SDTQ(x, c)
    #     end
    # elseif max_T_excite == 2
    #     let c = c
    #         x -> CC_loss_SD_SDTQ(x, c)
    #     end
    # end

    # len_p0 = length(p0)
    # if len_p0 >= REVERSE_DIFF_THRESH
    #     diff = OnceDifferentiable(loss_func, p0; autodiff = :reverse)
    # else
    #     #chunk_size = max(FORWARD_DIFF_CHUNK, ForwardDiff.structural_length(p0))
    #     diff = OnceDifferentiable(loss_func, p0; autodiff = :forward)
    # end

    # result = optimize(diff, p0, method, Optim.Options(iterations = MAX_ITER))
    # minimizer = real_to_complex(result.minimizer)

    # Optimization.jl API
    loss_func = if max_T_excite == 4
        (u, p) -> CC_loss_SDTQ_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 3
        (u, p) -> CC_loss_SDT_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 2
        (u, p) -> CC_loss_SD_SDTQ_normed(
            u,
            p.c,
            p.norms;
            weights=loss_weights,
            floor_eps=p.floor_eps,
        )
    end
    norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q))
    params = (; c = c, norms = norms, floor_eps = floor_eps)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)
    minimizer = real_to_complex(sol.u)

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    if max_T_excite == 2
        return (sol.stats, (t_s, t_d))
    end
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    if max_T_excite == 3
        return (sol.stats, (t_s, t_d, t_t))
    end
    idx = flat_to_tensor!(t_q, minimizer, idx, 4)
    return (sol.stats, (t_s, t_d, t_t, t_q))
end
function CC_fit_SDTQ_normed(method::Optim.AbstractOptimizer,
                    max_T_excite::Int,
                    c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                    floor_eps::Float64 = 1e-4)::Tuple where U <: Real
    c_s, c_d, c_t, c_q = c

    # Inital vector
    t_lens = Vector{Int}(undef, max_T_excite)
    @inbounds for i in 1:max_T_excite
        t_lens[i] = binomial(N_occ[], i) * binomial(N_vir[], i)
    end
    t_lens_acc = cumsum(t_lens)
    p_len = t_lens_acc[end]
    p0 = zeros(Float64, p_len << 1) # Init as a double real vector to store half complex numbers

    # t tensor for T_SD reparameterization
    # In occ1, occ2, ..., vir1, vir2, ... format
    t_s = zeros(U, N_occ[], N_vir[])
    if max_T_excite >= 2
        t_d = zeros(U, N_occ[], N_occ[], N_vir[], N_vir[])
    end
    if max_T_excite >= 3
        t_t = zeros(U, (N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[]))
    end
    if max_T_excite >= 4
        t_q = zeros(U, (N_occ[], N_occ[], N_occ[], N_occ[], N_vir[], N_vir[], N_vir[], N_vir[]))
    end

    # Optimization.jl API
    loss_func = if max_T_excite == 4
        (u, p) -> CC_loss_SDTQ_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 3
        (u, p) -> CC_loss_SDT_SDTQ(u, p.c; weights = loss_weights)
    elseif max_T_excite == 2
        (u, p) -> CC_loss_SD_SDTQ_normed(
            u,
            p.c,
            p.norms;
            weights=loss_weights,
            floor_eps=p.floor_eps,
        )
    end
    params = (;
        c = c,
        norms = (norm(c_s), norm(c_d), norm(c_t), norm(c_q)),
        floor_eps = floor_eps,
    )
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)

    minimizer = sol.u

    t_s = reshape(minimizer[1:t_lens_acc[1]], N_occ[], N_vir[])
    idx = t_lens_acc[1]
    idx = flat_to_tensor!(t_d, minimizer, idx, 2)
    if max_T_excite == 2
        return (sol.stats, (t_s, t_d))
    end
    idx = flat_to_tensor!(t_t, minimizer, idx, 3)
    if max_T_excite == 3
        return (sol.stats, (t_s, t_d, t_t))
    end
    idx = flat_to_tensor!(t_q, minimizer, idx, 4)
    return (sol.stats, (t_s, t_d, t_t, t_q))
end


function CC_loss_sqrt_D_SD_SDTQ(p::AbstractVector{T}, AB::AbstractArray{U, 3},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c

    p = real_to_complex(p)
    t_s = reshape(p[1:N_occ[]*N_vir[]], N_occ[], N_vir[])
    D = reshape(p[N_occ[]*N_vir[]+1:end], size(AB, 3), size(AB, 3))

    t_d = t2_sqrt_g_contract_AB_D(AB, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end


    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_sqrt_D_SD_SDTQ(p::AbstractVector{T}, AB::AbstractArray{U, 3},
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c

    t_s = reshape(p[1:N_occ[]*N_vir[]], N_occ[], N_vir[])
    D = reshape(p[N_occ[]*N_vir[]+1:end], size(AB, 3), size(AB, 3))

    t_d = t2_sqrt_g_contract_AB_D(AB, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end


    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

function CC_fit_sqrt_D_SD_SDTQ(method::Optim.AbstractOptimizer,
                    AB::AbstractArray{Float64},
                    t_s::AbstractArray{Float64, 2},
                    D::AbstractMatrix{Float64},
                    c::Tuple{AbstractArray{Float64, 2}, AbstractArray{Float64, 4}, AbstractArray{Float64, 6}, AbstractArray{Float64, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple
    p0 = vcat(vec(t_s), vec(D))

    loss_func = (u, p) -> CC_loss_sqrt_D_SD_SDTQ(u, p.AB, p.c; weights = loss_weights)
    params = (; c = c,
                AB = AB)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)
    t_s = reshape(sol.u[1:N_occ[]*N_vir[]], N_occ[], N_vir[])
    D = reshape(sol.u[N_occ[]*N_vir[]+1:end], size(D))

    return (sol.stats, (t_s, D))
end

function CC_loss_sqrt_ABD_SD_SDTQ(p::AbstractVector{T}, rank::Int, c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c

    p = real_to_complex(p)
    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(p[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(p[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(p[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(p[idx:idx+offset-1], rank, rank)

    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end


    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_sqrt_ABD_SD_SDTQ(p::AbstractVector{T}, rank::Int,
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c

    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(p[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(p[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(p[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(p[idx:idx+offset-1], rank, rank)

    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end


    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

function CC_loss_sqrt_ABD_SD_SDTQ_normed(p::AbstractVector{T}, rank::Int, c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}}, norms::NTuple{4, Float64};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                        floor_eps::Float64 = 1e-4)::T  where {T <: Real, U <: Complex}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms

    p = real_to_complex(p)
    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(p[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(p[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(p[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(p[idx:idx+offset-1], rank, rank)

    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end
    L_s /= (norm_s^2 + floor_eps)

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end
    L_d /= (norm_d^2 + floor_eps)

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end
    L_t /= (norm_t^2 + floor_eps)

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end
    L_q /= (norm_q^2 + floor_eps)


    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end
function CC_loss_sqrt_ABD_SD_SDTQ_normed(p::AbstractVector{T}, rank::Int,
                        c::Tuple{AbstractArray{U, 2}, AbstractArray{U, 4}, AbstractArray{U, 6}, AbstractArray{U, 8}}, norms::NTuple{4, Float64};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                        floor_eps::Float64 = 1e-4)::T  where {T <: Real, U <: Real}
    c_s, c_d, c_t, c_q = c
    norm_s, norm_d, norm_t, norm_q = norms

    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(p[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(p[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(p[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(p[idx:idx+offset-1], rank, rank)

    t_d = t2_sqrt_g_contract_A_B_D(A, B, D)

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end
    L_s /= (norm_s^2 + floor_eps)

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end
    L_d /= (norm_d^2 + floor_eps)

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end
    L_t /= (norm_t^2 + floor_eps)

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end
    L_q /= (norm_q^2 + floor_eps)

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

function CC_fit_sqrt_ABD_SD_SDTQ(method::Optim.AbstractOptimizer,
                    t_s::AbstractArray{Float64, 2},
                    A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64},
                    D::AbstractMatrix{Float64},
                    c::Tuple{AbstractArray{Float64, 2}, AbstractArray{Float64, 4}, AbstractArray{Float64, 6}, AbstractArray{Float64, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple
    p0 = vcat(vec(t_s), vec(A), vec(B), vec(D))
    rank = size(D, 1)

    loss_func = (u, p) -> CC_loss_sqrt_ABD_SD_SDTQ(u, p.rank, p.c; weights = loss_weights)
    params = (; c = c,
                rank = rank)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)

    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(sol.u[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(sol.u[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(sol.u[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(sol.u[idx:idx+offset-1], rank, rank)
    return (sol.stats, (t_s, A, B, D))
end

function CC_fit_sqrt_ABD_SD_SDTQ_normed(method::Optim.AbstractOptimizer,
                    t_s::AbstractArray{Float64, 2},
                    A::AbstractMatrix{Float64},
                    B::AbstractMatrix{Float64},
                    D::AbstractMatrix{Float64},
                    c::Tuple{AbstractArray{Float64, 2}, AbstractArray{Float64, 4}, AbstractArray{Float64, 6}, AbstractArray{Float64, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0),
                    floor_eps::Float64 = 1e-4)::Tuple
    p0 = vcat(vec(t_s), vec(A), vec(B), vec(D))
    rank = size(D, 1)
    norms = (norm(c[1]), norm(c[2]), norm(c[3]), norm(c[4]))

    loss_func = (u, p) -> CC_loss_sqrt_ABD_SD_SDTQ_normed(
        u,
        p.rank,
        p.c,
        p.norms;
        weights=loss_weights,
        floor_eps=p.floor_eps,
    )
    params = (; c = c,
                rank = rank,
                norms = norms,
                floor_eps = floor_eps)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)

    idx = 1; offset = N_occ[]*N_vir[]
    t_s = reshape(sol.u[idx:idx+offset-1], N_occ[], N_vir[])
    idx += offset; offset = rank*N_occ[]
    A = reshape(sol.u[idx:idx+offset-1], N_occ[], rank)
    idx += offset; offset = rank*N_vir[]
    B = reshape(sol.u[idx:idx+offset-1], N_vir[], rank)
    idx += offset; offset = rank*rank
    D = reshape(sol.u[idx:idx+offset-1], rank, rank)
    return (sol.stats, (t_s, A, B, D))
end

function CC_loss_t2_ABD_D_SD_SDTQ(p::AbstractVector{T}, AB::AbstractArray{T},
                        c::Tuple{AbstractArray{Float64, 2}, AbstractArray{Float64, 4}, AbstractArray{Float64, 6}, AbstractArray{Float64, 8}};
                        weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::T  where {T <: Real}
    c_s, c_d, c_t, c_q = c

    t_s = reshape(p[1:N_occ[]*N_vir[]], N_occ[], N_vir[])
    D = reshape(p[N_occ[]*N_vir[]+1:end], size(AB, 3), size(AB, 3))

    t_d = t2_contract_AB_D(AB, reshape(D, size(AB, 3), size(AB, 3)))

    res_s, res_d, res_t, res_q = gen_CC_SD_SDTQ_res(c_s, c_d, c_t, c_q, t_s, t_d)

    L_s = zero(T)
    for a in 1:N_vir[], i in 1:N_occ[]
        L_s += abs2(res_s(i,a))
    end

    L_d = zero(T)
    for b in 2:N_vir[], a in 1:(b-1),
        j in 2:N_occ[], i in 1:(j-1)
        L_d += abs2(res_d(i,j,a,b))
    end

    L_t = zero(T)
    for c in 3:N_vir[], b in 2:(c-1), a in 1:(b-1),
        k in 3:N_occ[], j in 2:(k-1), i in 1:(j-1)
        L_t += abs2(res_t(i,j,k,a,b,c))
    end

    L_q = zero(T)
    for d in 4:N_vir[], c in 3:(d-1), b in 2:(c-1), a in 1:(b-1),
        l in 4:N_occ[], k in 3:(l-1), j in 2:(k-1), i in 1:(j-1)
        L_q += abs2(res_q(i,j,k,l,a,b,c,d))
    end

    L = weights[1]*L_s + weights[2]*L_d + weights[3]*L_t + weights[4]*L_q
    return L
end

function CC_fit_t2_ABD_D_SD_SDTQ(method::Optim.AbstractOptimizer,
                    AB::AbstractArray{Float64, 3},
                    t_s::AbstractArray{Float64, 2},
                    D::AbstractMatrix{Float64},
                    c::Tuple{AbstractArray{Float64, 2}, AbstractArray{Float64, 4}, AbstractArray{Float64, 6}, AbstractArray{Float64, 8}};
                    auto_diff::AbstractADType = AutoEnzyme(),
                    max_iter::Int = typemax(Int),
                    loss_weights::NTuple{4, Float64} = (1.0, 1.0, 1.0, 1.0))::Tuple
    c_s, c_d, c_t, c_q = c
    p0 = vcat(vec(t_s), vec(D))

    loss_func = (u, p) -> CC_loss_t2_ABD_D_SD_SDTQ(u, p.AB, p.c; weights = loss_weights)
    params = (; c = c,
                AB = AB)
    ad = auto_diff
    opt_func = OptimizationFunction(loss_func, ad)
    prob = OptimizationProblem(opt_func, p0, params)
    sol = solve(prob, method; maxiters = max_iter)
    t_s = reshape(sol.u[1:N_occ[]*N_vir[]], N_occ[], N_vir[])
    D = reshape(sol.u[N_occ[]*N_vir[]+1:end], size(D))

    return (sol.stats, (t_s, D))
end
