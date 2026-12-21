using SparseArrays
using Combinatorics
using ExponentialUtilities
using ThreadSafeDicts
using Memoization
using Base.Threads

export excite, randn_amps, build_T, 
    build_target_state, build_expT_state, CI_extract_amps,
    randn_complex, excite_state, excite_state!,
    init_excite_cache, set_T_nz_size!, number,
    im_evo, im_approx_evo, CI_RMSE_per_excite

@inline function real_to_complex(z::AbstractVector{T})::AbstractVector{Complex{T}} where T<:Real
    return z[1:length(z) ÷ 2] .+ z[(length(z) ÷ 2 + 1):end] .* im
end

@inline function complex_to_real(z::AbstractVector{Complex{T}})::AbstractVector{T} where T<:Real
    re = real(z)
    im = imag(z)
    return vcat(re, im)
end

function randn_amps(max_excite::Int)::Tuple
    # Amplitudes
    amps = Vector{Any}(undef, max_excite)
    for r in 1:max_excite
        dims = (ntuple(_->N_occ[], r)..., ntuple(_->N_vir[], r)...)
        amp = zeros(ComplexF64, dims)
        for occ in combinations(1:N_occ[], r), vir in combinations(1:N_vir[], r)
            amp[occ..., vir...] = randn(ComplexF64)
        end
        amps[r] = amp
    end

    return Tuple(amps)  # (c1, c2, ..., c_maxrank)
end

@inline @memoize ThreadSafeDict function excite_ad_mul(virs::Tuple{Vararg{Int}})::AbstractMatrix{ComplexF64}
    op = 1
    for vir in virs
        op *= ad(opr[], vir)
    end
    return op
end

@inline @memoize ThreadSafeDict function excite_a_mul(occs::Tuple{Vararg{Int}})::AbstractMatrix{ComplexF64}
    op = 1
    for occ in reverse(occs)
        op *= a(opr[], occ)
    end
    return op
end

"""
Definition of excitation operators:
    excite(occ, vir) = a†_vir a_occ
    excite((occ1, occ2, ...), (vir1, vir2, ...)) = a†_vir1 a†_vir2 ... a_occ2 a_occ1
"""
@inline function excite(occ::Int,
                        vir::Int)::SparseMatrixCSC{ComplexF64, Int}
    return ada(opr[], vir, occ)
end
@inline function excite(occs::Tuple{Vararg{Int}},
                        virs::Tuple{Vararg{Int}})::SparseMatrixCSC{ComplexF64, Int}
    op = excite_ad_mul(virs)
    op *= excite_a_mul(occs)
    return op
end
@inline function excite(occs::Vector{Int},
                        virs::Vector{Int})::SparseMatrixCSC{ComplexF64, Int}
    if length(occs) == 1 && length(virs) == 1
        return excite(occs[1], virs[1])
    else
        return excite(Tuple(occs), Tuple(virs))
    end
end

@inline function init_excite_cache(max_excite::Int)
    for r in 1:max_excite
        # Combinations in strict ascending order
        @inbounds for occ in combinations(1:N_occ[], r)
            for vir in combinations(1:N_vir[], r)
                excite(occ, vir.+N_occ[])
            end
        end
    end
end

# @inline excite_state(state, occ, vir) = excite(occ, vir) * state
# @inline function excite_state!(state, occ, vir)
#     state .= excite(occ, vir) * state
#     return state
# end
# @inline function excite_state(state::AbstractVector{T},
#                             occs::Tuple{Vararg{Int}},
#                             virs::Tuple{Vararg{Int}})::AbstractVector{T} where T<:Number
#     # Computing from right to left is faster
#     for occ in occs
#         state = a(opr[], occ) * state
#     end
#     for vir in virs
#         state = ad(opr[], vir) * state
#     end
#     return state
# end
# @inline function excite_state!(state::AbstractVector{T},
#                             occs::Tuple{Vararg{Int}},
#                             virs::Tuple{Vararg{Int}}) where T<:Number
#     # Computing from right to left is faster
#     for occ in occs
#         state .= a(opr[], occ) * state
#     end
#     for vir in virs
#         state .= ad(opr[], vir) * state
#     end
#     return state
# end

@inline @memoize function number()::SparseMatrixCSC{ComplexF64, Int}
    num_op = spzeros(ComplexF64, dim[], dim[])
    for i in 1:N[]
        num_op += ada(opr[], i, i)
    end
    return num_op
end

@inline function flat_to_tensor!(T, p, start_idx, rank)::Int64
    n = 0
    for occ in combinations(1:N_occ[], rank),
                vir in combinations(1:N_vir[], rank)
        n += 1
        T[occ..., vir...] = p[start_idx + n]
    end
    return start_idx + n
end

@inline function tensor_to_flat!(T, p, start_idx, rank)::Int64
    n = 0
    for occ in combinations(1:N_occ[], rank),
                vir in combinations(1:N_vir[], rank)
        n += 1
        p[start_idx + n] = T[occ..., vir...]
    end
    return start_idx + n
end

function build_target_state(c_tensors::Vararg{AbstractArray{T}})::AbstractVector{T} where T<:Number
    # Build the target state from the amplitudes
    target = ref[]
    # r = 1 for single excitation, r = 2 for double excitation, and so on

    for (r, t_r) in enumerate(c_tensors)
        @assert ndims(t_r) == 2r
        # Combinations in strict ascending order
        @inbounds for occ in combinations(1:N_occ[], r)
            for vir in combinations(1:N_vir[], r)
                # t_r[i1,i2,..., a1,a2,...]
                amp = t_r[occ..., vir...]
                target += amp * excite(occ, vir .+ N_occ[]) * ref[]
            end
        end
    end

    return target
end

function build_T(amp::AbstractArray{T})::SparseMatrixCSC{T, Int} where T<:Number
    r = ndims(amp) ÷ 2

    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{T}()

    for vir in combinations(1:N_vir[], r), occ in combinations(1:N_occ[], r)
        ex = excite(occ, vir .+ N_occ[])
        rows, cols, vals = findnz(ex)

        append!(I, rows)
        append!(J, cols)
        @inbounds append!(V, amp[occ..., vir...] .* vals)
    end

    return sparse(I, J, V, dim[], dim[])
end
function build_T(T_amps::Vararg{AbstractArray{T}})::SparseMatrixCSC{T, Int} where T<:Number
    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{T}()
    # r = 1 for single excitation, r = 2 for double excitation, and so on
    for (r, t_r) in enumerate(T_amps)
        @assert ndims(t_r) == 2r
        # Combinations in strict ascending order
        for vir in combinations(1:N_vir[], r), occ in combinations(1:N_occ[], r)
            # t_r[i1,i2,..., a1,a2,...]
            @inbounds amp = t_r[occ..., vir...]
            ex = excite(occ, vir .+ N_occ[])
            rows, cols, vals = findnz(ex)
            # Property of excitation operators makes sure no overlap
            append!(I, rows)
            append!(J, cols)
            append!(V, amp .* vals)
        end
    end

    return sparse(I, J, V, dim[], dim[])
end


@inline function build_expT_state(vec::AbstractVector{U}, T_amps::AbstractArray{V}...)::AbstractVector{V} where {U<:Number, V<:Number}
    # expv is dramatically slower when its vector argument is sparse.
    T = build_T(T_amps...)
    dense_vec = Vector{V}(vec)
    return expv(1.0, T, dense_vec; ishermitian = false)   # excitation operators are not Hermitian
end
@inline function build_expT_state(T::SparseMatrixCSC{V, Int}, vec::AbstractVector{U}; ishermitian::Bool = false)::AbstractVector{V} where {U<:Number, V<:Number}
    # Guarantee the same dense-vector fast path for an explicitly supplied T.
    dense_vec = Vector{V}(vec)
    return expv(1.0, T, dense_vec; ishermitian = ishermitian)
end

function build_expT(T_amps::AbstractArray{V}...)::AbstractMatrix{V} where V<:Number
    T = Matrix(build_T(T_amps...))
    exponential!(T)
    return T
end

function im_evo(dt::Float64, H::AbstractMatrix, v::AbstractVector; step::Int = 1, normalization::Bool=false)
    dt = dt / step
    for _ in 1:step
        v = expv(-dt, H, v; ishermitian=true)
        if normalization
            v ./= norm(v, 2)
        end
    end
    return v
end

function im_approx_evo(dt::Float64, H::AbstractMatrix, v::AbstractVector; step::Int = 1, normalization::Bool=false)
    dt = dt / step
    for _ in 1:step
        v = v - dt * (H * v)
        if normalization
            v ./= norm(v, 2)
        end
    end
    return v
end

function im_approx_evo(dt::Float64, v::AbstractVector, H_cache::AbstractMatrix...; step::Int = 1, normalization::Bool=false)
    dt = dt / step
    for _ in 1:step
        factor = 1.0
        for i in eachindex(H_cache)
            factor *= -1.0 / i
            H = H_cache[i]
            v = v + factor * dt * (H * v)
        end
        if normalization
            v ./= norm(v, 2)
        end
    end
    return v
end

function CI_extract_amps(state::AbstractVector{T},
                        max_excite::Int; inter_norm::Bool=false)::Tuple where T<:Number
    # Extract the amplitudes from the state
    c0 = dot(ref[], state)
    amps = Vector{Any}(undef, max_excite + 1)
    amps[1] = c0

    for r in 1:max_excite
        dims = (ntuple(_->N_occ[], r)..., ntuple(_->N_vir[], r)...)
        amps[r+1] = zeros(T, dims)
        @inbounds for vir in combinations(1:N_vir[], r), occ in combinations(1:N_occ[], r)
            test = excite(occ, vir .+ N_occ[]) * ref[]
            amps[r+1][occ...,vir...] = dot(test, state)
        end
    end

    if inter_norm
        c0 = T(c0)
        for r in 1:max_excite
            amps[r+1] = amps[r+1] ./ c0
        end
    end

    return Tuple(amps)  # (c0, c1, c2, ..., c_maxrank)
end

@inline _CI_amp_norm2(x::Number) = abs2(x)
@inline _CI_amp_norm2(x::AbstractArray) = sum(abs2, x)

function CI_RMSE_per_excite(target::AbstractVector{U},
                                state::AbstractVector{T};
                                max_excite::Int=min(N_occ[], N_vir[]))::Float64 where {T<:Number, U<:Number}
    @assert length(state) == length(target)
    @assert 0 <= max_excite <= min(N_occ[], N_vir[])

    amps = CI_extract_amps(state, max_excite; inter_norm=true)
    target_amps = CI_extract_amps(target, max_excite; inter_norm=true)

    rel_err2 = 0.0
    for r in 1:max_excite
        amp = amps[r+1]
        target_amp = target_amps[r+1]

        diff_norm2 = _CI_amp_norm2(amp .- target_amp)
        target_norm2 = _CI_amp_norm2(target_amp)

        rel_err2 += if iszero(target_norm2)
            iszero(diff_norm2) ? 0.0 : Inf
        else
            Float64(diff_norm2 / target_norm2)
        end
    end

    return sqrt(rel_err2 / (max_excite + 1))
end
