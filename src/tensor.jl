using Einsum
#using OptimizationOptimJL
using ForwardDiff, ReverseDiff
using Enzyme
using Optim, NLSolversBase
using Tullio, LoopVectorization
using TensorToolbox
using TensorFactors
using StatsBase

export t2_EVD_CPD_decomp, t2_contract_A_B, t2_contract_AB_D, t2_contract_A_B_D,
    t2_EVD_Tucker_CPD_decomp, t2_EVD_Tucker_CPD_contract_A_B_D, t2_EVD_Tucker_CPD_contract_AB_D,
    t2_EVD_Tucker_CPD_contract_A_B, order4_Cholesky_decomp, t2_Cholesky_Cholesky_decomp,
    t2_DF_Cholesky_decomp, t2_sqrt_CPD_decomp, t2_sqrt_CPD_SVD_decomp,
    t2_sqrt_g_contract_A_B,
    t2_sqrt_g_contract_AB_D, t2_sqrt_g_contract_A_B_D, t2_sqrt_g_contract,
    t2_opt_ABD_fit, im_approx_evo_sqrt_CPD_decomp

function t2_EVD_CPD_decomp(
    t2::AbstractArray{T, 4},
    evd_rank::Int,
    cpd_rank::Int;
    max_iter::Int=1000,
    show_trace::Bool=false,
    show_every::Int=100,
    dloss_rtol::Float64=1e-6,
    loss_rtol::Float64=1e-8
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into CPD form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = reshape(t2, N_occ[]*N_vir[], N_occ[]*N_vir[])
    t2_evd = eigen(Hermitian((Matrix(t2))))
    S = t2_evd.values
    X = t2_evd.vectors

    # Sort eigenvalues by absolute value in descending order and get corresponding indices
    idx = sortperm(abs.(S), rev=true)
    
    # Select the top-k eigenvalues and corresponding eigenvectors
    S = t2_evd.values[idx[1:evd_rank]]
    X = t2_evd.vectors[:, idx[1:evd_rank]]

    X = Array(reshape(X, N_occ[], N_vir[], evd_rank)) # (i, a, r)
    lambda, A, B, C = TensorFactors.cp_als(X, cpd_rank; show_trace = show_trace, show_every = show_every, max_iter = max_iter, dloss_rtol = dloss_rtol, loss_rtol = loss_rtol)
    C .*= lambda'
    
    # D_r = size(C, 2)
    # D = zeros(T, D_r, D_r)
    # @einsum D[r, rp] = C[R, r] * S[R] * Int(R==Rp) * C[Rp, rp]
    D = transpose(C) * Diagonal(S) * C      # BLAS-based contraction
    return A, B, D
end

function t2_EVD_decomp(
    t2::AbstractArray{T, 4},
    k::Int
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD form with top-k eigenvalues/vectors.
    Returns eigenvectors and eigenvalues corresponding to the top-k eigenvalues by absolute value.
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = reshape(t2, N_occ[]*N_vir[], N_occ[]*N_vir[])
    t2_evd = eigen(Hermitian((Matrix(t2))))
    
    # Sort eigenvalues by absolute value in descending order and get corresponding indices
    idx = sortperm(abs.(t2_evd.values), rev=true)
    
    # Select the top-k eigenvalues and corresponding eigenvectors
    evals = t2_evd.values[idx[1:k]]
    evecs = t2_evd.vectors[:, idx[1:k]]
    return evals, evecs
end

function t2_EVD_contract(
    evals::AbstractVector{T},
    evecs::AbstractMatrix{T}
) where T<:Number
    t2_approx = evecs * Diagonal(evals) * adjoint(evecs)
    t2_approx = reshape(t2_approx, N_occ[], N_vir[], N_occ[], N_vir[])
    t2_approx = PermutedDimsArray(t2_approx, (1, 3, 2, 4))
    return t2_approx
end

function t2_Tucker_decomp(
    t2::AbstractArray{T, 4},
    k::Int
) where T<:Number
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = reshape(t2, N_occ[], N_vir[], N_occ[]*N_vir[])
    Tucker = hosvd(t2, reqrank=[N_occ[], N_vir[], k])
    return Tucker
end

@inline function t2_Tucker_contract(Tucker::ttensor)
    t2 = full(Tucker)
    t2 = reshape(t2, N_occ[], N_vir[], N_occ[], N_vir[])
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4))
    return t2
end

function t2_EVD_Tucker_CPD_decomp(
    t2::AbstractArray{T, 4},
    evd_rank::Int,
    tucker_rank::Int,
    cpd_rank::Int
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD, and then Tucker. Then use CPD to decompose Tucker core to form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4))            # to (N_occ, N_vir, N_occ, N_vir)
    t2 = reshape(t2, N_occ[]*N_vir[], N_occ[]*N_vir[])  # to (N_occ*N_vir, N_occ*N_vir)
    t2_evd = eigen(Hermitian((Matrix(t2))))             # t2 = X(ia, R)*S(R)*X(jb, R)
    S = t2_evd.values
    X = t2_evd.vectors
    # Sort eigenvalues by absolute value in descending order and get corresponding indices
    idx = sortperm(abs.(S), rev=true)
    # Select the top-k eigenvalues and corresponding eigenvectors
    S = t2_evd.values[idx[1:evd_rank]]
    X = t2_evd.vectors[:, idx[1:evd_rank]]

    # Tucker decomposition of X
    X = Array(reshape(X, N_occ[], N_vir[], evd_rank))               # to (N_occ, N_vir, evd_rank)
    X_Tucker = hosvd(X, reqrank=[N_occ[], N_vir[], tucker_rank])    # X = G(α, β, γ)*A_T(i, α)*B_T(a, β)*C_T(r, γ)

    # CPD of Tucker core
    A_T_core, B_T_core, C_T_core = cp_als(X_Tucker.cten, cpd_rank)    # G(α, β, γ) = p(α, s)*q(β, s)*r(γ, s)

    # Contract CPD tensors with Tucker tensors
    # X = A_T(i, α)*p(α, s)*B_T(a, β)*q(β, s)*C_T(r, γ)*r(γ, s)
    A = X_Tucker.fmat[1] * A_T_core
    B = X_Tucker.fmat[2] * B_T_core
    C = X_Tucker.fmat[3] * C_T_core

    # t2 = (A_T(i, α)*p(α, s)*B_T(a, β)*q(β, s)*C_T(R, γ)*r(γ, s))*S(R)*(A_T(j, α)*p(α, s)*B_T(b, β)*q(β, s)*C_T(R, γ)*r(γ, s))
    # A = A_T(i, α)*p(α, s), B = B_T(a, β)*q(β, s), C = C_T(R, γ)*r(γ, s)
    # t2 = A(i, s)*B(a, s)*C(R, s)*S(R)*C(R, s)*B(b, s)*A(j, s)
    # D = C(R, s)*S(R)*C(R, s)
    # Contract D tensor
    D = transpose(C) * Diagonal(S) * C      # BLAS-based contraction
    return A, B, D
end

function t2_EVD_Tucker_decomp(
    t2::AbstractArray{T, 4},
    evd_rank::Int,
    tucker_rank::Int
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD, and then Tucker. Then use CPD to decompose Tucker core to form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4))            # to (N_occ, N_vir, N_occ, N_vir)
    t2 = reshape(t2, N_occ[]*N_vir[], N_occ[]*N_vir[])  # to (N_occ*N_vir, N_occ*N_vir)
    t2_evd = eigen(Hermitian((Matrix(t2))))             # t2 = X(ia, R)*S(R)*X(jb, R)
    S = t2_evd.values
    X = t2_evd.vectors
    # Sort eigenvalues by absolute value in descending order and get corresponding indices
    idx = sortperm(abs.(S), rev=true)
    # Select the top-k eigenvalues and corresponding eigenvectors
    S = t2_evd.values[idx[1:evd_rank]]
    X = t2_evd.vectors[:, idx[1:evd_rank]]

    # Tucker decomposition of X
    X = Array(reshape(X, N_occ[], N_vir[], evd_rank))               # to (N_occ, N_vir, evd_rank)
    X_Tucker = hosvd(X, reqrank=[N_occ[], N_vir[], tucker_rank])    # X = G(α, β, γ)*A_T(i, α)*B_T(a, β)*C_T(r, γ)

    return X_Tucker, S
end

function t2_EVD_Tucker_contract(
    X_Tucker::ttensor,
    S::AbstractVector{T}
) where T<:Number
    X = full(X_Tucker)
    X = reshape(X, N_occ[]*N_vir[], size(X, 3)) # to (N_occ*N_vir, tucker_rank)
    t2 = X * Diagonal(S) * adjoint(X)
    t2 = reshape(t2, N_occ[], N_vir[], N_occ[], N_vir[])
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4))
    return t2
end

function t2_CPD_decomp(
    t2::AbstractArray{T, 4},
    cpd_rank::Int;
    max_iter::Int=10000,
    show_trace::Bool=false,
    dloss_rtol::Float64=1e-6,
    loss_rtol::Float64=1e-8
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD form with top-k eigenvalues/vectors, and then CPD decompose the eigenvector tensor to form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = Array(reshape(t2, N_occ[], N_vir[], N_occ[]*N_vir[]))
    lambda, A, B, C = TensorFactors.cp_als(t2, cpd_rank; show_trace = show_trace, max_iter = max_iter, dloss_rtol = dloss_rtol, loss_rtol = loss_rtol)
    C .*= lambda'

    return A, B, C
end

function t2_CPD_contract(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T},
    C::AbstractMatrix{T}
) where T<:Number
    t2 = zeros(eltype(A), N_occ[], N_vir[], N_occ[] * N_vir[])
    @einsum t2[i, a, R] := A[i, s] * B[a, s] * C[R, s]
    t2 = reshape(t2, N_occ[], N_vir[], N_occ[], N_vir[])
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4))
    return t2
end

function t2_contract_A_B_D(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T},
    D::AbstractMatrix{T}
) where T<:Number
    """
    Contract A B D to form t2.
    """
    # t2 = zeros(T, N_occ[], N_occ[], N_vir[], N_vir[])
    # @einsum t2[i,j,a,b] = A[i,r] * B[a,r] * D[r,rp] * A[j,rp] * B[b,rp]

    AB = t2_contract_A_B(A, B) # (i, a, r)
    t2 = t2_contract_AB_D(AB, D)   # (i, j, a, b)
    return t2
end

function t2_contract_A_B(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T}
) where T<:Number
    """
    Contract A and B to form intermediate AB matrix.
    """
    AB = zeros(T, N_occ[], N_vir[], size(A, 2))
    @tullio AB[i,a,r] = A[i,r] * B[a,r]
    return AB
end

function t2_contract_AB_D(
    AB::AbstractArray{T},
    D::AbstractMatrix{T}
) where T<:Number
    """
    Reconstruct t2 from its CPD components.
    Returns t2 in shape (N_occ, N_occ, N_vir, N_vir)
    """
    # t2 = zeros(T, N_occ[], N_occ[], N_vir[], N_vir[])
    # @einsum t2[i,j,a,b] = AB[i,a,r] * D[r,rp] * AB[j,b,rp]

    # temp[i,a,s] = sum_r AB[i,a,r] * D[r,s]

    n_occ = N_occ[]
    n_vir = N_vir[]
    n_aux = size(AB, 3)
    temp = zeros(T, n_occ, n_vir, n_aux)
    @inbounds for s in 1:n_aux
        for r in 1:n_aux
            D_rs = D[r, s]
            for a in 1:n_vir
                @simd for i in 1:n_occ
                    temp[i, a, s] += AB[i, a, r] * D_rs
                end
            end
        end
    end

    # t2[i,j,a,b] = sum_s temp[i,a,s] * AB[j,b,s]
    t2 = zeros(T, n_occ, n_occ, n_vir, n_vir)
    @inbounds for s in 1:n_aux
        for b in 1:n_vir
            for j in 1:n_occ
                AB_jbs = AB[j, b, s]
                for a in 1:n_vir
                    @simd for i in 1:n_occ
                        t2[i, j, a, b] += temp[i, a, s] * AB_jbs
                    end
                end
            end
        end
    end

    # BLAS-based contraction
    # Ni, Na, Nr = size(AB)
    # AB_mat = reshape(AB, Ni * Na, Nr)   # (i*a, r) matrix
    # t2 = AB_mat * D * transpose(AB_mat) # (i, a, j, b)
    # t2 = reshape(t2, Ni, Na, Ni, Na)    # (i, j, a, b)
    # t2 = permutedims(t2, (1, 3, 2, 4))
    return t2
end

@inline function flat_to_CPD_factors(
    p::AbstractVector{T},
    cpd_rank::Int,
    row_sizes::NTuple{N, Int}
) where {T <: Real, N}
    @assert length(p) == cpd_rank * sum(row_sizes)

    idx = 1
    factors = ntuple(N) do n
        row = row_sizes[n]
        len = row * cpd_rank
        factor = reshape(@view(p[idx:idx + len - 1]), row, cpd_rank)
        idx += len
        factor
    end

    return factors
end

function CPD_fit(
    method::Optim.AbstractOptimizer,
    cpd_rank::Int,
    tensor::AbstractArray{T, 3};
    max_iter::Int = typemax(Int),
    show_trace::Bool = false,
    show_every::Int = 100
) where {T <: Real}
    I, J, K = size(tensor)
    p0 = randn(T, cpd_rank * (I + J + K))
    
    f(u) = CPD_loss_order3(u, cpd_rank, tensor)
    g!(g, u) = CPD_loss_order3_grad!(g, u, cpd_rank, tensor)
    
    od = OnceDifferentiable(f, g!, p0)
    options = Optim.Options(iterations = max_iter, show_trace = show_trace, show_every = show_every)
    sol = optimize(od, p0, method, options)
    
    minimizer = Optim.minimizer(sol)

    A, B, C = flat_to_CPD_factors(minimizer, cpd_rank, size(tensor))
    return A, B, C
end

function t2_CPD_fit_decomp(
    t2::AbstractArray{T, 4},
    cpd_rank::Int
) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD form with top-k eigenvalues/vectors, and then CPD decompose the eigenvector tensor to form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = Array(reshape(t2, N_occ[], N_vir[], N_occ[]*N_vir[]))
    A, B, C = CPD_fit(ConjugateGradient(), cpd_rank, t2)
    
    return A, B, C
end

# function CPD_loss_order3_grad!(g::AbstractVector{T}, p::AbstractVector{T},
#                                cpd_rank::Int, tensor::AbstractArray{T,3}) where {T<:Real}
#     I, J, K = size(tensor)

#     idx = 0
#     offset = I * cpd_rank; A = reshape(@view(p[idx+1:idx+offset]), I, cpd_rank); idx += offset
#     offset = J * cpd_rank; B = reshape(@view(p[idx+1:idx+offset]), J, cpd_rank); idx += offset
#     offset = K * cpd_rank; C = reshape(@view(p[idx+1:idx+offset]), K, cpd_rank)

#     idx = 0
#     offset = I * cpd_rank; gA = reshape(@view(g[idx+1:idx+offset]), I, cpd_rank); idx += offset
#     offset = J * cpd_rank; gB = reshape(@view(g[idx+1:idx+offset]), J, cpd_rank); idx += offset
#     offset = K * cpd_rank; gC = reshape(@view(g[idx+1:idx+offset]), K, cpd_rank)

#     @tullio recon[i, j, k] := A[i, r] * B[j, r] * C[k, r]
#     @tullio d[i, j, k] := tensor[i, j, k] - recon[i, j, k]

#     @tullio gA[i, r] += -2 * d[i, j, k] * B[j, r] * C[k, r]
#     @tullio gB[j, r] += -2 * d[i, j, k] * A[i, r] * C[k, r]
#     @tullio gC[k, r] += -2 * d[i, j, k] * A[i, r] * B[j, r]

#     # @inbounds for k in 1:K, j in 1:J, i in 1:I
#     #     s = zero(T)
#     #     for r in 1:cpd_rank
#     #         s += A[i, r] * B[j, r] * C[k, r]
#     #     end
#     #     d = tensor[i, j, k] - s
#     #     coeff = -2 * d

#     #     for r in 1:cpd_rank
#     #         gA[i, r] += coeff * B[j, r] * C[k, r]
#     #         gB[j, r] += coeff * A[i, r] * C[k, r]
#     #         gC[k, r] += coeff * A[i, r] * B[j, r]
#     #     end
#     # end

#     return nothing
# end
function CPD_loss_order3_grad!(
    g::AbstractVector{T},
    p::AbstractVector{T},
    cpd_rank::Int,
    tensor::AbstractArray{T,3}
) where {T<:Real}
    A, B, C = flat_to_CPD_factors(p, cpd_rank, size(tensor))
    gA, gB, gC = flat_to_CPD_factors(g, cpd_rank, size(tensor))

    GtA = A' * A
    GtB = B' * B
    GtC = C' * C

    @tullio mttkrp_A[i, r] := tensor[i, j, k] * B[j, r] * C[k, r]
    @tullio mttkrp_B[j, r] := tensor[i, j, k] * A[i, r] * C[k, r]
    @tullio mttkrp_C[k, r] := tensor[i, j, k] * A[i, r] * B[j, r]

    gA .= -2 .* mttkrp_A .+ 2 .* (A * (GtB .* GtC))
    gB .= -2 .* mttkrp_B .+ 2 .* (B * (GtA .* GtC))
    gC .= -2 .* mttkrp_C .+ 2 .* (C * (GtA .* GtB))

    return g
end

function CPD_loss_order3(
    p::AbstractVector{T},
    cpd_rank::Int,
    X::AbstractArray{T, 3}
)::T where {T <: Real}
    @assert length(p) == cpd_rank * sum(size(X))
    A, B, C = flat_to_CPD_factors(p, cpd_rank, size(X))
    loss = CPD_loss_order3(A, B, C, X)
    return loss
end
@inline function CPD_loss_order3(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T},
    C::AbstractMatrix{T},
    X::AbstractArray{T, 3}
) where {T <: Real}
    @tullio recon[i, j, k] := A[i, r] * B[j, r] * C[k, r]
    @tullio loss := (X[i, j, k] - recon[i, j, k])^2
    return loss
end
@inline function CPD_loss_order3(
    X_norm2::T,
    Gt_A::AbstractMatrix{T},
    Gt_B::AbstractMatrix{T},
    Gt_C::AbstractMatrix{T},
    C::AbstractMatrix{T},
    mttkrp_C::AbstractMatrix{T}
) where {T <: Real}
    loss = X_norm2 - 2 * dot(mttkrp_C, C) + sum(Gt_A .* Gt_B .* Gt_C)
    return max(loss, zero(T))
end

function CPD_als_fit(
    tensor::AbstractArray{T,3},
    cpd_rank::Int;
    max_iter::Int=10000,
    dloss_rtol::Float64=1e-6,
    loss_rtol::Float64=1e-8,
    show_trace::Bool=false,
    show_every::Int=100,
) where {T<:Real}
    I, J, K = size(tensor)

    A = randn(T, I, cpd_rank)
    B = randn(T, J, cpd_rank)
    C = randn(T, K, cpd_rank)
    mttkrp_C = Matrix{T}(undef, K, cpd_rank)
    V = Matrix{T}(undef, cpd_rank, cpd_rank)    # For Hardamard product of Gram matrices

    GtA = Matrix{T}(undef, cpd_rank, cpd_rank)
    GtB = Matrix{T}(undef, cpd_rank, cpd_rank)
    GtC = Matrix{T}(undef, cpd_rank, cpd_rank)

    mul!(GtB, B', B)
    mul!(GtC, C', C)
    
    norm_tensor = norm(tensor)
    norm2_tensor = norm_tensor^2
    last_loss = sqrt(CPD_loss_order3(A, B, C, tensor)) / norm_tensor

    if show_trace
        println("Iteration 0: Time = 0.0 s, Loss = $last_loss")
    end
    start_time = time()
    for iter in 1:max_iter
        # Update A
        @tullio A[i, r] = tensor[i, j, k] * B[j, r] * C[k, r]
        @. V = GtB * GtC
        rdiv!(A, cholesky!(Symmetric(V)))  # Solve A * V_A = mttkrp_A
        mul!(GtA, A', A)

        # Update B
        @tullio B[j, r] = tensor[i, j, k] * A[i, r] * C[k, r]
        @. V = GtA * GtC
        rdiv!(B, cholesky!(Symmetric(V)))
        mul!(GtB, B', B)

        # Update C
        @tullio mttkrp_C[k, r] = tensor[i, j, k] * A[i, r] * B[j, r]
        @. V = GtA * GtB
        copyto!(C, mttkrp_C)
        rdiv!(C, cholesky!(Symmetric(V)))
        mul!(GtC, C', C)

        # Evaluate loss
        loss = sqrt(CPD_loss_order3(norm2_tensor, GtA, GtB, GtC, C, mttkrp_C)) / norm_tensor

        if show_trace && iter % show_every == 0
            println("Iteration $iter: Time = $(time() - start_time) s, Loss = $loss")
        end

        stop_criterion = (abs(last_loss - loss) < dloss_rtol
                          || loss < loss_rtol)
        if iter > 1 && stop_criterion
            show_trace && println("Converged at iteration $iter, Loss = $loss")
            break
        end
        last_loss = loss
    end

    return A, B, C
end

function CPD_pre_als_fit(
    method::Optim.AbstractOptimizer,
    tensor::AbstractArray{T,3},
    cpd_rank::Int;
    max_iter::Int = typemax(Int),
    show_trace::Bool = false,
    show_every::Int = 100
) where {T <: Real}
    lambda, als_A, als_B, als_C = TensorFactors.cp_als(tensor, cpd_rank; max_iter = 1000, dloss_rtol = 1e-4, loss_rtol = 1e-6)
    als_C .*= lambda'
    p0 = vcat(vec(als_A), vec(als_B), vec(als_C))
    
    f(u) = CPD_loss_order3(u, cpd_rank, tensor)
    g!(g, u) = CPD_loss_order3_grad!(g, u, cpd_rank, tensor)
    
    od = OnceDifferentiable(f, g!, p0)
    options = Optim.Options(iterations = max_iter, show_trace = show_trace, show_every = show_every)
    sol = optimize(od, p0, method, options)
    
    minimizer = Optim.minimizer(sol)
    A, B, C = flat_to_CPD_factors(minimizer, cpd_rank, size(tensor))    
    return A, B, C
end

function t2_CPD_pre_fit_decomp(
    method::Optim.AbstractOptimizer,
    t2::AbstractArray{T, 4},
    cpd_rank::Int;
    max_iter::Int=typemax(Int),
    show_trace::Bool=false,
    show_every::Int=100) where T<:Number
    """
    t2 should be in shape (N_occ, N_occ, N_vir, N_vir)
    Decompose t2 into EVD form with top-k eigenvalues/vectors, and then CPD decompose the eigenvector tensor to form A, B, D
    """
    t2 = PermutedDimsArray(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    t2 = Array(reshape(t2, N_occ[], N_vir[], N_occ[]*N_vir[]))
    A, B, C = CPD_pre_als_fit(method, t2, cpd_rank; max_iter=max_iter, show_trace=show_trace, show_every=show_every)
    
    return A, B, C
end

function order4_Cholesky_decomp(coulomb_mat::AbstractArray{T, 4}) where T<:Number
    """
    coulomb_mat should be in shape (N_occ, N_vir, N_occ, N_vir)
    Decompose coulomb_mat into density-fitted Cholesky form J_{ia}^{K}.
    """
    coulomb_mat = Matrix(reshape(coulomb_mat, N_occ[] * N_vir[], N_occ[] * N_vir[]))
    Cholesky_factor = cholesky(Symmetric(coulomb_mat), RowMaximum(), check=false)
    K = Cholesky_factor.rank
    p = Cholesky_factor.p
    inv_p = invperm(p)
    L = Cholesky_factor.L[inv_p, 1:K]   # L_{ia}^K
    return L
end

function t2_Cholesky_Cholesky_decomp(
    g_mo::AbstractArray{T, 4},
    mo_energy::AbstractVector{U}
) where {T<:Number, U<:Real}
    coulomb_mat = g_mo[1:N_occ[], N_occ[] + 1:N_occ[] + N_vir[],
                    1:N_occ[], N_occ[] + 1:N_occ[] + N_vir[]]
    L_coulomb = order4_Cholesky_decomp(coulomb_mat)

    energy_mat = Array{U, 4}(undef, N_occ[], N_vir[], N_occ[], N_vir[])
    @inbounds for i in 1:N_occ[], a in 1:N_vir[], j in 1:N_occ[], b in 1:N_vir[]
        a_idx = N_occ[] + a
        b_idx = N_occ[] + b
        energy_mat[i, a, j, b] = 1 / (mo_energy[a_idx] + mo_energy[b_idx] - mo_energy[i] - mo_energy[j])
    end
    L_energy = order4_Cholesky_decomp(energy_mat)

    K = size(L_coulomb, 2)
    Q = size(L_energy, 2)
    @tullio t2_L[ia, k, q] := L_coulomb[ia, k] * L_energy[ia, q]
    L_t2 = Array(reshape(t2_L, N_occ[] * N_vir[], K * Q))
    return L_t2
end

function t2_DF_Cholesky_decomp(
    df::AbstractArray{T, 3},
    mo_energy::AbstractVector{U}
) where {T<:Number, U<:Real}
    energy_mat = Array{U, 4}(undef, N_occ[], N_vir[], N_occ[], N_vir[])
    @inbounds for i in 1:N_occ[], a in 1:N_vir[], j in 1:N_occ[], b in 1:N_vir[]
        a_idx = N_occ[] + a
        b_idx = N_occ[] + b
        energy_mat[i, a, j, b] = 1 / (mo_energy[a_idx] + mo_energy[b_idx] - mo_energy[i] - mo_energy[j])
    end
    L_t2_denom = order4_Cholesky_decomp(energy_mat)

    L_t2_numer = df[1:N_occ[], N_occ[] + 1:N_occ[] + N_vir[], :]
    L_t2_numer = reshape(L_t2_numer, N_occ[] * N_vir[], size(df, 3))

    K = size(L_t2_numer, 2)
    Q = size(L_t2_denom, 2)
    @tullio t2_L[ia, k, q] := L_t2_numer[ia, k] * L_t2_denom[ia, q]
    L_t2 = Array(reshape(t2_L, N_occ[] * N_vir[], K * Q))
    return L_t2
end

function t2_ABD_fit_loss(
    p::AbstractVector{T},
    t2::AbstractArray{T, 4},
    rank::Int
)::T where T<:Real
    A, B, D = flat_to_CPD_factors(p, rank, (N_occ[], N_vir[], rank))
    AB = t2_contract_A_B(A, B)
    t2_approx = t2_contract_AB_D(AB, D)
    loss = sum((t2[i, j, a, b] - t2_approx[i, j, a, b])^2 for i in 1:N_occ[], j in 1:N_occ[], a in 1:N_vir[], b in 1:N_vir[])

    return loss
end

function t2_sqrt_CPD_decomp(
    L_t2::AbstractMatrix{T},
    cpd_rank::Int;
    show_trace::Bool = false,
    show_every::Int = 1000,
    max_iter::Int = 10000,
    dloss_rtol::Float64 = 1e-7,
    loss_rtol::Float64 = 1e-8,
) where {T<:Number}
    L_t2 = Array(reshape(L_t2, N_occ[], N_vir[], size(L_t2, 2)))
    lambda, A, B, C = TensorFactors.cp_als(L_t2, cpd_rank; max_iter=max_iter, show_trace=show_trace, show_every=show_every, dloss_rtol=dloss_rtol, loss_rtol=loss_rtol)
    C .*= lambda'
    D = adjoint(C) * C

    return A, B, D
end

function t2_sqrt_CPD_SVD_decomp(
    L_t2::AbstractMatrix{T},
    cpd_rank::Int,
    svd_rank::Int;
    show_trace::Bool = false,
    show_every::Int = 1000,
    max_iter::Int = 10000,
    dloss_rtol::Float64 = 1e-7,
    loss_rtol::Float64 = 1e-8,
) where {T<:Number}
    L_t2 = Array(reshape(L_t2, N_occ[], N_vir[], size(L_t2, 2)))
    lambda, A, B, C = TensorFactors.cp_als(L_t2, cpd_rank; max_iter=max_iter, show_trace=show_trace, show_every=show_every, dloss_rtol=dloss_rtol, loss_rtol=loss_rtol)
    C .*= lambda'
    D = adjoint(C) * C
    D_lowrank = _svd_lowrank_approx(D, svd_rank)

    return A, B, D_lowrank
end

@inline function t2_sqrt_g_contract(
    t2_L::AbstractMatrix{T}
) where {T<:Number}
    W = t2_L * t2_L'
    W = reshape(W, N_occ[], N_vir[], N_occ[], N_vir[])
    @tullio t2[i, j, a, b] := -(W[i, a, j, b] - W[i, b, j, a])  # Minus for denominator
    return t2
end

@inline function t2_sqrt_g_contract_A_B(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T}
) where {T<:Number}
    nocc, nvir, naux = size(A, 1), size(B, 1), size(A, 2)
    AB = zeros(T, nocc, nvir, naux)
    @inbounds for r in 1:naux
        @simd for a in 1:nvir
            AB[:, a, r] .= A[:, r] .* B[a, r]
        end
    end

    #@tullio AB[i, a, r] := A[i, r] * B[a, r]
    return AB
end

@inline function t2_sqrt_g_contract_AB_D(
    AB::AbstractArray{T, 3},
    D::AbstractArray{T, 2}
) where {T<:Number}
    n_occ, n_vir, n_aux = size(AB)

    temp = zeros(T, n_occ, n_vir, n_aux)
    @inbounds for s in 1:n_aux
        for r in 1:n_aux
            D_rs = D[r, s]
            for a in 1:n_vir
                @simd for i in 1:n_occ
                    temp[i, a, s] += AB[i, a, r] * D_rs
                end
            end
        end
    end

    W = zeros(T, n_occ, n_vir, n_occ, n_vir)
    @inbounds for s in 1:n_aux
        for b in 1:n_vir
            for j in 1:n_occ
                AB_jbs = AB[j, b, s]
                for a in 1:n_vir
                    @simd for i in 1:n_occ
                        W[i, a, j, b] += temp[i, a, s] * AB_jbs
                    end
                end
            end
        end
    end

    # AB_mat = reshape(AB, n_occ * n_vir, n_aux)   # (i*a, r)
    # W = AB_mat * D * AB_mat'   # (i*a, j*b)
    # W = reshape(W, n_occ, n_vir, n_occ, n_vir) # (i, a, j, b)
    # @tullio t2[i, j, a, b] := W[i, b, j, a] - W[i, a, j, b]  # Minus for denominator
    # Use SIMD to support Enzyme.jl
    t2 = zeros(T, n_occ, n_occ, n_vir, n_vir)
    @inbounds for b in 1:n_vir
        for a in 1:n_vir
            for j in 1:n_occ
                @simd for i in 1:n_occ
                    t2[i, j, a, b] = W[i, b, j, a] - W[i, a, j, b]
                end
            end
        end
    end
    return t2
end

@inline function t2_sqrt_g_contract_A_B_D(
    A::AbstractMatrix{T},
    B::AbstractMatrix{T},
    D::AbstractMatrix{T}
) where {T<:Number}
    AB = t2_sqrt_g_contract_A_B(A, B)
    t2 = t2_sqrt_g_contract_AB_D(AB, D)
    return t2
end

@inline function t2_opt_ABD_loss(
    p::AbstractVector{T},
    t2::AbstractArray{U, 4},
    rank::Int,
) where {T<:Real, U<:Real}
    # !!! t2 should be in shape (N_occ, N_vir, N_occ, N_vir)
    nocc = N_occ[]; nvir = N_vir[]
    idx = 1; len = nocc * rank
    A = reshape(@view(p[1:len]), nocc, rank)
    idx += len; len = nvir * rank
    B = reshape(@view(p[idx:idx+len-1]), nvir, rank)
    idx += len; len = rank * rank
    D = reshape(@view(p[idx:idx+len-1]), rank, rank)

    term1 = sum(abs2, t2) # ||t2||^2

    # -2 * sum(t2 .* t2_approx)
    # O(O^2 * V^2 * R)
    @tullio AB[i, a, r] := A[i, r] * B[a, r]
    AB_mat = reshape(AB, nocc * nvir, rank)   # (i*a, r)
    t2_mat = reshape(t2, nocc * nvir, nocc * nvir) # (i*a, j*b)
    half = t2_mat' * AB_mat   # (j*b, r)
    Q = half' * AB_mat
    term2 = -2 * dot(Q, D) # sum(Q .* D)

    # ||t2_approx||^2
    S = (A' * A) .* (B' * B)
    term3 = dot(S * D, D * S) # tr(D' * S * D * S)

    return term1 + term2 + term3
end

function t2_opt_ABD_loss_grad!(
    g::AbstractVector{T},
    p::AbstractVector{T},
    t2::AbstractArray{U, 4},
    rank::Int,
) where {T<:Real, U<:Real}
    # !!! t2 should be in shape (N_occ, N_vir, N_occ, N_vir)
    nocc = N_occ[]
    nvir = N_vir[]
    idx = 1; len = nocc * rank
    A = reshape(@view(p[1:len]), nocc, rank)
    dA = reshape(@view(g[1:len]), nocc, rank)
    idx += len; len = nvir * rank
    B = reshape(@view(p[idx:idx+len-1]), nvir, rank)
    dB = reshape(@view(g[idx:idx+len-1]), nvir, rank)
    idx += len; len = rank * rank
    D = reshape(@view(p[idx:idx+len-1]), rank, rank)
    dD = reshape(@view(g[idx:idx+len-1]), rank, rank)

    # Forward
    @tullio AB[i, a, r] := A[i, r] * B[a, r]
    AB_mat = reshape(AB, nocc * nvir, rank)   # (i*a, r)
    t2_mat = reshape(t2, nocc * nvir, nocc * nvir) # (i*a, j*b)
    half = t2_mat' * AB_mat   # (j*b, r)
    Q = half' * AB_mat # （r, r)

    ATA = A' * A
    BTB = B' * B
    S = ATA .* BTB  # Symmetric matrix
    SD = S * D
    DS = D * S

    # Reverse
    # Gradient of D
    # dD .= 2.0 .* (SD * S .- Q)
    mul!(dD, SD, S)
    @. dD -= Q
    dD .*= 2.0

    # Gradient of S (intermediate variable)
    #dS = DS * D' .+ D' * SD
    dS = DS * D'
    mul!(dS, D', SD, 1.0, 1.0)

    # Gradient of A and B (from term3 / penalty term)
    # dA .= 2.0 .* A * (dS .* BTB)
    # dB .= 2.0 .* B * (dS .* ATA)
    @. SD = 2.0 * dS * BTB
    @. DS = 2.0 * dS * ATA
    mul!(dA, A, SD)
    mul!(dB, B, DS)

    # Gradient of A and B (from term2 / data-fitting term)
    #half2 = t2_mat * AB_mat   # (i*a, r)
    # For t2 in quantum chemistry, t2 is symmetric, so t2_mat' * AB_mat == t2_mat * AB_mat
    
    # dAB = -2 * (half2 * D + half * D^T)
    @. S = D' + D
    mul!(AB_mat, half, S)
    AB_mat .*= -2.0
    dAB = reshape(AB_mat, nocc, nvir, rank)

    @tullio dA[i, r] += dAB[i, a, r] * B[a, r]
    @tullio dB[a, r] += dAB[i, a, r] * A[i, r]

    return g
end

@inline function t2_opt_ABD_fg!(
    F, G,
    p::AbstractVector{T},
    t2::AbstractArray{U, 4},
    rank::Int,
) where {T<:Real, U<:Real}
    nocc = N_occ[]
    nvir = N_vir[]
    
    idx = 1; len = nocc * rank
    A = reshape(@view(p[1:len]), nocc, rank)
    idx += len; len = nvir * rank
    B = reshape(@view(p[idx:idx+len-1]), nvir, rank)
    idx += len; len = rank * rank
    D = reshape(@view(p[idx:idx+len-1]), rank, rank)

    # Forward
    @tullio AB[i, a, r] := A[i, r] * B[a, r]
    AB_mat = reshape(AB, nocc * nvir, rank)   # (i*a, r)
    t2_mat = reshape(t2, nocc * nvir, nocc * nvir) # (i*a, j*b)
    
    half = t2_mat' * AB_mat   # (j*b, r)
    Q = half' * AB_mat        # (r, r)

    ATA = A' * A
    BTB = B' * B
    S = ATA .* BTB  # Symmetric matrix
    SD = S * D
    DS = D * S

    if F !== nothing
        term1 = sum(abs2, t2) # ||t2||^2
        term2 = -2.0 * dot(Q, D)
        # term3: dot(S * D, D * S)
        term3 = dot(SD, DS) 
        
        loss_val = term1 + term2 + term3
    end

    # Gradient
    if G !== nothing
        idx = 1; len = nocc * rank
        dA = reshape(@view(G[1:len]), nocc, rank)
        idx += len; len = nvir * rank
        dB = reshape(@view(G[idx:idx+len-1]), nvir, rank)
        idx += len; len = rank * rank
        dD = reshape(@view(G[idx:idx+len-1]), rank, rank)

        # Gradient of D
        mul!(dD, SD, S)
        @. dD -= Q
        dD .*= 2.0

        # Gradient of S (intermediate variable)
        dS = DS * D'
        mul!(dS, D', SD, 1.0, 1.0)

        # Gradient of A and B (from term3 / penalty term)
        @. SD = 2.0 * dS * BTB  # SD disposed
        @. DS = 2.0 * dS * ATA  # DS disposed
        mul!(dA, A, SD)
        mul!(dB, B, DS)

        # Gradient of A and B (from term2 / data-fitting term)
        @. S = D' + D           # S disposed
        mul!(AB_mat, half, S)   # AB_mat disposed
        AB_mat .*= -2.0
        
        dAB = reshape(AB_mat, nocc, nvir, rank)

        @tullio dA[i, r] += dAB[i, a, r] * B[a, r]
        @tullio dB[a, r] += dAB[i, a, r] * A[i, r]
    end

    if F !== nothing
        return loss_val
    end
    
    return nothing
end

function t2_opt_ABD_fit(
    method::Optim.AbstractOptimizer,
    t2::AbstractArray{T, 4},
    rank::Int;
    A0::Union{Nothing, AbstractMatrix{T}} = nothing,
    B0::Union{Nothing, AbstractMatrix{T}} = nothing,
    D0::Union{Nothing, AbstractMatrix{T}} = nothing,
    max_iter::Int = typemax(Int),
    show_trace::Bool = false,
    show_every::Int = 100
) where {T <: Real}
    nocc = N_occ[]; nvir = N_vir[]
    t2 = permutedims(t2, (1, 3, 2, 4)) # to (N_occ, N_vir, N_occ, N_vir)
    
    if A0 === nothing
        A0 = randn(T, nocc, rank)
    end
    if B0 === nothing
        B0 = randn(T, nvir, rank)
    end
    if D0 === nothing
        D0 = randn(T, rank, rank)
    end
    p0 = vcat(vec(A0), vec(B0), vec(D0))

    fg! = (F, G, u) -> t2_opt_ABD_fg!(F, G, u, t2, rank)
    od = OnceDifferentiable(only_fg!(fg!), p0)

    options = Optim.Options(iterations = max_iter, show_trace = show_trace, show_every = show_every)
    sol = optimize(od, p0, method, options)
    
    minimizer = Optim.minimizer(sol)
    
    idx = 1; len = nocc * rank
    A = Matrix(reshape(@view(minimizer[1:len]), nocc, rank))
    idx += len; len = nvir * rank
    B = Matrix(reshape(@view(minimizer[idx:idx+len-1]), nvir, rank))
    idx += len; len = rank * rank
    D = Matrix(reshape(@view(minimizer[idx:idx+len-1]), rank, rank))
    
    return A, B, D
end

function im_approx_evo_sqrt_CPD_decomp(
    L_ERI::AbstractArray{T,3},
    h_mo::AbstractMatrix{T},
    mo_energy::AbstractVector{U},
    step_size::Float64,
    cpd_rank::Int;
    show_trace::Bool = false,
    show_every::Int = 1000,
    max_iter::Int = 10000,
    dloss_rtol::Float64 = 1e-7,
    loss_rtol::Float64 = 1e-8,
) where {T<:Number, U<:Real}
    nocc = N_occ[]
    nvir = N_vir[]

    @views e_hf = 0.5 * sum(diag(h_mo)[1:nocc] .+ mo_energy[1:nocc])
    e_occ = sum(mo_energy[1:nocc])
    c0 = 1.0 - step_size * e_occ + step_size * (e_occ - e_hf)

    L_ERI = L_ERI * sqrt(step_size / c0)
    L_ERI = reshape(L_ERI, nocc * nvir, size(L_ERI, 3))
    A, B, D = t2_sqrt_CPD_decomp(L_ERI, cpd_rank; show_trace=show_trace, show_every=show_every, max_iter=max_iter, dloss_rtol=dloss_rtol, loss_rtol=loss_rtol)
    return A, B, D
end

function CUR_decomp(A::AbstractMatrix, c::Int, r::Int)
    m, n = size(A)

    col_norms_sq = [sum(abs2, A[:, j]) for j in 1:n]
    row_norms_sq = [sum(abs2, A[i, :]) for i in 1:m]
    
    norm_A_sq = sum(col_norms_sq)
    
    p_cols = col_norms_sq ./ norm_A_sq
    p_rows = row_norms_sq ./ norm_A_sq

    col_indices = sample(1:n, Weights(p_cols), c, replace=false)
    row_indices = sample(1:m, Weights(p_rows), r, replace=false)

    sort!(col_indices)
    sort!(row_indices)

    C = A[:, col_indices]
    R = A[row_indices, :]

    # Expensive
    # C_pinv = pinv(C)
    # R_pinv = pinv(R)
    # U = C_pinv * A * R_pinv

    U = pinv(A[row_indices, col_indices])

    return C, U, R
end

function lazy_CUR_decomp(element_func::Function, m::Int, n::Int, c::Int, r::Int)
    col_indices = sample(1:n, c, replace=false)
    row_indices = sample(1:m, r, replace=false)
    
    sort!(col_indices)
    sort!(row_indices)

    C = zeros(Float64, m, c)
    for (idx, j) in enumerate(col_indices)
        for i in 1:m
            C[i, idx] = element_func(i, j)
        end
    end

    R = zeros(Float64, r, n)
    for (idx, i) in enumerate(row_indices)
        for j in 1:n
            R[idx, j] = element_func(i, j)
        end
    end

    W = zeros(Float64, r, c)
    for (i_idx, row_i) in enumerate(row_indices)
        for (j_idx, col_j) in enumerate(col_indices)
            W[i_idx, j_idx] = element_func(row_i, col_j)
        end
    end
    
    U = pinv(W)

    return C, U, R
end

function get_mo_weights(N_occ, N_vir, mo_energy)    
    weights_I = zeros(Float64, N_occ * N_vir)
    for I in 1:(N_occ * N_vir)
        i = (I - 1) % N_occ + 1
        a = (I - 1) ÷ N_occ + 1
        
        delta_E = mo_energy[N_occ + a] - mo_energy[i]
        
        weights_I[I] = 1.0 / (delta_E + 0.1)^2
    end
    
    return weights_I
end

function find_aca_indices(element_func::Function, m::Int, n::Int, k::Int)
    row_indices = Int[]
    col_indices = Int[]

    # A ≈ U_factors * V_factors
    U_factors = zeros(Float64, m, k)
    V_factors = zeros(Float64, k, n)

    # Randomly select an initial row index to start
    current_row = rand(1:m)

    for step in 1:k
        res_row = zeros(Float64, n)
        for j in 1:n
            # Already approximated
            approx_val = 0.0
            for l in 1:(step-1)
                approx_val += U_factors[current_row, l] * V_factors[l, j]
            end
            res_row[j] = element_func(current_row, j) - approx_val
        end

        current_col = argmax(abs.(res_row))
        pivot_val = res_row[current_col]

        if abs(pivot_val) < 1e-12
            available_rows = setdiff(1:m, row_indices)
            if isempty(available_rows)
                break
            end
            current_row = rand(available_rows)
            continue
        end

        push!(row_indices, current_row)
        push!(col_indices, current_col)

        V_factors[step, :] = res_row ./ pivot_val

        res_col = zeros(Float64, m)
        for i in 1:m
            approx_val = 0.0
            for l in 1:(step-1)
                approx_val += U_factors[i, l] * V_factors[l, current_col]
            end
            res_col[i] = element_func(i, current_col) - approx_val
        end

        U_factors[:, step] = res_col

        masked_res_col = abs.(res_col)
        masked_res_col[row_indices] .= -1.0
        current_row = argmax(masked_res_col)
    end

    return unique(row_indices), unique(col_indices)
end

function lazy_selected_CUR_decomp(element_func::Function, row_indices::Vector{Int}, col_indices::Vector{Int}, m::Int, n::Int, c::Int, r::Int)
    sort!(col_indices)
    sort!(row_indices)

    C = zeros(Float64, m, c)
    for (idx, j) in enumerate(col_indices)
        for i in 1:m
            C[i, idx] = element_func(i, j)
        end
    end

    R = zeros(Float64, r, n)
    for (idx, i) in enumerate(row_indices)
        for j in 1:n
            R[idx, j] = element_func(i, j)
        end
    end

    W = zeros(Float64, r, c)
    for (i_idx, row_i) in enumerate(row_indices)
        for (j_idx, col_j) in enumerate(col_indices)
            W[i_idx, j_idx] = element_func(row_i, col_j)
        end
    end
    
    U = pinv(W)

    return C, U, R
end

function lazy_weighted_CUR_decomp(element_func::Function, weights::AbstractVector{Float64}, m::Int, n::Int, c::Int, r::Int)
    col_indices = sample(1:n, Weights(weights), c, replace=false)
    row_indices = sample(1:m, Weights(weights), r, replace=false)
    
    sort!(col_indices)
    sort!(row_indices)

    C = zeros(Float64, m, c)
    for (idx, j) in enumerate(col_indices)
        for i in 1:m
            C[i, idx] = element_func(i, j)
        end
    end

    R = zeros(Float64, r, n)
    for (idx, i) in enumerate(row_indices)
        for j in 1:n
            R[idx, j] = element_func(i, j)
        end
    end

    W = zeros(Float64, r, c)
    for (i_idx, row_i) in enumerate(row_indices)
        for (j_idx, col_j) in enumerate(col_indices)
            W[i_idx, j_idx] = element_func(row_i, col_j)
        end
    end
    
    U = pinv(W)

    return C, U, R
end
