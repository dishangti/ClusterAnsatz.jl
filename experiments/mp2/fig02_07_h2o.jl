# Run from the repository root with julia --project=. -t 6
# experiments/mp2/fig02_07_h2o.jl [HDF5 file] [CSV directory].
using LinearAlgebra, Random, ClusterAnsatz, TensorFactors

if Sys.isapple() && Base.find_package("AppleAccelerate") !== nothing
    using AppleAccelerate
end

const SEED = 20261219
const ALS_OPTIONS = (max_iter=20_000, dloss_rtol=1e-6, loss_rtol=1e-8)

# TensorFactors.cp_als for three modes, using two BLAS products per sweep.
# The A and B updates share X*C since C is updated last. Keep the original
# order, random initialization, column normalization and stopping test.
function fit_rank(X, rank; max_iter, dloss_rtol, loss_rtol)
    no, nv, nk = size(X)
    M = reshape(X, no * nv, nk)
    A, B, C = randn(no, rank), randn(nv, rank), randn(nk, rank)
    GA = Matrix{Float64}(undef, rank, rank)
    GB, GC = B' * B, C' * C
    V, D = similar(GA), similar(GA)
    rhs, scaled = similar(C), similar(C)
    weights = ones(rank)
    Z = Array{Float64}(undef, no, nv, rank)
    flat = reshape(Z, no * nv, rank)
    nrm = norm(X)
    last = Inf
    for iter in 1:max_iter
        mul!(flat, M, C)
        fill!(A, 0)
        @inbounds for r in 1:rank, a in 1:nv
            @simd for i in 1:no
                A[i,r] += Z[i,a,r] * B[a,r]
            end
        end
        @. V = GB * GC
        rdiv!(A, cholesky!(Symmetric(V)))
        TensorFactors.colnormalize!(A)
        mul!(GA, A', A)

        @inbounds for r in 1:rank, a in 1:nv
            val = 0.0
            @simd for i in 1:no
                val += Z[i,a,r] * A[i,r]
            end
            B[a,r] = val
        end
        @. V = GA * GC
        rdiv!(B, cholesky!(Symmetric(V)))
        TensorFactors.colnormalize!(B)
        mul!(GB, B', B)

        @inbounds for r in 1:rank, a in 1:nv
            @simd for i in 1:no
                Z[i,a,r] = A[i,r] * B[a,r]
            end
        end
        mul!(rhs, M', flat)
        @. V = GA * GB
        copyto!(C, rhs)
        rdiv!(C, cholesky!(Symmetric(V)))
        TensorFactors.colnormalize!(C, weights)
        mul!(GC, C', C)
        @. scaled = C * weights'
        mul!(D, scaled', scaled)
        loss = sqrt(TensorFactors.cp_loss(GA, GB, D, scaled, rhs, nrm^2)) / nrm
        if iter > 1 && (abs(last - loss) < dloss_rtol || loss < loss_rtol)
            @info "CP fit converged" rank iter loss
            return A, B, D
        end
        last = loss
    end
    error("CP fit did not converge at rank $rank (loss $last)")
end

function load_system(path)
    name, no, h, g, eps, enuc, t, df = read_DF(path)
    nv = length(eps) - no
    ClusterAnsatz.init_nmo!(no, nv)
    err = norm(t - ClusterAnsatz.build_MP2_t2(g, eps)) / norm(t)
    err < 1e-10 || error("Expected full-integral MP2 reference in $path (error $err)")
    L = t2_DF_Laplace_decomp(df, eps)
    E = energy_MP2(h, g, t) + enuc
    @info "MP2 reference" name no nv E err
    return (; name, no, nv, h, g, enuc, t, L, E)
end

function metrics(sys, t)
    E = energy_MP2(sys.h, sys.g, t) + sys.enuc
    return norm(sys.t - t) / norm(sys.t), E, abs(E - sys.E) / abs(sys.E)
end

function core_sweep(sys, factors, outdir)
    A, B, D = factors
    U, s, V = svd(D)
    R = length(s)
    AB = reshape(t2_sqrt_g_contract_A_B(A, B), :, R)
    P, Q = AB * U, AB * V
    Dk, W = zeros(R, R), zeros(R, R)
    no, nv = sys.no, sys.nv
    w = reshape(W, no, nv, no, nv)
    t = similar(sys.t)
    path = joinpath(outdir, "fig02_svd_$(sys.name).csv")
    open(path, "w") do io
        println(io, "Rank,t2_err,D_err,Energy,Energy_err")
        for k in eachindex(s)
            # Update D_k and AB * D_k * AB' by one singular component.
            @views BLAS.ger!(s[k], U[:,k], V[:,k], Dk)
            @views BLAS.ger!(s[k], P[:,k], Q[:,k], W)
            @inbounds for b in 1:nv, a in 1:nv, j in 1:no, i in 1:no
                t[i,j,a,b] = w[i,b,j,a] - w[i,a,j,b]
            end
            if k in (1, R ÷ 2, R)
                direct = t2_sqrt_g_contract_A_B_D(A, B, Dk)
                @assert isapprox(t, direct; rtol=1e-8)
            end
            err, E, eerr = metrics(sys, t)
            println(io, join((k, err, norm(D - Dk) / norm(D), E, eerr), ','))
        end
    end
end

function cp_sweep(sys, getfactors, outdir)
    R = sys.no * sys.nv
    ranks = unique([10:10:R; R])
    rows = Vector{String}(undef, length(ranks))
    Threads.@threads :greedy for idx in eachindex(ranks)
        if isdefined(@__MODULE__, :AppleAccelerate)
            AppleAccelerate.set_num_threads(1)
        end
        k = ranks[idx]
        t = t2_sqrt_g_contract_A_B_D(getfactors(k)...)
        rows[idx] = join((k, metrics(sys, t)...), ',')
    end
    path = joinpath(outdir, "fig07_cpd_$(sys.name).csv")
    open(path, "w") do io
        println(io, "Rank,t2_err,Energy,Energy_err")
        foreach(row -> println(io, row), rows)
    end
end

function main()
    path = get(ARGS, 1, joinpath(get(ENV, "MP2_H5_DIR", joinpath(@__DIR__, "..", "..", "build", "inputs")), "H2O_ccpvtz_DF.h5"))
    outdir = mkpath(get(ARGS, 2, joinpath(@__DIR__, "..", "..", "build", "mp2")))
    sys = load_system(path)
    R = sys.no * sys.nv
    Random.seed!(SEED + R)
    full = t2_sqrt_CPD_decomp(sys.L, R; ALS_OPTIONS...)
    core_sweep(sys, full, outdir)
    X = reshape(sys.L, sys.no, sys.nv, :)
    function getfactors(k)
        k == R && return full
        Random.seed!(SEED + k)
        return fit_rank(X, k; ALS_OPTIONS...)
    end
    cp_sweep(sys, getfactors, outdir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
