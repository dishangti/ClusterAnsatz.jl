using ClusterAnsatz
using Enzyme
using LinearAlgebra
using Optimization
using OptimizationOptimJL
using Random
using Test

include("api.jl")

# Julia 1.11's Pkg.test forces bounds checks. With these long SDTQ
# expressions, Enzyme's optional LLVM Attributor pass can take many minutes.
# Keep the checks and run just the two solver tests without that pass.
function test_bfgs(problem)
    if VERSION < v"1.12" && Base.JLOptions().check_bounds == 1 &&
       isdefined(Enzyme.Compiler, :RunAttributor)
        flag = Enzyme.Compiler.RunAttributor
        previous = flag[]
        try
            flag[] = false
            return solve(problem, BFGS(); maxiters=2)
        finally
            flag[] = previous
        end
    end
    return solve(problem, BFGS(); maxiters=2)
end

@testset "Normed SD/SDTQ loss consistency" begin
    n_occ = 4
    n_vir = 4
    ClusterAnsatz.init!(n_occ, n_vir)

    rng = MersenneTwister(20260815)
    amplitudes = (
        randn(rng, n_occ, n_vir),
        randn(rng, n_occ, n_occ, n_vir, n_vir),
        randn(rng, n_occ, n_occ, n_occ, n_vir, n_vir, n_vir),
        randn(
            rng,
            n_occ,
            n_occ,
            n_occ,
            n_occ,
            n_vir,
            n_vir,
            n_vir,
            n_vir,
        ),
    )
    norms = ntuple(rank -> norm(amplitudes[rank]), 4)
    weights = (0.7, 1.1, 1.3, 0.9)
    floor_eps = 1e-3

    rank = 3
    t_s = randn(rng, n_occ, n_vir)
    A = randn(rng, n_occ, rank)
    B = randn(rng, n_vir, rank)
    D = randn(rng, rank, rank)
    t_d = ClusterAnsatz.t2_sqrt_g_contract_A_B_D(A, B, D)

    packed_t = copy(vec(t_s))
    for i in 1:n_occ, j in (i + 1):n_occ,
        a in 1:n_vir, b in (a + 1):n_vir
        push!(packed_t, t_d[i, j, a, b])
    end
    packed_lowrank = vcat(vec(t_s), vec(A), vec(B), vec(D))
    full_sample =
        ClusterAnsatz.gen_SDTQ_sampled_indices((1.0, 1.0, 1.0, 1.0))

    direct_loss = ClusterAnsatz.CC_loss_SD_SDTQ_normed(
        packed_t,
        amplitudes,
        norms;
        weights,
        floor_eps,
    )
    sampled_loss = ClusterAnsatz.CC_loss_SD_SDTQ_term_sampled_normed(
        packed_t,
        amplitudes,
        norms,
        full_sample;
        scaling=true,
        weights,
        floor_eps,
    )
    lowrank_loss = ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_normed(
        packed_lowrank,
        rank,
        amplitudes,
        norms;
        weights,
        floor_eps,
    )
    sampled_lowrank_loss =
        ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
            packed_lowrank,
            rank,
            amplitudes,
            norms,
            full_sample;
            scaling=true,
            weights,
            floor_eps,
        )

    @test isapprox(sampled_loss, direct_loss; rtol=1e-12, atol=1e-12)
    @test isapprox(lowrank_loss, direct_loss; rtol=1e-12, atol=1e-12)
    @test isapprox(
        sampled_lowrank_loss,
        lowrank_loss;
        rtol=1e-12,
        atol=1e-12,
    )

    partial_indices = ntuple(4) do excitation_rank
        rank_indices = full_sample[1][excitation_rank]
        rank_indices[1:max(1, cld(length(rank_indices), 3))]
    end
    partial_sample = (partial_indices, full_sample[2])
    partial_loss =
        ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
            packed_lowrank,
            rank,
            amplitudes,
            norms,
            partial_sample;
            scaling=true,
            weights,
            floor_eps,
        )
    @test isfinite(partial_loss)

    loss_function = (parameters, data) ->
        ClusterAnsatz.CC_loss_sqrt_ABD_SD_SDTQ_term_sampled_normed(
            parameters,
            data.rank,
            data.amplitudes,
            data.norms,
            data.sample;
            scaling=true,
            weights=data.weights,
            floor_eps=data.floor_eps,
        )
    optimization_function = OptimizationFunction(loss_function, AutoEnzyme())
    problem = OptimizationProblem(
        optimization_function,
        packed_lowrank,
        (;
            rank,
            amplitudes,
            norms,
            sample=partial_sample,
            weights,
            floor_eps,
        ),
    )
    solution = test_bfgs(problem)
    @test all(isfinite, solution.u)

    direct_loss_function = (parameters, data) ->
        ClusterAnsatz.CC_loss_SD_SDTQ_term_sampled_normed(
            parameters,
            data.amplitudes,
            data.norms,
            data.sample;
            scaling=true,
            weights=data.weights,
            floor_eps=data.floor_eps,
        )
    direct_optimization_function = OptimizationFunction(
        direct_loss_function,
        AutoEnzyme(),
    )
    direct_problem = OptimizationProblem(
        direct_optimization_function,
        packed_t,
        (;
            amplitudes,
            norms,
            sample=partial_sample,
            weights,
            floor_eps,
        ),
    )
    direct_solution = test_bfgs(direct_problem)
    @test all(isfinite, direct_solution.u)

    zero_amplitudes = ntuple(rank -> zero(amplitudes[rank]), 4)
    zero_norms = (0.0, 0.0, 0.0, 0.0)
    @test isfinite(
        ClusterAnsatz.CC_loss_SD_SDTQ_normed(
            packed_t,
            zero_amplitudes,
            zero_norms;
            floor_eps,
        ),
    )
end
