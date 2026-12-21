@testset "ClusterAnsatz interface" begin
    @test all(name -> isdefined(ClusterAnsatz, name), names(ClusterAnsatz))
    @test_throws ArgumentError cluster_amplitudes(zeros(2, 2), zeros(2, 2, 2, 2))
    @test_throws ArgumentError reference_state(0, 2)
    @test_throws ArgumentError reference_state(3, -1)
    @test_throws ArgumentError reference_state(32, 32)

    reference = reference_state(2, 3)
    @test length(reference) == 32
    @test norm(reference) ≈ 1
    @test reference !== ClusterAnsatz.ref[]
    c1 = [0.1 0.0 0.0; 0.0 0.2 0.0]
    c2 = zeros(2, 2, 3, 3)
    c2[1, 2, 1, 2] = 0.05
    t1, t2 = cluster_amplitudes(c1, c2)
    @test t1 == c1
    @test t2[1, 2, 1, 2] ≈ 0.03
    psi = build_expT_state(reference, t1, t2)
    @test psi ≈ build_target_state(c1, c2)
    c0, singles, doubles = CI_extract_amps(psi, 2)
    @test c0 ≈ 1
    @test singles ≈ c1
    @test doubles ≈ c2
    @test_throws DimensionMismatch cluster_amplitudes(c1, zeros(3, 3, 2, 2))
    @test_throws DimensionMismatch cluster_amplitudes(c1, c2, zeros(2, 2, 2, 3, 3, 2))

    ClusterAnsatz.init_nmo!(4, 4)
    @test_throws DimensionMismatch cluster_amplitudes(c1, c2)
    ci = ntuple(r -> zeros(ComplexF64, ntuple(_ -> 4, 2r)), 4)
    ci[3][1, 2, 3, 1, 2, 3] = 0.1im
    ci[4][1, 2, 3, 4, 1, 2, 3, 4] = 0.2
    @test cluster_amplitudes(ci[1:3]...) == ci[1:3]
    @test cluster_amplitudes(ci...) == ci
    @test_throws ArgumentError cluster_amplitudes(ci..., ci[4])
end
