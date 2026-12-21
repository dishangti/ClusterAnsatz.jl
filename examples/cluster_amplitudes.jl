using ClusterAnsatz

# Two electrons, two occupied spin orbitals and two virtual spin orbitals.
reference = reference_state(2, 2)
c1 = [0.1 0.0; 0.0 0.2]
c2 = zeros(2, 2, 2, 2)
c2[1, 2, 1, 2] = 0.05

# The disconnected product of singles contributes 0.02 to the double.
t1, t2 = cluster_amplitudes(c1, c2)
@assert t2[1, 2, 1, 2] ≈ 0.03

# For two electrons, singles and doubles span all possible excitations.
psi = build_expT_state(reference, t1, t2)
@assert psi ≈ build_target_state(c1, c2)
c0, singles, doubles = CI_extract_amps(psi, 2)
@assert c0 ≈ 1 && singles ≈ c1 && doubles ≈ c2
println("Connected double = ", t2[1, 2, 1, 2])
