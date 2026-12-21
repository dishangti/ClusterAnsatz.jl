using ClusterAnsatz

# Tensor contractions need only the orbital counts, so we can skip the Fock basis.
ClusterAnsatz.init_nmo!(2, 3)

# Each column pairs an occupied factor A[:, r] with a virtual factor B[:, r].
A = [1.0 0.0; 0.0 1.0]
B = [1.0 0.0; 0.0 1.0; 1.0 0.5]
D = [0.5 0.1; 0.1 0.2]

# The core D couples the two pairs (i, a) and (j, b) before antisymmetrization.
t2 = t2_contract_A_B_D(A, B, D)
@assert size(t2) == (2, 2, 3, 3)
@assert t2[1, 2, 1, 2] ≈ 0.1
println("Tensor dimensions (i, j, a, b) = ", size(t2))
println("t2[1, 2, 1, 2] = ", t2[1, 2, 1, 2])
