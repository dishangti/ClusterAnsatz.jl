using ClusterAnsatz
using LinearAlgebra

# One electron occupies the first of two spin orbitals in the reference state.
reference = reference_state(1, 1)
h = [-1.0 0.2; 0.2 0.5]
H = gen_Hamiltonian(h, zeros(2, 2, 2, 2))

# In the one-electron sector, the lowest eigenvalue of h is the exact ground energy.
state = im_evo(1.0, H, reference; normalization=true)
initial_energy = energy_Rayleigh(H, reference)
final_energy = energy_Rayleigh(H, state)
ground_energy = eigmin(h)

@assert norm(state) ≈ 1
@assert ground_energy <= final_energy < initial_energy
println("Energy before evolution = ", initial_energy)
println("Energy after evolution  = ", final_energy)
println("Exact ground energy     = ", ground_energy)
