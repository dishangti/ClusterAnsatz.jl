"""
    CoupledCluster

    Utilities to build and analyze coupled–cluster–like states over a fermionic
    Fock space using creation/annihilation operators from `Fermionic.jl`. The
    module supports:

    - Constructing Slater-reference and excitation operators
    - Sampling random (normalized) CI-like amplitude tensors
    - Mapping between CI amplitudes (C) and exponential CC amplitudes (T)
    at SD / SDT / SDTQ levels
    - Building target states `|ψ⟩` from amplitudes and exp(T)|ref⟩ states
    - Extracting amplitudes from a given state
    - Fitting CC parameters by minimizing analytic loss functions

    # Globals (set by `init`)
    - `N_occ::Ref{Int}`   Number of occupied orbitals in the reference
    - `N_vir::Ref{Int}`   Number of virtual orbitals
    - `N::Ref{Int}`       Total number of spin-orbitals `N_occ + N_vir`
    - `dim::Ref{Int}`     Hilbert-space dimension `2^N`
    - `opr::Ref{Op}`      Fermionic operator factory from `Fermionic`
    - `id::Ref{SparseMatrixCSC{ComplexF64,Int}}` Identity on Fock space
    - `vac::Ref{SparseVector{ComplexF64}}`        Vacuum state |0⟩
    - `ref::Ref{SparseVector{ComplexF64}}`        Slater reference |ref⟩ = ∏_{i=1}^{N_occ} a_i† |0⟩

    # Constants
    - `MAX_ITER = 100_000`  Default optimizer iteration cap

    > Call `init(occ, vir)` once before other routines to populate globals.
"""
module CoupledCluster
    include("fit.jl")
    include("utils.jl")
    include("trans.jl")
    include("sketch.jl")
    include("spin.jl")
    include("hamiltonian.jl")
    include("tensor.jl")
    include("energy.jl")
    include("mp2.jl")
    include("laplace.jl")

    using SparseArrays
    using LinearAlgebra
    using Fermionic

    const N_occ = Ref{Int}()    # Occupied orbitals (contains spin-up and spin-down)
    const N_vir = Ref{Int}()    # Virtual orbitals
    const N = Ref{Int}()        # Total number of spin-orbitals
    const N_space = Ref{Int}()  # Number of spatial orbitals
    const spinR = Ref{Bool}()   # Spin-restricted flag
    const dim = Ref{Int}()      # Hilbert-space dimension
    const opr = Ref{Op}()       # Fermionic operator factory
    const id = Ref{SparseMatrixCSC{ComplexF64, Int}}()  # Identity on Fock space
    const vac = Ref{SparseVector{ComplexF64}}()         # Vacuum state |0⟩
    const ref = Ref{Vector{ComplexF64}}()         # Slater reference |ref⟩ = ∏_{i=1}^{N_occ} a_i† |0⟩

    @inline function init!(occ::Int, vir::Int; spin_restricted::Bool = false)::Tuple{Int, Int, Int, Int, Bool, Int, Op, SparseVector{ComplexF64}, Vector{ComplexF64}}
        Memoization.empty_all_caches!()

        spinR[] = spin_restricted
        N_occ[] = spin_restricted ? (occ << 1) : occ
        N_vir[] = spin_restricted ? (vir << 1) : vir
        N[] = N_occ[] + N_vir[]
        dim[] = 1 << N[]
        opr[] = Op(N[])
        vac[] = vacuum(opr[])
        N_space[] = spin_restricted ? (N[] >> 1) : N[]

        ref[] = Vector(if spin_restricted
            refα = foldr(*, (ad(opr[], i) for i in 1:(N_occ[] >> 1)); init = vac[])
            foldr(*, (ad(opr[], i+N_space[]) for i in 1:(N_occ[] >> 1)); init = refα)
        else
            foldr(*, (ad(opr[], i) for i in 1:N_occ[]); init = vac[])
        end)
        return (N_occ[], N_vir[], N_space[], N[], spinR[], dim[], opr[], vac[], ref[])
    end

    @inline function init_nmo!(occ::Int, vir::Int)
        # Initialize only the orbital counts without setting up the full Fock space for larger systems
        N_occ[] = occ
        N_vir[] = vir
        N[] = N_occ[] + N_vir[]
        dim[] = 1 << N[]
        return N_occ[], N_vir[], N[], dim[]
    end
end