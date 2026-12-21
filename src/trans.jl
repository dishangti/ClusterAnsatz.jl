using JLD2

export CI_reverse_occ_vir, reverse_opr, load_FCIJulia,
    read_GHF, read_MP2, read_CCSD, read_DF

"""
    reverse_CI_occ_vir(c0, amps::Tuple{Vararg{AbstractArray}})::Tuple

    Reorder CI excitation amplitude tensors from (occ..., vir...) to (vir..., occ...).

    Arguments:
    - `c0`    :: scalar coefficient for the reference determinant (rank 0).
    - `amps`  :: tuple of excitation tensors, one for each rank ≥ 1.
                For rank-r amplitudes, the tensor is 2r-dimensional:
                the first r axes correspond to occupied orbitals (occ),
                the last  r axes correspond to virtual orbitals (vir).

    Returns:
    - A tuple `(c0, rev1, rev2, ...)`, where
    * `c0` is unchanged,
    * each rank-r tensor is permuted to the new ordering (vir..., occ...).

    Examples:
    - singles: (i, a) → (a, i)
    - doubles: (i, j, a, b) → (a, b, i, j)
    - triples: (i, j, k, a, b, c) → (a, b, c, i, j, k)
"""
function CI_reverse_occ_vir(c0::ComplexF64,
                            amps::Tuple{Vararg{AbstractArray}})::Tuple
    n = length(amps)
    rev = Vector{AbstractArray}(undef, n)

    for k in 1:n
        A = amps[k]
        d = ndims(A)
        @assert iseven(d)
        r = d ÷ 2

        # Desired permutation: move virtual axes before occupied axes
        # New order = (r+1, r+2, ..., 2r, 1, 2, ..., r)
        perm = ntuple(i -> (i <= r ? i + r : i - r), 2r)

        rev[k] = permutedims(A, perm)
    end

    return (c0, rev...)
end

"""
    reverse_opr(opr::AbstractMatrix{T}) where {T}

    Apply a full reversal of the computational basis ordering to a square operator matrix.
    This corresponds to the transformation O₂ = P * O₁ * P’, where P is the permutation matrix that reverses the basis order (index k → d+1−k, with d the dimension).

    Arguments:
        •	opr::AbstractMatrix{T}: A square operator matrix.

    Returns:
        •	A new matrix of the same type with rows and columns reordered according to the reversed basis.

    Notes:
        •	Preserves Hermitian or unitary structure if present.
        •	This is equivalent to reordering the basis from |000…0⟩ last to |000…0⟩ first (or vice versa).
        •	The function throws an error if the input is not square.

    Example:
    H1 = [1 2 3; 2 5 6; 3 6 9]
    H2 = reverse_opr(H1)
    H2 == [9 6 3; 6 5 2; 3 2 1]
"""
function reverse_opr(opr::AbstractMatrix{T}) where T
    perm = [dim[] - i + 1 for i in 1:dim[]]   # 1-based permutation vector
    # P = sparse(collect(1:dim), perm, ones(Int8, dim), dim, dim)  # permutation matrix
    return opr[perm, perm] # Equi to P * H1 * P'
end

function load_FCIJulia(path)
    phydata = JLD2.load(path)
    FCI_H = ComplexF64.(reverse_opr(phydata["FCI_Hamiltonian"]))
    FCI_states = collect(eachcol(ComplexF64.(reverse(phydata["FCI_states"]))))
    FCI_energies = phydata["FCI_energies"]
    FCI_ref = ComplexF64.(reverse(phydata["FCI_reference"]))
    return (FCI_H, FCI_states, FCI_energies, FCI_ref)
end

function read_GHF(file_path::String)
    h5file = h5open(file_path, "r")
    name = read(h5file["name"])
    ne = read(h5file["ne"])
    h_mo = read(h5file["h_mo"])
    h_mo = Array(PermutedDimsArray(h_mo, (2, 1)))  # Inverse order
    g_mo = read(h5file["g_mo"])
    g_mo = Array(PermutedDimsArray(g_mo, (4, 3, 2, 1)))  # Inverse order

    mo_energy = nothing
    try
        mo_energy = read(h5file["mo_energy"])
    catch
        mo_energy = nothing
    end
    e_nuc = read(h5file["e_nuc"])
    close(h5file)

    if mo_energy === nothing
        return name, ne, h_mo, g_mo, e_nuc
    else
        return name, ne, h_mo, g_mo, mo_energy, e_nuc
    end
    
end

function read_MP2(file_path::String)
    h5file = h5open(file_path, "r")
    name = read(h5file["name"])
    ne = read(h5file["ne"])
    h_mo = read(h5file["h_mo"])
    h_mo = Array(PermutedDimsArray(h_mo, (2, 1)))  # Inverse order
    g_mo = read(h5file["g_mo"])
    g_mo = Array(PermutedDimsArray(g_mo, (4, 3, 2, 1)))  # Inverse order
    e_nuc = read(h5file["e_nuc"])
    t2 = read(h5file["t2"])
    t2 = Array(PermutedDimsArray(t2, (4, 3, 2, 1)))  # Inverse order
    mo_energy = read(h5file["mo_energy"])
    close(h5file)

    return name, ne, h_mo, g_mo, mo_energy, e_nuc, t2
end

function read_CCSD(file_path::String)
    h5file = h5open(file_path, "r")
    name = read(h5file["name"])
    ne = read(h5file["ne"])
    nmo = read(h5file["nmo"])
    e_nuc = read(h5file["e_nuc"])
    t1 = read(h5file["t1"])
    t1 = Array(PermutedDimsArray(t1, (2, 1)))  # Inverse order
    t2 = read(h5file["t2"])
    t2 = Array(PermutedDimsArray(t2, (4, 3, 2, 1)))  # Inverse order
    close(h5file)

    return name, ne, nmo, e_nuc, t1, t2
end

function read_DF(file_path::String)
    h5file = h5open(file_path, "r")
    name = read(h5file["name"])
    ne = read(h5file["ne"])
    h_mo = read(h5file["h_mo"])
    h_mo = Array(PermutedDimsArray(h_mo, (2, 1)))  # Inverse order
    g_mo = read(h5file["g_mo"])
    g_mo = Array(PermutedDimsArray(g_mo, (4, 3, 2, 1)))  # Inverse order
    e_nuc = read(h5file["e_nuc"])
    t2 = read(h5file["t2"])
    t2 = Array(PermutedDimsArray(t2, (4, 3, 2, 1)))  # Inverse order
    mo_energy = read(h5file["mo_energy"])
    df  = read(h5file["df"])
    df = Array(PermutedDimsArray(df, (2, 1, 3)))  # Inverse order
    close(h5file)

    return name, ne, h_mo, g_mo, mo_energy, e_nuc, t2, df
end