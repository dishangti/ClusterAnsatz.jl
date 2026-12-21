using HDF5

export gen_Hamiltonian

# function gen_Hamiltonian(h_mo::Matrix{T}, g_mo::Array{U, 4}) where {T <: Number, U <: Number}
#     nmo = size(h_mo, 1)
#     H1 = spzeros(ComplexF64, dim[], dim[])
#     for p in 1:nmo, q in 1:nmo
#         H1 += h_mo[p, q] * excite(q, p)
#     end

#     H2 = spzeros(ComplexF64, dim[], dim[])
#     for p in 1:nmo, q in 1:nmo, r in 1:nmo, s in 1:nmo
#         H2 += g_mo[p, q, r, s] * excite((s, p), (r, q))
#     end
#     H2 .*= 0.5
#     return H1 + H2
# end
function gen_Hamiltonian(h_mo::Matrix{T}, g_mo::Array{U, 4}; tol = 1e-12) where {T <: Number, U <: Number}
    nmo = size(h_mo, 1)
    Is = Int[]
    Js = Int[]
    Vals = ComplexF64[]

    for p in 1:nmo, q in 1:nmo
        val = h_mo[q, p]
        if abs(val) > tol
            E_pq = excite(q, p)
            _append_sparse_elements!(Is, Js, Vals, E_pq, val)
        end
    end

    for p in 1:nmo, q in 1:nmo, r in 1:nmo, s in 1:nmo
        val = 0.5 * g_mo[s, r, q, p]
        if abs(val) > tol
            E_pqrs = excite((s, p), (r, q))
            _append_sparse_elements!(Is, Js, Vals, E_pqrs, val)
        end
    end

    return sparse(Is, Js, Vals, dim[], dim[])
end

function _append_sparse_elements!(I_list, J_list, V_list, Mat::SparseMatrixCSC, factor)
    rows = rowvals(Mat)
    vals = nonzeros(Mat)
    m, n = size(Mat)
    
    for j in 1:n
        for k in nzrange(Mat, j)
            row = rows[k]
            val = vals[k]
            
            push!(I_list, row)
            push!(J_list, j)
            push!(V_list, val * factor)
        end
    end
end