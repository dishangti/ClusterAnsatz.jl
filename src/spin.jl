export excite_spinR

function excite_spinR(i::Int, a::Int)::SparseMatrixCSC{ComplexF64, Int}
    return excite(i, a) + excite(i + N_space[], a + N_space[])
end

function excite_spinR(occ::NTuple{2, Int}, vir::NTuple{2, Int})::SparseMatrixCSC{ComplexF64, Int}
    i, j = occ
    a, b = vir

    dt2_mat = excite((i, j + N_space[]), (a, b + N_space[])) #αβ
    dt2_mat += excite((i + N_space[], j), (a + N_space[], b)) #βα

    dt2_mat += excite((i, j), (a, b)) #αα
    dt2_mat += excite((i + N_space[], j + N_space[]), (a + N_space[], b + N_space[])) #ββ
        return dt2_mat
end

function excite_spinR(occ::NTuple{3, Int}, vir::NTuple{3, Int})::SparseMatrixCSC{ComplexF64, Int}
    i, j, k = occ
    a, b, c = vir

    dt3 = excite((i, j, k + N_space[]), (a, b, c + N_space[])) # ααβ
    dt3 += excite((i, j + N_space[], k), (a, b + N_space[], c)) # αβα
    dt3 += excite((i + N_space[], j, k), (a + N_space[], b, c)) # βαα

    dt3 += excite((i + N_space[], j + N_space[], k), (a + N_space[], b + N_space[], c)) # ββα
    dt3 += excite((i + N_space[], j, k + N_space[]), (a + N_space[], b, c + N_space[])) # βαβ
    dt3 += excite((i, j + N_space[], k + N_space[]), (a, b + N_space[], c + N_space[])) # αββ

    dt3 += excite((i, j, k), (a, b, c)) # ααα
    dt3 += excite((i + N_space[], j + N_space[], k + N_space[]), (a + N_space[], b + N_space[], c + N_space[])) # βββ
    return dt3
end