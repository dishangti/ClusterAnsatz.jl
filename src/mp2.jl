function build_MP2_t2(g_mo::AbstractArray{T, 4}, mo_energy::AbstractVector{U}) where {T <: Number, U <: Real}
    t2 = zeros(T, N_occ[], N_occ[], N_vir[], N_vir[])

    for i in 1:N_occ[], j in 1:N_occ[], a in 1:N_vir[], b in 1:N_vir[]
        a_idx = N_occ[] + a
        b_idx = N_occ[] + b
        # Antisymmetrize two-body integral: <ij||ab> = <ij|ab> - <ij|ba> = (ia|jb) - (ib|ja)
        int_ab = g_mo[i, a_idx, j, b_idx] - g_mo[i, b_idx, j, a_idx]
        # Møller-Plesset denominator
        denom = mo_energy[i] + mo_energy[j] - mo_energy[a_idx] - mo_energy[b_idx]
        t2[i, j, a, b] = int_ab / denom
    end

    return t2
end