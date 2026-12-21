export energy_Rayleigh, energy_bivar, energy_CC, energy_CCSD,
    energy_HF, energy_MP2

@inline function energy_Rayleigh(H::AbstractMatrix, state::AbstractVector)
    return real(dot(state, H*state) / dot(state, state))
end

@inline function energy_CC(T::AbstractMatrix{V}, H::AbstractMatrix{U}) where {U<:Number, V<:Number}
    res_type = promote_type(U, V)
    loc_ref = res_type.(ref[])

    R_state = build_expT_state(T, loc_ref)
    L_state = build_expT_state(-transpose(T), loc_ref)
    return real(dot(L_state, H * R_state) / dot(L_state, R_state))
end
@inline function energy_CC(H::AbstractMatrix{U}, T_amps::AbstractArray{V}...) where {U<:Number, V<:Number}
    res_type = promote_type(U, V)
    loc_ref = res_type.(ref[])

    T = build_T(T_amps...)
    R_state = build_expT_state(T, loc_ref)
    L_state = build_expT_state(-transpose(T), loc_ref)
    return real(dot(L_state, H * R_state) / dot(L_state, R_state))
end

function energy_HF(h_mo::AbstractMatrix{T}, g_mo::AbstractArray{U, 4}) where {T<:Number, U<:Number}
    # HF Energy
    E_type = promote_type(T, U)
    E_ref = zero(E_type)
    for i in 1:N_occ[]
        E_ref += h_mo[i, i]
        for j in 1:N_occ[]
            # Chemist notation: <ij||ij> = <ij|ij> - <ij|ji> = (ii|jj) - (ij|ji)
            # <ij||ij> = (ii|jj) - (ij|ji)
            E_ref += 0.5 * (g_mo[i, i, j, j] - g_mo[i, j, j, i])
        end
    end
    return real(E_ref)
end

function energy_CCSD(h_mo::AbstractMatrix{T}, g_mo::AbstractArray{U, 4}, t1::AbstractArray{V}, t2::AbstractArray{V}) where {T<:Number, U<:Number, V<:Number}
    E_type = promote_type(T, U, V)
    
    # HF Energy
    E_ref = energy_HF(h_mo, g_mo)

    # Correlation Energy
    E_corr = zero(E_type)

    # Single excitation: sum_{ia} f_ia * t1_ia
    for i in 1:N_occ[], a in 1:N_vir[]
        a_idx = N_occ[] + a
        
        f_ia = E_type(h_mo[i, a_idx])
        for j in 1:N_occ[]
            # <ij||aj> = <ij|aj> - <ij|ja> = (ia|jj) - (ij|ja)
            f_ia += g_mo[i, a_idx, j, j] - g_mo[i, j, j, a_idx]
        end
        E_corr += f_ia * t1[i, a]
    end

    # Double excitation: 1/4 * sum_{ijab} <ij||ab> * tau_ijab
    for i in 1:N_occ[], j in 1:N_occ[], a in 1:N_vir[], b in 1:N_vir[]
        a_idx = N_occ[] + a
        b_idx = N_occ[] + b
                    
        # Antisymmetrize two-body integral: <ij||ab> = <ij|ab> - <ij|ba> = (ia|jb) - (ib|ja)
        int_ab = g_mo[i, a_idx, j, b_idx] - g_mo[i, b_idx, j, a_idx]

        
        # Effective double excitation amplitudes
        tau = t2[i, j, a, b] + t1[i, a] * t1[j, b] - t1[i, b] * t1[j, a]
        
        E_corr += 0.25 * int_ab * tau
    end

    return E_ref + real(E_corr)
end

function energy_MP2(h_mo::AbstractMatrix{T}, g_mo::AbstractArray{U, 4}, t2::AbstractArray{V}) where {T<:Number, U<:Number, V<:Number}
    E_type = promote_type(T, U, V)
    E_corr = zero(E_type)

    E_ref = energy_HF(h_mo, g_mo)

    # MP2 Correlation Energy: 1/4 * sum_{ijab} <ij||ab> * t2_ijab
    for i in 1:N_occ[], j in 1:N_occ[], a in 1:N_vir[], b in 1:N_vir[]
        a_idx = N_occ[] + a
        b_idx = N_occ[] + b
            
        # Antisymmetrize two-body integral: <ij||ab> = <ij|ab> - <ij|ba> = (ia|jb) - (ib|ja)
        int_ab = g_mo[i, a_idx, j, b_idx] - g_mo[i, b_idx, j, a_idx]
        
        # Accumulate double excitation contribution
        E_corr += 0.25 * int_ab * t2[i, j, a, b]
    end

    return E_ref + real(E_corr)
end

@inline function energy_bivar(T::AbstractMatrix{V}, H::AbstractMatrix{U}) where {U<:Number, V<:Number}
    res_type = promote_type(U, V)
    loc_ref = res_type.(ref[])

    left  = (I + T) * loc_ref
    right = H * build_expT_state(T, loc_ref)
    right = build_expT_state(-T, right)

    return real(dot(left, right))
end
@inline function energy_bivar(H::AbstractMatrix{U}, T_amps::AbstractArray{V}...) where {U<:Number, V<:Number}
    res_type = promote_type(U, V)
    loc_ref = res_type.(ref[])

    T = build_T(T_amps...)
    left  = (I + T) * loc_ref
    right = H * build_expT_state(T, loc_ref)
    right = build_expT_state(-T, right)

    return real(dot(left, right))
end