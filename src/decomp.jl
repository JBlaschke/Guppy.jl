# Exact Unitary Gate Decompositions (ZYZ, KAK/Cartan SU(4), Pauli Exponentials)
# Pure Julia using stdlib LinearAlgebra — powers VQE, QAOA, and MPS compilation.

const _MAGIC_Q = (1 / sqrt(2)) * ComplexF64[
    1  0  0  im
    0  im 1  0
    0  im -1 0
    1  0  0  -im
]

const _PAULI_I = ComplexF64[1 0; 0 1]
const _PAULI_X = ComplexF64[0 1; 1 0]
const _PAULI_Y = ComplexF64[0 -im; im 0]
const _PAULI_Z = ComplexF64[1 0; 0 -1]

function _rx_mat(θ::Real)
    return ComplexF64[
        cos(θ / 2)        -im * sin(θ / 2)
        -im * sin(θ / 2)  cos(θ / 2)
    ]
end

function _ry_mat(θ::Real)
    return ComplexF64[
        cos(θ / 2)  -sin(θ / 2)
        sin(θ / 2)  cos(θ / 2)
    ]
end

function _rz_mat(θ::Real)
    return ComplexF64[
        exp(-im * θ / 2)  0
        0                 exp(im * θ / 2)
    ]
end

"""
    zyz_decompose(U::AbstractMatrix; atol = 1e-10) -> NamedTuple

Decompose a 2×2 unitary matrix `U` into ZYZ Euler angles (in radians) such that:

    U ≈ exp(im * phase) * Rz(γ) * Ry(β) * Rz(δ)

In quantum circuit order (right-to-left), apply `rz(q, δ)`, then `ry(q, β)`,
then `rz(q, γ)`.
"""
function zyz_decompose(U::AbstractMatrix; atol::Real = 1e-10)
    if size(U) != (2, 2)
        throw(ArgumentError(
            "zyz_decompose expects a 2×2 matrix, got $(size(U))"
        ))
    end
    Uc = ComplexF64.(U)
    unit_err = norm(Uc' * Uc - I)
    if unit_err > 1e-6
        throw(ArgumentError(
            "Input matrix to zyz_decompose is not unitary " *
            "(‖U†U - I‖ = $unit_err)"
        ))
    end

    d = det(Uc)
    phase = angle(d) / 2
    V = exp(-im * phase) * Uc  # V ∈ SU(2), det(V) = 1

    # V = [exp(-i(γ+δ)/2) cos(β/2)   -exp(-i(γ-δ)/2) sin(β/2);
    #      exp( i(γ-δ)/2) sin(β/2)    exp( i(γ+δ)/2) cos(β/2)]
    c = abs(V[1, 1])
    s = abs(V[2, 1])
    β = 2 * atan(s, c)

    if s < atol
        # β ≈ 0: V ≈ diag(exp(-iγ/2), exp(iγ/2))
        δ = 0.0
        γ = 2 * angle(V[2, 2])
    elseif c < atol
        # β ≈ π: V ≈ [0 -exp(-iγ/2); exp(iγ/2) 0]
        δ = 0.0
        γ = 2 * angle(V[2, 1])
    else
        # General case: (γ+δ)/2 = angle(V[2,2]), (γ-δ)/2 = angle(V[2,1])
        half_sum  = angle(V[2, 2])
        half_diff = angle(V[2, 1])
        γ = half_sum + half_diff
        δ = half_sum - half_diff
    end

    # Verify sign (±I) and absorb into global phase if flipped
    recon = _rz_mat(γ) * _ry_mat(β) * _rz_mat(δ)
    overlap = tr(recon' * V) / 2
    if real(overlap) < 0
        phase += π
    end

    return (δ = δ, β = β, γ = γ, phase = phase)
end

# Simultaneously diagonalize commuting real symmetric 4×4 matrices (A, B) with
# an SO(4) matrix P.
function _simultaneous_so4_diag(
            A::Matrix{Float64}, B::Matrix{Float64};
            tol::Float64 = 1e-9
        )
    F = eigen(Symmetric(A))
    vals = F.values
    P = copy(F.vectors)

    # Group degenerate eigenvalues of A and resolve degeneracy using B
    i = 1
    n = length(vals)
    while i <= n
        j = i
        while j < n && abs(vals[j + 1] - vals[i]) < tol
            j += 1
        end
        if j > i
            sub = P[:, i:j]
            B_sub = sub' * B * sub
            Fb = eigen(Symmetric(B_sub))
            P[:, i:j] = sub * Fb.vectors
        end
        i = j + 1
    end

    if det(P) < 0
        P[:, 1] .= -P[:, 1]
    end
    return P
end

# Factor W = A ⊗ B where W ∈ Q * SO(4) * Q† into (A, B) ∈ SU(2) × SU(2)
function _factor_su2_kron(W::Matrix{ComplexF64})
    # W = [a11*B a12*B; a21*B a22*B]
    blocks = (
        W[1:2, 1:2],
        W[1:2, 3:4],
        W[3:4, 1:2],
        W[3:4, 3:4],
    )
    norms = norm.(blocks)
    best = argmax(norms)
    B_raw = blocks[best]
    dB = det(B_raw)
    B = B_raw / sqrt(dB)

    A = ComplexF64[
        tr(B' * blocks[1]) / 2  tr(B' * blocks[2]) / 2
        tr(B' * blocks[3]) / 2  tr(B' * blocks[4]) / 2
    ]
    dA = det(A)
    A = A / sqrt(dA)
    return A, B
end

"""
    kak_decompose(U::AbstractMatrix; tol = 1e-10) -> NamedTuple

Exact Cartan / KAK decomposition of an arbitrary 4×4 two-qubit unitary matrix
`U ∈ U(4)` (in computational basis `|00⟩, |01⟩, |10⟩, |11⟩`, qubit 0 MSB,
qubit 1 LSB):

    U ≈ exp(im * phase) * (A1 ⊗ A2) *
        exp(im * (tx * XX + ty * YY + tz * ZZ)) * (B1 ⊗ B2)

Returns `(A1, A2, B1, B2, tx, ty, tz, phase)` where `A1, A2, B1, B2 ∈ SU(2)`
and `tx, ty, tz ∈ ℝ`. Used by `unitary2q!` to compile arbitrary 2-qubit gates
(e.g. MPS bond tensors) into at most 3 CNOTs + single-qubit ZYZ rotations.
"""
function kak_decompose(U::AbstractMatrix; tol::Real = 1e-10)
    if size(U) != (4, 4)
        throw(ArgumentError(
            "kak_decompose expects a 4×4 matrix, got $(size(U))"
        ))
    end
    Uc = ComplexF64.(U)
    unit_err = norm(Uc' * Uc - I)
    if unit_err > 1e-6
        throw(ArgumentError(
            "Input matrix to kak_decompose is not unitary " *
            "(‖U†U - I‖ = $unit_err)"
        ))
    end

    # Project to SU(4)
    d = det(Uc)
    phase = angle(d) / 4
    V = exp(-im * phase) * Uc

    # Transform to magic Bell basis
    Q = _MAGIC_Q
    UB = Q' * V * Q
    M = transpose(UB) * UB  # complex symmetric unitary: M = M_R + i M_I

    MR = 0.5 .* (real.(M) .+ transpose(real.(M)))
    MI = 0.5 .* (imag.(M) .+ transpose(imag.(M)))
    P = _simultaneous_so4_diag(MR, MI)

    D = transpose(P) * M * P
    diag_vals = ComplexF64[D[k, k] for k in 1:4]
    # diag_vals[k] = exp(2i θ_k); pick θ_k = angle(diag_vals[k]) / 2
    θ = Float64[angle(diag_vals[k]) / 2 for k in 1:4]

    # Ensure sum(θ) ≡ 0 (mod π) so det(Λ) = ±1; force det(K1) = +1.
    # Note det(Λ) = exp(i * sum(θ)), and det(UB) = 1, det(P) = 1 =>
    # det(K1) = det(Λ)⁻¹ ∈ {±1}.
    Λ = Diagonal(ComplexF64[exp(im * θ[k]) for k in 1:4])
    K1c = UB * P * conj(Λ)
    K1 = real.(K1c)
    if det(K1) < 0
        θ[1] += π
        Λ = Diagonal(ComplexF64[exp(im * θ[k]) for k in 1:4])
        K1 = real.(UB * P * conj(Λ))
    end
    # Ensure exact orthogonality via SVD projection (cleans any ~1e-15 drift)
    sv1 = svd(K1)
    K1 = sv1.U * sv1.Vt
    if det(K1) < 0
        sv1.U[:, 4] .= -sv1.U[:, 4]
        K1 = sv1.U * sv1.Vt
    end
    K2 = transpose(P)

    # Recompute exact diagonal phases from K1ᵀ UB K2ᵀ = Λ
    Λ_exact = transpose(K1) * UB * transpose(K2)
    θ = Float64[angle(Λ_exact[k, k]) for k in 1:4]

    # Check Pauli diagonal eigenvalues in Q basis:
    # Q[:,1] = (|00⟩+|11⟩)/√2   : XX=+1, YY=-1, ZZ=+1
    # Q[:,2] = i(|01⟩+|10⟩)/√2  : XX=+1, YY=+1, ZZ=-1
    # Q[:,3] = (|01⟩-|10⟩)/√2   : XX=-1, YY=-1, ZZ=-1
    # Q[:,4] = i(|00⟩-|11⟩)/√2  : XX=-1, YY=+1, ZZ=+1
    # θ = g + tx*(+1,+1,-1,-1) + ty*(-1,+1,-1,+1) + tz*(+1,-1,-1,+1)
    # Invert that 4×4 Hadamard matrix:
    g  = 0.25 * ( θ[1] + θ[2] + θ[3] + θ[4])
    tx = 0.25 * ( θ[1] + θ[2] - θ[3] - θ[4])
    ty = 0.25 * (-θ[1] + θ[2] - θ[3] + θ[4])
    tz = 0.25 * ( θ[1] - θ[2] - θ[3] + θ[4])
    phase += g

    W1 = Q * K1 * Q'
    W2 = Q * K2 * Q'
    A1, A2 = _factor_su2_kron(W1)
    B1, B2 = _factor_su2_kron(W2)

    # Absorb any ±1 sign from factoring W1, W2 into global phase
    canon = exp(im * (
        tx * kron(_PAULI_X, _PAULI_X) +
        ty * kron(_PAULI_Y, _PAULI_Y) +
        tz * kron(_PAULI_Z, _PAULI_Z)
    ))
    recon = kron(A1, A2) * canon * kron(B1, B2)
    ov = tr(recon' * V) / 4
    phase += angle(ov)

    return (
        A1 = A1, A2 = A2, B1 = B1, B2 = B2,
        tx = tx, ty = ty, tz = tz, phase = phase
    )
end

"""
    kak_to_circuit_gates(U::AbstractMatrix; tol = 1e-10) -> Vector{Tuple}

Compile an arbitrary 4×4 two-qubit unitary matrix `U` into a sequence of native
gates (`:rx`, `:ry`, `:rz`, `:cx`) acting on local qubit indices `1` (MSB) and
`2` (LSB), using the optimal number of CNOTs (0, 1, 2, or 3; Vatan & Williams
2004).
"""
function kak_to_circuit_gates(U::AbstractMatrix; tol::Real = 1e-10)
    k = kak_decompose(U; tol)
    gates = Tuple[]

    # Helper to append ZYZ Euler rotations for a 2×2 unitary on qubit idx
    function push_1q!(idx::Int, M::Matrix{ComplexF64})
        e = zyz_decompose(M)
        abs(mod2pi(e.δ + π) - π) > tol && push!(gates, (:rz, idx, e.δ))
        abs(mod2pi(e.β + π) - π) > tol && push!(gates, (:ry, idx, e.β))
        abs(mod2pi(e.γ + π) - π) > tol && push!(gates, (:rz, idx, e.γ))
    end

    is_pi_half_mult(t) = abs(sin(2 * t)) < tol
    is_half_odd(t)     = abs(cos(2 * t)) < tol

    # 0-CNOT case: purely local (all three angles are multiples of π/2)
    if is_pi_half_mult(k.tx) && is_pi_half_mult(k.ty) && is_pi_half_mult(k.tz)
        canon = exp(im * (
            k.tx * kron(_PAULI_X, _PAULI_X) +
            k.ty * kron(_PAULI_Y, _PAULI_Y) +
            k.tz * kron(_PAULI_Z, _PAULI_Z)
        ))
        W = kron(k.A1, k.A2) * canon * kron(k.B1, k.B2)
        L1, L2 = _factor_su2_kron(W / (det(W))^(1 / 4))
        push_1q!(1, L1)
        push_1q!(2, L2)
        return gates
    end

    # 1-CNOT case: two axes are multiples of π/2 and the third is ±π/4 (mod π/2)
    axes_info = (
        (:x, k.tx, _PAULI_X),
        (:y, k.ty, _PAULI_Y),
        (:z, k.tz, _PAULI_Z)
    )
    half_odd_axes = filter(a -> is_half_odd(a[2]), axes_info)
    mult_axes     = filter(a -> is_pi_half_mult(a[2]), axes_info)
    if length(half_odd_axes) == 1 && length(mult_axes) == 2
        ax_name, t_a, _ = half_odd_axes[1]
        # Factor out the local Pauli term from the two mult-of-π/2 axes
        p_loc = Matrix{ComplexF64}(I, 4, 4)
        for (_, t_o, P_o) in mult_axes
            p_loc = exp(im * t_o * kron(P_o, P_o)) * p_loc
        end
        # Split t_a = k_int * (π/2) + s * (π/4), with s ∈ {+1, -1}
        t_mod = mod2pi(t_a + π) - π
        k_int = round(Int, (t_mod - π / 4) / (π / 2))
        rem_a = t_mod - k_int * (π / 2)
        s = rem_a >= 0 ? 1.0 : -1.0
        _, _, P_a = half_odd_axes[1]
        if k_int != 0
            p_loc = exp(im * (k_int * π / 2) * kron(P_a, P_a)) * p_loc
        end
        P1, P2 = _factor_su2_kron(p_loc / (det(p_loc))^(1 / 4))
        A1_p = k.A1 * P1
        A2_p = k.A2 * P2

        # exp(i s (π/4) Z⊗X) ∝ (Rz(-s π/2) ⊗ Rx(-s π/2)) * CX(1→2)
        I2 = Matrix{ComplexF64}(I, 2, 2)
        H2 = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
        L1 = _rz_mat(-s * π / 2)
        L2 = _rx_mat(-s * π / 2)
        if ax_name == :z
            U1_l, U2_l = I2, H2
            U1_r, U2_r = I2, H2
        elseif ax_name == :x
            U1_l, U2_l = H2, I2
            U1_r, U2_r = H2, I2
        else # :y (Rx(-π/2) Z Rx(π/2) = Y)
            U1_l, U2_l = _rx_mat(-π / 2), _rx_mat(-π / 2) * H2
            U1_r, U2_r = _rx_mat(π / 2), H2 * _rx_mat(π / 2)
        end
        push_1q!(1, U1_r * k.B1)
        push_1q!(2, U2_r * k.B2)
        push!(gates, (:cx, 1, 2))
        push_1q!(1, A1_p * U1_l * L1)
        push_1q!(2, A2_p * U2_l * L2)
        return gates
    end

    # 2-CNOT cases (axis-symmetric): any one of tx, ty, tz ≡ 0 (mod π).
    # Canonical: exp(i*(a XX + b ZZ)) = CX12 * (Rx(-2a) ⊗ Rz(-2b)) * CX12
    S_mat   = ComplexF64[1 0; 0 im]
    SDG_mat = ComplexF64[1 0; 0 -im]
    function emit_2cx!(A1, A2, B1, B2, a, b)
        push_1q!(1, B1)
        push_1q!(2, B2)
        push!(gates, (:cx, 1, 2))
        if abs(mod2pi(-2 * a + π) - π) > tol
            push!(gates, (:rx, 1, -2 * a))
        end
        if abs(mod2pi(-2 * b + π) - π) > tol
            push!(gates, (:rz, 2, -2 * b))
        end
        push!(gates, (:cx, 1, 2))
        push_1q!(1, A1)
        push_1q!(2, A2)
    end
    if abs(sin(k.ty)) < tol
        emit_2cx!(k.A1, k.A2, k.B1, k.B2, k.tx, k.tz)
        return gates
    elseif abs(sin(k.tx)) < tol
        # (S⊗S) exp(i(ty XX + tz ZZ)) (S†⊗S†) = exp(i(ty YY + tz ZZ))
        emit_2cx!(
            k.A1 * S_mat, k.A2 * S_mat,
            SDG_mat * k.B1, SDG_mat * k.B2,
            k.ty, k.tz
        )
        return gates
    elseif abs(sin(k.tz)) < tol
        # (Rx(π/2)⊗Rx(π/2)) exp(i(tx XX + ty ZZ)) (Rx(-π/2)⊗Rx(-π/2))
        # = exp(i(tx XX + ty YY))
        R_p = _rx_mat(π / 2)
        R_m = _rx_mat(-π / 2)
        emit_2cx!(
            k.A1 * R_p, k.A2 * R_p,
            R_m * k.B1, R_m * k.B2,
            k.tx, k.ty
        )
        return gates
    end

    # General 3-CNOT Vatan & Williams (2004) Fig. 6 exact circuit for
    #   exp(i*(tx XX + ty YY + tz ZZ)) =
    #     (I ⊗ Rz(π/2)) * CX(2→1) * (I ⊗ Ry(2*tx - π/2)) * CX(1→2) *
    #     (Rz(π/2 - 2*tz) ⊗ Ry(π/2 - 2*ty)) * CX(2→1) * (Rz(-π/2) ⊗ I)
    # Fold outer Rz(±π/2) into local layers B1 and A2 so no extra gates emit.
    B1_eff = _rz_mat(-π / 2) * k.B1
    B2_eff = k.B2
    A1_eff = k.A1
    A2_eff = k.A2 * _rz_mat(π / 2)

    # Applied right-to-left to the state:
    push_1q!(1, B1_eff)
    push_1q!(2, B2_eff)
    push!(gates, (:cx, 2, 1))
    u = π / 2 - 2 * k.tz
    v = π / 2 - 2 * k.ty
    w = 2 * k.tx - π / 2
    abs(mod2pi(u + π) - π) > tol && push!(gates, (:rz, 1, u))
    abs(mod2pi(v + π) - π) > tol && push!(gates, (:ry, 2, v))
    push!(gates, (:cx, 1, 2))
    abs(mod2pi(w + π) - π) > tol && push!(gates, (:ry, 2, w))
    push!(gates, (:cx, 2, 1))
    push_1q!(1, A1_eff)
    push_1q!(2, A2_eff)
    return gates
end

"""
    kak_to_helios_gates(U::AbstractMatrix; tol = 1e-10) -> Vector{Tuple}

Compile an arbitrary 4×4 two-qubit unitary matrix `U` directly into Quantinuum
Helios native gates (`:phased_x`, `:helios_rz`, `:zz_phase`) acting on local
qubit indices `1` (MSB) and `2` (LSB), using at most 3 `ZZPhase` gates (0 for
local, 1 for single-axis, 2 for two-axis, 3 for general `SU(4)`).
"""
function kak_to_helios_gates(U::AbstractMatrix; tol::Real = 1e-10)
    k = kak_decompose(U; tol)
    gates = Tuple[]

    # Decompose M ∈ U(2) as Rz(γ + δ) * PhasedX(β, π/2 - δ)
    function push_helios_1q!(idx::Int, M::Matrix{ComplexF64})
        e = zyz_decompose(M)
        β_mod = mod2pi(e.β + π) - π
        z_mod = mod2pi(e.γ + e.δ + π) - π
        if abs(β_mod) > tol
            push!(gates, (:phased_x, idx, e.β, π / 2 - e.δ))
        end
        if abs(z_mod) > tol
            push!(gates, (:helios_rz, idx, z_mod))
        end
    end

    active_axes = Tuple{Symbol,Float64}[]
    for (ax, t) in ((:z, k.tz), (:x, k.tx), (:y, k.ty))
        ang = mod2pi(-2 * t + π) - π
        if abs(ang) > tol
            push!(active_axes, (ax, ang))
        end
    end

    # Purely local: 0 ZZPhase gates
    if isempty(active_axes)
        W = kron(k.A1, k.A2) * kron(k.B1, k.B2)
        L1, L2 = _factor_su2_kron(W / (det(W))^(1 / 4))
        push_helios_1q!(1, L1)
        push_helios_1q!(2, L2)
        return gates
    end

    # Basis map U_ax such that U_ax' * ZZ * U_ax = σ_ax ⊗ σ_ax
    # exp(i t σ_ax⊗σ_ax) = U_ax' * ZZPhase(-2t) * U_ax
    H2 = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
    basis_to_z(ax) = ax == :z ? Matrix{ComplexF64}(I, 2, 2) :
                     ax == :x ? H2 : _rx_mat(-π / 2)
    basis_from_z(ax) = ax == :z ? Matrix{ComplexF64}(I, 2, 2) :
                       ax == :x ? H2 : _rx_mat(π / 2)

    cur_l1 = basis_to_z(active_axes[1][1]) * k.B1
    cur_l2 = basis_to_z(active_axes[1][1]) * k.B2
    push_helios_1q!(1, cur_l1)
    push_helios_1q!(2, cur_l2)
    push!(gates, (:zz_phase, 1, 2, active_axes[1][2]))

    for idx in 2:length(active_axes)
        prev_ax = active_axes[idx - 1][1]
        next_ax = active_axes[idx][1]
        trans = basis_to_z(next_ax) * basis_from_z(prev_ax)
        push_helios_1q!(1, trans)
        push_helios_1q!(2, trans)
        push!(gates, (:zz_phase, 1, 2, active_axes[idx][2]))
    end

    last_ax = active_axes[end][1]
    push_helios_1q!(1, k.A1 * basis_from_z(last_ax))
    push_helios_1q!(2, k.A2 * basis_from_z(last_ax))
    return gates
end

"""
    pauli_exp_gates(pauli::AbstractString, θ::Real) -> Vector{Tuple}

Compile the multi-qubit Pauli exponential `exp(-i * (θ/2) * P)` for a Pauli
string `P` (e.g. `"XZYI"`, `'I'`, `'X'`, `'Y'`, `'Z'`, case-insensitive) into
native single-qubit rotations and a CNOT ladder acting on 1-based qubit indices
`1:length(pauli)`.
"""
function pauli_exp_gates(pauli::AbstractString, θ::Real)
    gates = Tuple[]
    active = Tuple{Int,Char}[]
    for (idx, ch) in enumerate(uppercase(pauli))
        if ch == 'I'
            continue
        elseif ch in ('X', 'Y', 'Z')
            push!(active, (idx, ch))
        else
            throw(ArgumentError(
                "Invalid Pauli character $(repr(ch)) in $(repr(pauli)); " *
                "expected I, X, Y, or Z"
            ))
        end
    end
    isempty(active) && return gates

    # Basis change: map X -> Z via H, Y -> Z via Rx(+π/2)
    # (since Rx(π/2) Y Rx(-π/2) = Z)
    for (idx, ch) in active
        if ch == 'X'
            push!(gates, (:h, idx))
        elseif ch == 'Y'
            push!(gates, (:rx, idx, π / 2))
        end
    end

    # Forward CNOT ladder accumulating parity onto last active qubit
    for k in 1:(length(active) - 1)
        push!(gates, (:cx, active[k][1], active[k + 1][1]))
    end

    # Central Z rotation exp(-i * (θ/2) * Z)
    push!(gates, (:rz, active[end][1], Float64(θ)))

    # Reverse CNOT ladder
    for k in (length(active) - 1):-1:1
        push!(gates, (:cx, active[k][1], active[k + 1][1]))
    end

    # Uncompute basis change
    for (idx, ch) in active
        if ch == 'X'
            push!(gates, (:h, idx))
        elseif ch == 'Y'
            push!(gates, (:rx, idx, -π / 2))
        end
    end
    return gates
end
