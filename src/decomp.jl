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
gates (`:rx`, `:ry`, `:rz`, `:cx`, `:s`, `:sdg`, `:h`) acting on local qubit
indices `1` (MSB) and `2` (LSB), using at most 3 CNOTs (Vatan & Williams 2004).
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

    # Check if purely local (0 CNOTs)
    if abs(sin(2 * k.tx)) < tol &&
            abs(sin(2 * k.ty)) < tol &&
            abs(sin(2 * k.tz)) < tol
        # exp(i*(tx XX + ty YY + tz ZZ)) is a product of local Paulis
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

    # Check if 2 CNOTs suffice when ty ≡ 0 (mod π):
    #   exp(i*(tx XX + tz ZZ)) = CX12 * (Rx(-2*tx) ⊗ Rz(-2*tz)) * CX12
    if abs(sin(k.ty)) < tol
        # If cos(k.ty) == -1 (ty ≡ π), exp(i π YY) = -I (global phase),
        # so 2 CNOTs still suffice.
        push_1q!(1, k.B1)
        push_1q!(2, k.B2)
        push!(gates, (:cx, 1, 2))
        if abs(mod2pi(-2 * k.tx + π) - π) > tol
            push!(gates, (:rx, 1, -2 * k.tx))
        end
        if abs(mod2pi(-2 * k.tz + π) - π) > tol
            push!(gates, (:rz, 2, -2 * k.tz))
        end
        push!(gates, (:cx, 1, 2))
        push_1q!(1, k.A1)
        push_1q!(2, k.A2)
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
