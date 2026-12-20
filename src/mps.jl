# Arbitrary Bond-Dimension Matrix Product State (MPS) Circuit Compilation
# Pure Julia (stdlib LinearAlgebra) — generalizes χ = 2 KAK staircases to
# arbitrary bond dimension χ via Householder QR isometry embedding and exact
# Gray-code multi-controlled two-level unitary synthesis.

"""
    embed_isometry(V::AbstractMatrix) -> Matrix{ComplexF64}

Embed an arbitrary `d × m` isometry `V` (`m <= d`, `V†V ≈ I_m`) into a full
`d × d` unitary matrix `U ∈ U(d)` whose first `m` columns equal `V`.
Uses Householder QR factorization for numerical stability.
"""
function embed_isometry(V::AbstractMatrix)::Matrix{ComplexF64}
    d, m = size(V)
    if m > d
        throw(ArgumentError(
            "embed_isometry requires rows ($d) >= columns ($m)"
        ))
    end
    Vc = ComplexF64.(V)
    iso_err = norm(Vc' * Vc - I)
    if iso_err > 1e-6
        throw(ArgumentError(
            "Input matrix to embed_isometry is not an isometry " *
            "(‖V†V - I‖ = $iso_err)"
        ))
    end
    F = qr(Vc)
    # Materialize the full d × d unitary Q from Householder reflectors
    Q = F.Q * Matrix{ComplexF64}(I, d, d)
    # Align the first m columns with Vc (removing Householder diagonal phases)
    for j in 1:m
        ph = dot(view(Q, :, j), view(Vc, :, j))
        if abs(ph) > 0
            Q[:, j] .*= ph / abs(ph)
        end
    end
    return Q
end

# Exact matrix square root of a 2×2 unitary matrix V ∈ U(2), preserving phase
function _sqrt_u2(V::Matrix{ComplexF64})::Matrix{ComplexF64}
    F = schur(ComplexF64.(V))
    vals = sqrt.(ComplexF64.(diag(F.T)))
    return Matrix{ComplexF64}(F.Z * Diagonal(vals) * F.Z')
end

# Push ZYZ gates for a 2×2 unitary onto local qubit index `idx`
function _push_zyz!(
            gates::Vector{Tuple}, idx::Int, M::Matrix{ComplexF64}, tol::Float64
        )
    e = zyz_decompose(M)
    abs(mod2pi(e.δ + π) - π) > tol && push!(gates, (:rz, idx, e.δ))
    abs(mod2pi(e.β + π) - π) > tol && push!(gates, (:ry, idx, e.β))
    abs(mod2pi(e.γ + π) - π) > tol && push!(gates, (:rz, idx, e.γ))
end

# Exact multi-controlled 1-qubit unitary (all controls trigger on |1⟩)
# using Barenco et al. Lemma 7.5 recursion (zero ancilla qubits).
function _emit_mc_u!(
            gates::Vector{Tuple}, ctrls::Vector{Int}, tgt::Int,
            V::Matrix{ComplexF64}, tol::Float64
        )
    if norm(V - I) < tol
        return
    end
    m = length(ctrls)
    if m == 0
        _push_zyz!(gates, tgt, V, tol)
        return
    elseif m == 1
        c = ctrls[1]
        e = zyz_decompose(V)
        # V = e^{i α} Rz(γ) Ry(β) Rz(δ)
        # Exact controlled-V:
        #   (Rz(α) ⊗ I) * (I ⊗ A) * CX(c,t) * (I ⊗ B) * CX(c,t) * (I ⊗ C)
        A = _rz_mat(e.γ) * _ry_mat(e.β / 2)
        B = _ry_mat(-e.β / 2) * _rz_mat(-(e.δ + e.γ) / 2)
        C = _rz_mat((e.δ - e.γ) / 2)
        _push_zyz!(gates, tgt, C, tol)
        push!(gates, (:cx, c, tgt))
        _push_zyz!(gates, tgt, B, tol)
        push!(gates, (:cx, c, tgt))
        _push_zyz!(gates, tgt, A, tol)
        if abs(mod2pi(e.phase + π) - π) > tol
            push!(gates, (:rz, c, e.phase))
        end
        return
    else
        c_last = ctrls[end]
        c_rest = ctrls[1:(end - 1)]
        W = _sqrt_u2(V)
        _emit_mc_u!(gates, Int[c_last], tgt, W, tol)
        _emit_mc_x!(gates, c_rest, c_last, tol)
        _emit_mc_u!(gates, Int[c_last], tgt, Matrix{ComplexF64}(W'), tol)
        _emit_mc_x!(gates, c_rest, c_last, tol)
        _emit_mc_u!(gates, c_rest, tgt, W, tol)
    end
end

function _emit_mc_x!(
            gates::Vector{Tuple}, ctrls::Vector{Int}, tgt::Int, tol::Float64
        )
    X2 = ComplexF64[0 1; 1 0]
    _emit_mc_u!(gates, ctrls, tgt, X2, tol)
end

# Emit a 2-level unitary V acting on basis indices (s, t) (0-based, MSB qubit 1)
function _emit_two_level!(
            gates::Vector{Tuple}, k::Int, s::Int, t::Int,
            V::Matrix{ComplexF64}, tol::Float64
        )
    if norm(V - I) < tol
        return
    end
    # Build Gray code path from s to t (single-bit steps)
    path = Int[s]
    cur = s
    for bit in 0:(k - 1)
        mask = 1 << bit
        if (cur & mask) != (t & mask)
            cur = xor(cur, mask)
            push!(path, cur)
        end
    end

    # Map s onto path[end - 1] (adjacent to t = path[end])
    swaps = Tuple{Int,Vector{Int},Vector{Int}}[]
    for j in 1:(length(path) - 2)
        p_prev = path[j]
        p_next = path[j + 1]
        diff_mask = xor(p_prev, p_next)
        bit_pos = trailing_zeros(diff_mask) # 0-based LSB
        tgt = k - bit_pos                   # 1-based MSB
        ctrls = Int[]
        zeros_flip = Int[]
        for q in 1:k
            q == tgt && continue
            push!(ctrls, q)
            qm = 1 << (k - q)
            if (p_prev & qm) == 0
                push!(zeros_flip, q)
            end
        end
        push!(swaps, (tgt, ctrls, zeros_flip))
        for zq in zeros_flip
            push!(gates, (:rx, zq, Float64(π)))
        end
        _emit_mc_x!(gates, ctrls, tgt, tol)
        for zq in zeros_flip
            push!(gates, (:rx, zq, Float64(π)))
        end
    end

    # Apply multi-controlled V between path[end - 1] and path[end] = t
    p_a = path[end - 1]
    p_b = path[end]
    diff_mask = xor(p_a, p_b)
    bit_pos = trailing_zeros(diff_mask)
    tgt = k - bit_pos
    ctrls = Int[]
    zeros_flip = Int[]
    for q in 1:k
        q == tgt && continue
        push!(ctrls, q)
        qm = 1 << (k - q)
        if (p_b & qm) == 0
            push!(zeros_flip, q)
        end
    end
    # Ensure index 0 maps to p_a (s) and index 1 maps to p_b (t)
    t_mask = 1 << bit_pos
    X2 = ComplexF64[0 1; 1 0]
    V_eff = (p_a & t_mask) != 0 ? X2 * V * X2 : V
    for zq in zeros_flip
        push!(gates, (:rx, zq, Float64(π)))
    end
    _emit_mc_u!(gates, ctrls, tgt, V_eff, tol)
    for zq in zeros_flip
        push!(gates, (:rx, zq, Float64(π)))
    end

    # Uncompute Gray code swaps in reverse order
    for (tgt_s, ctrls_s, zeros_s) in Iterators.reverse(swaps)
        for zq in zeros_s
            push!(gates, (:rx, zq, Float64(π)))
        end
        _emit_mc_x!(gates, ctrls_s, tgt_s, tol)
        for zq in zeros_s
            push!(gates, (:rx, zq, Float64(π)))
        end
    end
end

"""
    two_level_unitary_gates(U::AbstractMatrix; tol = 1e-10) -> Vector{Tuple}

Decompose an arbitrary `2^k × 2^k` unitary matrix `U` into native gates
(`:rx`, `:ry`, `:rz`, `:cx`) acting on local qubit indices `1:k` (qubit 1 MSB).
Dispatches to [`zyz_decompose`](@ref) for `k = 1`, [`kak_to_circuit_gates`](@ref)
for `k = 2`, and exact Gray-code two-level Givens synthesis for `k >= 3`.
"""
function two_level_unitary_gates(
            U::AbstractMatrix; tol::Real = 1e-10
        )::Vector{Tuple}
    d1, d2 = size(U)
    d1 == d2 || throw(ArgumentError("Expected square matrix, got ($d1, $d2)"))
    d = d1
    (d >= 2 && (d & (d - 1)) == 0) || throw(ArgumentError(
        "Expected dimension to be a power of 2, got $d"
    ))
    k = trailing_zeros(d)
    Uc = ComplexF64.(U)
    unit_err = norm(Uc' * Uc - I)
    if unit_err > 1e-6
        throw(ArgumentError(
            "Input matrix is not unitary (‖U†U - I‖ = $unit_err)"
        ))
    end
    tol_f = Float64(tol)

    if k == 1
        gates = Tuple[]
        _push_zyz!(gates, 1, Uc, tol_f)
        return gates
    elseif k == 2
        return kak_to_circuit_gates(Uc; tol = tol_f)
    end

    # Reduce W = Uc -> I via Givens two-level rotations: G_m * ... * G_1 * U = I
    # => U = G_1† * ... * G_m†, applied right-to-left as G_m†, ..., G_1†.
    W = copy(Uc)
    factors = Tuple{Int,Int,Matrix{ComplexF64}}[]
    for col in 1:(d - 1)
        for row in d:-1:(col + 1)
            b = W[row, col]
            if abs(b) > tol_f
                a = W[row - 1, col]
                r = hypot(abs(a), abs(b))
                G = ComplexF64[
                    conj(a) / r   conj(b) / r
                    -b / r        a / r
                ]
                r1 = W[row - 1, :]
                r2 = W[row, :]
                W[row - 1, :] = G[1, 1] .* r1 .+ G[1, 2] .* r2
                W[row, :]     = G[2, 1] .* r1 .+ G[2, 2] .* r2
                push!(factors, (row - 2, row - 1, Matrix{ComplexF64}(G')))
            end
        end
        ph = W[col, col]
        if abs(ph - 1.0) > tol_f
            G = ComplexF64[conj(ph) 0; 0 1]
            W[col, :] .*= conj(ph)
            push!(factors, (col - 1, col, Matrix{ComplexF64}(G')))
        end
    end
    ph_last = W[d, d]
    if abs(ph_last - 1.0) > tol_f
        G = ComplexF64[1 0; 0 conj(ph_last)]
        push!(factors, (d - 2, d - 1, Matrix{ComplexF64}(G')))
    end

    gates = Tuple[]
    for (s, t, G_inv) in Iterators.reverse(factors)
        _emit_two_level!(gates, k, s, t, G_inv, tol_f)
    end
    return gates
end

# Right-canonicalize an open-boundary MPS (list of (χ_L, d, χ_R) tensors)
function _right_canonicalize_mps(
            tensors::AbstractVector{<:AbstractArray{<:Number,3}}
        )::Vector{Array{ComplexF64,3}}
    n = length(tensors)
    n >= 1 || throw(ArgumentError("MPS tensor list must be non-empty"))
    canon = Array{ComplexF64,3}[ComplexF64.(t) for t in tensors]
    size(canon[1], 1) == 1 || throw(ArgumentError(
        "Left boundary bond dimension must be 1, got $(size(canon[1], 1))"
    ))
    size(canon[end], 3) == 1 || throw(ArgumentError(
        "Right boundary bond dimension must be 1, got $(size(canon[end], 3))"
    ))
    for k in 1:n
        size(canon[k], 2) == 2 || throw(ArgumentError(
            "MPS site $k must have physical dimension 2, " *
            "got $(size(canon[k], 2))"
        ))
        if k < n && size(canon[k], 3) != size(canon[k + 1], 1)
            throw(ArgumentError(
                "Bond dimension mismatch between site $k " *
                "($(size(canon[k], 3))) and site $(k + 1) " *
                "($(size(canon[k + 1], 1)))"
            ))
        end
    end

    svd_tol = 1e-13
    # Left-to-right thin SVD sweep trims redundant / over-allocated bond dims
    for k in 1:(n - 1)
        χL, d, χR = size(canon[k])
        M = reshape(canon[k], χL * d, χR)
        F = svd(M)
        smax = isempty(F.S) ? 0.0 : F.S[1]
        smax > 0 || throw(ArgumentError("MPS has zero norm"))
        r = max(1, count(s -> s > svd_tol * smax, F.S))
        canon[k] = reshape(F.U[:, 1:r], χL, d, r)
        R = Diagonal(F.S[1:r]) * F.Vt[1:r, :]
        _, dn, χRn = size(canon[k + 1])
        Mn = R * reshape(canon[k + 1], χR, dn * χRn)
        canon[k + 1] = reshape(Mn, r, dn, χRn)
    end

    for k in n:-1:2
        χL, d, χR = size(canon[k])
        M = reshape(canon[k], χL, d * χR)
        F = svd(M)
        smax = isempty(F.S) ? 0.0 : F.S[1]
        smax > 0 || throw(ArgumentError("MPS has zero norm"))
        r = max(1, count(s -> s > svd_tol * smax, F.S))
        canon[k] = reshape(F.Vt[1:r, :], r, d, χR)
        R = F.U[:, 1:r] * Diagonal(F.S[1:r])  # χL × r
        χLp, dp, _ = size(canon[k - 1])
        Mp = reshape(canon[k - 1], χLp * dp, χL) * R
        canon[k - 1] = reshape(Mp, χLp, dp, r)
    end
    nrm = norm(canon[1])
    nrm > 0 || throw(ArgumentError("MPS has zero norm"))
    canon[1] ./= nrm
    return canon
end

"""
    mps_to_hugr(tensors; module_name = "mps", helios = false, measure_tag = "bits") -> HUGRPackage

Compile an arbitrary open-boundary Matrix Product State (vector of 3-index site
tensors `A[k]` of shape `(χ_L, 2, χ_R)` with `χ_L = 1` at `k = 1` and `χ_R = 1`
at `k = N`) into a validated [`HUGRPackage`](@ref).

Performs right-to-left SVD canonicalization, embeds each site isometry into a
`2^m × 2^m` unitary via [`embed_isometry`](@ref), and compiles the staircase
using ZYZ (`m = 1`), optimal Cartan/KAK (`m = 2`, or [`kak_to_helios_gates`](@ref)
when `helios = true`), or exact Gray-code two-level synthesis (`m >= 3`).
"""
function mps_to_hugr(
            tensors::AbstractVector{<:AbstractArray{<:Number,3}};
            module_name::AbstractString = "mps",
            helios::Bool                = false,
            measure_tag::Union{AbstractString,Nothing} = "bits"
        )::HUGRPackage
    canon = _right_canonicalize_mps(tensors)
    n = length(canon)

    pkg = build_hugr(module_name) do cb
        qs = alloc_qubits!(cb, n)
        for k in 1:n
            A = canon[k]
            χL, _, χR = size(A)
            b_in  = k == 1 ? 0 : (χL <= 1 ? 0 : ceil(Int, log2(χL)))
            b_out = k == n ? 0 : (χR <= 1 ? 0 : ceil(Int, log2(χR)))
            m_q   = max(b_in, b_out + 1)
            dim   = 1 << m_q
            if k + m_q - 1 > n
                error(
                    "MPS site $k requires $m_q qubits starting at $k, " *
                    "exceeding total chain length $n"
                )
            end

            # Build dim × χL isometry V mapping |α, 0...0⟩ -> ∑_{s,β} A[α,s,β] |s,β⟩
            V = zeros(ComplexF64, dim, χL)
            for α in 0:(χL - 1)
                for s in 0:1
                    for β in 0:(χR - 1)
                        out_idx = (s << (m_q - 1)) |
                            (β << (m_q - 1 - b_out))
                        V[out_idx + 1, α + 1] = A[α + 1, s + 1, β + 1]
                    end
                end
            end

            # Permute columns so input bond states sit at (α << (m_q - b_in))
            # and embed into U(dim).
            U_full = embed_isometry(V)
            in_positions = Int[(α << (m_q - b_in)) + 1 for α in 0:(χL - 1)]
            in_set = Set(in_positions)
            rest_positions = Int[p for p in 1:dim if !(p in in_set)]
            U = zeros(ComplexF64, dim, dim)
            for (col, p) in enumerate(in_positions)
                U[:, p] = U_full[:, col]
            end
            for (offset, p) in enumerate(rest_positions)
                U[:, p] = U_full[:, χL + offset]
            end

            local_qs = qs[k:(k + m_q - 1)]
            if m_q == 2 && helios
                for g in kak_to_helios_gates(U)
                    op = g[1]
                    if op == :phased_x
                        phased_x!(cb, local_qs[g[2]], g[3], g[4])
                    elseif op == :helios_rz
                        helios_rz!(cb, local_qs[g[2]], g[3])
                    elseif op == :zz_phase
                        zz_phase!(cb, local_qs[g[2]], local_qs[g[3]], g[4])
                    end
                end
            elseif m_q == 1
                unitary1q!(cb, local_qs[1], U)
            elseif m_q == 2
                unitary2q!(cb, local_qs[1], local_qs[2], U)
            else
                gates = two_level_unitary_gates(U)
                slots = Int[q.slot for q in local_qs]
                _apply_decomp_gates!(cb.st, slots, gates)
            end
        end

        if measure_tag !== nothing
            result!(cb, measure_tag, measure!(cb, qs))
        else
            discard!(cb, qs)
        end
    end
    return helios ? to_helios(pkg) : pkg
end
