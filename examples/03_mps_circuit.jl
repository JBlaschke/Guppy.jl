# Example 3: Matrix Product State (MPS) Circuit Compilation via KAK
#
# Prepares an arbitrary bond-dimension χ = 2 Matrix Product State (e.g. a
# 4-qubit W-state or AKLT-like entangled MPS) by embedding each MPS isometry
# into a 4×4 unitary tensor and compiling the staircase of 2-qubit unitaries
# directly to HUGR via `unitary2q!`.

using Guppy
using LinearAlgebra
using Random

"""
    embed_isometry_to_u4(V::Matrix{ComplexF64}) -> Matrix{ComplexF64}

Given a 4×2 isometry `V` (whose 2 columns are orthonormal, corresponding to an
MPS site tensor `A[α, s, β]` reshaped as `(s, β) × α` for bond dimension
χ = 2), complete it via QR/Gram-Schmidt to a full 4×4 unitary `U ∈ U(4)` such
that `U[:, 1:2] == V`.
"""
function embed_isometry_to_u4(V::Matrix{ComplexF64})
    size(V) == (4, 2) || error("Expected 4×2 isometry")
    # Complete orthonormal basis of ℂ⁴ using columns of I₄
    cols = [V[:, 1], V[:, 2]]
    for k in 1:4
        length(cols) == 4 && break
        e = zeros(ComplexF64, 4)
        e[k] = 1.0
        for c in cols
            e .-= dot(c, e) .* c
        end
        if norm(e) > 1e-8
            push!(cols, e / norm(e))
        end
    end
    return hcat(cols...)
end

"""
Build a 4-qubit W-state |W₄⟩ = (|1000⟩ + |0100⟩ + |0010⟩ + |0001⟩) / 2
as a χ = 2 canonical MPS staircase of 2-qubit unitaries U₁, U₂, U₃
(zero extra SWAPs).

At step k acting on `(qs[k], qs[k+1])`:
- Input `qs[k]` carries the incoming bond state (`|0⟩` = emitted,
  `|1⟩` = still to emit).
- Input `qs[k+1]` is a fresh physical qubit initialized in `|0⟩`.
- Output `qs[k]` becomes the finalized physical site `k`, and output `qs[k+1]`
  carries the outgoing bond:
  |0⟩_in ⊗ |0⟩_fresh -> |0⟩_site ⊗ |0⟩_bond
  |1⟩_in ⊗ |0⟩_fresh -> (1/√m) |1⟩_site ⊗ |0⟩_bond +
                        √((m-1)/m) |0⟩_site ⊗ |1⟩_bond
"""
function w_state_mps_unitaries(n::Int)
    unitaries = Matrix{ComplexF64}[]
    for k in 1:(n - 1)
        m = n - k + 1
        # Basis: |00⟩ (col 1), |01⟩ (col 2), |10⟩ (col 3), |11⟩ (col 4)
        # Active input subspace is |00⟩ (col 1) and |10⟩ (col 3).
        v0 = ComplexF64[1, 0, 0, 0] # |00⟩ -> |00⟩
        # |10⟩ -> √((m-1)/m)|01⟩ + (1/√m)|10⟩
        v2 = ComplexF64[0, sqrt((m - 1) / m), 1 / sqrt(m), 0]
        # Complete orthonormal basis for columns 2 and 4
        cols = [v0, v2]
        for j in 1:4
            length(cols) == 4 && break
            e = zeros(ComplexF64, 4)
            e[j] = 1.0
            for c in cols
                e .-= dot(c, e) .* c
            end
            norm(e) > 1e-8 && push!(cols, e / norm(e))
        end
        U = hcat(cols[1], cols[3], cols[2], cols[4])
        push!(unitaries, U)
    end
    return unitaries
end

# Compile an arbitrary χ=2 MPS staircase directly to Quantinuum HUGR!
@guppy function mps_prepare(U_list::Vector{Matrix{ComplexF64}})
    n = length(U_list) + 1
    qs = qubits(n)
    x(qs[1])  # Initialize left bond state to |1⟩ ("one excitation")
    for k in 1:(n - 1)
        unitary2q!(qs[k], qs[k + 1], U_list[k])
    end
    result("w_state", measure(qs))
end

function main()
    n = 4
    U_list = w_state_mps_unitaries(n)
    pkg = compile(mps_prepare, U_list)
    println("Compiled $n-qubit MPS W-state circuit: ", pkg)

    res = simulate(pkg; shots = 4000, rng = MersenneTwister(123))
    hist = bitstring_counts(res, "w_state")
    println(
        "Measured bitstring counts " *
        "(expected ~1000 each on 1000, 0100, 0010, 0001):"
    )
    for (k, v) in sort(collect(hist))
        println("  |$k⟩ : $v")
    end
end

main()
