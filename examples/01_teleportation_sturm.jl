# Example 1: Quantum Teleportation — Classic Guppy vs. Sturm.jl-Inspired Julia
# Style
#
# Demonstrates mid-circuit measurement, runtime quantum control flow lowered to
# HUGR CFG, and Sturm.jl-style reversible XOR (`⊻=`, `false ⊻ b`), `QBool`,
# `dual(...)`, and `&&`.

using Guppy
using Random

# --- Style A: Classic Quantinuum Guppy style ---
@guppy function teleport_guppy(θ::Float64)
    # Prepare arbitrary payload state |ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
    ψ = qubit()
    ry(ψ, θ)

    # Create Bell pair (alice, bob)
    alice = qubit()
    bob = qubit()
    h(alice)
    cx(alice, bob)

    # Bell-basis measurement on (ψ, alice)
    cx(ψ, alice)
    h(ψ)
    m_z = measure(alice)
    m_x = measure(ψ)

    # Real-time mid-circuit feed-forward corrections (compiled to HUGR CFG)
    if m_z
        x(bob)
    end
    if m_x
        z(bob)
    end

    result("bob", measure(bob))
end

# --- Style B: Sturm.jl-inspired natural Julia style ---
@guppy function teleport_sturm(θ::Float64)
    ψ = QBool(false)
    ry(ψ, θ)

    b = QBool(0.5)            # Fair quantum coin |+⟩
    c = false ⊻ b             # Entangled pair via reversible XOR
    b ⊻= ψ                    # Correlate payload with Alice's half

    m_phase = Bool(dual(ψ))   # Conjugate-basis readout (consumes ψ)
    m_value = Bool(b)         # Standard readout (consumes b)

    m_value && not!(c)        # Ordinary conditional logic -> HUGR CFG
    m_phase && not!(dual(c))  # Conjugate-basis correction (= Z)

    result("bob", measure(c))
end

function main()
    θ = 2π / 3  # Expected P(|1⟩) = sin²(θ/2) = 0.75
    rng = MersenneTwister(42)

    pkg_a = compile(teleport_guppy, θ)
    pkg_b = compile(teleport_sturm, θ)

    res_a = simulate(pkg_a; shots = 2000, rng = rng)
    res_b = simulate(pkg_b; shots = 2000, rng = rng)

    pa = round(mean_result(res_a, "bob"); digits = 3)
    pb = round(mean_result(res_b, "bob"); digits = 3)
    env = to_bytes(pkg_b)
    println("Classic Guppy style:  P(1) = ", pa, " (exact: 0.750)")
    println("Sturm.jl Julia style: P(1) = ", pb, " (exact: 0.750)")
    println(
        "HUGR envelope size:   ", length(env),
        " bytes (magic: ", String(env[1:10]), ")"
    )
end

main()
