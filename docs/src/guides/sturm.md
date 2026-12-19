# Sturm.jl-Style Syntax

`Guppy.jl` supports natural Julia quantum programming idioms inspired by
[Sturm.jl](https://github.com/tobiasosborne/Sturm.jl), lowered to the exact same
validated Quantinuum HUGR IR as classic Guppy code.

## Idioms Supported Inside `@guppy`

| Syntax | Meaning |
| :--- | :--- |
| `QBool(false)` / `QBool(true)` | Allocate a qubit initialized in `|0⟩` or `|1⟩`. |
| `QBool(p)` | Allocate a qubit in a superposition with `P(1) = p` (`QBool(0.5)` gives `|+⟩`). |
| `false ⊻ b` | Allocate an ancilla in `|0⟩` and CNOT from `b` into it, returning the entangled target qubit. |
| `target ⊻= control` | In-place reversible XOR (CNOT from `control` to `target`). |
| `not!(q)` / `phase!(q)` / `dual!(q)` | In-place `X`, `Z`, and `H` aliases. |
| `dual(q)` | Conjugate-basis (Hadamard-dual) view over `q` (no extra copy; linearity preserved). |
| `not!(dual(q))` | Conjugate-basis bit flip (equivalent to `Z` on `q`). |
| `Bool(q)` / `Bool(dual(q))` | Computational-basis or X-basis destructive readout returning `Bool`. |
| `cond && op` | Runtime mid-circuit conditional lowered to a HUGR `CFG` branch. |

## Quantum Teleportation: Classic Guppy vs. Sturm.jl Style

Both implementations below teleport `|ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩` with
`θ = 2π/3` (exact `P(1) = sin²(θ/2) = 0.75`) using real mid-circuit
feed-forward lowered to HUGR `CFG` nodes:

```@example sturm_teleport
using Guppy
using Random

@guppy function teleport_guppy(θ::Float64)
    ψ = qubit()
    ry(ψ, θ)

    alice = qubit()
    bob = qubit()
    h(alice)
    cx(alice, bob)

    cx(ψ, alice)
    h(ψ)
    m_z = measure(alice)
    m_x = measure(ψ)

    if m_z
        x(bob)
    end
    if m_x
        z(bob)
    end

    result("bob", measure(bob))
end

@guppy function teleport_sturm(θ::Float64)
    ψ = QBool(false)
    ry(ψ, θ)

    b = QBool(0.5)            # Fair quantum coin |+⟩
    c = false ⊻ b             # Entangled pair via reversible XOR
    b ⊻= ψ                    # Correlate payload with Alice's half

    m_phase = Bool(dual(ψ))   # Conjugate-basis readout (consumes ψ)
    m_value = Bool(b)         # Standard readout (consumes b)

    m_value && not!(c)        # Mid-circuit conditional -> HUGR CFG
    m_phase && not!(dual(c))  # Conjugate-basis correction (= Z)

    result("bob", measure(c))
end

θ = 2π / 3
rng = MersenneTwister(42)

res_a = simulate(compile(teleport_guppy, θ); shots = 2000, rng = rng)
res_b = simulate(compile(teleport_sturm, θ); shots = 2000, rng = rng)

(
    guppy_p1 = round(mean_result(res_a, "bob"); digits = 3),
    sturm_p1 = round(mean_result(res_b, "bob"); digits = 3),
    exact    = 0.75
)
```
