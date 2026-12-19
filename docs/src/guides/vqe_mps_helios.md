# VQE, MPS & Helios

`Guppy.jl` is designed for hybrid quantum–HPC workloads where Julia constructs
parameters, tensors, and Hamiltonians on the host and compiles specialized
HUGR packages with zero Python overhead.

## Host-Parameterized VQE Circuits

Pass variational parameters directly to [`compile`](@ref) and use `pauli_exp`
together with [`z_expectation`](@ref) to evaluate Pauli expectation values:

```@example vqe_demo
using Guppy
using Random

@guppy function zz_ansatz(θ::Float64)
    qs = qubits(2)
    rx(qs[1], θ)
    rx(qs[2], θ)
    pauli_exp(qs, "ZZ", 0.5 * θ)
    result("zz", measure(qs))
end

pkg = compile(zz_ansatz, 0.7)
res = simulate(pkg; shots = 2000, rng = MersenneTwister(42))
round(z_expectation(res, "zz"); digits = 3)
```

For a complete pure-Julia Transverse-Field Ising Model VQE gradient-descent
loop, see `examples/02_vqe_ising.jl` in the repository.

## Shot-Free Analytics, Symbolic Parameters & Gradients

For rapid hybrid prototyping without sampling noise or recompilation, use
[`SymbolicAngle`](@ref) together with [`statevector`](@ref),
[`expectation`](@ref), and [`parameter_shift_gradient`](@ref):

```@example vqe_analytics
using Guppy

@guppy function sym_ansatz()
    qs = qubits(2)
    ry(qs[1], symbolic_angle("t1"))
    ry(qs[2], symbolic_angle("t2"))
    cx(qs[1], qs[2])
    result("bits", measure(qs))
end

pkg = compile(sym_ansatz)
H = [-1.0 => "ZZ", -0.7 => "XI", -0.7 => "IX"]
θ = [0.3, 0.5]
E = expectation(pkg, H; params = Dict("t1" => θ[1], "t2" => θ[2]))
g = parameter_shift_gradient(pkg, ["t1", "t2"], θ, H)
(energy = round(E; digits = 4), grad = round.(g; digits = 4))
```

## Optimization, Helios Lowering, Noise & Stabilizer Simulation

- [`optimize`](@ref) cancels adjacent inverse gates, merges adjacent constant
  rotations, and eliminates dead constant loads.
- [`to_helios`](@ref) lowers `tket.quantum` programs directly to
  `tket.qsystem.helios` (`PhasedX`, `Rz`, `ZZPhase`, `Reset`, `QFree`,
  `LazyMeasure`).
- [`mps_to_hugr`](@ref) compiles open-boundary MPS tensor lists of arbitrary
  bond dimension `χ` via [`embed_isometry`](@ref) and
  [`two_level_unitary_gates`](@ref) (or [`kak_to_helios_gates`](@ref) with
  `helios = true`).
- [`HeliosNoiseModel`](@ref) / [`NoiseModel`](@ref) adds depolarizing,
  dephasing, readout, reset, and leakage noise to [`simulate`](@ref).
- [`simulate_stabilizer`](@ref) runs Clifford circuits (checked by
  [`is_clifford`](@ref)) using an `O(n²)` Aaronson–Gottesman CHP tableau.

## Unitary Synthesis & MPS State Preparation

Arbitrary 2×2 and 4×4 unitary matrices can be decomposed directly into native
gates:

- [`zyz_decompose`](@ref) / `unitary1q!`: single-qubit ZYZ Euler angles.
- [`kak_decompose`](@ref) / [`kak_to_circuit_gates`](@ref) / `unitary2q!`:
  exact Cartan/KAK decomposition into at most 3 CNOTs (Vatan & Williams Fig. 6).
- [`pauli_exp_gates`](@ref): CNOT-ladder decomposition for Pauli exponentials.

Below we prepare a 4-qubit W-state
`|W₄⟩ = (|1000⟩ + |0100⟩ + |0010⟩ + |0001⟩) / 2` as a bond-dimension `χ = 2`
MPS staircase of 2-qubit unitaries:

```@example mps_demo
using Guppy
using LinearAlgebra
using Random

function w_state_mps_unitaries(n::Int)
    unitaries = Matrix{ComplexF64}[]
    for k in 1:(n - 1)
        m = n - k + 1
        v0 = ComplexF64[1, 0, 0, 0]
        v2 = ComplexF64[0, sqrt((m - 1) / m), 1 / sqrt(m), 0]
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
        push!(unitaries, hcat(cols[1], cols[3], cols[2], cols[4]))
    end
    return unitaries
end

@guppy function mps_prepare(U_list::Vector{Matrix{ComplexF64}})
    n = length(U_list) + 1
    qs = qubits(n)
    x(qs[1])
    for k in 1:(n - 1)
        unitary2q!(qs[k], qs[k + 1], U_list[k])
    end
    result("w_state", measure(qs))
end

pkg = compile(mps_prepare, w_state_mps_unitaries(4))
res = simulate(pkg; shots = 2000, rng = MersenneTwister(123))
sort(collect(bitstring_counts(res, "w_state")))
```

## Repeat-Until-Success & Helios Native Gates

`Guppy.jl` lowers dynamic loops with per-iteration ancilla allocation and
deallocation directly to HUGR `CFG` blocks, and emits Quantinuum Helios native
operations (`phased_x`, `zz_phase`, `zz_max`, `measure_and_reset`) directly to
`tket.qsystem.helios`:

```@example rus_helios
using Guppy
using Random

@guppy function repeat_until_success()
    target = qubit()
    success = false
    attempts = 0
    while !success
        anc = qubit()
        h(anc)
        t(anc)
        cx(anc, target)
        h(anc)
        success = !measure(anc)
        attempts += 1
        if !success
            reset(target)
        end
    end
    result("attempts", attempts)
    result("target", measure(target))
end

@guppy function helios_native_bell()
    q0 = qubit()
    q1 = qubit()
    phased_x(q0, π / 2, π / 2)
    phased_x(q1, π / 2, π / 2)
    zz_max(q0, q1)
    phased_x(q1, π / 2, 0.0)
    b0 = measure_and_reset(q0)
    b1 = measure_and_reset(q1)
    discard(q0)
    discard(q1)
    result("c0", b0)
    result("c1", b1)
end

rng = MersenneTwister(99)
rus_res = simulate(compile(repeat_until_success); shots = 500, rng = rng)
hel_res = simulate(compile(helios_native_bell); shots = 1000, rng = rng)

(
    rus_mean_attempts = round(mean_result(rus_res, "attempts"); digits = 2),
    helios_bell       = bitstring_counts(hel_res, ["c0", "c1"])
)
```
