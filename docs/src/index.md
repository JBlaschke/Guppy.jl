# Guppy.jl

A **pure-Julia implementation of Quantinuum's Guppy** quantum programming
language. `Guppy.jl` compiles native Julia quantum programs (`@guppy`) and
imperative circuits (`build_hugr`) directly into standard **Quantinuum HUGR
envelopes** (`HUGRiHJv)@` `S_EXPRESSION_WITH_EXTS` format) — with **zero Python
runtime dependencies** and only Julia standard libraries (`Base64`,
`LinearAlgebra`, `Random`).

Designed for **hybrid quantum–HPC workflows** (VQE, QAOA, MPS state preparation,
and adaptive mid-circuit measurement circuits) and natural Julia quantum idioms
inspired by [Sturm.jl](https://github.com/tobiasosborne/Sturm.jl), `Guppy.jl`
emits HUGR packages readable by **Quantinuum Nexus** (`QNexus.jl`), **Helios**,
**Selene**, **TKET**, and **`hugr-rs`**.

## Key Features

- **Zero-Python HUGR Compiler**: Emits HUGR S-expression envelopes bundling only
  the referenced `tket.*` extensions (`tket.quantum`, `tket.rotation`,
  `tket.measurement`, `tket.result`, `tket.qsystem.helios`, `tket.futures`,
  `tket.global_phase`).
- **Compile-Time Linear Ownership Checking**: Rejects cloning/aliasing,
  use-after-move/measure/discard, leaked qubits, inconsistent `if`/`else`
  branch ownership, and outer-qubit consumption in `while` loops.
- **Quantum-Classical Control Flow (`CFG`)**: Mid-circuit measurements drive
  runtime `if`/`elseif`/`else`, `while`, `for`, `&&`, `||`, classical
  `Int64`/`Float64`/`Bool` arithmetic, and `@guppy` subroutines.
- **Sturm.jl-Inspired Julia Syntax**: `QBool`, reversible XOR
  (`target ⊻= control`, `false ⊻ b`), conjugate-basis views (`dual(q)`,
  `Bool(dual(q))`, `not!(dual(q))`), and short-circuit `cond && op`.
- **VQE, MPS & Helios Primitives**: Host-parameterized specialization
  (`compile(f, θ, U_list...)`), multi-qubit `pauli_exp`, exact ZYZ (`unitary1q!`)
  and ≤3-CNOT Cartan/KAK (`unitary2q!`) decompositions, and Helios native gates
  (`phased_x`, `zz_phase`, `zz_max`, `measure_and_reset`).
- **Built-in Pure-Julia HUGR Simulator**: [`simulate`](@ref) executes compiled
  HUGR IR directly with dynamic qubit allocation and deallocation.

## Quick Example

```@example home_bell
using Guppy
using Random

@guppy function bell()
    q0 = qubit()
    q1 = qubit()
    h(q0)
    cx(q0, q1)
    result("c0", measure(q0))
    result("c1", measure(q1))
end

pkg = compile(bell)
res = simulate(pkg; shots = 1000, rng = MersenneTwister(42))
bitstring_counts(res, ["c0", "c1"])
```

## Documentation Map

- [Getting Started](@ref): Installation, `@guppy` vs. `build_hugr`, simulation,
  and `.hugr` file I/O.
- [Language & Linear Ownership](@ref): Full `@guppy` syntax, built-in gates,
  angles, control flow, subroutines, and ownership rules.
- [Sturm.jl-Style Syntax](@ref): Reversible XOR, `QBool`, conjugate-basis
  views, and teleportation comparison.
- [VQE, MPS & Helios](@ref): Parameterized VQE circuits, KAK/ZYZ synthesis for
  MPS states, Repeat-Until-Success loops, and Helios native gates.
- [HUGR Format & QNexus.jl](@ref): Envelope format, extension bundling,
  serialization helpers, and the Quantinuum Nexus upload contract.
- [API Reference](@ref): Docstrings for all exported symbols.
