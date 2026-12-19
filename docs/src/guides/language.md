# Language & Linear Ownership

## Defining `@guppy` Programs

[`@guppy`](@ref) supports both standard and short-form Julia function
definitions:

```julia
@guppy function ansatz(θ::Float64)
    q = qubit()
    ry(q, θ)
    result("b", measure(q))
end

@guppy flip_and_measure() = begin
    q = qubit()
    x(q)
    result("b", measure(q))
end
```

Compile-time host parameters (numbers, `Vector{Float64}`,
`Vector{Matrix{ComplexF64}}`, `String`, ranges, etc.) are passed to
[`compile`](@ref) and specialized directly into the emitted HUGR graph:

```julia
pkg = compile(ansatz, π / 3)
```

## Qubit Lifecycle

| Function | Description |
| :--- | :--- |
| `qubit()` | Allocate a fresh linear qubit initialized in `|0⟩`. |
| `qubits(n)` | Allocate a register of `n` qubits (compile-time integer `n`). |
| `QBool(...)` / `qbool(...)` | Sturm-style qubit constructor (see [Sturm.jl-Style Syntax](@ref)). |
| `measure(q)` / `Bool(q)` | Measure and consume `q` in the Z basis, returning `Bool`. |
| `dual_measure(q)` | Measure and consume `q` in the X (Hadamard-dual) basis. |
| `lazy_measure(q)` | Consume `q` and return a lazy [`Measurement`](@ref) handle. |
| `read(m)` | Read the `Bool` outcome from a [`Measurement`](@ref) handle. |
| `project_z(q)` | Mid-circuit Z measurement keeping `q` alive; returns `Bool`. |
| `measure_and_reset(q)` | Helios `LazyMeasureReset` keeping `q` alive in `|0⟩`. |
| `discard(q)` | Free `q` without recording a measurement outcome. |
| `reset(q)` | Reset a live qubit `q` back to `|0⟩`. |

## Built-in Gates

### Standard `tket.quantum` Gates

- **1-qubit Clifford/T**: `h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `v`, `vdg`
- **1-qubit rotations**: `rx(q, θ)`, `ry(q, θ)`, `rz(q, θ)`, `u3(q, θ, ϕ, λ)`
- **2-qubit & multi-qubit**: `cx`, `cy`, `cz`, `crz`, `swap`, `toffoli` / `ccx`,
  `rxx`, `ryy`, `rzz`

### Quantinuum Helios Native Gates

Lowered directly to `tket.qsystem.helios`:

- `phased_x(q, θ, ϕ)`
- `zz_phase(q0, q1, θ)`
- `zz_max(q0, q1)`
- `helios_rz(q, θ)`

### VQE & MPS Primitives

- `pauli_exp(qs, pauli, θ)`: multi-qubit Pauli exponential
  `exp(-i (θ / 2) P)` for a string of `'I'`, `'X'`, `'Y'`, `'Z'` characters.
- `unitary1q!(q, U)`: arbitrary 2×2 matrix via ZYZ decomposition.
- `unitary2q!(q0, q1, U)`: arbitrary 4×4 matrix via exact ≤3-CNOT Cartan/KAK
  decomposition.

## Angles: Radians vs. Half-Turns

Rotation gates accept ordinary Julia `Real` / `Float64` values in **radians**,
[`Angle`](@ref) values measured in **half-turns** (`1.0` half-turn = `π`
radians, matching Quantinuum Guppy's `angle` convention), and named
[`SymbolicAngle`](@ref) parameters via `symbolic_angle("name")` (bound at
simulation time via `params = Dict("name" => rad)`). Convert between units
with [`halfturns`](@ref) and [`radians`](@ref):

```@example lang_angles
using Guppy

a = Angle(0.5)
(halfturns(a), radians(a))
```

## Classical Arithmetic, Results & Control Flow

Inside `@guppy`, classical `Bool`, `Int64`, and `Float64` values lower to HUGR
SSA wires (`arithmetic.int`, `arithmetic.float`, `logic`). Emit tagged shot
outputs with `result("tag", val)` for `Bool`, `Int64`, `Float64`, or fixed
arrays.

Runtime quantum-classical control flow lowers to HUGR `CFG` basic blocks:

- `if` / `elseif` / `else` and ternary `cond ? a : b`
- `while` loops (including dynamic ancilla allocation/deallocation per
  iteration)
- `for` loops (unrolled for compile-time ranges/registers, or lowered to a
  HUGR `while` loop for runtime ranges)
- Short-circuit `&&` and `||`

## Subroutines & Linear Ownership

`@guppy` helper functions compile to HUGR `FuncDefn` + `core.call` (when taking
runtime qubits/wires) or specialize inline (when taking host values or qubit
registers). Parameters typed `q::Qubit` are **borrowed** by default; annotate
`q::Owned{Qubit}` when a helper consumes the qubit:

```julia
@guppy function apply_bell_prep(a::Qubit, b::Qubit)
    h(a)
    cx(a, b)
end

@guppy function consume_qubit(q::Owned{Qubit})
    return measure(q)
end
```

At compile time, `Guppy.jl` enforces strict linear ownership and raises
[`GuppyOwnershipError`](@ref) on any violation:

- Use-after-measure or use-after-discard (`measure(q); h(q)`)
- Use-after-move (`p = q; h(q)`)
- Qubit aliasing / no-cloning (`cx(q, q)`)
- Leaked qubits at function exit (`q = qubit(); h(q)`)
- Inconsistent consumption across `if`/`else` branches
- Consuming an outer qubit inside a `while` loop

```@example lang_ownership
using Guppy

@guppy function double_use()
    q = qubit()
    h(q)
    cx(q, q)
    discard(q)
end

try
    compile(double_use)
catch err
    println(typeof(err))
    println(err)
end
```
