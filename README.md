# Guppy.jl

[![CI](https://github.com/JBlaschke/Guppy.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JBlaschke/Guppy.jl/actions/workflows/ci.yml)
[![Docs: Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JBlaschke.github.io/Guppy.jl/stable/)
[![Docs: Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JBlaschke.github.io/Guppy.jl/dev/)

A **pure-Julia implementation of Quantinuum's Guppy** quantum programming language that compiles native Julia quantum programs directly into **Quantinuum HUGR envelopes** (`HUGRiHJv)@` `S_EXPRESSION_WITH_EXTS` format) — with **zero Python runtime dependencies** and only Julia standard libraries (`Base64`, `LinearAlgebra`, `Random`).

Designed for **hybrid quantum–HPC workflows** (VQE, QAOA, MPS state preparation, adaptive mid-circuit measurement circuits) and natural Julia quantum DSL idioms inspired by [Sturm.jl](https://github.com/tobiasosborne/Sturm.jl), emitting HUGR packages natively readable by **Quantinuum Nexus** (`QNexus.jl`), **Helios**, **Selene**, **TKET**, and **`hugr-rs`**.

---

## Features

- **Zero-Python Pure-Julia HUGR Compiler & Deserializer**: Emits and parses official HUGR S-expression envelopes (`HUGRiHJv)@`, `read_hugr` / `from_bytes` / `from_str` / `from_sexp`) with only the referenced `tket.*` extensions bundled (`tket.quantum`, `tket.rotation`, `tket.measurement`, `tket.result`, `tket.qsystem.helios`, `tket.futures`, `tket.global_phase`).
- **Compile-Time Linear Ownership Checking**: Enforces quantum linearity (no-cloning, no use-after-move/measure/discard, no leaked qubits, consistent ownership across `if`/`else` branches and `while` loops, borrowed vs. `Owned{Qubit}` subroutine parameters).
- **Real Quantum-Classical Control Flow (`CFG`)**: Mid-circuit measurements driving runtime `if`/`elseif`/`else`, `while` (e.g., Repeat-Until-Success with dynamic ancilla reuse), `for` (including negative/runtime steps), early `return`, `&&`, `||`, classical `Int64`/`Float64`/`Bool` arithmetic, and recursive `@guppy` subroutines (`FuncDefn` + `core.call`).
- **Sturm.jl-Inspired Natural Julia Syntax**: `QBool(false|true|p)`, reversible XOR (`target ⊻= control`, `false ⊻ b`), conjugate-basis views (`dual(q)`, `Bool(dual(q))`, `not!(dual(q))`), and short-circuit conditional ops (`m && not!(c)`).
- **Mathematical Primitives for VQE, QAOA & MPS**:
  - Host-parameterized specialization (`compile(ansatz, θ, U_tensors...)`) and reusable `SymbolicAngle` templates (`symbolic_angle("θ")`).
  - Multi-qubit Pauli exponentials `pauli_exp(qs, "XZY", θ)`.
  - Exact single-qubit ZYZ (`unitary1q!`), optimal 0/1/2/3-CNOT Cartan/KAK (`unitary2q!`, `kak_to_helios_gates`), and arbitrary bond-dimension MPS compilation (`embed_isometry`, `two_level_unitary_gates`, `mps_to_hugr`).
  - Shot-free exact `statevector(pkg)`, `O(2^n)` `expectation(pkg, H)`, and analytical `parameter_shift_gradient`.
- **Optimization & Quantinuum Helios Native Gates**: `optimize(pkg)` peephole pass, `to_helios(pkg)` lowering pass, `phased_x`, `zz_phase`, `zz_max`, `helios_rz`, `global_phase`, `measure_and_reset`.
- **Fast Pure-Julia Simulators & Noise Models**: Prefix-cached `simulate(pkg; shots=1000, params=..., noise=HeliosNoiseModel())` with direct CDF sampling, plus an `O(n²)` Aaronson–Gottesman CHP stabilizer backend (`is_clifford`, `simulate_stabilizer`).
- **Programmatic `CircuitBuilder` API**: `build_hugr(...)` with full gate/measurement parity for library authors building custom DSL or compiler backends targeting HUGR.

---

## Quick Start

### 1. Bell State & HUGR Serialization

```julia
using Guppy

@guppy function bell()
    q0 = qubit()
    q1 = qubit()
    h(q0)
    cx(q0, q1)
    result("c0", measure(q0))
    result("c1", measure(q1))
end

pkg = compile(bell)

# Simulate locally in pure Julia (executes the compiled HUGR IR)
res = simulate(pkg; shots = 1000)
println(bitstring_counts(res, ["c0", "c1"]))

# Serialize to standard HUGR envelope (bytes, string, Base64, or .hugr file)
bytes = to_bytes(pkg)
write_hugr("bell.hugr", pkg)
```

### 2. Sturm.jl-Inspired Quantum Teleportation

```julia
@guppy function teleport(θ::Float64)
    ψ = QBool(false)
    ry(ψ, θ)

    b = QBool(0.5)            # Fair quantum coin |+⟩
    c = false ⊻ b             # Entangled pair via reversible XOR
    b ⊻= ψ                    # Correlate payload with Alice's half

    m_phase = Bool(dual(ψ))   # Conjugate-basis readout (consumes ψ)
    m_value = Bool(b)         # Standard readout (consumes b)

    m_value && not!(c)        # Real mid-circuit conditional (HUGR CFG)
    m_phase && not!(dual(c))  # Conjugate-basis correction (= Z)

    result("bob", measure(c))
end

pkg = compile(teleport, 2π / 3)
res = simulate(pkg; shots = 2000)
println("P(1) = ", mean_result(res, "bob")) # ≈ 0.75
```

### 3. Hybrid VQE & MPS Compilation

Pass native Julia `Vector{Float64}` parameters or `Vector{Matrix{ComplexF64}}` MPS tensors directly to `compile(...)`:

```julia
@guppy function mps_prepare(U_list::Vector{Matrix{ComplexF64}})
    qs = qubits(length(U_list) + 1)
    x(qs[1])
    for k in eachindex(U_list)
        unitary2q!(qs[k], qs[k + 1], U_list[k])  # Exact ≤3-CNOT KAK decomposition
    end
    result("bits", measure(qs))
end

pkg = compile(mps_prepare, U_tensors)
```

See the [`examples/`](examples/) directory for complete runnable scripts:
- [`examples/01_teleportation_sturm.jl`](examples/01_teleportation_sturm.jl) — Classic Guppy vs. Sturm.jl-style teleportation
- [`examples/02_vqe_ising.jl`](examples/02_vqe_ising.jl) — Hybrid pure-Julia VQE loop for the Transverse-Field Ising Model
- [`examples/03_mps_circuit.jl`](examples/03_mps_circuit.jl) — 4-qubit W-state MPS circuit via KAK decomposition
- [`examples/04_repeat_until_success_and_helios.jl`](examples/04_repeat_until_success_and_helios.jl) — Repeat-Until-Success (`while` + nested `if`) and Helios native gates

---

## Linear Ownership Checking

`Guppy.jl` enforces quantum linearity at compile time with clear diagnostics:

- `measure(q); h(q)` → `GuppyOwnershipError` (use-after-measure)
- `p = q; h(q)` → `GuppyOwnershipError` (use-after-move)
- `cx(q, q)` → `GuppyOwnershipError` (aliasing / no-cloning violation)
- `q = qubit(); h(q)` (unmeasured at exit) → `GuppyOwnershipError` (leaked qubit)
- `if m; discard(q); end` → `GuppyOwnershipError` (inconsistent branch ownership)
- Consuming an outer qubit inside `while` → `GuppyOwnershipError`
- Helper functions borrow `q::Qubit` by default; annotate `q::Owned{Qubit}` to transfer ownership.

---

## Quantinuum Nexus (`QNexus.jl`) Integration Contract

`Guppy.jl` produces standard HUGR envelopes (`HUGRiHJv)@`) accepted directly by Quantinuum Nexus's HUGR upload API (`POST /api/hugr/v1beta2`):

```julia
pkg = compile(bell)

# Construct the exact JSON:API payload for `POST https://nexus.quantinuum.com/api/hugr/v1beta2`
payload = nexus_upload_payload(
    pkg;
    name        = "bell_v1",
    project_id  = "<nexus-project-uuid>",
    description = "Compiled natively with Guppy.jl"
)
# `payload["data"]["attributes"]["contents"]` is `to_base64(pkg)`.
```

When building **`QNexus.jl`** on top of `Guppy.jl`:
1. Authenticate against Nexus (`/auth/...`) to obtain Bearer/cookie tokens.
2. `POST /api/hugr/v1beta2` with `nexus_upload_payload(pkg; name, project_id)` → returns `HUGRRef` UUID.
3. `POST /api/jobs/v1beta3` with the `HUGRRef` UUID and a `HeliosConfig` (`Helios-1`, `Helios-1E`, `Helios-1SC`, etc.) to execute shots.
4. Poll job status and fetch `QsysResult` tagged shot streams matching your `result("tag", ...)` calls.

---

## Running Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Documentation

Build the Documenter.jl documentation locally:

```bash
julia --project=docs -e '
    using Pkg
    Pkg.develop(PackageSpec(path = pwd()))
    Pkg.instantiate()
'
julia --project=docs docs/make.jl
```

Generated HTML is written to `docs/build/` (gitignored). Documentation is also built and deployed automatically via `.github/workflows/docs.yml`.
