# Getting Started

## Installation

`Guppy.jl` requires **Julia 1.10+** and has zero non-stdlib runtime
dependencies (`Base64`, `LinearAlgebra`, and `Random` only).

From the Julia REPL:

```julia
using Pkg
Pkg.develop(url = "https://github.com/JBlaschke/Guppy.jl.git")
```

For a local checkout:

```julia
using Pkg
Pkg.develop(path = "/path/to/Guppy.jl")
```

## Compiling and Simulating with `@guppy`

Define a quantum program with [`@guppy`](@ref), compile it into a validated
[`HUGRPackage`](@ref) with [`compile`](@ref), and execute it locally with the
built-in pure-Julia HUGR simulator [`simulate`](@ref):

```@example gs_bell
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
println(pkg)

res = simulate(pkg; shots = 1000, rng = MersenneTwister(42))
bitstring_counts(res, ["c0", "c1"])
```

You can also pass a `@guppy` function directly to `simulate(bell; shots = 1000)`
to compile and simulate in one call.

## Imperative Circuits with `build_hugr`

Library authors building custom DSLs, compilers, or variational circuit
generators can skip macros and construct a [`HUGRPackage`](@ref) directly using
[`build_hugr`](@ref) and [`CircuitBuilder`](@ref):

```@example gs_builder
using Guppy
using Random

pkg = build_hugr("ghz3") do cb
    qs = alloc_qubits!(cb, 3)
    h!(cb, qs[1])
    cx!(cb, qs[1], qs[2])
    cx!(cb, qs[2], qs[3])
    result!(cb, "bits", measure!(cb, qs))
end

res = simulate(pkg; shots = 1000, rng = MersenneTwister(42))
bitstring_counts(res, "bits")
```

`build_hugr` enforces the same linear ownership checks as `@guppy` and runs
[`validate`](@ref) before returning `pkg`.

## Writing and Inspecting `.hugr` Envelopes

Serialize any compiled package to disk with [`write_hugr`](@ref) and verify its
10-byte envelope header with [`read_hugr_header`](@ref):

```@example gs_io
using Guppy

pkg = build_hugr("single_x") do cb
    q = alloc_qubit!(cb)
    x!(cb, q)
    result!(cb, "b", measure!(cb, q))
end

mktempdir() do dir
    path = joinpath(dir, "single_x.hugr")
    write_hugr(path, pkg)
    raw = read(path)
    (bytes = length(raw), header = read_hugr_header(raw))
end
```
