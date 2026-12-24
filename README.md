# Guppy.jl

[![CI](https://github.com/JBlaschke/Guppy.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JBlaschke/Guppy.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/JBlaschke/Guppy.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JBlaschke/Guppy.jl)
[![Docs: Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JBlaschke.github.io/Guppy.jl/stable/)
[![Docs: Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JBlaschke.github.io/Guppy.jl/dev/)

Guppy.jl is a pure-Julia implementation of Quantinuum's Guppy quantum
programming language. It compiles Julia quantum programs (`@guppy`) and
imperative circuits (`build_hugr`) directly into HUGR envelopes (`HUGRiHJv)@`
`S_EXPRESSION_WITH_EXTS` format) using only the Julia standard library
(`Base64`, `LinearAlgebra`, `Random`). It includes compile-time linear
ownership checking, quantum-classical control flow, and a local pure-Julia
simulator. The syntax is inspired by 
[Strum.jl](https://jblaschke.github.io/Guppy.jl/dev/guides/sturm/), providing
a natural language for expressing quantum circuits.

## Installation

Requires Julia 1.10 or newer. From the Julia REPL:

```julia
using Pkg
Pkg.add(url = "https://github.com/JBlaschke/Guppy.jl")
```

## Example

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

res = simulate(pkg; shots = 1000)
println(bitstring_counts(res, ["c0", "c1"]))

write_hugr("bell.hugr", pkg)
```

## Documentation

See the [documentation](https://JBlaschke.github.io/Guppy.jl/dev/) for guides
on `@guppy` syntax, linear ownership rules, Sturm.jl-style syntax, VQE/MPS and
Helios workflows, HUGR serialization, and the API reference. Runnable scripts
are in [`examples/`](examples/).

## License

Guppy.jl is licensed under the MIT License (see [`LICENSE`](LICENSE)). The
bundled Quantinuum `tket.*` HUGR extension definitions in
`src/hugr/extensions.jl` are derived from `Quantinuum/tket2` and licensed under
the Apache License, Version 2.0 (see [`NOTICE`](NOTICE) and
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)).
