```@meta
CurrentModule = Guppy
```

# API Reference

```@contents
Pages = ["api.md"]
Depth = 2
```

## Module

```@docs
Guppy
```

## Core Macro & Compilation

```@docs
@guppy
compile
GuppyFunction
```

## Quantum Types, Angles & Diagnostics

```@docs
Qubit
Owned
Measurement
Angle
halfturns
radians
GuppyCompileError
GuppyOwnershipError
HUGRValidationError
```

## HUGR IR & Serialization

```@docs
HUGRPackage
HUGRModule
validate
to_str
to_bytes
to_base64
to_sexp
write_hugr
read_hugr_header
nexus_upload_payload
```

## Unitary & Pauli Decompositions

```@docs
zyz_decompose
kak_decompose
kak_to_circuit_gates
pauli_exp_gates
```

## Programmatic `CircuitBuilder` API

```@docs
CircuitBuilder
build_hugr
alloc_qubit!
alloc_qubits!
h!
x!
y!
z!
s!
sdg!
t!
tdg!
rx!
ry!
rz!
cx!
cy!
cz!
phased_x!
zz_phase!
pauli_exp!
unitary1q!
unitary2q!
measure!
discard!
reset!
result!
```

## Pure-Julia HUGR Simulator

```@docs
SimulationResult
simulate
counts
bitstring_counts
z_expectation
mean_result
```

## Index

```@index
```
