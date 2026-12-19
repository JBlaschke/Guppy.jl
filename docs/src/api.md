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
QubitSlot
Owned
Measurement
Angle
SymbolicAngle
halfturns
radians
GuppyCompileError
GuppyOwnershipError
HUGRValidationError
```

## HUGR IR, Serialization & Passes

```@docs
HUGRPackage
HUGRModule
validate
optimize
to_helios
to_str
to_bytes
to_base64
to_sexp
from_str
from_bytes
from_sexp
write_hugr
read_hugr
read_hugr_header
nexus_upload_payload
```

## Unitary, Pauli & MPS Decompositions

```@docs
zyz_decompose
kak_decompose
kak_to_circuit_gates
kak_to_helios_gates
pauli_exp_gates
embed_isometry
two_level_unitary_gates
mps_to_hugr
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
v!
vdg!
rx!
ry!
rz!
u3!
cx!
cy!
cz!
crz!
toffoli!
ccx!
swap!
rxx!
ryy!
rzz!
phased_x!
zz_phase!
zz_max!
helios_rz!
global_phase!
pauli_exp!
unitary1q!
unitary2q!
measure!
lazy_measure!
read_measurement!
project_z!
measure_and_reset!
discard!
reset!
result!
```

## Noise Models, Simulators & Analytics

```@docs
NoiseModel
HeliosNoiseModel
SimulationResult
simulate
statevector
expectation
parameter_shift_gradient
is_clifford
simulate_stabilizer
counts
bitstring_counts
z_expectation
mean_result
```

## Index

```@index
```
