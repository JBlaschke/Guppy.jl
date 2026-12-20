"""
    Guppy

A pure-Julia implementation of Quantinuum's Guppy quantum programming language.
Compiles native Julia quantum programs (`@guppy`) and programmatic circuits
(`build_hugr`) into standard Quantinuum HUGR envelopes (`HUGRiHJv)@`
S-expression format with bundled `tket.*` extensions), ready for Quantinuum
Nexus (`QNexus.jl`), Helios, Selene, and local pure-Julia statevector
simulation — with zero Python dependencies.
"""
module Guppy

using Base64: base64encode
using LinearAlgebra: Diagonal, Symmetric, det, diag, dot, eigen, I, kron, norm,
    qr, schur, svd, tr
using Random: AbstractRNG, Random

# 1. HUGR IR, Extension Specs, Serializer & Deserializer
include("hugr/extensions.jl")
include("hugr/types.jl")
include("hugr/ir.jl")
include("hugr/serialize.jl")
include("hugr/deserialize.jl")

# 2. Unitary & Pauli Decompositions (ZYZ, KAK/Cartan SU(4), Pauli Exponentials)
include("decomp.jl")

# 3. @guppy Compiler, Ownership Checker, Builtins & Programmatic Builder
include("compiler/types.jl")
include("compiler/ops.jl")
include("compiler/lowering.jl")
include("compiler/macro.jl")

# 4. Arbitrary Bond-Dimension MPS Compilation & HUGR Passes
include("mps.jl")
include("passes.jl")

# 5. Noise Models, Pure-Julia Simulators, Analytics & Stabilizer Backend
include("noise.jl")
include("simulator.jl")
include("analytics.jl")
include("stabilizer.jl")

# Exports: Core Macros, Compilation, HUGR Serialization, Types & Simulators
export @guppy, compile
export Qubit, QubitSlot, Owned, Angle, SymbolicAngle, Measurement
export halfturns, radians
export GuppyFunction, GuppyCompileError, GuppyOwnershipError
export HUGRValidationError
export HUGRPackage, HUGRModule, validate
export to_str, to_bytes, to_base64, to_sexp
export from_str, from_bytes, from_sexp, read_hugr
export write_hugr, read_hugr_header, nexus_upload_payload
export zyz_decompose, kak_decompose, kak_to_circuit_gates, kak_to_helios_gates
export pauli_exp_gates, embed_isometry, two_level_unitary_gates, mps_to_hugr
export optimize, to_helios
export CircuitBuilder, build_hugr, alloc_qubit!, alloc_qubits!
export h!, x!, y!, z!, s!, sdg!, t!, tdg!, v!, vdg!
export rx!, ry!, rz!, u3!, cx!, cy!, cz!, crz!, toffoli!, ccx!, swap!
export rxx!, ryy!, rzz!
export phased_x!, zz_phase!, zz_max!, helios_rz!, global_phase!
export pauli_exp!, unitary1q!, unitary2q!
export measure!, lazy_measure!, read_measurement!, project_z!
export measure_and_reset!, discard!, reset!, result!
export NoiseModel, HeliosNoiseModel
export SimulationResult, simulate, counts
export bitstring_counts, z_expectation, mean_result
export statevector, expectation, parameter_shift_gradient
export is_clifford, simulate_stabilizer

end # module Guppy
