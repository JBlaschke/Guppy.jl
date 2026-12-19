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
using LinearAlgebra: Diagonal, Symmetric, det, eigen, I, kron, norm, svd, tr
using Random: AbstractRNG, Random

# 1. HUGR IR, Extension Specs & Envelope Serializer
include("hugr/extensions.jl")
include("hugr/types.jl")
include("hugr/ir.jl")
include("hugr/serialize.jl")

# 2. Unitary & Pauli Decompositions (ZYZ, KAK/Cartan SU(4), Pauli Exponentials)
include("decomp.jl")

# 3. @guppy Compiler, Ownership Checker, Builtins & Programmatic Builder
include("compiler/types.jl")
include("compiler/ops.jl")
include("compiler/lowering.jl")
include("compiler/macro.jl")

# 4. Built-in Pure-Julia Dynamic HUGR Statevector Simulator
include("simulator.jl")

# Exports: Core Macros, Compilation, HUGR Serialization, Types & Simulator
export @guppy, compile
export Qubit, Owned, Angle, Measurement, halfturns, radians
export GuppyFunction, GuppyCompileError, GuppyOwnershipError
export HUGRValidationError
export HUGRPackage, HUGRModule, validate
export to_str, to_bytes, to_base64, to_sexp
export write_hugr, read_hugr_header, nexus_upload_payload
export zyz_decompose, kak_decompose, kak_to_circuit_gates, pauli_exp_gates
export CircuitBuilder, build_hugr, alloc_qubit!, alloc_qubits!
export h!, x!, y!, z!, s!, sdg!, t!, tdg!
export rx!, ry!, rz!, cx!, cy!, cz!
export phased_x!, zz_phase!, pauli_exp!, unitary1q!, unitary2q!
export measure!, discard!, reset!, result!
export SimulationResult, simulate, counts
export bitstring_counts, z_expectation, mean_result

end # module Guppy
