# Public Quantum Types, Angle Type, Errors, and Compiler IR Values

"""
    Qubit

Marker type for quantum bits inside `@guppy` functions. `Qubit` obeys linear
ownership: every allocated qubit must be consumed (via `measure` or `discard`)
or returned, and cannot be duplicated (no-cloning). In `@guppy` helper function
signatures, `q::Qubit` is borrowed by default; use `q::Owned{Qubit}` for
functions that consume `q`.
"""
struct Qubit end

"""
    Owned{T}

Ownership annotation for `@guppy` helper function parameters indicating that
the callee takes ownership of (and consumes) a linear argument such as
`Owned{Qubit}`.
"""
struct Owned{T} end

"""
    Measurement

Marker type for a lazy quantum measurement handle produced by `lazy_measure(q)`.
Call `read(m)` to obtain the `Bool` outcome.
"""
struct Measurement end

"""
    Angle(halfturns::Float64)

Represents a rotation angle in **half-turns** (matching Quantinuum Guppy's
`angle` type), where `Angle(0.5) == angle(0.5)` corresponds to `π/2` radians
(`1` half-turn = `π` radians).

Note: Rotation gates (`rx`, `ry`, `rz`, `crz`, `rxx`, `ryy`, `rzz`, `phased_x`,
`zz_phase`) accept ordinary `Float64` / `Real` numbers in **radians** (standard
in Julia) as well as `Angle` values in **half-turns**.
"""
struct Angle
    halfturns::Float64
end
Angle(x::Real) = Angle(Float64(x))

"""
    SymbolicAngle(name::AbstractString)

Named symbolic rotation angle lowered to `tket.quantum.symbolic_angle`. Pass
values for symbolic parameters via `params = Dict(name => radians)` when
calling [`simulate`](@ref), [`statevector`](@ref), [`expectation`](@ref), or
[`simulate_stabilizer`](@ref).
"""
struct SymbolicAngle
    name::String
end
SymbolicAngle(name::AbstractString) = SymbolicAngle(String(name))

Base.show(io::IO, s::SymbolicAngle) = print(io, "SymbolicAngle(", repr(s.name), ")")

"""
    halfturns(a::Angle) -> Float64

Return the angle value of `a` in half-turns (`1.0` half-turn = `π` radians).
"""
halfturns(a::Angle) = a.halfturns

"""
    radians(a::Angle) -> Float64

Return the angle value of `a` converted to radians (`halfturns(a) * π`).
"""
radians(a::Angle) = a.halfturns * π

Base.:+(a::Angle, b::Angle) = Angle(a.halfturns + b.halfturns)
Base.:-(a::Angle, b::Angle) = Angle(a.halfturns - b.halfturns)
Base.:-(a::Angle)           = Angle(-a.halfturns)
Base.:*(a::Angle, s::Real)  = Angle(a.halfturns * Float64(s))
Base.:*(s::Real, a::Angle)  = Angle(Float64(s) * a.halfturns)
Base.:/(a::Angle, s::Real)  = Angle(a.halfturns / Float64(s))
Base.:(==)(a::Angle, b::Angle) = a.halfturns == b.halfturns
Base.Float64(a::Angle)         = a.halfturns * π
Base.show(io::IO, a::Angle)    = print(io, "Angle(", a.halfturns, "π)")

# ---------------------------------------------------------------------------
# Compiler Diagnostics
# ---------------------------------------------------------------------------

"""
    GuppyCompileError <: Exception

Exception thrown when `@guppy` compilation fails due to unsupported syntax,
type mismatches, invalid arguments, or undefined bindings.
"""
struct GuppyCompileError <: Exception
    msg::String
    line::Union{LineNumberNode,Nothing}
end
GuppyCompileError(msg::AbstractString) = GuppyCompileError(String(msg), nothing)

function Base.showerror(io::IO, e::GuppyCompileError)
    print(io, "GuppyCompileError: ", e.msg)
    if e.line !== nothing
        print(io, "\n  at ", e.line.file, ":", e.line.line)
    end
end

"""
    GuppyOwnershipError <: Exception

Exception thrown when a `@guppy` program or `build_hugr` block violates linear
quantum ownership rules (use-after-measure, use-after-move, qubit aliasing,
leaked qubits, inconsistent branch ownership, or consuming an outer qubit
inside a `while` loop).
"""
struct GuppyOwnershipError <: Exception
    msg::String
    line::Union{LineNumberNode,Nothing}
end

function GuppyOwnershipError(msg::AbstractString)
    return GuppyOwnershipError(String(msg), nothing)
end

function Base.showerror(io::IO, e::GuppyOwnershipError)
    print(io, "GuppyOwnershipError: ", e.msg)
    if e.line !== nothing
        print(io, "\n  at ", e.line.file, ":", e.line.line)
    end
end

# ---------------------------------------------------------------------------
# @guppy Function Descriptor
# ---------------------------------------------------------------------------

struct GuppyParam
    name::Symbol
    type_expr::Any
    default_expr::Any
    has_default::Bool
end

"""
    GuppyFunction

Compiled descriptor produced by the [`@guppy`](@ref) macro holding the
function name, parameter metadata, optional return type annotation, AST body,
defining module, and source line. Pass it to [`compile`](@ref) or
[`simulate`](@ref).
"""
struct GuppyFunction
    name::Symbol
    params::Vector{GuppyParam}
    return_type_expr::Any
    body::Expr
    mod::Module
    line::Union{LineNumberNode,Nothing}
    locals::Dict{Symbol,Any}
end

function GuppyFunction(
            name::Symbol, params::Vector{GuppyParam}, return_type_expr,
            body::Expr, mod::Module, line::Union{LineNumberNode,Nothing}
        )
    return GuppyFunction(
        name, params, return_type_expr, body, mod, line, Dict{Symbol,Any}()
    )
end

function Base.show(io::IO, f::GuppyFunction)
    ps = join(
        [
            p.type_expr === nothing ? string(p.name) :
                "$(p.name)::$(p.type_expr)"
            for p in f.params
        ],
        ", "
    )
    print(io, "@guppy function $(f.name)($ps)")
end

function (gf::GuppyFunction)(args...)
    throw(GuppyCompileError(
        "Cannot call `@guppy` function `$(gf.name)` directly; " *
        "use `compile($(gf.name), ...)` or `simulate($(gf.name), ...)`",
        gf.line
    ))
end

# ---------------------------------------------------------------------------
# Internal Compiler Staged Values
# ---------------------------------------------------------------------------

abstract type GValue end

"""
Compile-time Julia host value (numbers, vectors, matrices, strings, ranges,
functions).
"""
struct HostVal <: GValue
    val::Any
end

"""
Runtime HUGR SSA wire (Bool, Int64, Float64, Rotation, Measurement, Future).
"""
struct WireVal <: GValue
    wire::Wire
end

"""
    QubitSlot

Linearly owned qubit handle backed by a slot ID in the compiler's slot table.
Returned by [`alloc_qubit!`](@ref) and [`alloc_qubits!`](@ref) and accepted by
[`CircuitBuilder`](@ref) gate and lifecycle operations.
"""
struct QubitSlot <: GValue
    slot::Int
end

"""Sturm-style conjugate-basis (Hadamard-dual) view over an owned QubitSlot."""
struct DualQubit <: GValue
    slot::Int
end

"""
Compile-time-sized mutable register/vector of GValues (e.g. `qubits(n)` or
`[measure(q) for q in qs]`).
"""
mutable struct RegVal <: GValue
    elems::Vector{GValue}
end

"""Compile-time-sized tuple of GValues."""
struct TupleVal <: GValue
    elems::Vector{GValue}
end

"""
Sentinel marking a variable whose linear qubit ownership was moved or consumed.
"""
struct MovedVar <: GValue
    name::Symbol
    reason::String
end

"""Represents nothing / void return."""
const UNIT_VAL = HostVal(nothing)
