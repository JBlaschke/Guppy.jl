# HUGR Type System & Value Constants

abstract type HUGRType end

struct HUGRQubit <: HUGRType end
struct HUGRFloat <: HUGRType end
struct HUGRRotation <: HUGRType end
struct HUGRMeasurement <: HUGRType end

struct HUGRInt <: HUGRType
    log_width::Int
end
const HUGRInt64 = HUGRInt(6)

struct HUGRSum <: HUGRType
    rows::Vector{Vector{HUGRType}}
end
const HUGRUnit = HUGRSum([HUGRType[]])
const HUGRBool = HUGRSum([HUGRType[], HUGRType[]])

struct HUGRFuture <: HUGRType
    elem::HUGRType
end

struct HUGRArray <: HUGRType
    size::Int
    elem::HUGRType
end

struct HUGRFuncType
    inputs::Vector{HUGRType}
    outputs::Vector{HUGRType}
end

# Structural equality & hashing for HUGRType
Base.:(==)(::HUGRQubit, ::HUGRQubit)             = true
Base.:(==)(::HUGRFloat, ::HUGRFloat)             = true
Base.:(==)(::HUGRRotation, ::HUGRRotation)       = true
Base.:(==)(::HUGRMeasurement, ::HUGRMeasurement) = true
Base.:(==)(a::HUGRInt, b::HUGRInt)               = a.log_width == b.log_width
Base.:(==)(a::HUGRFuture, b::HUGRFuture)         = a.elem == b.elem
Base.:(==)(a::HUGRArray, b::HUGRArray)           = a.size == b.size && a.elem == b.elem

function Base.:(==)(a::HUGRSum, b::HUGRSum)
    return length(a.rows) == length(b.rows) &&
        all(a.rows[i] == b.rows[i] for i in eachindex(a.rows))
end

function Base.:(==)(a::HUGRFuncType, b::HUGRFuncType)
    return a.inputs == b.inputs && a.outputs == b.outputs
end

Base.hash(x::HUGRQubit, h::UInt)       = hash(:HUGRQubit, h)
Base.hash(x::HUGRFloat, h::UInt)       = hash(:HUGRFloat, h)
Base.hash(x::HUGRRotation, h::UInt)    = hash(:HUGRRotation, h)
Base.hash(x::HUGRMeasurement, h::UInt) = hash(:HUGRMeasurement, h)
Base.hash(x::HUGRInt, h::UInt)         = hash((:HUGRInt, x.log_width), h)
Base.hash(x::HUGRSum, h::UInt)         = hash((:HUGRSum, x.rows), h)
Base.hash(x::HUGRFuture, h::UInt)      = hash((:HUGRFuture, x.elem), h)
Base.hash(x::HUGRArray, h::UInt)       = hash((:HUGRArray, x.size, x.elem), h)

"""
    is_linear(ty::HUGRType) -> Bool

Returns `true` if values of `ty` obey linear/affine ownership (cannot be
implicitly copied or dropped, e.g. `HUGRQubit`, `HUGRFuture`, `HUGRArray`).
"""
is_linear(::HUGRQubit)       = true
is_linear(::HUGRFloat)       = false
is_linear(::HUGRRotation)    = false
is_linear(::HUGRMeasurement) = false
is_linear(::HUGRInt)         = false
is_linear(s::HUGRSum)        = any(any(is_linear, row) for row in s.rows)
is_linear(::HUGRFuture)      = true
is_linear(::HUGRArray)       = true

function Base.show(io::IO, ::HUGRQubit)
    print(io, "Qubit")
end
function Base.show(io::IO, ::HUGRFloat)
    print(io, "Float64")
end
function Base.show(io::IO, ::HUGRRotation)
    print(io, "Rotation")
end
function Base.show(io::IO, ::HUGRMeasurement)
    print(io, "Measurement")
end
function Base.show(io::IO, t::HUGRInt)
    print(io, "Int", 1 << t.log_width)
end
function Base.show(io::IO, t::HUGRSum)
    if t == HUGRBool
        print(io, "Bool")
    elseif t == HUGRUnit
        print(io, "Unit")
    else
        print(io, "Sum(", t.rows, ")")
    end
end
function Base.show(io::IO, t::HUGRFuture)
    print(io, "Future{", t.elem, "}")
end
function Base.show(io::IO, t::HUGRArray)
    print(io, "Array{", t.elem, ",", t.size, "}")
end

# Type arguments for polymorphic HUGR extension operations
abstract type TypeArg end

struct NatArg <: TypeArg
    n::Int
end

struct StringArg <: TypeArg
    s::String
end

struct TypeTypeArg <: TypeArg
    ty::HUGRType
end

# HUGR Constant Values
abstract type HUGRConst end

struct ConstBool <: HUGRConst
    value::Bool
end

struct ConstUnitSum <: HUGRConst
    n_variants::Int
    tag::Int
end

struct ConstInt <: HUGRConst
    log_width::Int
    value::Int64
end

struct ConstFloat <: HUGRConst
    value::Float64
end

struct ConstRotation <: HUGRConst
    half_turns::Float64
end

const_type(::ConstBool)      = HUGRBool
const_type(c::ConstUnitSum) = HUGRSum([HUGRType[] for _ in 1:c.n_variants])
const_type(c::ConstInt)     = HUGRInt(c.log_width)
const_type(::ConstFloat)    = HUGRFloat()
const_type(::ConstRotation) = HUGRRotation()

# Collect extensions required by a HUGRType
function collect_type_extensions!(exts::Set{String}, ::HUGRQubit)
    push!(exts, "prelude")
end
function collect_type_extensions!(exts::Set{String}, ::HUGRFloat)
    push!(exts, "arithmetic.float.types")
end
function collect_type_extensions!(exts::Set{String}, ::HUGRRotation)
    push!(exts, "tket.rotation")
end
function collect_type_extensions!(exts::Set{String}, ::HUGRMeasurement)
    push!(exts, "tket.measurement")
end
function collect_type_extensions!(exts::Set{String}, ::HUGRInt)
    push!(exts, "arithmetic.int.types")
end
function collect_type_extensions!(exts::Set{String}, s::HUGRSum)
    for row in s.rows
        for t in row
            collect_type_extensions!(exts, t)
        end
    end
end
function collect_type_extensions!(exts::Set{String}, f::HUGRFuture)
    push!(exts, "tket.futures")
    collect_type_extensions!(exts, f.elem)
end
function collect_type_extensions!(exts::Set{String}, a::HUGRArray)
    push!(exts, "collections.array")
    collect_type_extensions!(exts, a.elem)
end
