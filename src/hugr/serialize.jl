# Official HUGR Envelope Serialization (S_EXPRESSION_WITH_EXTS, format byte 41)
# Wire-compatible with hugr-rs, Python hugr, tket, selene-hugr-qis-compiler,
# and Quantinuum Nexus.

const HUGR_MAGIC                     = Vector{UInt8}(codeunits("HUGRiHJv"))
const ENVELOPE_FORMAT_MODEL          = UInt8(1)
const ENVELOPE_FORMAT_MODEL_WITH_EXTS = UInt8(2)
const ENVELOPE_FORMAT_SEXP           = UInt8(40)
const ENVELOPE_FORMAT_SEXP_WITH_EXTS = UInt8(41) # ')' in ASCII
const ENVELOPE_FORMAT_JSON           = UInt8(63) # '?' in ASCII
const ENVELOPE_FLAGS_DEFAULT         = UInt8(0x40) # '@' in ASCII (uncompressed)
const ENVELOPE_FLAGS_ZSTD            = UInt8(0x41) # 'A' in ASCII (zstd-compressed)

# Minimal JSON string escaper (zero external dependencies)
function _json_escape(io::IO, s::AbstractString)
    write(io, '"')
    for c in s
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif codepoint(c) < 0x20
            write(io, "\\u", lpad(string(codepoint(c); base = 16), 4, '0'))
        else
            write(io, c)
        end
    end
    write(io, '"')
end

function _json_string(s::AbstractString)
    buf = IOBuffer()
    _json_escape(buf, s)
    return String(take!(buf))
end

# Format Float64 so it ALWAYS parses as a floating-point literal in both JSON
# and HUGR S-expressions.
function _format_float(x::Float64)
    if !isfinite(x)
        error("Non-finite Float64 constant ($x) cannot be serialized to HUGR")
    end
    # Normalize -0.0 to 0.0 to avoid surprises
    val = x == 0.0 ? 0.0 : x
    s = string(val)
    if !occursin('.', s) && !occursin('e', s) && !occursin('E', s)
        s *= ".0"
    end
    return s
end

# Format signed Int64 as two's-complement unsigned 64-bit integer for
# arithmetic.int.const.
function _format_int_unsigned(log_width::Int, val::Int64)
    bits = 1 << log_width
    if bits == 64
        return string(reinterpret(UInt64, val))
    else
        half = Int64(1) << (bits - 1)
        if val < -half || val >= half
            error("Int value $val out of range for $bits-bit signed integer")
        end
        u = val < 0 ? (UInt64(1) << bits) + reinterpret(UInt64, val) : UInt64(val)
        return string(u)
    end
end

# Serialize HUGRType to hugr-model S-expression
function _emit_type(io::IO, ::HUGRQubit)
    write(io, "prelude.qubit")
end

function _emit_type(io::IO, ::HUGRFloat)
    v = ALL_EXTENSION_VERSIONS["arithmetic.float.types"]
    write(io, "arithmetic.float.types.float64@", v)
end

function _emit_type(io::IO, ::HUGRRotation)
    v = ALL_EXTENSION_VERSIONS["tket.rotation"]
    write(io, "tket.rotation.rotation@", v)
end

function _emit_type(io::IO, ::HUGRMeasurement)
    v = ALL_EXTENSION_VERSIONS["tket.measurement"]
    write(io, "tket.measurement.Measurement@", v)
end

function _emit_type(io::IO, t::HUGRInt)
    v = ALL_EXTENSION_VERSIONS["arithmetic.int.types"]
    print(io, "(arithmetic.int.types.int@", v, ' ', t.log_width, ')')
end

function _emit_type(io::IO, t::HUGRSum)
    write(io, "(core.adt [")
    for (i, row) in enumerate(t.rows)
        i > 1 && write(io, ' ')
        _emit_type_list(io, row)
    end
    write(io, "])")
end

function _emit_type(io::IO, t::HUGRFuture)
    v = ALL_EXTENSION_VERSIONS["tket.futures"]
    write(io, "(tket.futures.Future@", v, ' ')
    _emit_type(io, t.elem)
    write(io, ')')
end

function _emit_type(io::IO, t::HUGRArray)
    v = ALL_EXTENSION_VERSIONS["collections.array"]
    print(io, "(collections.array.array@", v, ' ', t.size, ' ')
    _emit_type(io, t.elem)
    write(io, ')')
end

function _emit_type_list(io::IO, tys::Vector{HUGRType})
    write(io, '[')
    for (i, t) in enumerate(tys)
        i > 1 && write(io, ' ')
        _emit_type(io, t)
    end
    write(io, ']')
end

function _emit_fn_sig(
            io::IO, in_types::Vector{HUGRType}, out_types::Vector{HUGRType}
        )
    write(io, "(core.fn ")
    _emit_type_list(io, in_types)
    write(io, ' ')
    _emit_type_list(io, out_types)
    write(io, ')')
end

function _emit_wire_list(io::IO, wires::Vector{Wire})
    write(io, '[')
    for (i, w) in enumerate(wires)
        i > 1 && write(io, ' ')
        print(io, "%_", w.id)
    end
    write(io, ']')
end

function _emit_ctrl_list(io::IO, ctrls::Vector{Int})
    write(io, '[')
    for (i, c) in enumerate(ctrls)
        i > 1 && write(io, ' ')
        print(io, "%_", c)
    end
    write(io, ']')
end

function _emit_type_arg(io::IO, a::NatArg)
    write(io, string(a.n))
end

function _emit_type_arg(io::IO, a::StringArg)
    _json_escape(io, a.s)
end

function _emit_type_arg(io::IO, a::TypeTypeArg)
    _emit_type(io, a.ty)
end

function _emit_const_term(io::IO, c::ConstBool)
    tag = c.value ? 1 : 0
    print(io, "(core.const.adt [[] []] [] ", tag, " (tuple))")
end

function _emit_const_term(io::IO, c::ConstUnitSum)
    write(io, "(core.const.adt [")
    for i in 1:c.n_variants
        i > 1 && write(io, ' ')
        write(io, "[]")
    end
    print(io, "] [] ", c.tag, " (tuple))")
end

function _emit_const_term(io::IO, c::ConstInt)
    unsigned = _format_int_unsigned(c.log_width, c.value)
    print(io, "(arithmetic.int.const ", c.log_width, ' ', unsigned, ')')
end

function _emit_const_term(io::IO, c::ConstFloat)
    write(io, "(arithmetic.float.const_f64 ", _format_float(c.value), ')')
end

function _emit_const_term(io::IO, c::ConstRotation)
    v = ALL_EXTENSION_VERSIONS["tket.rotation"]
    ht = _format_float(c.half_turns)
    inner_json = "{\"c\":\"ConstRotation\",\"v\":{\"half_turns\":" * ht * "}}"
    write(io, "(compat.const_json tket.rotation.rotation@", v, ' ')
    _json_escape(io, inner_json)
    write(io, ')')
end

function _emit_indent(io::IO, depth::Int)
    for _ in 1:depth
        write(io, "  ")
    end
end

function _emit_dfg(
            io::IO, dfg::DFGRegion, depth::Int;
            omit_empty_ports::Bool = false
        )
    _emit_indent(io, depth)
    write(io, "(dfg")
    if !(omit_empty_ports && isempty(dfg.inputs) && isempty(dfg.outputs))
        write(io, ' ')
        _emit_wire_list(io, dfg.inputs)
        write(io, ' ')
        _emit_wire_list(io, dfg.outputs)
    end
    write(io, '\n')
    _emit_indent(io, depth + 1)
    write(io, "(signature ")
    _emit_fn_sig(io, dfg.in_types, dfg.out_types)
    write(io, ')')

    if dfg.input_order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.input_key ", dfg.input_order_key, "))")
    end
    if dfg.output_order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.output_key ", dfg.output_order_key, "))")
    end
    for (src, dst) in dfg.order_edges
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.order ", src, ' ', dst, "))")
    end

    for node in dfg.nodes
        write(io, '\n')
        _emit_node(io, node, depth + 1)
    end
    write(io, ')')
end

function _emit_node(io::IO, node::ExtOpNode, depth::Int)
    _emit_indent(io, depth)
    ver = ALL_EXTENSION_VERSIONS[node.extension]
    qname = string(node.extension, '.', node.name, '@', ver)
    write(io, '(')
    if isempty(node.args)
        write(io, qname)
    else
        write(io, '(', qname)
        for a in node.args
            write(io, ' ')
            _emit_type_arg(io, a)
        end
        write(io, ')')
    end
    write(io, ' ')
    _emit_wire_list(io, node.inputs)
    write(io, ' ')
    _emit_wire_list(io, node.outputs)
    write(io, '\n')
    _emit_indent(io, depth + 1)
    write(io, "(signature ")
    _emit_fn_sig(io, node.in_types, node.out_types)
    write(io, ')')
    if node.order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.key ", node.order_key, "))")
    end
    write(io, ')')
end

function _emit_node(io::IO, node::LoadConstNode, depth::Int)
    ct = const_type(node.value)
    _emit_indent(io, depth)
    write(io, "((core.load_const ")
    _emit_type(io, ct)
    write(io, ' ')
    _emit_const_term(io, node.value)
    print(io, ") [] [%_", node.output.id, "]\n")
    _emit_indent(io, depth + 1)
    write(io, "(signature ")
    _emit_fn_sig(io, HUGRType[], HUGRType[ct])
    write(io, ')')
    if node.order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.key ", node.order_key, "))")
    end
    write(io, ')')
end

function _emit_node(io::IO, node::CallNode, depth::Int)
    _emit_indent(io, depth)
    write(io, "((core.call ")
    _emit_type_list(io, node.in_types)
    write(io, ' ')
    _emit_type_list(io, node.out_types)
    print(io, ' ', node.func_sym, ") ")
    _emit_wire_list(io, node.inputs)
    write(io, ' ')
    _emit_wire_list(io, node.outputs)
    write(io, '\n')
    _emit_indent(io, depth + 1)
    write(io, "(signature ")
    _emit_fn_sig(io, node.in_types, node.out_types)
    write(io, ')')
    if node.order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.key ", node.order_key, "))")
    end
    write(io, ')')
end

function _emit_node(io::IO, node::CFGNode, depth::Int)
    _emit_indent(io, depth)
    write(io, "(cfg ")
    _emit_wire_list(io, node.inputs)
    write(io, ' ')
    _emit_wire_list(io, node.outputs)
    write(io, '\n')
    _emit_indent(io, depth + 1)
    write(io, "(signature ")
    _emit_fn_sig(io, node.in_types, node.out_types)
    write(io, ')')
    if node.order_key !== nothing
        write(io, '\n')
        _emit_indent(io, depth + 1)
        print(io, "(meta (core.order_hint.key ", node.order_key, "))")
    end
    write(io, '\n')
    _emit_indent(io, depth + 1)
    print(io, "(cfg [%_", node.entry_ctrl, "] [%_", node.exit_ctrl, "]\n")
    _emit_indent(io, depth + 2)
    write(io, "(signature (core.ctrl [")
    _emit_type_list(io, node.in_types)
    write(io, "] [")
    _emit_type_list(io, node.out_types)
    write(io, "]))")

    for block in node.blocks
        write(io, '\n')
        _emit_indent(io, depth + 2)
        print(io, "(block [%_", block.ctrl_in, "] ")
        _emit_ctrl_list(io, block.ctrl_outs)
        write(io, '\n')
        _emit_indent(io, depth + 3)
        write(io, "(signature (core.ctrl [")
        _emit_type_list(io, block.in_types)
        write(io, "] [")
        for (i, bt) in enumerate(block.branch_types)
            i > 1 && write(io, ' ')
            _emit_type_list(io, bt)
        end
        write(io, "]))\n")
        _emit_dfg(io, block.dfg, depth + 3)
        write(io, ')')
    end
    write(io, "))")
end

function _emit_func(io::IO, f::FuncDefn)
    vis = f.public ? "public" : "private"
    write(io, "(define-func ", vis, ' ', f.sym, ' ')
    _emit_fn_sig(io, f.in_types, f.out_types)
    write(io, '\n')
    if f.entrypoint
        write(io, "  (meta core.entrypoint)\n")
    else
        write(io, "  (meta (core.title ")
        _json_escape(io, f.title)
        write(io, "))\n")
    end
    _emit_dfg(io, f.body, 1; omit_empty_ports = true)
    write(io, ")\n")
end

"""
    to_sexp(pkg::HUGRPackage) -> String

Serialize only the `hugr-model` S-expression body of `pkg` (without envelope
header or bundled extension JSON). Useful for debugging and inspecting compiled
HUGR IR.
"""
function to_sexp(pkg::HUGRPackage)
    used_exts = collect_used_extensions(pkg)
    io = IOBuffer()
    write(io, "(hugr 0)\n\n(mod)\n\n")

    gen_name = _json_string(pkg.generator_name)
    gen_ver  = _json_string(pkg.generator_version)
    gen_json = "{\"name\":" * gen_name * ",\"version\":" * gen_ver * "}"
    write(io, "(meta (compat.meta_json \"core.generator\" ")
    _json_escape(io, gen_json)
    write(io, "))\n\n")

    used_io = IOBuffer()
    write(used_io, '[')
    first = true
    for ext_name in sort!(collect(used_exts))
        first || write(used_io, ',')
        first = false
        ver = ALL_EXTENSION_VERSIONS[ext_name]
        write(used_io, "{\"name\":")
        _json_escape(used_io, ext_name)
        write(used_io, ",\"version\":")
        _json_escape(used_io, ver)
        write(used_io, '}')
    end
    write(used_io, ']')
    write(io, "(meta (compat.meta_json \"core.used_extensions\" ")
    _json_escape(io, String(take!(used_io)))
    write(io, "))\n\n")

    write(io, "(meta (compat.meta_json \"name\" ")
    _json_escape(io, _json_string(pkg.mod.name))
    write(io, "))\n\n")

    for (i, f) in enumerate(pkg.mod.functions)
        i > 1 && write(io, '\n')
        _emit_func(io, f)
    end
    return String(take!(io))
end

"""
    to_str(pkg::HUGRPackage; validate_pkg::Bool = true) -> String

Serialize `pkg` to a standard ASCII HUGR envelope string
(`EnvelopeFormat.S_EXPRESSION_WITH_EXTS`, header `HUGRiHJv)@`). Readable
natively by `hugr-rs`, Python `hugr`, `tket`, `selene`, and Quantinuum Nexus.
"""
function to_str(pkg::HUGRPackage; validate_pkg::Bool = true)
    validate_pkg && validate(pkg)
    used_exts = collect_used_extensions(pkg)

    io = IOBuffer()
    # 10-byte HUGR envelope header: magic (8) + format=41 (1) + flags=0x40 (1)
    write(io, HUGR_MAGIC)
    write(io, ENVELOPE_FORMAT_SEXP_WITH_EXTS)
    write(io, ENVELOPE_FLAGS_DEFAULT)

    # JSON array of bundled non-core extensions referenced by this package
    write(io, '[')
    first = true
    for ext_name in BUNDLED_EXTENSION_ORDER
        if ext_name in used_exts
            first || write(io, ',')
            first = false
            write(io, BUNDLED_EXTENSION_JSON[ext_name])
        end
    end
    write(io, ']')

    # S-expression hugr-model
    write(io, to_sexp(pkg))
    return String(take!(io))
end

"""
    to_bytes(pkg::HUGRPackage; validate_pkg::Bool = true) -> Vector{UInt8}

Serialize `pkg` to a standard HUGR envelope byte vector (`Vector{UInt8}`),
ready for writing to disk or Base64-encoding for Quantinuum Nexus
(`POST /api/hugr/v1beta2`).
"""
function to_bytes(pkg::HUGRPackage; validate_pkg::Bool = true)
    return Vector{UInt8}(codeunits(to_str(pkg; validate_pkg)))
end

"""
    to_base64(pkg::HUGRPackage; validate_pkg::Bool = true) -> String

Serialize `pkg` to a Base64-encoded HUGR envelope string — the exact
`data.attributes.contents` field accepted by Quantinuum Nexus
(`POST /api/hugr/v1beta2`).
"""
function to_base64(pkg::HUGRPackage; validate_pkg::Bool = true)
    return base64encode(to_bytes(pkg; validate_pkg))
end

"""
    write_hugr(path::AbstractString, pkg::HUGRPackage; validate_pkg::Bool = true)

Write `pkg` as a HUGR envelope file to `path` (conventionally `.hugr`).
"""
function write_hugr(
            path::AbstractString, pkg::HUGRPackage;
            validate_pkg::Bool = true
        )
    bytes = to_bytes(pkg; validate_pkg)
    open(path, "w") do io
        write(io, bytes)
    end
    return path
end

"""
    read_hugr_header(data::AbstractVector{UInt8}) -> NamedTuple
    read_hugr_header(path::AbstractString) -> NamedTuple

Parse and validate the 10-byte HUGR envelope header, returning `(format, zstd)`.
"""
function read_hugr_header(data::AbstractVector{UInt8})
    if length(data) < 10
        error(
            "Invalid HUGR envelope: expected at least 10 bytes, " *
            "got $(length(data))"
        )
    end
    data[1:8] == HUGR_MAGIC || error("Invalid HUGR envelope magic header")
    fmt   = data[9]
    flags = data[10]
    zstd  = (flags & 0x01) != 0
    return (format = fmt, zstd = zstd)
end

function read_hugr_header(path::AbstractString)
    hdr = open(path, "r") do io
        read(io, 10)
    end
    return read_hugr_header(hdr)
end

"""
    nexus_upload_payload(pkg::HUGRPackage; name, project_id, ...) -> Dict

Construct the exact JSON:API request body expected by Quantinuum Nexus
`POST /api/hugr/v1beta2` for uploading a compiled HUGR program (designed for
`QNexus.jl`).
"""
function nexus_upload_payload(
            pkg::HUGRPackage;
            name::AbstractString,
            project_id::AbstractString,
            description::Union{AbstractString,Nothing} = nothing,
            properties::Union{Dict{String,<:Any},Nothing} = nothing
        )
    attributes = Dict{String,Any}(
        "contents"   => to_base64(pkg),
        "name"       => String(name),
        "properties" => properties === nothing ?
            Dict{String,Any}() : properties
    )
    if description !== nothing
        attributes["description"] = String(description)
    end
    return Dict{String,Any}(
        "data" => Dict{String,Any}(
            "attributes" => attributes,
            "relationships" => Dict{String,Any}(
                "project" => Dict{String,Any}(
                    "data" => Dict{String,Any}(
                        "id"   => String(project_id),
                        "type" => "project"
                    )
                )
            ),
            "type" => "hugr"
        )
    )
end
