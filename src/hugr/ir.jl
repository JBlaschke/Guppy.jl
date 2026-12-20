# Core HUGR IR Graph & Validation

struct Wire
    id::Int
    ty::HUGRType
end

abstract type DFGNode end

mutable struct ExtOpNode <: DFGNode
    extension::String
    name::String
    args::Vector{TypeArg}
    inputs::Vector{Wire}
    outputs::Vector{Wire}
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    order_key::Union{Int,Nothing}
end

mutable struct LoadConstNode <: DFGNode
    value::HUGRConst
    output::Wire
    order_key::Union{Int,Nothing}
end

mutable struct CallNode <: DFGNode
    func_sym::String
    inputs::Vector{Wire}
    outputs::Vector{Wire}
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    order_key::Union{Int,Nothing}
end

mutable struct DFGRegion
    inputs::Vector{Wire}
    outputs::Vector{Wire}
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    nodes::Vector{DFGNode}
    input_order_key::Union{Int,Nothing}
    output_order_key::Union{Int,Nothing}
    order_edges::Vector{Tuple{Int,Int}}
end

function DFGRegion(
            in_types::Vector{HUGRType}, out_types::Vector{HUGRType},
            inputs::Vector{Wire}
        )
    return DFGRegion(
        inputs, Wire[], in_types, out_types,
        DFGNode[], nothing, nothing, Tuple{Int,Int}[]
    )
end

mutable struct BasicBlock
    ctrl_in::Int
    ctrl_outs::Vector{Int}
    in_types::Vector{HUGRType}
    branch_types::Vector{Vector{HUGRType}}
    dfg::DFGRegion
end

mutable struct CFGNode <: DFGNode
    inputs::Vector{Wire}
    outputs::Vector{Wire}
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    entry_ctrl::Int
    exit_ctrl::Int
    blocks::Vector{BasicBlock}
    order_key::Union{Int,Nothing}
end

mutable struct FuncDefn
    sym::String
    title::String
    public::Bool
    entrypoint::Bool
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    body::DFGRegion
end

"""
    HUGRModule

Container for a named collection of compiled HUGR `FuncDefn` definitions
within a [`HUGRPackage`](@ref).
"""
mutable struct HUGRModule
    name::String
    functions::Vector{FuncDefn}
end

"""
    HUGRPackage(mod::HUGRModule; generator_name = "Guppy.jl", generator_version = "0.1.0")

Self-contained compiled HUGR package wrapping a [`HUGRModule`](@ref) along with
generator metadata. Validate with [`validate`](@ref), serialize with
[`to_bytes`](@ref) / [`to_str`](@ref) / [`to_base64`](@ref) /
[`write_hugr`](@ref), or execute with [`simulate`](@ref).
"""
struct HUGRPackage
    mod::HUGRModule
    generator_name::String
    generator_version::String
end

function HUGRPackage(
            mod::HUGRModule;
            generator_name::String    = "Guppy.jl",
            generator_version::String = let v = pkgversion(@__MODULE__)
                v === nothing ? "0.1.0" : string(v)
            end
        )
    return HUGRPackage(mod, generator_name, generator_version)
end

function Base.show(io::IO, pkg::HUGRPackage)
    n_funcs = length(pkg.mod.functions)
    ep      = findfirst(f -> f.entrypoint, pkg.mod.functions)
    ep_name = ep === nothing ? "<none>" : pkg.mod.functions[ep].sym
    n_ops   = sum(count_ops(f.body) for f in pkg.mod.functions; init = 0)
    print(
        io,
        "HUGRPackage(module=$(repr(pkg.mod.name)), " *
        "entrypoint=$(repr(ep_name)), functions=$n_funcs, ops=$n_ops)"
    )
end

function count_ops(dfg::DFGRegion)
    n = 0
    for node in dfg.nodes
        if node isa CFGNode
            n += 1
            for b in node.blocks
                n += count_ops(b.dfg)
            end
        else
            n += 1
        end
    end
    return n
end

"""
    collect_used_extensions(pkg::HUGRPackage) -> Set{String}

Compute the transitive closure of all HUGR extensions referenced by `pkg`.
"""
function collect_used_extensions(pkg::HUGRPackage)
    exts = Set{String}()
    for f in pkg.mod.functions
        for t in f.in_types
            collect_type_extensions!(exts, t)
        end
        for t in f.out_types
            collect_type_extensions!(exts, t)
        end
        _collect_dfg_exts!(exts, f.body)
    end
    # Transitive dependency closure
    changed = true
    while changed
        changed = false
        for e in collect(exts)
            deps = get(EXTENSION_DEPS, e, String[])
            for d in deps
                if !(d in exts)
                    push!(exts, d)
                    changed = true
                end
            end
        end
    end
    return exts
end

function _collect_dfg_exts!(exts::Set{String}, dfg::DFGRegion)
    for t in dfg.in_types
        collect_type_extensions!(exts, t)
    end
    for t in dfg.out_types
        collect_type_extensions!(exts, t)
    end
    for node in dfg.nodes
        if node isa ExtOpNode
            push!(exts, node.extension)
            for a in node.args
                if a isa TypeTypeArg
                    collect_type_extensions!(exts, a.ty)
                end
            end
            for t in node.in_types
                collect_type_extensions!(exts, t)
            end
            for t in node.out_types
                collect_type_extensions!(exts, t)
            end
        elseif node isa LoadConstNode
            collect_type_extensions!(exts, const_type(node.value))
        elseif node isa CallNode
            for t in node.in_types
                collect_type_extensions!(exts, t)
            end
            for t in node.out_types
                collect_type_extensions!(exts, t)
            end
        elseif node isa CFGNode
            for t in node.in_types
                collect_type_extensions!(exts, t)
            end
            for t in node.out_types
                collect_type_extensions!(exts, t)
            end
            for b in node.blocks
                for t in b.in_types
                    collect_type_extensions!(exts, t)
                end
                for bt in b.branch_types
                    for t in bt
                        collect_type_extensions!(exts, t)
                    end
                end
                _collect_dfg_exts!(exts, b.dfg)
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Stateful Wire & Order-Key Allocator + Builder Helpers
# ---------------------------------------------------------------------------

mutable struct WireAllocator
    next_wire::Int
    next_order_key::Int
end
WireAllocator() = WireAllocator(1, 1)

function fresh_wire!(alloc::WireAllocator, ty::HUGRType)
    id = alloc.next_wire
    alloc.next_wire += 1
    return Wire(id, ty)
end

function fresh_ctrl!(alloc::WireAllocator)
    id = alloc.next_wire
    alloc.next_wire += 1
    return id
end

function fresh_order_key!(alloc::WireAllocator)
    k = alloc.next_order_key
    alloc.next_order_key += 1
    return k
end

"""
    DFGBuilder

Low-level builder for constructing a `DFGRegion` with automatic order-edge
threading for side-effecting operations (qubit allocation, measurement, results,
calls, CFGs).
"""
mutable struct DFGBuilder
    alloc::WireAllocator
    dfg::DFGRegion
    last_order_key::Union{Int,Nothing}
end

function DFGBuilder(
            alloc::WireAllocator,
            in_types::Vector{HUGRType}, out_types::Vector{HUGRType}
        )
    inputs = Wire[fresh_wire!(alloc, t) for t in in_types]
    dfg = DFGRegion(in_types, out_types, inputs)
    return DFGBuilder(alloc, dfg, nothing)
end

function _attach_order!(b::DFGBuilder)
    if b.dfg.input_order_key === nothing
        in_k = fresh_order_key!(b.alloc)
        b.dfg.input_order_key = in_k
        b.last_order_key = in_k
    end
    k = fresh_order_key!(b.alloc)
    push!(b.dfg.order_edges, (b.last_order_key::Int, k))
    b.last_order_key = k
    return k
end

function emit_ext!(
            b::DFGBuilder, extension::String, name::String,
            inputs::Vector{Wire}, out_types::Vector{HUGRType};
            args::Vector{TypeArg} = TypeArg[],
            ordered::Bool         = false
        )
    in_types = HUGRType[w.ty for w in inputs]
    outputs  = Wire[fresh_wire!(b.alloc, t) for t in out_types]
    ok       = ordered ? _attach_order!(b) : nothing
    push!(b.dfg.nodes, ExtOpNode(
        extension, name, args, inputs, outputs, in_types, out_types, ok
    ))
    return outputs
end

function emit_const!(b::DFGBuilder, val::HUGRConst)
    w = fresh_wire!(b.alloc, const_type(val))
    push!(b.dfg.nodes, LoadConstNode(val, w, nothing))
    return w
end

function emit_call!(
            b::DFGBuilder, func_sym::String,
            inputs::Vector{Wire}, out_types::Vector{HUGRType};
            ordered::Bool = true
        )
    in_types = HUGRType[w.ty for w in inputs]
    outputs  = Wire[fresh_wire!(b.alloc, t) for t in out_types]
    ok       = ordered ? _attach_order!(b) : nothing
    push!(b.dfg.nodes, CallNode(
        func_sym, inputs, outputs, in_types, out_types, ok
    ))
    return outputs
end

function emit_cfg!(
            b::DFGBuilder, inputs::Vector{Wire}, out_types::Vector{HUGRType},
            entry_ctrl::Int, exit_ctrl::Int, blocks::Vector{BasicBlock};
            ordered::Bool = true
        )
    in_types = HUGRType[w.ty for w in inputs]
    outputs  = Wire[fresh_wire!(b.alloc, t) for t in out_types]
    ok       = ordered ? _attach_order!(b) : nothing
    push!(b.dfg.nodes, CFGNode(
        inputs, outputs, in_types, out_types,
        entry_ctrl, exit_ctrl, blocks, ok
    ))
    return outputs
end

function finish_dfg!(b::DFGBuilder, outputs::Vector{Wire})
    if length(outputs) != length(b.dfg.out_types)
        n_exp = length(b.dfg.out_types)
        n_got = length(outputs)
        error("DFG output arity mismatch: expected $n_exp, got $n_got")
    end
    for (i, (w, expected)) in enumerate(zip(outputs, b.dfg.out_types))
        if w.ty != expected
            error("DFG output $i type mismatch: expected $expected, got $(w.ty)")
        end
    end
    b.dfg.outputs = outputs
    if b.last_order_key !== nothing
        out_k = fresh_order_key!(b.alloc)
        b.dfg.output_order_key = out_k
        push!(b.dfg.order_edges, (b.last_order_key::Int, out_k))
    end
    return b.dfg
end

# ---------------------------------------------------------------------------
# HUGR Structural & Linearity Validator
# ---------------------------------------------------------------------------

"""
    HUGRValidationError <: Exception

Exception thrown by [`validate`](@ref) when a [`HUGRPackage`](@ref) fails
structural, type, linearity, or control-flow validation.
"""
struct HUGRValidationError <: Exception
    msg::String
end

function Base.showerror(io::IO, e::HUGRValidationError)
    print(io, "HUGRValidationError: ", e.msg)
end

const _HUGR_SYM_RE = r"^[A-Za-z_][A-Za-z0-9_.-]*$"

function max_wire_id(pkg::HUGRPackage)::Int
    m = 0
    for f in pkg.mod.functions
        m = max(m, _max_wire_id_dfg(f.body))
    end
    return m
end

function _max_wire_id_dfg(dfg::DFGRegion)::Int
    m = 0
    for w in dfg.inputs
        m = max(m, w.id)
    end
    for node in dfg.nodes
        if node isa ExtOpNode || node isa CallNode
            for w in node.outputs
                m = max(m, w.id)
            end
        elseif node isa LoadConstNode
            m = max(m, node.output.id)
        elseif node isa CFGNode
            for w in node.outputs
                m = max(m, w.id)
            end
            for b in node.blocks
                m = max(m, _max_wire_id_dfg(b.dfg))
            end
        end
    end
    return m
end

"""
    validate(pkg::HUGRPackage) -> Bool

Validate a `HUGRPackage`: checks entrypoint existence, function call signatures,
wire scoping, port type consistency, strict linearity of linear types (`Qubit`,
`Future`, `Array` — every produced linear wire must be consumed exactly once),
and CFG block connectivity and signature matching. Throws `HUGRValidationError`
on failure.
"""
function validate(pkg::HUGRPackage)
    funcs = Dict{String,FuncDefn}()
    ep_count = 0
    for f in pkg.mod.functions
        if !occursin(_HUGR_SYM_RE, f.sym)
            throw(HUGRValidationError(
                "Invalid HUGR function symbol $(repr(f.sym)); " *
                "expected ASCII identifier matching $_HUGR_SYM_RE"
            ))
        end
        if haskey(funcs, f.sym)
            throw(HUGRValidationError(
                "Duplicate function symbol $(repr(f.sym))"
            ))
        end
        if f.in_types != f.body.in_types
            throw(HUGRValidationError(
                "Function $(f.sym) in_types $(f.in_types) != " *
                "body in_types $(f.body.in_types)"
            ))
        end
        if f.out_types != f.body.out_types
            throw(HUGRValidationError(
                "Function $(f.sym) out_types $(f.out_types) != " *
                "body out_types $(f.body.out_types)"
            ))
        end
        funcs[f.sym] = f
        if f.entrypoint
            ep_count += 1
            if !isempty(f.in_types)
                throw(HUGRValidationError(
                    "Entrypoint function $(f.sym) must take no inputs, " *
                    "got $(f.in_types)"
                ))
            end
        end
    end
    if ep_count != 1
        throw(HUGRValidationError(
            "Module must have exactly 1 entrypoint function, found $ep_count"
        ))
    end
    for f in pkg.mod.functions
        wire_ids = Set{Int}()
        ctrl_ids = Set{Int}()
        _validate_dfg(
            f.body, funcs, "function $(f.sym)", wire_ids, ctrl_ids
        )
        overlap = intersect(wire_ids, ctrl_ids)
        if !isempty(overlap)
            ids_str = sort!(collect(overlap))
            throw(HUGRValidationError(
                "function $(f.sym): wire and CFG control IDs collide on " *
                "$ids_str"
            ))
        end
    end
    return true
end

function _validate_dfg(
            dfg::DFGRegion, funcs::Dict{String,FuncDefn}, ctx::String,
            wire_ids::Set{Int} = Set{Int}(),
            ctrl_ids::Set{Int} = Set{Int}()
        )
    defined = Dict{Int,HUGRType}()
    uses = Dict{Int,Int}()

    if length(dfg.inputs) != length(dfg.in_types)
        n_w = length(dfg.inputs)
        n_t = length(dfg.in_types)
        throw(HUGRValidationError(
            "$ctx: input wire count ($n_w) != input type count ($n_t)"
        ))
    end
    for (w, t) in zip(dfg.inputs, dfg.in_types)
        if w.ty != t
            throw(HUGRValidationError(
                "$ctx: input wire %_$(w.id) has type $(w.ty), expected $t"
            ))
        end
        if haskey(defined, w.id)
            throw(HUGRValidationError(
                "$ctx: duplicate wire definition %_$(w.id)"
            ))
        end
        defined[w.id] = t
        uses[w.id] = 0
        push!(wire_ids, w.id)
    end

    for (idx, node) in enumerate(dfg.nodes)
        if node isa ExtOpNode
            if !haskey(ALL_EXTENSION_VERSIONS, node.extension)
                throw(HUGRValidationError(
                    "$ctx: unknown extension $(repr(node.extension))"
                ))
            end
            op_ctx = "$ctx op $(node.extension).$(node.name)"
            _validate_inputs(node.inputs, node.in_types, defined, uses, op_ctx)
            _register_outputs(
                node.outputs, node.out_types, defined, uses, op_ctx
            )
            for w in node.outputs
                push!(wire_ids, w.id)
            end
        elseif node isa LoadConstNode
            ct = const_type(node.value)
            _register_outputs(
                Wire[node.output], HUGRType[ct],
                defined, uses, "$ctx LoadConst"
            )
            push!(wire_ids, node.output.id)
        elseif node isa CallNode
            if !haskey(funcs, node.func_sym)
                throw(HUGRValidationError(
                    "$ctx: Call to undefined function $(repr(node.func_sym))"
                ))
            end
            callee = funcs[node.func_sym]
            if node.in_types != callee.in_types
                throw(HUGRValidationError(
                    "$ctx: Call $(node.func_sym) input types " *
                    "$(node.in_types) != callee $(callee.in_types)"
                ))
            end
            if node.out_types != callee.out_types
                throw(HUGRValidationError(
                    "$ctx: Call $(node.func_sym) output types " *
                    "$(node.out_types) != callee $(callee.out_types)"
                ))
            end
            call_ctx = "$ctx Call $(node.func_sym)"
            _validate_inputs(
                node.inputs, node.in_types, defined, uses, call_ctx
            )
            _register_outputs(
                node.outputs, node.out_types, defined, uses, call_ctx
            )
            for w in node.outputs
                push!(wire_ids, w.id)
            end
        elseif node isa CFGNode
            _validate_inputs(
                node.inputs, node.in_types, defined, uses, "$ctx CFG"
            )
            _validate_cfg(
                node, funcs, "$ctx CFG#$idx", wire_ids, ctrl_ids
            )
            _register_outputs(
                node.outputs, node.out_types, defined, uses, "$ctx CFG"
            )
            for w in node.outputs
                push!(wire_ids, w.id)
            end
        end
    end

    _validate_inputs(
        dfg.outputs, dfg.out_types, defined, uses, "$ctx DFG output"
    )

    # Enforce strict linearity: every linear wire in this DFG must be used
    # EXACTLY once.
    for (wid, ty) in defined
        if is_linear(ty)
            u = uses[wid]
            if u == 0
                throw(HUGRValidationError(
                    "$ctx: linear wire %_$wid of type $ty was never " *
                    "consumed (leaked)"
                ))
            elseif u > 1
                throw(HUGRValidationError(
                    "$ctx: linear wire %_$wid of type $ty was used $u times " *
                    "(no-cloning violation)"
                ))
            end
        end
    end

    _validate_order_edges(dfg, ctx)
end

function _validate_order_edges(dfg::DFGRegion, ctx::String)
    isempty(dfg.order_edges) && return
    keys_set = Set{Int}()
    dfg.input_order_key !== nothing && push!(keys_set, dfg.input_order_key)
    dfg.output_order_key !== nothing && push!(keys_set, dfg.output_order_key)
    for node in dfg.nodes
        node.order_key !== nothing && push!(keys_set, node.order_key)
    end
    adj = Dict{Int,Vector{Int}}()
    indeg = Dict{Int,Int}(k => 0 for k in keys_set)
    for (src, dst) in dfg.order_edges
        if !(src in keys_set)
            throw(HUGRValidationError(
                "$ctx: order edge references unknown source key $src"
            ))
        end
        if !(dst in keys_set)
            throw(HUGRValidationError(
                "$ctx: order edge references unknown target key $dst"
            ))
        end
        push!(get!(adj, src, Int[]), dst)
        indeg[dst] += 1
    end
    # Kahn's topological sort check for acyclicity
    queue = Int[k for (k, d) in indeg if d == 0]
    visited = 0
    while !isempty(queue)
        u = pop!(queue)
        visited += 1
        for v in get(adj, u, Int[])
            indeg[v] -= 1
            indeg[v] == 0 && push!(queue, v)
        end
    end
    if visited != length(keys_set)
        throw(HUGRValidationError("$ctx: order_edges contain a cycle"))
    end
end

function _validate_inputs(
            wires::Vector{Wire}, expected::Vector{HUGRType},
            defined::Dict{Int,HUGRType}, uses::Dict{Int,Int}, ctx::String
        )
    if length(wires) != length(expected)
        n_exp = length(expected)
        n_got = length(wires)
        throw(HUGRValidationError(
            "$ctx: expected $n_exp inputs, got $n_got"
        ))
    end
    for (i, (w, t)) in enumerate(zip(wires, expected))
        if !haskey(defined, w.id)
            throw(HUGRValidationError(
                "$ctx: input $i references undefined wire %_$(w.id)"
            ))
        end
        if defined[w.id] != t
            throw(HUGRValidationError(
                "$ctx: input $i wire %_$(w.id) has type $(defined[w.id]), " *
                "expected $t"
            ))
        end
        uses[w.id] += 1
    end
end

function _register_outputs(
            wires::Vector{Wire}, expected::Vector{HUGRType},
            defined::Dict{Int,HUGRType}, uses::Dict{Int,Int}, ctx::String
        )
    if length(wires) != length(expected)
        n_exp = length(expected)
        n_got = length(wires)
        throw(HUGRValidationError(
            "$ctx: expected $n_exp outputs, got $n_got"
        ))
    end
    for (i, (w, t)) in enumerate(zip(wires, expected))
        if w.ty != t
            throw(HUGRValidationError(
                "$ctx: output $i wire %_$(w.id) has type $(w.ty), expected $t"
            ))
        end
        if haskey(defined, w.id)
            throw(HUGRValidationError(
                "$ctx: duplicate wire definition %_$(w.id)"
            ))
        end
        defined[w.id] = t
        uses[w.id] = 0
    end
end

function _validate_cfg(
            cfg::CFGNode, funcs::Dict{String,FuncDefn}, ctx::String,
            wire_ids::Set{Int} = Set{Int}(),
            ctrl_ids::Set{Int} = Set{Int}()
        )
    if isempty(cfg.blocks)
        throw(HUGRValidationError("$ctx: CFG has no basic blocks"))
    end
    push!(ctrl_ids, cfg.entry_ctrl)
    push!(ctrl_ids, cfg.exit_ctrl)
    block_by_ctrl = Dict{Int,BasicBlock}()
    for b in cfg.blocks
        if haskey(block_by_ctrl, b.ctrl_in)
            throw(HUGRValidationError(
                "$ctx: duplicate block ctrl_in %_$(b.ctrl_in)"
            ))
        end
        block_by_ctrl[b.ctrl_in] = b
        push!(ctrl_ids, b.ctrl_in)
        for c in b.ctrl_outs
            push!(ctrl_ids, c)
        end
    end
    if haskey(block_by_ctrl, cfg.exit_ctrl)
        throw(HUGRValidationError(
            "$ctx: exit_ctrl %_$(cfg.exit_ctrl) collides with a block ctrl_in"
        ))
    end
    if !haskey(block_by_ctrl, cfg.entry_ctrl)
        throw(HUGRValidationError(
            "$ctx: entry_ctrl %_$(cfg.entry_ctrl) has no matching block"
        ))
    end
    entry = block_by_ctrl[cfg.entry_ctrl]
    if entry.in_types != cfg.in_types
        throw(HUGRValidationError(
            "$ctx: entry block in_types $(entry.in_types) != " *
            "CFG in_types $(cfg.in_types)"
        ))
    end

    for (bi, b) in enumerate(cfg.blocks)
        if b.dfg.in_types != b.in_types
            throw(HUGRValidationError(
                "$ctx block $bi: DFG in_types mismatch"
            ))
        end
        if length(b.ctrl_outs) != length(b.branch_types)
            throw(HUGRValidationError(
                "$ctx block $bi: ctrl_outs count != branch_types count"
            ))
        end
        if isempty(b.dfg.out_types)
            throw(HUGRValidationError(
                "$ctx block $bi: DFG must output a branching Sum as output 0"
            ))
        end
        branch_sum = b.dfg.out_types[1]
        if !(branch_sum isa HUGRSum)
            throw(HUGRValidationError(
                "$ctx block $bi: first DFG output must be HUGRSum, " *
                "got $branch_sum"
            ))
        end
        if length(branch_sum.rows) != length(b.ctrl_outs)
            throw(HUGRValidationError(
                "$ctx block $bi: branch Sum variant count != ctrl_outs count"
            ))
        end
        other_outs = b.dfg.out_types[2:end]
        for (vi, (target_ctrl, btypes)) in
                enumerate(zip(b.ctrl_outs, b.branch_types))
            expected_branch = vcat(branch_sum.rows[vi], other_outs)
            if btypes != expected_branch
                throw(HUGRValidationError(
                    "$ctx block $bi branch $vi: branch_types $btypes != " *
                    "$expected_branch"
                ))
            end
            if target_ctrl == cfg.exit_ctrl
                if btypes != cfg.out_types
                    throw(HUGRValidationError(
                        "$ctx block $bi exit branch: types $btypes != " *
                        "CFG out_types $(cfg.out_types)"
                    ))
                end
            elseif haskey(block_by_ctrl, target_ctrl)
                target_b = block_by_ctrl[target_ctrl]
                if btypes != target_b.in_types
                    throw(HUGRValidationError(
                        "$ctx block $bi -> target %_$target_ctrl: types " *
                        "$btypes != target in_types $(target_b.in_types)"
                    ))
                end
            else
                throw(HUGRValidationError(
                    "$ctx block $bi: target ctrl %_$target_ctrl does not exist"
                ))
            end
        end
        _validate_dfg(b.dfg, funcs, "$ctx block $bi", wire_ids, ctrl_ids)
    end
end
