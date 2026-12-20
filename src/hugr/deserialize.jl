# Pure-Julia HUGR Envelope Deserializer (S_EXPRESSION & S_EXPRESSION_WITH_EXTS)
# Parses standard uncompressed HUGR envelopes produced by Guppy.jl, hugr-rs,
# Python hugr, and tket back into validated `HUGRPackage` values.

# ---------------------------------------------------------------------------
# Minimal S-Expression Lexer & AST
# ---------------------------------------------------------------------------

struct SexpList
    items::Vector{Any}
end

struct SexpVec
    items::Vector{Any}
end

struct SexpSym
    name::String
end

function _unescape_json_string(raw::AbstractString)::String
    buf = IOBuffer()
    i = firstindex(raw)
    last_i = lastindex(raw)
    while i <= last_i
        c = raw[i]
        if c == '\\'
            i = nextind(raw, i)
            i > last_i && error("Truncated escape sequence in string literal")
            esc = raw[i]
            if esc == '"'
                write(buf, '"')
            elseif esc == '\\'
                write(buf, '\\')
            elseif esc == '/'
                write(buf, '/')
            elseif esc == 'b'
                write(buf, '\b')
            elseif esc == 'f'
                write(buf, '\f')
            elseif esc == 'n'
                write(buf, '\n')
            elseif esc == 'r'
                write(buf, '\r')
            elseif esc == 't'
                write(buf, '\t')
            elseif esc == 'u'
                hex_chars = Char[]
                for _ in 1:4
                    i = nextind(raw, i)
                    i > last_i && error("Truncated \\u escape in string literal")
                    push!(hex_chars, raw[i])
                end
                code = parse(UInt32, String(hex_chars); base = 16)
                if 0xD800 <= code <= 0xDBFF
                    # Surrogate pair
                    i = nextind(raw, i)
                    i > last_i && error("Truncated surrogate pair in string")
                    raw[i] == '\\' || error("Expected low surrogate escape")
                    i = nextind(raw, i)
                    raw[i] == 'u' || error("Expected \\u for low surrogate")
                    low_chars = Char[]
                    for _ in 1:4
                        i = nextind(raw, i)
                        i > last_i && error("Truncated low surrogate escape")
                        push!(low_chars, raw[i])
                    end
                    low = parse(UInt32, String(low_chars); base = 16)
                    full = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    write(buf, Char(full))
                else
                    write(buf, Char(code))
                end
            else
                error("Unknown escape sequence '\\$esc' in string literal")
            end
        else
            write(buf, c)
        end
        i = nextind(raw, i)
    end
    return String(take!(buf))
end

mutable struct SexpCursor
    src::String
    pos::Int
    len::Int
end

SexpCursor(src::AbstractString) = SexpCursor(String(src), 1, ncodeunits(src))

function _skip_ws!(cur::SexpCursor)
    while cur.pos <= cur.len
        c = cur.src[cur.pos]
        if c == ' ' || c == '\t' || c == '\n' || c == '\r'
            cur.pos = nextind(cur.src, cur.pos)
        elseif c == ';'
            while cur.pos <= cur.len && cur.src[cur.pos] != '\n'
                cur.pos = nextind(cur.src, cur.pos)
            end
        else
            break
        end
    end
end

function _parse_string!(cur::SexpCursor)::String
    cur.src[cur.pos] == '"' || error("Expected '\"' at byte $(cur.pos)")
    cur.pos = nextind(cur.src, cur.pos)
    start = cur.pos
    while cur.pos <= cur.len
        c = cur.src[cur.pos]
        if c == '\\'
            cur.pos = nextind(cur.src, cur.pos)
            cur.pos > cur.len && error("Unterminated string escape")
            cur.pos = nextind(cur.src, cur.pos)
        elseif c == '"'
            raw = SubString(cur.src, start, prevind(cur.src, cur.pos))
            cur.pos = nextind(cur.src, cur.pos)
            return _unescape_json_string(raw)
        else
            cur.pos = nextind(cur.src, cur.pos)
        end
    end
    error("Unterminated string literal in HUGR S-expression")
end

function _parse_sexp_form!(cur::SexpCursor)
    _skip_ws!(cur)
    cur.pos <= cur.len || error("Unexpected EOF in HUGR S-expression")
    c = cur.src[cur.pos]
    if c == '('
        cur.pos = nextind(cur.src, cur.pos)
        items = Any[]
        while true
            _skip_ws!(cur)
            cur.pos <= cur.len || error("Unclosed '(' in HUGR S-expression")
            if cur.src[cur.pos] == ')'
                cur.pos = nextind(cur.src, cur.pos)
                return SexpList(items)
            end
            push!(items, _parse_sexp_form!(cur))
        end
    elseif c == '['
        cur.pos = nextind(cur.src, cur.pos)
        items = Any[]
        while true
            _skip_ws!(cur)
            cur.pos <= cur.len || error("Unclosed '[' in HUGR S-expression")
            if cur.src[cur.pos] == ']'
                cur.pos = nextind(cur.src, cur.pos)
                return SexpVec(items)
            end
            push!(items, _parse_sexp_form!(cur))
        end
    elseif c == '"'
        return _parse_string!(cur)
    else
        start = cur.pos
        while cur.pos <= cur.len
            ch = cur.src[cur.pos]
            if ch in (' ', '\t', '\n', '\r', '(', ')', '[', ']', ';', '"')
                break
            end
            cur.pos = nextind(cur.src, cur.pos)
        end
        tok = String(SubString(cur.src, start, prevind(cur.src, cur.pos)))
        isempty(tok) && error("Unexpected character '$c' at byte $(cur.pos)")
        return SexpSym(tok)
    end
end

function _parse_all_sexps(src::AbstractString)::Vector{Any}
    cur = SexpCursor(src)
    forms = Any[]
    while true
        _skip_ws!(cur)
        cur.pos > cur.len && break
        push!(forms, _parse_sexp_form!(cur))
    end
    return forms
end

# ---------------------------------------------------------------------------
# Minimal JSON String/Field Extractors (zero external dependencies)
# ---------------------------------------------------------------------------

function _skip_json_array(env::AbstractString, start_pos::Int)::Int
    n = ncodeunits(env)
    pos = start_pos
    while pos <= n && env[pos] in (' ', '\t', '\n', '\r')
        pos = nextind(env, pos)
    end
    pos <= n && env[pos] == '[' ||
        error("Expected JSON extension array '[' at byte $pos")
    depth = 0
    in_str = false
    while pos <= n
        c = env[pos]
        if in_str
            if c == '\\'
                pos = nextind(env, pos)
                pos > n && error("Truncated escape in JSON extension array")
            elseif c == '"'
                in_str = false
            end
        else
            if c == '"'
                in_str = true
            elseif c == '['
                depth += 1
            elseif c == ']'
                depth -= 1
                depth == 0 && return nextind(env, pos)
            end
        end
        pos = nextind(env, pos)
    end
    error("Unterminated JSON extension array in HUGR envelope")
end

function _extract_json_string_field(
            json::AbstractString, field::AbstractString
        )::Union{String,Nothing}
    pat = Regex("\"" * field * "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"")
    m = match(pat, json)
    return m === nothing ? nothing : _unescape_json_string(m.captures[1])
end

function _extract_json_number_field(
            json::AbstractString, field::AbstractString
        )::Union{Float64,Nothing}
    pat = Regex("\"" * field * "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
    m = match(pat, json)
    return m === nothing ? nothing : parse(Float64, m.captures[1])
end

# ---------------------------------------------------------------------------
# HUGR Model Decoder
# ---------------------------------------------------------------------------

function _strip_version(qname::String)::String
    at = findlast('@', qname)
    return at === nothing ? qname : qname[1:(at - 1)]
end

function _split_ext_op(qname::String)::Tuple{String,String}
    base = _strip_version(qname)
    dot = findlast('.', base)
    dot === nothing && error("Invalid extension op name $(repr(qname))")
    return (base[1:(dot - 1)], base[(dot + 1):end])
end

struct _DecodeCtx
    canonical::Bool
    next_id::Ref{Int}
end

function _uses_canonical_positive_links(forms)::Bool
    for form in forms
        if form isa SexpSym
            name = form.name
            if startswith(name, "%")
                startswith(name, "%_") || return false
                n = tryparse(Int, name[3:end])
                (n !== nothing && n >= 1) || return false
            end
        elseif form isa SexpList || form isa SexpVec
            _uses_canonical_positive_links(form.items) || return false
        end
    end
    return true
end

function _parse_link_id!(
            sym, ctx::_DecodeCtx, link_map::Dict{String,Int}
        )::Int
    sym isa SexpSym || error("Expected wire symbol, got $(repr(sym))")
    if ctx.canonical
        startswith(sym.name, "%_") ||
            error("Expected wire '%_<id>', got $(repr(sym.name))")
        return parse(Int, sym.name[3:end])
    end
    startswith(sym.name, "%") ||
        error("Expected link symbol '%...', got $(repr(sym.name))")
    return get!(link_map, sym.name) do
        id = ctx.next_id[]
        ctx.next_id[] += 1
        return id
    end
end

function _node_inputs(nd::DFGNode)::Vector{Wire}
    if nd isa ExtOpNode || nd isa CallNode || nd isa CFGNode
        return nd.inputs
    end
    return Wire[]
end

function _node_outputs(nd::DFGNode)::Vector{Wire}
    if nd isa LoadConstNode
        return Wire[nd.output]
    elseif nd isa ExtOpNode || nd isa CallNode || nd isa CFGNode
        return nd.outputs
    end
    return Wire[]
end

function _toposort_dfg_nodes(
            in_ids::Vector{Int}, nodes::Vector{DFGNode},
            order_edges::Vector{Tuple{Int,Int}}
        )::Vector{DFGNode}
    n = length(nodes)
    n <= 1 && return nodes

    # Fast path: keep original order intact if already topologically valid.
    defined = Set{Int}(in_ids)
    key_to_idx = Dict{Int,Int}()
    already_sorted = true
    for (i, nd) in enumerate(nodes)
        for w in _node_inputs(nd)
            if !(w.id in defined)
                already_sorted = false
                break
            end
        end
        already_sorted || break
        for w in _node_outputs(nd)
            push!(defined, w.id)
        end
        nd.order_key !== nothing && (key_to_idx[nd.order_key] = i)
    end
    if already_sorted
        for (src, dst) in order_edges
            if haskey(key_to_idx, src) && haskey(key_to_idx, dst) &&
                    key_to_idx[src] >= key_to_idx[dst]
                already_sorted = false
                break
            end
        end
    end
    already_sorted && return nodes

    producer = Dict{Int,Int}()
    empty!(key_to_idx)
    for (i, nd) in enumerate(nodes)
        for w in _node_outputs(nd)
            producer[w.id] = i
        end
        nd.order_key !== nothing && (key_to_idx[nd.order_key] = i)
    end

    adj = [Set{Int}() for _ in 1:n]
    indeg = zeros(Int, n)
    function add_edge!(u::Int, v::Int)
        if u != v && !(v in adj[u])
            push!(adj[u], v)
            indeg[v] += 1
        end
    end

    for (i, nd) in enumerate(nodes)
        for w in _node_inputs(nd)
            if haskey(producer, w.id)
                add_edge!(producer[w.id], i)
            end
        end
    end
    for (src, dst) in order_edges
        if haskey(key_to_idx, src) && haskey(key_to_idx, dst)
            add_edge!(key_to_idx[src], key_to_idx[dst])
        end
    end

    ready = Int[i for i in 1:n if indeg[i] == 0]
    sorted = DFGNode[]
    sizehint!(sorted, n)
    while !isempty(ready)
        min_pos = argmin(ready)
        u = ready[min_pos]
        deleteat!(ready, min_pos)
        push!(sorted, nodes[u])
        for v in adj[u]
            indeg[v] -= 1
            indeg[v] == 0 && push!(ready, v)
        end
    end
    if length(sorted) != n
        error("Cycle detected while topologically sorting DFG nodes")
    end
    return sorted
end

function _parse_int_sym(sym)::Int
    sym isa SexpSym || error("Expected integer token, got $(repr(sym))")
    return parse(Int, sym.name)
end

function _decode_signed_int(log_width::Int, unsigned_str::String)::Int64
    u = parse(UInt64, unsigned_str)
    bits = 1 << log_width
    if bits == 64
        return reinterpret(Int64, u)
    end
    sign_bit = UInt64(1) << (bits - 1)
    if (u & sign_bit) != 0
        return Int64(reinterpret(Int64, u) - (Int64(1) << bits))
    end
    return Int64(u)
end

function _decode_type(form)::HUGRType
    if form isa SexpSym
        name = _strip_version(form.name)
        if name == "prelude.qubit"
            return HUGRQubit()
        elseif name == "arithmetic.float.types.float64"
            return HUGRFloat()
        elseif name == "tket.rotation.rotation"
            return HUGRRotation()
        elseif name == "tket.measurement.Measurement"
            return HUGRMeasurement()
        else
            error("Unsupported HUGR type symbol $(repr(form.name))")
        end
    elseif form isa SexpList
        isempty(form.items) && error("Empty type list in HUGR S-expression")
        head = form.items[1]
        head isa SexpSym || error("Expected type constructor symbol")
        name = _strip_version(head.name)
        if name == "arithmetic.int.types.int"
            lw = _parse_int_sym(form.items[2])
            return HUGRInt(lw)
        elseif name == "core.adt"
            variants_vec = form.items[2]::SexpVec
            rows = Vector{HUGRType}[
                _decode_type_list(v::SexpVec) for v in variants_vec.items
            ]
            return HUGRSum(rows)
        elseif name == "tket.futures.Future"
            return HUGRFuture(_decode_type(form.items[2]))
        elseif name == "collections.array.array"
            sz = _parse_int_sym(form.items[2])
            elem = _decode_type(form.items[3])
            return HUGRArray(sz, elem)
        else
            error("Unsupported HUGR type constructor $(repr(head.name))")
        end
    else
        error("Invalid HUGR type form: $(repr(form))")
    end
end

function _decode_type_list(vec::SexpVec)::Vector{HUGRType}
    return HUGRType[_decode_type(item) for item in vec.items]
end

function _decode_fn_sig(form::SexpList)::Tuple{Vector{HUGRType},Vector{HUGRType}}
    length(form.items) == 3 || error("Invalid core.fn signature")
    (form.items[1]::SexpSym).name == "core.fn" ||
        error("Expected core.fn in signature")
    in_tys = _decode_type_list(form.items[2]::SexpVec)
    out_tys = _decode_type_list(form.items[3]::SexpVec)
    return (in_tys, out_tys)
end

function _decode_sig_meta(form::SexpList)::Tuple{Vector{HUGRType},Vector{HUGRType}}
    return _decode_fn_sig(form.items[2]::SexpList)
end

function _decode_type_arg(form)::TypeArg
    if form isa String
        return StringArg(form)
    elseif form isa SexpSym
        n = tryparse(Int, form.name)
        if n !== nothing
            return NatArg(n)
        end
        return TypeTypeArg(_decode_type(form))
    elseif form isa SexpList
        return TypeTypeArg(_decode_type(form))
    else
        error("Unsupported TypeArg in HUGR S-expression: $(repr(form))")
    end
end

function _decode_const_term(form::SexpList)::HUGRConst
    head = _strip_version((form.items[1]::SexpSym).name)
    if head == "core.const.adt"
        variants = (form.items[2]::SexpVec).items
        n_var = length(variants)
        tag = _parse_int_sym(form.items[4])
        if n_var == 2 && all(v -> v isa SexpVec && isempty(v.items), variants)
            return ConstBool(tag != 0)
        end
        return ConstUnitSum(n_var, tag)
    elseif head == "arithmetic.int.const"
        lw = _parse_int_sym(form.items[2])
        raw_u = (form.items[3]::SexpSym).name
        return ConstInt(lw, _decode_signed_int(lw, raw_u))
    elseif head == "arithmetic.float.const_f64"
        val = parse(Float64, (form.items[2]::SexpSym).name)
        return ConstFloat(val)
    elseif head == "compat.const_json"
        ty = _decode_type(form.items[2])
        json = form.items[3]::String
        if ty == HUGRRotation()
            ht = _extract_json_number_field(json, "half_turns")
            ht === nothing && error("Invalid ConstRotation JSON: $json")
            return ConstRotation(ht)
        end
        error("Unsupported compat.const_json type: $ty")
    else
        error("Unsupported HUGR constant term $(repr(head))")
    end
end

function _decode_dfg(
            form::SexpList, in_types::Vector{HUGRType},
            out_types::Vector{HUGRType}, ctx::_DecodeCtx
        )::DFGRegion
    wire_map = Dict{String,Int}()
    idx = 2
    in_ids = Int[]
    out_ids = Int[]
    if idx <= length(form.items) && form.items[idx] isa SexpVec
        in_ids = Int[
            _parse_link_id!(x, ctx, wire_map)
            for x in (form.items[idx]::SexpVec).items
        ]
        out_ids = Int[
            _parse_link_id!(x, ctx, wire_map)
            for x in (form.items[idx + 1]::SexpVec).items
        ]
        idx += 2
    end

    # First pass: collect signature & metadata
    nodes_forms = SexpList[]
    input_ok = nothing
    output_ok = nothing
    order_edges = Tuple{Int,Int}[]
    dfg_in_types = in_types
    dfg_out_types = out_types

    for k in idx:length(form.items)
        item = form.items[k]::SexpList
        isempty(item.items) && continue
        ih = item.items[1]
        if ih isa SexpSym && ih.name == "signature"
            dfg_in_types, dfg_out_types = _decode_sig_meta(item)
        elseif ih isa SexpSym && ih.name == "meta"
            if length(item.items) >= 2 && item.items[2] isa SexpList
                meta_body = item.items[2]::SexpList
                if !isempty(meta_body.items) && meta_body.items[1] isa SexpSym
                    mhead = (meta_body.items[1]::SexpSym).name
                    if mhead == "core.order_hint.input_key"
                        input_ok = _parse_int_sym(meta_body.items[2])
                    elseif mhead == "core.order_hint.output_key"
                        output_ok = _parse_int_sym(meta_body.items[2])
                    elseif mhead == "core.order_hint.order"
                        push!(order_edges, (
                            _parse_int_sym(meta_body.items[2]),
                            _parse_int_sym(meta_body.items[3])
                        ))
                    end
                end
            end
        else
            push!(nodes_forms, item)
        end
    end

    wire_types = Dict{Int,HUGRType}()
    in_wires = Wire[]
    for (wid, ty) in zip(in_ids, dfg_in_types)
        wire_types[wid] = ty
        push!(in_wires, Wire(wid, ty))
    end

    nodes = DFGNode[]
    for nf in nodes_forms
        node = _decode_node(nf, wire_types, ctx, wire_map)
        push!(nodes, node)
    end
    nodes = _toposort_dfg_nodes(in_ids, nodes, order_edges)

    out_wires = Wire[Wire(wid, wire_types[wid]) for wid in out_ids]
    return DFGRegion(
        in_wires, out_wires, dfg_in_types, dfg_out_types,
        nodes, input_ok, output_ok, order_edges
    )
end

function _extract_node_meta(items::Vector{Any}, start_idx::Int)
    in_types = HUGRType[]
    out_types = HUGRType[]
    order_key = nothing
    extra = SexpList[]
    for k in start_idx:length(items)
        it = items[k]::SexpList
        isempty(it.items) && continue
        ih = it.items[1]
        if ih isa SexpSym && ih.name == "signature"
            if length(it.items) >= 2 && it.items[2] isa SexpList
                sig_body = it.items[2]::SexpList
                if !isempty(sig_body.items) && sig_body.items[1] isa SexpSym &&
                        (sig_body.items[1]::SexpSym).name == "core.fn"
                    in_types, out_types = _decode_fn_sig(sig_body)
                else
                    push!(extra, it)
                end
            else
                push!(extra, it)
            end
        elseif ih isa SexpSym && ih.name == "meta"
            if length(it.items) >= 2 && it.items[2] isa SexpList
                meta_body = it.items[2]::SexpList
                if !isempty(meta_body.items) && meta_body.items[1] isa SexpSym &&
                        (meta_body.items[1]::SexpSym).name ==
                        "core.order_hint.key"
                    order_key = _parse_int_sym(meta_body.items[2])
                end
            end
        else
            push!(extra, it)
        end
    end
    return in_types, out_types, order_key, extra
end

function _decode_node(
            nf::SexpList, wire_types::Dict{Int,HUGRType},
            ctx::_DecodeCtx, wire_map::Dict{String,Int}
        )::DFGNode
    head = nf.items[1]
    in_ids = Int[
        _parse_link_id!(x, ctx, wire_map) for x in (nf.items[2]::SexpVec).items
    ]
    out_ids = Int[
        _parse_link_id!(x, ctx, wire_map) for x in (nf.items[3]::SexpVec).items
    ]
    in_types, out_types, order_key, extra = _extract_node_meta(nf.items, 4)

    in_wires = Wire[Wire(wid, ty) for (wid, ty) in zip(in_ids, in_types)]
    out_wires = Wire[]
    for (wid, ty) in zip(out_ids, out_types)
        wire_types[wid] = ty
        push!(out_wires, Wire(wid, ty))
    end

    if head isa SexpSym && head.name == "cfg"
        ctrl_map = Dict{String,Int}()
        inner_cfg = extra[1]
        entry_ctrl = _parse_link_id!(
            (inner_cfg.items[2]::SexpVec).items[1], ctx, ctrl_map
        )
        exit_ctrl = _parse_link_id!(
            (inner_cfg.items[3]::SexpVec).items[1], ctx, ctrl_map
        )
        blocks = BasicBlock[]
        for k in 4:length(inner_cfg.items)
            it = inner_cfg.items[k]::SexpList
            (it.items[1]::SexpSym).name == "block" || continue
            push!(blocks, _decode_block(it, ctx, ctrl_map))
        end
        return CFGNode(
            in_wires, out_wires, in_types, out_types,
            entry_ctrl, exit_ctrl, blocks, order_key
        )
    elseif head isa SexpList
        op_head = (head.items[1]::SexpSym).name
        if op_head == "core.load_const"
            cval = _decode_const_term(head.items[3]::SexpList)
            return LoadConstNode(cval, out_wires[1], order_key)
        elseif op_head == "core.call"
            func_sym = (head.items[4]::SexpSym).name
            return CallNode(
                func_sym, in_wires, out_wires, in_types, out_types, order_key
            )
        else
            ext, op = _split_ext_op(op_head)
            args = TypeArg[_decode_type_arg(a) for a in head.items[2:end]]
            return ExtOpNode(
                ext, op, args, in_wires, out_wires,
                in_types, out_types, order_key
            )
        end
    elseif head isa SexpSym
        ext, op = _split_ext_op(head.name)
        return ExtOpNode(
            ext, op, TypeArg[], in_wires, out_wires,
            in_types, out_types, order_key
        )
    else
        error("Unsupported HUGR node head: $(repr(head))")
    end
end

function _decode_block(
            bf::SexpList, ctx::_DecodeCtx, ctrl_map::Dict{String,Int}
        )::BasicBlock
    ctrl_in = _parse_link_id!(
        (bf.items[2]::SexpVec).items[1], ctx, ctrl_map
    )
    ctrl_outs = Int[
        _parse_link_id!(x, ctx, ctrl_map)
        for x in (bf.items[3]::SexpVec).items
    ]
    in_types = HUGRType[]
    branch_types = Vector{HUGRType}[]
    dfg_form = nothing
    for k in 4:length(bf.items)
        it = bf.items[k]::SexpList
        ih = (it.items[1]::SexpSym).name
        if ih == "signature"
            ctrl_sig = it.items[2]::SexpList
            in_types = _decode_type_list(
                (ctrl_sig.items[2]::SexpVec).items[1]::SexpVec
            )
            branch_outer = (ctrl_sig.items[3]::SexpVec).items
            branch_types = Vector{HUGRType}[
                _decode_type_list(bt::SexpVec) for bt in branch_outer
            ]
        elseif ih == "dfg"
            dfg_form = it
        end
    end
    dfg_form === nothing && error("BasicBlock missing inner dfg")
    dfg = _decode_dfg(dfg_form, in_types, HUGRType[], ctx)
    return BasicBlock(ctrl_in, ctrl_outs, in_types, branch_types, dfg)
end

function _decode_func(ff::SexpList, ctx::_DecodeCtx)::FuncDefn
    vis = (ff.items[2]::SexpSym).name
    is_public = vis == "public"
    sym = (ff.items[3]::SexpSym).name
    in_types, out_types = _decode_fn_sig(ff.items[4]::SexpList)
    title = sym
    entrypoint = false
    dfg_form = nothing
    for k in 5:length(ff.items)
        it = ff.items[k]::SexpList
        ih = (it.items[1]::SexpSym).name
        if ih == "meta" && length(it.items) >= 2
            meta_body = it.items[2]
            if meta_body isa SexpSym && meta_body.name == "core.entrypoint"
                entrypoint = true
            elseif meta_body isa SexpList && !isempty(meta_body.items) &&
                    meta_body.items[1] isa SexpSym &&
                    (meta_body.items[1]::SexpSym).name == "core.title"
                title = meta_body.items[2]::String
            end
        elseif ih == "dfg"
            dfg_form = it
        end
    end
    dfg_form === nothing && error("FuncDefn $sym missing body dfg")
    body = _decode_dfg(dfg_form, in_types, out_types, ctx)
    return FuncDefn(sym, title, is_public, entrypoint, in_types, out_types, body)
end

# ---------------------------------------------------------------------------
# Public Deserialization API
# ---------------------------------------------------------------------------

"""
    from_sexp(sexp::AbstractString; validate_pkg::Bool = true) -> HUGRPackage

Parse a `hugr-model` S-expression body (as produced by [`to_sexp`](@ref)) back
into a [`HUGRPackage`](@ref).
"""
function from_sexp(sexp::AbstractString; validate_pkg::Bool = true)::HUGRPackage
    forms = _parse_all_sexps(sexp)
    ctx = _DecodeCtx(_uses_canonical_positive_links(forms), Ref(1))
    mod_name = "main"
    gen_name = "Guppy.jl"
    gen_ver  = "0.1.0"
    funcs = FuncDefn[]

    for form in forms
        form isa SexpList && !isempty(form.items) || continue
        head = (form.items[1]::SexpSym).name
        if head == "hugr" || head == "mod"
            continue
        elseif head == "meta"
            if length(form.items) >= 2 && form.items[2] isa SexpList
                meta_body = form.items[2]::SexpList
                if !isempty(meta_body.items) && meta_body.items[1] isa SexpSym
                    mhead = (meta_body.items[1]::SexpSym).name
                    if mhead == "compat.meta_json"
                        key = meta_body.items[2]::String
                        val = meta_body.items[3]::String
                        if key == "name"
                            trimmed = strip(val)
                            if startswith(trimmed, '"') &&
                                    endswith(trimmed, '"')
                                mod_name = _unescape_json_string(
                                    trimmed[2:(end - 1)]
                                )
                            else
                                mod_name = String(trimmed)
                            end
                        elseif key == "core.generator"
                            gn = _extract_json_string_field(val, "name")
                            gv = _extract_json_string_field(val, "version")
                            gn !== nothing && (gen_name = gn)
                            gv !== nothing && (gen_ver = gv)
                        end
                    end
                end
            end
        elseif head == "define-func"
            push!(funcs, _decode_func(form, ctx))
        end
    end

    pkg = HUGRPackage(HUGRModule(mod_name, funcs), gen_name, gen_ver)
    validate_pkg && validate(pkg)
    return pkg
end

"""
    from_str(env::AbstractString; validate_pkg::Bool = true) -> HUGRPackage

Deserialize an uncompressed HUGR envelope string (`S_EXPRESSION` or
`S_EXPRESSION_WITH_EXTS`, header `HUGRiHJv(@` or `HUGRiHJv)@`) back into a
[`HUGRPackage`](@ref).
"""
function from_str(env::AbstractString; validate_pkg::Bool = true)::HUGRPackage
    bytes = Vector{UInt8}(codeunits(env))
    hdr = read_hugr_header(bytes)
    if hdr.zstd
        error("Zstd-compressed HUGR envelopes are not supported yet")
    end
    pos = 11
    if hdr.format == ENVELOPE_FORMAT_SEXP_WITH_EXTS
        pos = _skip_json_array(env, pos)
    elseif hdr.format != ENVELOPE_FORMAT_SEXP
        error(
            "Unsupported HUGR envelope format byte $(hdr.format); " *
            "expected $(ENVELOPE_FORMAT_SEXP) or " *
            "$(ENVELOPE_FORMAT_SEXP_WITH_EXTS)"
        )
    end
    sexp = SubString(env, pos)
    return from_sexp(sexp; validate_pkg = validate_pkg)
end

"""
    from_bytes(data::AbstractVector{UInt8}; validate_pkg::Bool = true) -> HUGRPackage

Deserialize raw HUGR envelope bytes back into a [`HUGRPackage`](@ref).
"""
function from_bytes(
            data::AbstractVector{UInt8}; validate_pkg::Bool = true
        )::HUGRPackage
    return from_str(String(copy(data)); validate_pkg = validate_pkg)
end

"""
    read_hugr(path::AbstractString; validate_pkg::Bool = true) -> HUGRPackage

Read and deserialize a `.hugr` envelope file from `path` into a validated
[`HUGRPackage`](@ref).
"""
function read_hugr(
            path::AbstractString; validate_pkg::Bool = true
        )::HUGRPackage
    return from_bytes(read(path); validate_pkg = validate_pkg)
end
