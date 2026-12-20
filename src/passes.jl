# HUGR Optimization & Quantinuum Helios Native Lowering Passes
# Pure-Julia IR-to-IR transforms preserving full HUGR validity.

# ---------------------------------------------------------------------------
# Peephole Optimization Pass (`optimize`)
# ---------------------------------------------------------------------------

const _INVERSE_1Q_PAIRS = Dict{String,String}(
    "H"   => "H",
    "X"   => "X",
    "Y"   => "Y",
    "Z"   => "Z",
    "S"   => "Sdg",
    "Sdg" => "S",
    "T"   => "Tdg",
    "Tdg" => "T",
    "V"   => "Vdg",
    "Vdg" => "V"
)

const _SELF_INVERSE_2Q = Set{String}(["CX", "CY", "CZ"])

const _MERGEABLE_ROT_TKET   = Set{String}(["Rx", "Ry", "Rz"])
const _MERGEABLE_ROT_HELIOS = Set{String}(["Rz"])

function _wrap_signed(x::Float64, half_period::Float64)::Float64
    period = 2.0 * half_period
    y = mod(x + half_period, period) - half_period
    return y == -half_period ? half_period : y
end

function _const_angle_map(nodes::Vector{DFGNode})::Dict{Int,Float64}
    cmap = Dict{Int,Float64}()
    for node in nodes
        if node isa LoadConstNode
            if node.value isa ConstRotation
                cmap[node.output.id] = node.value.half_turns
            elseif node.value isa ConstFloat
                cmap[node.output.id] = node.value.value
            end
        end
    end
    return cmap
end

function _max_dfg_id(dfg::DFGRegion)::Int
    mx = 0
    for w in dfg.inputs
        mx = max(mx, w.id)
    end
    for nd in dfg.nodes
        if nd isa ExtOpNode || nd isa CallNode
            for w in nd.outputs
                mx = max(mx, w.id)
            end
        elseif nd isa CFGNode
            for w in nd.outputs
                mx = max(mx, w.id)
            end
            mx = max(mx, nd.entry_ctrl, nd.exit_ctrl)
            for blk in nd.blocks
                mx = max(mx, blk.ctrl_in)
                for c in blk.ctrl_outs
                    mx = max(mx, c)
                end
                mx = max(mx, _max_dfg_id(blk.dfg))
            end
        elseif nd isa LoadConstNode
            mx = max(mx, nd.output.id)
        end
    end
    return mx
end

function _peephole_once(dfg::DFGRegion)::Tuple{DFGRegion,Bool}
    nodes = copy(dfg.nodes)
    cmap  = _const_angle_map(nodes)
    n     = length(nodes)
    removed = falses(n)
    wire_alias = Dict{Int,Int}()
    resolve(id::Int) = begin
        cur = id
        while haskey(wire_alias, cur)
            cur = wire_alias[cur]
        end
        cur
    end

    # Track the most recent unremoved, non-ordered gate index touching each
    # active qubit wire (keyed by resolved wire ID).
    last_on_q = Dict{Int,Int}()
    replacements = Dict{Int,Vector{DFGNode}}()
    changed = false

    # Collect extra LoadConstNodes to prepend when merging rotations
    extra_consts = LoadConstNode[]
    next_wid = _max_dfg_id(dfg)

    function fresh_const_wire!(c::HUGRConst)::Wire
        next_wid += 1
        w = Wire(next_wid, const_type(c))
        push!(extra_consts, LoadConstNode(c, w, nothing))
        if c isa ConstRotation
            cmap[w.id] = c.half_turns
        elseif c isa ConstFloat
            cmap[w.id] = c.value
        end
        return w
    end

    for i in 1:n
        nd = nodes[i]
        if nd isa LoadConstNode
            continue
        elseif !(nd isa ExtOpNode) || nd.order_key !== nothing
            # Barrier: invalidate qubit tracking across ordered ops/calls/CFGs
            empty!(last_on_q)
            continue
        end

        ext = nd.extension
        op  = nd.name

        # 1-qubit Clifford/Pauli/T gates
        if ext == "tket.quantum" && haskey(_INVERSE_1Q_PAIRS, op)
            qin = resolve(nd.inputs[1].id)
            qout = nd.outputs[1].id
            prev_i = get(last_on_q, qin, 0)
            if prev_i > 0 && !removed[prev_i]
                prev = nodes[prev_i]::ExtOpNode
                if prev.extension == "tket.quantum" &&
                        prev.name == _INVERSE_1Q_PAIRS[op]
                    removed[prev_i] = true
                    removed[i] = true
                    prev_qin = resolve(prev.inputs[1].id)
                    wire_alias[qout] = prev_qin
                    delete!(last_on_q, qin)
                    changed = true
                    continue
                end
            end
            delete!(last_on_q, qin)
            last_on_q[qout] = i

        # 2-qubit self-inverse gates (CX, CY, CZ)
        elseif ext == "tket.quantum" && op in _SELF_INVERSE_2Q
            q1in  = resolve(nd.inputs[1].id)
            q2in  = resolve(nd.inputs[2].id)
            q1out = nd.outputs[1].id
            q2out = nd.outputs[2].id
            p1 = get(last_on_q, q1in, 0)
            p2 = get(last_on_q, q2in, 0)
            if p1 > 0 && p1 == p2 && !removed[p1]
                prev = nodes[p1]::ExtOpNode
                if prev.extension == "tket.quantum" && prev.name == op &&
                        resolve(prev.outputs[1].id) == q1in &&
                        resolve(prev.outputs[2].id) == q2in
                    removed[p1] = true
                    removed[i] = true
                    wire_alias[q1out] = resolve(prev.inputs[1].id)
                    wire_alias[q2out] = resolve(prev.inputs[2].id)
                    delete!(last_on_q, q1in)
                    delete!(last_on_q, q2in)
                    changed = true
                    continue
                end
            end
            delete!(last_on_q, q1in)
            delete!(last_on_q, q2in)
            last_on_q[q1out] = i
            last_on_q[q2out] = i

        # Mergeable constant rotations (tket.quantum Rx/Ry/Rz & helios Rz)
        elseif (ext == "tket.quantum" && op in _MERGEABLE_ROT_TKET) ||
                (ext == "tket.qsystem.helios" && op in _MERGEABLE_ROT_HELIOS)
            qin  = resolve(nd.inputs[1].id)
            ain  = resolve(nd.inputs[2].id)
            qout = nd.outputs[1].id
            is_ht = (ext == "tket.quantum")
            half_p = is_ht ? 1.0 : Float64(π)

            if haskey(cmap, ain)
                θ_cur = _wrap_signed(cmap[ain], half_p)
                if abs(θ_cur) < 1e-12
                    removed[i] = true
                    wire_alias[qout] = qin
                    delete!(last_on_q, qin)
                    changed = true
                    continue
                end
                prev_i = get(last_on_q, qin, 0)
                if prev_i > 0 && !removed[prev_i]
                    prev = nodes[prev_i]::ExtOpNode
                    if prev.extension == ext && prev.name == op
                        prev_ain = resolve(prev.inputs[2].id)
                        if haskey(cmap, prev_ain)
                            θ_sum = _wrap_signed(
                                cmap[prev_ain] + θ_cur, half_p
                            )
                            prev_qin = resolve(prev.inputs[1].id)
                            removed[prev_i] = true
                            delete!(last_on_q, qin)
                            if abs(θ_sum) < 1e-12
                                removed[i] = true
                                wire_alias[qout] = prev_qin
                            else
                                cval = is_ht ?
                                    ConstRotation(θ_sum) : ConstFloat(θ_sum)
                                new_aw = fresh_const_wire!(cval)
                                nodes[i] = ExtOpNode(
                                    ext, op, nd.args,
                                    Wire[Wire(prev_qin, HUGRQubit()), new_aw],
                                    nd.outputs, nd.in_types, nd.out_types,
                                    nd.order_key
                                )
                                last_on_q[qout] = i
                            end
                            changed = true
                            continue
                        end
                    end
                end
            end
            delete!(last_on_q, qin)
            last_on_q[qout] = i

        # Quantinuum Helios PhasedX(θ, ϕ): elide θ = 0 and merge matching/
        # anti-parallel axes (ϕ₂ - ϕ₁ ≡ 0 or ±π mod 2π)
        elseif ext == "tket.qsystem.helios" && op == "PhasedX"
            qin  = resolve(nd.inputs[1].id)
            θin  = resolve(nd.inputs[2].id)
            ϕin  = resolve(nd.inputs[3].id)
            qout = nd.outputs[1].id
            half_p = Float64(π)
            if haskey(cmap, θin)
                θ_cur = _wrap_signed(cmap[θin], half_p)
                if abs(θ_cur) < 1e-12
                    removed[i] = true
                    wire_alias[qout] = qin
                    delete!(last_on_q, qin)
                    changed = true
                    continue
                end
                if haskey(cmap, ϕin)
                    prev_i = get(last_on_q, qin, 0)
                    if prev_i > 0 && !removed[prev_i]
                        prev = nodes[prev_i]::ExtOpNode
                        if prev.extension == ext && prev.name == "PhasedX"
                            prev_θin = resolve(prev.inputs[2].id)
                            prev_ϕin = resolve(prev.inputs[3].id)
                            if haskey(cmap, prev_θin) && haskey(cmap, prev_ϕin)
                                dϕ = _wrap_signed(
                                    cmap[ϕin] - cmap[prev_ϕin], half_p
                                )
                                same_ax = abs(dϕ) < 1e-12
                                anti_ax = abs(abs(dϕ) - half_p) < 1e-12
                                if same_ax || anti_ax
                                    θ_eff = same_ax ? θ_cur : -θ_cur
                                    θ_sum = _wrap_signed(
                                        cmap[prev_θin] + θ_eff, half_p
                                    )
                                    prev_qin = resolve(prev.inputs[1].id)
                                    removed[prev_i] = true
                                    delete!(last_on_q, qin)
                                    if abs(θ_sum) < 1e-12
                                        removed[i] = true
                                        wire_alias[qout] = prev_qin
                                    else
                                        new_θw = fresh_const_wire!(
                                            ConstFloat(θ_sum)
                                        )
                                        new_ϕw = fresh_const_wire!(
                                            ConstFloat(cmap[prev_ϕin])
                                        )
                                        nodes[i] = ExtOpNode(
                                            ext, op, nd.args,
                                            Wire[
                                                Wire(prev_qin, HUGRQubit()),
                                                new_θw, new_ϕw
                                            ],
                                            nd.outputs, nd.in_types,
                                            nd.out_types, nd.order_key
                                        )
                                        last_on_q[qout] = i
                                    end
                                    changed = true
                                    continue
                                end
                            end
                        end
                    end
                end
            end
            delete!(last_on_q, qin)
            last_on_q[qout] = i

        # Quantinuum Helios ZZPhase(θ): elide θ = 0, fuse adjacent pairs on
        # the same qubits (symmetric), and lower θ = ±π to Rz(π) ⊗ Rz(π)
        elseif ext == "tket.qsystem.helios" && op == "ZZPhase"
            q1in  = resolve(nd.inputs[1].id)
            q2in  = resolve(nd.inputs[2].id)
            ain   = resolve(nd.inputs[3].id)
            q1out = nd.outputs[1].id
            q2out = nd.outputs[2].id
            half_p = Float64(π)
            if haskey(cmap, ain)
                θ_cur = _wrap_signed(cmap[ain], half_p)
                if abs(θ_cur) < 1e-12
                    removed[i] = true
                    wire_alias[q1out] = q1in
                    wire_alias[q2out] = q2in
                    delete!(last_on_q, q1in)
                    delete!(last_on_q, q2in)
                    changed = true
                    continue
                end
                p1 = get(last_on_q, q1in, 0)
                p2 = get(last_on_q, q2in, 0)
                if p1 > 0 && p1 == p2 && !removed[p1]
                    prev = nodes[p1]::ExtOpNode
                    if prev.extension == ext && prev.name == "ZZPhase"
                        prev_ain = resolve(prev.inputs[3].id)
                        po1 = resolve(prev.outputs[1].id)
                        po2 = resolve(prev.outputs[2].id)
                        same_ord = (po1 == q1in && po2 == q2in)
                        swap_ord = (po1 == q2in && po2 == q1in)
                        if haskey(cmap, prev_ain) && (same_ord || swap_ord)
                            merged_q1in = same_ord ?
                                resolve(prev.inputs[1].id) :
                                resolve(prev.inputs[2].id)
                            merged_q2in = same_ord ?
                                resolve(prev.inputs[2].id) :
                                resolve(prev.inputs[1].id)
                            θ_sum = _wrap_signed(
                                cmap[prev_ain] + θ_cur, half_p
                            )
                            removed[p1] = true
                            delete!(last_on_q, q1in)
                            delete!(last_on_q, q2in)
                            if abs(θ_sum) < 1e-12
                                removed[i] = true
                                wire_alias[q1out] = merged_q1in
                                wire_alias[q2out] = merged_q2in
                            elseif abs(abs(θ_sum) - half_p) < 1e-12
                                pi_w = fresh_const_wire!(ConstFloat(half_p))
                                rz_in_t = HUGRType[HUGRQubit(), HUGRFloat()]
                                rz_out_t = HUGRType[HUGRQubit()]
                                replacements[i] = DFGNode[
                                    ExtOpNode(
                                        ext, "Rz", TypeArg[],
                                        Wire[
                                            Wire(merged_q1in, HUGRQubit()),
                                            pi_w
                                        ],
                                        Wire[nd.outputs[1]], rz_in_t, rz_out_t,
                                        nothing
                                    ),
                                    ExtOpNode(
                                        ext, "Rz", TypeArg[],
                                        Wire[
                                            Wire(merged_q2in, HUGRQubit()),
                                            pi_w
                                        ],
                                        Wire[nd.outputs[2]], rz_in_t, rz_out_t,
                                        nothing
                                    )
                                ]
                            else
                                new_aw = fresh_const_wire!(ConstFloat(θ_sum))
                                nodes[i] = ExtOpNode(
                                    ext, op, nd.args,
                                    Wire[
                                        Wire(merged_q1in, HUGRQubit()),
                                        Wire(merged_q2in, HUGRQubit()),
                                        new_aw
                                    ],
                                    nd.outputs, nd.in_types, nd.out_types,
                                    nd.order_key
                                )
                                last_on_q[q1out] = i
                                last_on_q[q2out] = i
                            end
                            changed = true
                            continue
                        end
                    end
                end
                if abs(abs(θ_cur) - half_p) < 1e-12
                    pi_w = fresh_const_wire!(ConstFloat(half_p))
                    rz_in_t = HUGRType[HUGRQubit(), HUGRFloat()]
                    rz_out_t = HUGRType[HUGRQubit()]
                    replacements[i] = DFGNode[
                        ExtOpNode(
                            ext, "Rz", TypeArg[],
                            Wire[Wire(q1in, HUGRQubit()), pi_w],
                            Wire[nd.outputs[1]], rz_in_t, rz_out_t, nothing
                        ),
                        ExtOpNode(
                            ext, "Rz", TypeArg[],
                            Wire[Wire(q2in, HUGRQubit()), pi_w],
                            Wire[nd.outputs[2]], rz_in_t, rz_out_t, nothing
                        )
                    ]
                    delete!(last_on_q, q1in)
                    delete!(last_on_q, q2in)
                    changed = true
                    continue
                end
            end
            delete!(last_on_q, q1in)
            delete!(last_on_q, q2in)
            last_on_q[q1out] = i
            last_on_q[q2out] = i
        else
            for w in nd.inputs
                w.ty == HUGRQubit() && delete!(last_on_q, resolve(w.id))
            end
            for w in nd.outputs
                w.ty == HUGRQubit() && (last_on_q[w.id] = i)
            end
        end
    end

    # Rewrite wire references and rebuild node list
    surviving = DFGNode[]
    append!(surviving, extra_consts)
    for i in 1:n
        removed[i] && continue
        if haskey(replacements, i)
            for rnd in replacements[i]
                if rnd isa ExtOpNode
                    new_ins = Wire[Wire(resolve(w.id), w.ty) for w in rnd.inputs]
                    push!(surviving, ExtOpNode(
                        rnd.extension, rnd.name, rnd.args, new_ins,
                        rnd.outputs, rnd.in_types, rnd.out_types, rnd.order_key
                    ))
                else
                    push!(surviving, rnd)
                end
            end
            continue
        end
        nd = nodes[i]
        if nd isa ExtOpNode
            new_ins = Wire[Wire(resolve(w.id), w.ty) for w in nd.inputs]
            push!(surviving, ExtOpNode(
                nd.extension, nd.name, nd.args, new_ins, nd.outputs,
                nd.in_types, nd.out_types, nd.order_key
            ))
        elseif nd isa CallNode
            new_ins = Wire[Wire(resolve(w.id), w.ty) for w in nd.inputs]
            push!(surviving, CallNode(
                nd.func_sym, new_ins, nd.outputs,
                nd.in_types, nd.out_types, nd.order_key
            ))
        elseif nd isa CFGNode
            new_ins = Wire[Wire(resolve(w.id), w.ty) for w in nd.inputs]
            push!(surviving, CFGNode(
                new_ins, nd.outputs, nd.in_types, nd.out_types,
                nd.entry_ctrl, nd.exit_ctrl, nd.blocks, nd.order_key
            ))
        else
            push!(surviving, nd)
        end
    end

    new_outs = Wire[Wire(resolve(w.id), w.ty) for w in dfg.outputs]

    # Dead LoadConstNode elimination (order-preserving)
    used_wires = Set{Int}(w.id for w in new_outs)
    for nd in surviving
        if nd isa ExtOpNode || nd isa CallNode || nd isa CFGNode
            for w in nd.inputs
                push!(used_wires, w.id)
            end
        end
    end
    final_nodes = DFGNode[]
    for nd in surviving
        if nd isa LoadConstNode && !(nd.output.id in used_wires)
            changed = true
            continue
        end
        push!(final_nodes, nd)
    end

    # Place LoadConstNodes before their consumers (safe since constants have
    # no inputs or order dependencies).
    const_nodes = LoadConstNode[]
    other_nodes = DFGNode[]
    for nd in final_nodes
        if nd isa LoadConstNode
            push!(const_nodes, nd)
        else
            push!(other_nodes, nd)
        end
    end
    ordered_nodes = DFGNode[]
    append!(ordered_nodes, const_nodes)
    append!(ordered_nodes, other_nodes)

    new_dfg = DFGRegion(
        dfg.inputs, new_outs, dfg.in_types, dfg.out_types,
        ordered_nodes, dfg.input_order_key, dfg.output_order_key,
        dfg.order_edges
    )
    return new_dfg, changed
end

function _optimize_dfg(dfg::DFGRegion)::DFGRegion
    new_nodes = DFGNode[]
    for nd in dfg.nodes
        if nd isa CFGNode
            new_blocks = BasicBlock[
                BasicBlock(
                    b.ctrl_in, b.ctrl_outs, b.in_types, b.branch_types,
                    _optimize_dfg(b.dfg)
                )
                for b in nd.blocks
            ]
            push!(new_nodes, CFGNode(
                nd.inputs, nd.outputs, nd.in_types, nd.out_types,
                nd.entry_ctrl, nd.exit_ctrl, new_blocks, nd.order_key
            ))
        else
            push!(new_nodes, nd)
        end
    end
    cur = DFGRegion(
        dfg.inputs, dfg.outputs, dfg.in_types, dfg.out_types,
        new_nodes, dfg.input_order_key, dfg.output_order_key, dfg.order_edges
    )
    for _ in 1:64
        cur, changed = _peephole_once(cur)
        changed || break
    end
    return cur
end

"""
    optimize(pkg::HUGRPackage) -> HUGRPackage

Run a pure-Julia peephole optimization pass over all functions and CFG basic
blocks in `pkg`: cancels adjacent inverse 1-qubit gates (`H;H`, `X;X`, `Y;Y`,
`Z;Z`, `S;Sdg`, `T;Tdg`, `V;Vdg`), cancels adjacent self-inverse 2-qubit gates
(`CX;CX`, `CY;CY`, `CZ;CZ`), merges adjacent constant rotations (`Rx`, `Ry`,
`Rz`, `helios.Rz`), elides identity rotations, and removes dead constant loads.
"""
function optimize(pkg::HUGRPackage)::HUGRPackage
    validate(pkg)
    new_funcs = FuncDefn[
        FuncDefn(
            f.sym, f.title, f.public, f.entrypoint,
            f.in_types, f.out_types, _optimize_dfg(f.body)
        )
        for f in pkg.mod.functions
    ]
    out = HUGRPackage(
        HUGRModule(pkg.mod.name, new_funcs),
        pkg.generator_name, pkg.generator_version
    )
    validate(out)
    return out
end

# ---------------------------------------------------------------------------
# Quantinuum Helios Native Lowering Pass (`to_helios`)
# ---------------------------------------------------------------------------

function _lower_rot_wire_to_rad!(
            b::DFGBuilder, old_id::Int, new_w::Wire, cmap::Dict{Int,Float64}
        )::Wire
    if haskey(cmap, old_id)
        return emit_const!(b, ConstFloat(cmap[old_id] * Float64(π)))
    end
    ht = op_to_halfturns!(b, new_w)
    pi_w = emit_const!(b, ConstFloat(Float64(π)))
    return op_fmul!(b, ht, pi_w)
end

function _emit_helios_h!(b::DFGBuilder, q::Wire)::Wire
    # H = i * Rz(π) * PhasedX(π/2, -π/2)
    q = op_helios_phased_x!(
        b, q,
        emit_const!(b, ConstFloat(Float64(π / 2))),
        emit_const!(b, ConstFloat(Float64(-π / 2)))
    )
    return op_helios_rz!(b, q, emit_const!(b, ConstFloat(Float64(π))))
end

function _emit_helios_cx!(
            b::DFGBuilder, c::Wire, t::Wire
        )::Tuple{Wire,Wire}
    # CX(c, t) = (I ⊗ H) * (Rz(-π/2) ⊗ Rz(-π/2)) * ZZPhase(π/2) * (I ⊗ H)
    t = _emit_helios_h!(b, t)
    c, t = op_helios_zz_phase!(
        b, c, t, emit_const!(b, ConstFloat(Float64(π / 2)))
    )
    c = op_helios_rz!(b, c, emit_const!(b, ConstFloat(Float64(-π / 2))))
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(Float64(-π / 2))))
    t = _emit_helios_h!(b, t)
    return (c, t)
end

function _emit_helios_cz!(
            b::DFGBuilder, c::Wire, t::Wire
        )::Tuple{Wire,Wire}
    c, t = op_helios_zz_phase!(
        b, c, t, emit_const!(b, ConstFloat(Float64(π / 2)))
    )
    c = op_helios_rz!(b, c, emit_const!(b, ConstFloat(Float64(-π / 2))))
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(Float64(-π / 2))))
    return (c, t)
end

function _emit_helios_cy!(
            b::DFGBuilder, c::Wire, t::Wire
        )::Tuple{Wire,Wire}
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(Float64(-π / 2))))
    c, t = _emit_helios_cx!(b, c, t)
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(Float64(π / 2))))
    return (c, t)
end

function _emit_helios_toffoli!(
            b::DFGBuilder, c1::Wire, c2::Wire, t::Wire
        )::Tuple{Wire,Wire,Wire}
    p4  = Float64(π / 4)
    mp4 = Float64(-π / 4)
    t = _emit_helios_h!(b, t)
    c2, t = _emit_helios_cx!(b, c2, t)
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(mp4)))
    c1, t = _emit_helios_cx!(b, c1, t)
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(p4)))
    c2, t = _emit_helios_cx!(b, c2, t)
    t = op_helios_rz!(b, t, emit_const!(b, ConstFloat(mp4)))
    c1, t = _emit_helios_cx!(b, c1, t)
    c2 = op_helios_rz!(b, c2, emit_const!(b, ConstFloat(p4)))
    t  = op_helios_rz!(b, t, emit_const!(b, ConstFloat(p4)))
    t  = _emit_helios_h!(b, t)
    c1, c2 = _emit_helios_cx!(b, c1, c2)
    c1 = op_helios_rz!(b, c1, emit_const!(b, ConstFloat(p4)))
    c2 = op_helios_rz!(b, c2, emit_const!(b, ConstFloat(mp4)))
    c1, c2 = _emit_helios_cx!(b, c1, c2)
    return (c1, c2, t)
end

function _to_helios_dfg(dfg::DFGRegion, alloc::WireAllocator)::DFGRegion
    b = DFGBuilder(alloc, dfg.in_types, dfg.out_types)
    wmap = Dict{Int,Wire}()
    for (old_w, new_w) in zip(dfg.inputs, b.dfg.inputs)
        wmap[old_w.id] = new_w
    end
    cmap = _const_angle_map(dfg.nodes)

    for nd in dfg.nodes
        if nd isa LoadConstNode
            nw = emit_const!(b, nd.value)
            wmap[nd.output.id] = nw
        elseif nd isa CallNode
            ins = Wire[wmap[w.id] for w in nd.inputs]
            outs = emit_call!(
                b, nd.func_sym, ins, nd.out_types;
                ordered = (nd.order_key !== nothing)
            )
            for (ow, nw) in zip(nd.outputs, outs)
                wmap[ow.id] = nw
            end
        elseif nd isa CFGNode
            ins = Wire[wmap[w.id] for w in nd.inputs]
            ctrl_map = Dict{Int,Int}()
            map_ctrl(cid::Int) = get!(ctrl_map, cid) do
                fresh_ctrl!(alloc)
            end
            new_entry = map_ctrl(nd.entry_ctrl)
            new_exit  = map_ctrl(nd.exit_ctrl)
            new_blocks = BasicBlock[
                BasicBlock(
                    map_ctrl(blk.ctrl_in),
                    Int[map_ctrl(c) for c in blk.ctrl_outs],
                    blk.in_types, blk.branch_types,
                    _to_helios_dfg(blk.dfg, alloc)
                )
                for blk in nd.blocks
            ]
            outs = emit_cfg!(
                b, ins, nd.out_types, new_entry, new_exit,
                new_blocks; ordered = (nd.order_key !== nothing)
            )
            for (ow, nw) in zip(nd.outputs, outs)
                wmap[ow.id] = nw
            end
        elseif nd isa ExtOpNode
            ins = Wire[wmap[w.id] for w in nd.inputs]
            ext = nd.extension
            op  = nd.name
            if ext == "tket.quantum"
                if op == "H"
                    wmap[nd.outputs[1].id] = _emit_helios_h!(b, ins[1])
                elseif op == "X"
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1],
                        emit_const!(b, ConstFloat(Float64(π))),
                        emit_const!(b, ConstFloat(0.0))
                    )
                elseif op == "Y"
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1],
                        emit_const!(b, ConstFloat(Float64(π))),
                        emit_const!(b, ConstFloat(Float64(π / 2)))
                    )
                elseif op == "Z"
                    wmap[nd.outputs[1].id] = op_helios_rz!(
                        b, ins[1], emit_const!(b, ConstFloat(Float64(π)))
                    )
                elseif op == "S"
                    wmap[nd.outputs[1].id] = op_helios_rz!(
                        b, ins[1], emit_const!(b, ConstFloat(Float64(π / 2)))
                    )
                elseif op == "Sdg"
                    wmap[nd.outputs[1].id] = op_helios_rz!(
                        b, ins[1], emit_const!(b, ConstFloat(Float64(-π / 2)))
                    )
                elseif op == "T"
                    wmap[nd.outputs[1].id] = op_helios_rz!(
                        b, ins[1], emit_const!(b, ConstFloat(Float64(π / 4)))
                    )
                elseif op == "Tdg"
                    wmap[nd.outputs[1].id] = op_helios_rz!(
                        b, ins[1], emit_const!(b, ConstFloat(Float64(-π / 4)))
                    )
                elseif op == "V"
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1],
                        emit_const!(b, ConstFloat(Float64(π / 2))),
                        emit_const!(b, ConstFloat(0.0))
                    )
                elseif op == "Vdg"
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1],
                        emit_const!(b, ConstFloat(Float64(-π / 2))),
                        emit_const!(b, ConstFloat(0.0))
                    )
                elseif op == "Rx"
                    rad = _lower_rot_wire_to_rad!(
                        b, nd.inputs[2].id, ins[2], cmap
                    )
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1], rad, emit_const!(b, ConstFloat(0.0))
                    )
                elseif op == "Ry"
                    rad = _lower_rot_wire_to_rad!(
                        b, nd.inputs[2].id, ins[2], cmap
                    )
                    wmap[nd.outputs[1].id] = op_helios_phased_x!(
                        b, ins[1], rad,
                        emit_const!(b, ConstFloat(Float64(π / 2)))
                    )
                elseif op == "Rz"
                    rad = _lower_rot_wire_to_rad!(
                        b, nd.inputs[2].id, ins[2], cmap
                    )
                    wmap[nd.outputs[1].id] = op_helios_rz!(b, ins[1], rad)
                elseif op == "CX"
                    c, t = _emit_helios_cx!(b, ins[1], ins[2])
                    wmap[nd.outputs[1].id] = c
                    wmap[nd.outputs[2].id] = t
                elseif op == "CY"
                    c, t = _emit_helios_cy!(b, ins[1], ins[2])
                    wmap[nd.outputs[1].id] = c
                    wmap[nd.outputs[2].id] = t
                elseif op == "CZ"
                    c, t = _emit_helios_cz!(b, ins[1], ins[2])
                    wmap[nd.outputs[1].id] = c
                    wmap[nd.outputs[2].id] = t
                elseif op == "CRz"
                    # CRz(θ) = (I ⊗ Rz(θ/2)) * ZZPhase(-θ/2)
                    half_rad, neg_half = if haskey(cmap, nd.inputs[3].id)
                        hr = cmap[nd.inputs[3].id] * Float64(π / 2)
                        (
                            emit_const!(b, ConstFloat(hr)),
                            emit_const!(b, ConstFloat(-hr))
                        )
                    else
                        rad = _lower_rot_wire_to_rad!(
                            b, nd.inputs[3].id, ins[3], cmap
                        )
                        two = emit_const!(b, ConstFloat(2.0))
                        hr = op_fdiv!(b, rad, two)
                        (hr, op_fneg!(b, hr))
                    end
                    c, t = op_helios_zz_phase!(b, ins[1], ins[2], neg_half)
                    t = op_helios_rz!(b, t, half_rad)
                    wmap[nd.outputs[1].id] = c
                    wmap[nd.outputs[2].id] = t
                elseif op == "Toffoli"
                    c1, c2, t = _emit_helios_toffoli!(
                        b, ins[1], ins[2], ins[3]
                    )
                    wmap[nd.outputs[1].id] = c1
                    wmap[nd.outputs[2].id] = c2
                    wmap[nd.outputs[3].id] = t
                elseif op == "Reset"
                    wmap[nd.outputs[1].id] = op_helios_reset!(b, ins[1])
                elseif op == "QFree"
                    op_helios_qfree!(b, ins[1])
                elseif op == "MeasureFree"
                    fut = op_helios_lazy_measure!(b, ins[1])
                    meas = op_helios_future_to_measurement!(b, fut)
                    wmap[nd.outputs[1].id] = meas
                else
                    outs = emit_ext!(
                        b, ext, op, ins, nd.out_types;
                        args = nd.args, ordered = (nd.order_key !== nothing)
                    )
                    for (ow, nw) in zip(nd.outputs, outs)
                        wmap[ow.id] = nw
                    end
                end
            else
                outs = emit_ext!(
                    b, ext, op, ins, nd.out_types;
                    args = nd.args, ordered = (nd.order_key !== nothing)
                )
                for (ow, nw) in zip(nd.outputs, outs)
                    wmap[ow.id] = nw
                end
            end
        end
    end

    final_outs = Wire[wmap[w.id] for w in dfg.outputs]
    return finish_dfg!(b, final_outs)
end

"""
    to_helios(pkg::HUGRPackage; optimize_result = true) -> HUGRPackage

Lower standard `tket.quantum` operations in `pkg` directly to Quantinuum Helios
native operations (`tket.qsystem.helios`: `PhasedX`, `Rz`, `ZZPhase`, `Reset`,
`QFree`, `LazyMeasure`). Runs [`optimize`](@ref) afterwards when
`optimize_result == true`.
"""
function to_helios(
            pkg::HUGRPackage; optimize_result::Bool = true
        )::HUGRPackage
    src = optimize_result ? optimize(pkg) : (validate(pkg); pkg)
    alloc = WireAllocator()
    new_funcs = FuncDefn[
        FuncDefn(
            f.sym, f.title, f.public, f.entrypoint,
            f.in_types, f.out_types, _to_helios_dfg(f.body, alloc)
        )
        for f in src.mod.functions
    ]
    out = HUGRPackage(
        HUGRModule(src.mod.name, new_funcs),
        src.generator_name, src.generator_version
    )
    return optimize_result ? optimize(out) : (validate(out); out)
end
