# AST-to-HUGR Staged Compiler with Linear Qubit Ownership Checking & CFG
# Lowering

# ---------------------------------------------------------------------------
# Module & Block Compiler State
# ---------------------------------------------------------------------------

mutable struct CompiledSubroutine
    sym::String
    in_types::Vector{HUGRType}
    out_types::Vector{HUGRType}
    # Indices in caller argument list that are borrowed qubits (automatically
    # returned by callee)
    borrowed_qubit_arg_indices::Vector{Int}
    # Whether the callee explicitly returns a value (excluding borrowed qubit
    # pass-throughs)
    has_explicit_return::Bool
    explicit_return_type::Union{HUGRType,Nothing}
end

mutable struct ModuleCompiler
    alloc::WireAllocator
    next_slot::Ref{Int}
    next_fn_id::Int
    functions::Vector{FuncDefn}
    subroutines::Dict{Any,CompiledSubroutine}
    compiling_subroutines::Set{Any}
end

function ModuleCompiler()
    return ModuleCompiler(
        WireAllocator(), Ref(1), 1, FuncDefn[],
        Dict{Any,CompiledSubroutine}(), Set{Any}()
    )
end

mutable struct BlockState
    mc::ModuleCompiler
    builder::DFGBuilder
    env::Dict{Symbol,GValue}
    slot_wire::Dict{Int,Union{Wire,Nothing}}
    slot_name::Dict{Int,String}
    slot_consumed::Dict{Int,String}
    source_mod::Module
    cur_line::Ref{Union{LineNumberNode,Nothing}}
    returned::Bool
    return_val::GValue
    in_runtime_branch::Bool
    local_scope::Dict{Symbol,Any}
end

function BlockState(
            mc::ModuleCompiler, builder::DFGBuilder, source_mod::Module;
            line = nothing,
            in_runtime_branch::Bool = false,
            local_scope::Dict{Symbol,Any} = Dict{Symbol,Any}()
        )
    return BlockState(
        mc, builder, Dict{Symbol,GValue}(),
        Dict{Int,Union{Wire,Nothing}}(), Dict{Int,String}(),
        Dict{Int,String}(), source_mod,
        Ref{Union{LineNumberNode,Nothing}}(line), false, UNIT_VAL,
        in_runtime_branch, local_scope
    )
end

function _func_local_scope(gf::GuppyFunction)::Dict{Symbol,Any}
    scope = copy(gf.locals)
    scope[gf.name] = gf
    return scope
end

function _err(st::BlockState, msg::AbstractString)
    throw(GuppyCompileError(String(msg), st.cur_line[]))
end

function _own_err(st::BlockState, msg::AbstractString)
    throw(GuppyOwnershipError(String(msg), st.cur_line[]))
end

# ---------------------------------------------------------------------------
# Slot / Ownership Helpers
# ---------------------------------------------------------------------------

function _alloc_slot!(st::BlockState, w::Wire, label::String)
    sid = st.mc.next_slot[]
    st.mc.next_slot[] += 1
    st.slot_wire[sid] = w
    st.slot_name[sid] = label
    return QubitSlot(sid)
end

function _require_live_slot(
            st::BlockState, slot::Int, opname::AbstractString
        )::Wire
    w = get(st.slot_wire, slot, nothing)
    if w === nothing
        lbl = get(st.slot_name, slot, "qubit#$slot")
        reason = get(st.slot_consumed, slot, "already consumed")
        _own_err(
            st,
            "Cannot apply `$opname` to qubit `$lbl`: it was $reason " *
            "(use-after-move / linear violation)"
        )
    end
    return w
end

function _consume_slot!(st::BlockState, slot::Int, reason::String)::Wire
    w = _require_live_slot(st, slot, reason)
    st.slot_wire[slot] = nothing
    line = st.cur_line[]
    line_str = line === nothing ? "" : " (at $(line.file):$(line.line))"
    st.slot_consumed[slot] = reason * line_str
    return w
end

function _update_slot!(st::BlockState, slot::Int, w::Wire)
    st.slot_wire[slot] = w
end

function _check_distinct_slots!(
            st::BlockState, slots::Vector{Int}, opname::AbstractString
        )
    for i in 1:length(slots)
        for j in (i + 1):length(slots)
            if slots[i] == slots[j]
                lbl = get(st.slot_name, slots[i], "qubit#$(slots[i])")
                _own_err(
                    st,
                    "Aliasing violation in `$opname`: qubit `$lbl` passed " *
                    "more than once (violates no-cloning theorem)"
                )
            end
        end
    end
end

function _extract_qubit_arg(
            st::BlockState, v::GValue, opname::AbstractString
        )
    if v isa QubitSlot
        return (v.slot, false)
    elseif v isa DualQubit
        return (v.slot, true)
    elseif v isa MovedVar
        _own_err(
            st,
            "Cannot use moved qubit `$(v.name)` in `$opname`: $(v.reason)"
        )
    else
        _err(st, "`$opname` expected a Qubit, got $(typeof(v))")
    end
end

# ---------------------------------------------------------------------------
# Type / Constant Lifting Helpers
# ---------------------------------------------------------------------------

function _is_liftable_host(v)
    return v isa Bool || v isa Integer || v isa AbstractFloat ||
        v isa Angle || v isa SymbolicAngle || v === π || v isa Irrational
end

function _host_to_hugr_type(v)::Union{HUGRType,Nothing}
    if v isa Bool
        return HUGRBool
    elseif v isa Integer
        return HUGRInt64
    elseif v isa AbstractFloat || v isa Irrational
        return HUGRFloat()
    elseif v isa Angle || v isa SymbolicAngle
        return HUGRRotation()
    else
        return nothing
    end
end

function _lift_to_wire!(
            st::BlockState, gv::GValue;
            target::Union{HUGRType,Nothing} = nothing
        )::Wire
    if gv isa WireVal
        w = gv.wire
        if target !== nothing && w.ty != target
            if target == HUGRFloat() && w.ty == HUGRInt64
                return op_int_to_float!(st.builder, w)
            elseif target == HUGRRotation() && w.ty == HUGRFloat()
                return op_radians_to_rotation!(st.builder, w)
            elseif target == HUGRRotation() && w.ty == HUGRInt64
                fw = op_int_to_float!(st.builder, w)
                return op_radians_to_rotation!(st.builder, fw)
            elseif target == HUGRInt64 && w.ty == HUGRBool
                return op_bool_to_int!(st.builder, w)
            else
                _err(st, "Type mismatch: expected $target, got $(w.ty)")
            end
        end
        return w
    elseif gv isa HostVal
        v = gv.val
        if target == HUGRRotation()
            if v isa Angle
                return op_const_rotation!(st.builder, v.halfturns)
            elseif v isa SymbolicAngle
                return op_symbolic_angle!(st.builder, v.name)
            elseif v isa Real
                return op_const_rotation!(st.builder, Float64(v) / Float64(π))
            else
                _err(
                    st,
                    "Cannot convert host value of type $(typeof(v)) " *
                    "to Rotation"
                )
            end
        elseif target == HUGRFloat()
            if v isa Angle
                return emit_const!(
                    st.builder, ConstFloat(v.halfturns * Float64(π))
                )
            elseif v isa SymbolicAngle
                rw = op_symbolic_angle!(st.builder, v.name)
                ht = op_to_halfturns!(st.builder, rw)
                pi_w = emit_const!(st.builder, ConstFloat(Float64(π)))
                return op_fmul!(st.builder, ht, pi_w)
            elseif v isa Real
                return emit_const!(st.builder, ConstFloat(Float64(v)))
            else
                _err(
                    st,
                    "Cannot convert host value of type $(typeof(v)) to Float64"
                )
            end
        elseif target == HUGRInt64
            if v isa Bool
                return emit_const!(st.builder, ConstInt(6, Int64(v ? 1 : 0)))
            elseif v isa Integer
                return emit_const!(st.builder, ConstInt(6, Int64(v)))
            else
                _err(
                    st,
                    "Cannot convert host value of type $(typeof(v)) to Int64"
                )
            end
        elseif target == HUGRBool
            if v isa Bool
                return emit_const!(st.builder, ConstBool(v))
            else
                _err(
                    st,
                    "Cannot convert host value of type $(typeof(v)) to Bool"
                )
            end
        else
            if v isa Bool
                return emit_const!(st.builder, ConstBool(v))
            elseif v isa Integer
                return emit_const!(st.builder, ConstInt(6, Int64(v)))
            elseif v isa Angle
                return op_const_rotation!(st.builder, v.halfturns)
            elseif v isa SymbolicAngle
                return op_symbolic_angle!(st.builder, v.name)
            elseif v isa Real
                return emit_const!(st.builder, ConstFloat(Float64(v)))
            else
                _err(
                    st,
                    "Host value of type $(typeof(v)) cannot be lowered to " *
                    "a runtime HUGR wire"
                )
            end
        end
    elseif gv isa MovedVar
        _own_err(st, "Cannot use moved variable `$(gv.name)`: $(gv.reason)")
    else
        _err(st, "Expected a classical value, got $(typeof(gv))")
    end
end

# Convert a GValue angle (Float64 radians OR Angle half-turns) to a Rotation
# wire for tket.quantum.*
function _to_rotation_wire!(st::BlockState, gv::GValue)::Wire
    if gv isa HostVal
        v = gv.val
        if v isa Angle
            return op_const_rotation!(st.builder, v.halfturns)
        elseif v isa SymbolicAngle
            return op_symbolic_angle!(st.builder, v.name)
        elseif v isa Real
            return op_const_rotation!(st.builder, Float64(v) / Float64(π))
        else
            _err(
                st,
                "Expected angle (Real radians, Angle, or SymbolicAngle), " *
                "got $(typeof(v))"
            )
        end
    elseif gv isa WireVal
        w = gv.wire
        if w.ty == HUGRRotation()
            return w
        elseif w.ty == HUGRFloat()
            return op_radians_to_rotation!(st.builder, w)
        elseif w.ty == HUGRInt64
            fw = op_int_to_float!(st.builder, w)
            return op_radians_to_rotation!(st.builder, fw)
        else
            _err(
                st,
                "Expected Float64 or Rotation for gate angle, got $(w.ty)"
            )
        end
    else
        _err(st, "Invalid angle argument of type $(typeof(gv))")
    end
end

# Convert a GValue angle (Float64 radians OR Angle half-turns) to a Float64
# radians wire for Helios native gates
function _to_radians_wire!(st::BlockState, gv::GValue)::Wire
    if gv isa HostVal
        v = gv.val
        if v isa Angle
            return emit_const!(st.builder, ConstFloat(v.halfturns * Float64(π)))
        elseif v isa SymbolicAngle
            rw = op_symbolic_angle!(st.builder, v.name)
            ht = op_to_halfturns!(st.builder, rw)
            pi_w = emit_const!(st.builder, ConstFloat(Float64(π)))
            return op_fmul!(st.builder, ht, pi_w)
        elseif v isa Real
            return emit_const!(st.builder, ConstFloat(Float64(v)))
        else
            _err(
                st,
                "Expected angle (Real radians, Angle, or SymbolicAngle), " *
                "got $(typeof(v))"
            )
        end
    elseif gv isa WireVal
        w = gv.wire
        if w.ty == HUGRFloat()
            return w
        elseif w.ty == HUGRRotation()
            ht = op_to_halfturns!(st.builder, w)
            pi_w = emit_const!(st.builder, ConstFloat(Float64(π)))
            return op_fmul!(st.builder, ht, pi_w)
        elseif w.ty == HUGRInt64
            return op_int_to_float!(st.builder, w)
        else
            _err(
                st,
                "Expected Float64 or Rotation for Helios gate angle, " *
                "got $(w.ty)"
            )
        end
    else
        _err(st, "Invalid angle argument of type $(typeof(gv))")
    end
end

# ---------------------------------------------------------------------------
# AST Static Analysis: Variables Assigned in an Expression
# ---------------------------------------------------------------------------

function _assigned_vars(ex)
    vars = Set{Symbol}()
    _collect_assigned!(vars, ex)
    return vars
end

function _collect_lhs_syms!(vars::Set{Symbol}, lhs)
    if lhs isa Symbol
        push!(vars, lhs)
    elseif lhs isa Expr && lhs.head == :tuple
        for a in lhs.args
            _collect_lhs_syms!(vars, a)
        end
    elseif lhs isa Expr && lhs.head == :ref && lhs.args[1] isa Symbol
        push!(vars, lhs.args[1])
    end
end

function _collect_assigned!(vars::Set{Symbol}, ex)
    ex isa Expr || return
    h = ex.head
    if h == :(=) || h in (
        :(+=), :(-=), :(*=), :(/=), :(÷=), :(%=), :(&=), :(|=), :(⊻=)
    )
        _collect_lhs_syms!(vars, ex.args[1])
        _collect_assigned!(vars, ex.args[2])
    else
        for a in ex.args
            _collect_assigned!(vars, a)
        end
    end
end

# Collect all runtime WireVal paths inside env so nested RegVal/TupleVal
# wires survive CFG boundaries.
struct WirePath
    var::Symbol
    indices::Vector{Int}
    wire::Wire
end

function _collect_wire_paths(env::Dict{Symbol,GValue})
    paths = WirePath[]
    for var in sort!(collect(keys(env)))
        _collect_wire_paths_rec!(paths, var, Int[], env[var])
    end
    return paths
end

function _collect_wire_paths_rec!(
            paths::Vector{WirePath}, var::Symbol,
            idxs::Vector{Int}, gv::GValue
        )
    if gv isa WireVal
        push!(paths, WirePath(var, copy(idxs), gv.wire))
    elseif gv isa RegVal
        for (i, e) in enumerate(gv.elems)
            push!(idxs, i)
            _collect_wire_paths_rec!(paths, var, idxs, e)
            pop!(idxs)
        end
    elseif gv isa TupleVal
        for (i, e) in enumerate(gv.elems)
            push!(idxs, i)
            _collect_wire_paths_rec!(paths, var, idxs, e)
            pop!(idxs)
        end
    end
end

function _clone_gvalue(gv::GValue)
    if gv isa RegVal
        return RegVal(GValue[_clone_gvalue(e) for e in gv.elems])
    elseif gv isa TupleVal
        return TupleVal(GValue[_clone_gvalue(e) for e in gv.elems])
    else
        return gv
    end
end

function _set_wire_at_path!(
            env::Dict{Symbol,GValue}, var::Symbol,
            idxs::Vector{Int}, w::Wire
        )
    if isempty(idxs)
        env[var] = WireVal(w)
        return
    end
    cur = env[var]
    for k in 1:(length(idxs) - 1)
        cur = cur.elems[idxs[k]]
    end
    cur.elems[idxs[end]] = WireVal(w)
end

function _get_val_at_path(
            env::Dict{Symbol,GValue}, var::Symbol, idxs::Vector{Int}
        )::GValue
    cur = env[var]
    for i in idxs
        cur = cur.elems[i]
    end
    return cur
end

# ---------------------------------------------------------------------------
# Gate Decomposition Emitters (ZYZ, KAK, Pauli Exp, Composites)
# ---------------------------------------------------------------------------

function _apply_1q_gate!(
            st::BlockState, gate::String, arg::GValue, opname::String
        )
    slot, is_dual = _extract_qubit_arg(st, arg, opname)
    w = _require_live_slot(st, slot, opname)
    if is_dual
        # Conjugate by H: dual(X)=Z, dual(Z)=X, dual(H)=H, general: H * G * H
        if gate == "X"
            w = op_1q!(st.builder, "Z", w)
        elseif gate == "Z"
            w = op_1q!(st.builder, "X", w)
        elseif gate == "H"
            w = op_1q!(st.builder, "H", w)
        else
            w = op_1q!(st.builder, "H", w)
            w = op_1q!(st.builder, gate, w)
            w = op_1q!(st.builder, "H", w)
        end
    else
        w = op_1q!(st.builder, gate, w)
    end
    _update_slot!(st, slot, w)
    return UNIT_VAL
end

function _apply_rot_1q!(
            st::BlockState, gate::String, qarg::GValue,
            angle_arg::GValue, opname::String
        )
    slot, is_dual = _extract_qubit_arg(st, qarg, opname)
    w = _require_live_slot(st, slot, opname)
    rot_w = _to_rotation_wire!(st, angle_arg)
    if is_dual
        if gate == "Rx"
            w = op_rot_1q!(st.builder, "Rz", w, rot_w)
        elseif gate == "Rz"
            w = op_rot_1q!(st.builder, "Rx", w, rot_w)
        else
            w = op_1q!(st.builder, "H", w)
            w = op_rot_1q!(st.builder, gate, w, rot_w)
            w = op_1q!(st.builder, "H", w)
        end
    else
        w = op_rot_1q!(st.builder, gate, w, rot_w)
    end
    _update_slot!(st, slot, w)
    return UNIT_VAL
end

function _apply_2q_gate!(
            st::BlockState, gate::String,
            a1::GValue, a2::GValue, opname::String
        )
    s1, d1 = _extract_qubit_arg(st, a1, opname)
    s2, d2 = _extract_qubit_arg(st, a2, opname)
    _check_distinct_slots!(st, Int[s1, s2], opname)
    w1 = _require_live_slot(st, s1, opname)
    w2 = _require_live_slot(st, s2, opname)
    d1 && (w1 = op_1q!(st.builder, "H", w1))
    d2 && (w2 = op_1q!(st.builder, "H", w2))
    w1, w2 = op_2q!(st.builder, gate, w1, w2)
    d1 && (w1 = op_1q!(st.builder, "H", w1))
    d2 && (w2 = op_1q!(st.builder, "H", w2))
    _update_slot!(st, s1, w1)
    _update_slot!(st, s2, w2)
    return UNIT_VAL
end

function _apply_decomp_gates!(
            st::BlockState, slots::Vector{Int}, gates::Vector{Tuple}
        )
    for g in gates
        op = g[1]
        if op == :h
            s = slots[g[2]]
            w = _require_live_slot(st, s, "decomp")
            _update_slot!(st, s, op_1q!(st.builder, "H", w))
        elseif op == :rx
            s = slots[g[2]]
            rw = op_const_rotation!(st.builder, Float64(g[3]) / Float64(π))
            w = _require_live_slot(st, s, "decomp")
            _update_slot!(st, s, op_rot_1q!(st.builder, "Rx", w, rw))
        elseif op == :ry
            s = slots[g[2]]
            rw = op_const_rotation!(st.builder, Float64(g[3]) / Float64(π))
            w = _require_live_slot(st, s, "decomp")
            _update_slot!(st, s, op_rot_1q!(st.builder, "Ry", w, rw))
        elseif op == :rz
            s = slots[g[2]]
            rw = op_const_rotation!(st.builder, Float64(g[3]) / Float64(π))
            w = _require_live_slot(st, s, "decomp")
            _update_slot!(st, s, op_rot_1q!(st.builder, "Rz", w, rw))
        elseif op == :cx
            sc, stgt = slots[g[2]], slots[g[3]]
            wc = _require_live_slot(st, sc, "decomp")
            wt = _require_live_slot(st, stgt, "decomp")
            wc, wt = op_2q!(st.builder, "CX", wc, wt)
            _update_slot!(st, sc, wc)
            _update_slot!(st, stgt, wt)
        end
    end
end

function _apply_pauli_exp!(
            st::BlockState, qargs::GValue, pauli_arg::GValue, θ_arg::GValue
        )
    if !(pauli_arg isa HostVal && pauli_arg.val isa AbstractString)
        _err(
            st,
            "pauli_exp requires a compile-time Pauli string (e.g. \"XZY\")"
        )
    end
    pstr = uppercase(String(pauli_arg.val))
    slots = Int[]
    duals = Bool[]
    if qargs isa RegVal || qargs isa TupleVal
        for e in qargs.elems
            s, is_d = _extract_qubit_arg(st, e, "pauli_exp")
            push!(slots, s)
            push!(duals, is_d)
        end
    elseif qargs isa QubitSlot || qargs isa DualQubit
        s, is_d = _extract_qubit_arg(st, qargs, "pauli_exp")
        push!(slots, s)
        push!(duals, is_d)
    else
        _err(st, "pauli_exp first argument must be a Qubit or qubit register")
    end
    if length(slots) != length(pstr)
        n_q = length(slots)
        n_p = length(pstr)
        _err(
            st,
            "pauli_exp: register length ($n_q) != Pauli string length ($n_p)"
        )
    end
    _check_distinct_slots!(st, slots, "pauli_exp")

    # Conjugate Pauli string by H on dual() positions:
    # H*X*H = Z, H*Z*H = X, H*Y*H = -Y (flips sign of θ).
    active = Tuple{Int,Char}[]
    flip_sign = false
    for (i, ch) in enumerate(pstr)
        eff_ch = ch
        if ch == 'I'
            continue
        elseif ch == 'X'
            duals[i] && (eff_ch = 'Z')
        elseif ch == 'Z'
            duals[i] && (eff_ch = 'X')
        elseif ch == 'Y'
            duals[i] && (flip_sign = !flip_sign)
        else
            _err(st, "Invalid Pauli character $(repr(ch)) in $(repr(pstr))")
        end
        push!(active, (slots[i], eff_ch))
    end
    isempty(active) && return UNIT_VAL

    # Basis change
    for (s, ch) in active
        w = _require_live_slot(st, s, "pauli_exp")
        if ch == 'X'
            w = op_1q!(st.builder, "H", w)
        elseif ch == 'Y'
            rw = op_const_rotation!(st.builder, 0.5)
            w = op_rot_1q!(st.builder, "Rx", w, rw)
        end
        _update_slot!(st, s, w)
    end
    # Forward CNOT ladder
    for k in 1:(length(active) - 1)
        sc, stgt = active[k][1], active[k + 1][1]
        wc = _require_live_slot(st, sc, "pauli_exp")
        wt = _require_live_slot(st, stgt, "pauli_exp")
        wc, wt = op_2q!(st.builder, "CX", wc, wt)
        _update_slot!(st, sc, wc)
        _update_slot!(st, stgt, wt)
    end
    # Central Rz(θ) (supports BOTH host constant AND runtime Float64/Rotation)
    last_s = active[end][1]
    eff_θ = flip_sign ? _eval_unary_op!(st, :-, θ_arg) : θ_arg
    rot_w = _to_rotation_wire!(st, eff_θ)
    w_last = _require_live_slot(st, last_s, "pauli_exp")
    _update_slot!(st, last_s, op_rot_1q!(st.builder, "Rz", w_last, rot_w))
    # Reverse CNOT ladder
    for k in (length(active) - 1):-1:1
        sc, stgt = active[k][1], active[k + 1][1]
        wc = _require_live_slot(st, sc, "pauli_exp")
        wt = _require_live_slot(st, stgt, "pauli_exp")
        wc, wt = op_2q!(st.builder, "CX", wc, wt)
        _update_slot!(st, sc, wc)
        _update_slot!(st, stgt, wt)
    end
    # Uncompute basis change
    for (s, ch) in active
        w = _require_live_slot(st, s, "pauli_exp")
        if ch == 'X'
            w = op_1q!(st.builder, "H", w)
        elseif ch == 'Y'
            rw = op_const_rotation!(st.builder, -0.5)
            w = op_rot_1q!(st.builder, "Rx", w, rw)
        end
        _update_slot!(st, s, w)
    end
    return UNIT_VAL
end

# ---------------------------------------------------------------------------
# Built-in Call Dispatch
# ---------------------------------------------------------------------------

function _emit_result!(st::BlockState, tag_gv::GValue, val_gv::GValue)
    if !(tag_gv isa HostVal && tag_gv.val isa AbstractString)
        _err(st, "`result(tag, val)` requires a compile-time String tag")
    end
    tag = String(tag_gv.val)

    if val_gv isa RegVal || val_gv isa TupleVal
        elems = val_gv.elems
        if isempty(elems)
            _err(st, "`result($(repr(tag)), ...)` cannot emit an empty array")
        end
        # Determine element type from first element
        first_w = _lift_to_wire!(st, elems[1])
        et = first_w.ty
        wires = Wire[first_w]
        for i in 2:length(elems)
            push!(wires, _lift_to_wire!(st, elems[i]; target = et))
        end
        if et == HUGRBool
            op_result_array_bool!(st.builder, tag, wires)
        elseif et == HUGRInt64
            op_result_array_int!(st.builder, tag, wires)
        elseif et == HUGRFloat()
            op_result_array_f64!(st.builder, tag, wires)
        else
            _err(
                st,
                "`result` array elements must be Bool, Int64, or Float64; " *
                "got $et"
            )
        end
        return UNIT_VAL
    elseif val_gv isa HostVal && val_gv.val isa AbstractVector
        arr = val_gv.val
        if isempty(arr)
            _err(st, "`result($(repr(tag)), ...)` cannot emit an empty array")
        end
        first_w = _lift_to_wire!(st, HostVal(arr[1]))
        et = first_w.ty
        wires = Wire[first_w]
        for i in 2:length(arr)
            push!(wires, _lift_to_wire!(st, HostVal(arr[i]); target = et))
        end
        if et == HUGRBool
            op_result_array_bool!(st.builder, tag, wires)
        elseif et == HUGRInt64
            op_result_array_int!(st.builder, tag, wires)
        elseif et == HUGRFloat()
            op_result_array_f64!(st.builder, tag, wires)
        else
            _err(
                st,
                "`result` array elements must be Bool, Int64, or Float64; " *
                "got $et"
            )
        end
        return UNIT_VAL
    else
        w = _lift_to_wire!(st, val_gv)
        if w.ty == HUGRBool
            op_result_bool!(st.builder, tag, w)
        elseif w.ty == HUGRInt64
            op_result_int!(st.builder, tag, w)
        elseif w.ty == HUGRFloat()
            op_result_f64!(st.builder, tag, w)
        else
            _err(
                st,
                "`result` supports Bool, Int64, Float64 (or arrays thereof), " *
                "got $(w.ty)"
            )
        end
        return UNIT_VAL
    end
end

function _measure_value!(st::BlockState, arg::GValue, opname::String)
    if arg isa RegVal
        bits = GValue[_measure_value!(st, e, opname) for e in arg.elems]
        return RegVal(bits)
    elseif arg isa TupleVal
        bits = GValue[_measure_value!(st, e, opname) for e in arg.elems]
        return TupleVal(bits)
    end
    slot, is_dual = _extract_qubit_arg(st, arg, opname)
    w = _consume_slot!(st, slot, "measured")
    if is_dual
        w = op_1q!(st.builder, "H", w)
    end
    m = op_measure_free!(st.builder, w)
    b = op_read_measurement!(st.builder, m)
    return WireVal(b)
end

function _discard_value!(st::BlockState, arg::GValue)
    if arg isa RegVal || arg isa TupleVal
        for e in arg.elems
            _discard_value!(st, e)
        end
        return UNIT_VAL
    end
    slot, _ = _extract_qubit_arg(st, arg, "discard")
    w = _consume_slot!(st, slot, "discarded")
    op_qfree!(st.builder, w)
    return UNIT_VAL
end

function _qbool_alloc!(st::BlockState, args::Vector{GValue})
    w = op_qalloc!(st.builder)
    if !isempty(args)
        a = args[1]
        if a isa HostVal
            v = a.val
            if v isa Bool
                v && (w = op_1q!(st.builder, "X", w))
            elseif v isa Real
                p = Float64(v)
                if !(0.0 <= p <= 1.0)
                    _err(st, "QBool(p) probability p=$p must be in [0, 1]")
                end
                if abs(p - 0.5) < 1e-12
                    w = op_1q!(st.builder, "H", w)
                elseif p > 0.0
                    θ = 2.0 * asin(sqrt(p))
                    rw = op_const_rotation!(st.builder, θ / Float64(π))
                    w = op_rot_1q!(st.builder, "Ry", w, rw)
                end
            else
                _err(
                    st,
                    "QBool(...) expects Bool or probability in [0, 1], " *
                    "got $(typeof(v))"
                )
            end
        elseif a isa WireVal && a.wire.ty == HUGRBool
            # Runtime QBool(b::Bool): allocate |0⟩, conditionally apply X if b!
            slot_val = _alloc_slot!(st, w, "qbool")
            # Build inline 2-branch conditional X
            _emit_cond_x_on_slot!(st, a.wire, slot_val.slot)
            return slot_val
        else
            _err(st, "Unsupported argument to QBool: $(typeof(a))")
        end
    end
    return _alloc_slot!(st, w, "qbool")
end

function _emit_cond_x_on_slot!(st::BlockState, cond_w::Wire, slot::Int)
    qw      = _require_live_slot(st, slot, "QBool")
    alloc   = st.mc.alloc
    entry_c = fresh_ctrl!(alloc)
    false_c = fresh_ctrl!(alloc)
    true_c  = fresh_ctrl!(alloc)
    exit_c  = fresh_ctrl!(alloc)

    # Entry block: (Bool, Qubit) -> branch on Bool carrying Qubit
    entry_tys = HUGRType[HUGRBool, HUGRQubit()]
    q_tys     = Vector{HUGRType}[HUGRType[HUGRQubit()], HUGRType[HUGRQubit()]]
    eb        = DFGBuilder(alloc, entry_tys, entry_tys)
    finish_dfg!(eb, Wire[eb.dfg.inputs[1], eb.dfg.inputs[2]])
    b_entry = BasicBlock(entry_c, Int[false_c, true_c], entry_tys, q_tys, eb.dfg)

    # False block: identity
    unit_q = HUGRType[HUGRUnit, HUGRQubit()]
    one_q  = HUGRType[HUGRQubit()]
    fb     = DFGBuilder(alloc, one_q, unit_q)
    u_f    = emit_const!(fb, ConstUnitSum(1, 0))
    finish_dfg!(fb, Wire[u_f, fb.dfg.inputs[1]])
    b_false = BasicBlock(
        false_c, Int[exit_c], one_q, Vector{HUGRType}[one_q], fb.dfg
    )

    # True block: apply X
    tb  = DFGBuilder(alloc, one_q, unit_q)
    u_t = emit_const!(tb, ConstUnitSum(1, 0))
    qx  = op_1q!(tb, "X", tb.dfg.inputs[1])
    finish_dfg!(tb, Wire[u_t, qx])
    b_true = BasicBlock(
        true_c, Int[exit_c], one_q, Vector{HUGRType}[one_q], tb.dfg
    )

    outs = emit_cfg!(
        st.builder, Wire[cond_w, qw], one_q,
        entry_c, exit_c, BasicBlock[b_entry, b_false, b_true]
    )
    _update_slot!(st, slot, outs[1])
end

# ---------------------------------------------------------------------------
# Binary & Unary Operators (Host + Runtime HUGR)
# ---------------------------------------------------------------------------

function _eval_unary_op!(st::BlockState, op::Symbol, x::GValue)
    if x isa HostVal
        if op == :!
            return HostVal(!x.val)
        elseif op == :-
            return HostVal(-x.val)
        elseif op == :+
            return HostVal(+x.val)
        end
    end
    w = _lift_to_wire!(st, x)
    if op == :!
        w.ty == HUGRBool || _err(st, "Unary `!` requires Bool, got $(w.ty)")
        return WireVal(op_not!(st.builder, w))
    elseif op == :-
        if w.ty == HUGRInt64
            return WireVal(op_ineg!(st.builder, w))
        elseif w.ty == HUGRFloat()
            return WireVal(op_fneg!(st.builder, w))
        elseif w.ty == HUGRRotation()
            ht = op_to_halfturns!(st.builder, w)
            return WireVal(
                op_from_halfturns!(st.builder, op_fneg!(st.builder, ht))
            )
        else
            _err(st, "Unary `-` not supported on $(w.ty)")
        end
    elseif op == :+
        return WireVal(w)
    end
    _err(st, "Unsupported unary operator `$op`")
end

function _eval_binary_op!(st::BlockState, op::Symbol, a::GValue, b::GValue)
    # Sturm-style quantum XOR: `false ⊻ q` or `true ⊻ q` creates entangled
    # fresh qubit.
    if op == :⊻ && (b isa QubitSlot || b isa DualQubit) &&
            a isa HostVal && a.val isa Bool
        fresh = _qbool_alloc!(st, GValue[a])
        _apply_2q_gate!(st, "CX", b, fresh, "⊻")
        return fresh
    end
    if op == :⊻ && (a isa QubitSlot || a isa DualQubit) &&
            b isa HostVal && b.val isa Bool
        fresh = _qbool_alloc!(st, GValue[b])
        _apply_2q_gate!(st, "CX", a, fresh, "⊻")
        return fresh
    end

    # Pure host evaluation when both operands are compile-time HostVals
    if a isa HostVal && b isa HostVal
        fn = getfield(Base, op)
        return HostVal(fn(a.val, b.val))
    end

    # Special case: range `a:b` with runtime Int64 endpoints -> handled in `for`
    wa = _lift_to_wire!(st, a)
    wb = _lift_to_wire!(st, b)

    # Rotation arithmetic
    if wa.ty == HUGRRotation() || wb.ty == HUGRRotation()
        if op == :+
            ra = _to_rotation_wire!(st, a)
            rb = _to_rotation_wire!(st, b)
            return WireVal(op_radd!(st.builder, ra, rb))
        elseif op == :-
            ha = if wa.ty == HUGRRotation()
                op_to_halfturns!(st.builder, wa)
            else
                _lift_to_wire!(st, a; target = HUGRFloat())
            end
            hb = if wb.ty == HUGRRotation()
                op_to_halfturns!(st.builder, wb)
            else
                _lift_to_wire!(st, b; target = HUGRFloat())
            end
            return WireVal(
                op_from_halfturns!(st.builder, op_fsub!(st.builder, ha, hb))
            )
        elseif op == :*
            if wa.ty == HUGRRotation()
                ha = op_to_halfturns!(st.builder, wa)
                fb = _lift_to_wire!(st, b; target = HUGRFloat())
                return WireVal(
                    op_from_halfturns!(st.builder, op_fmul!(st.builder, ha, fb))
                )
            else
                fa = _lift_to_wire!(st, a; target = HUGRFloat())
                hb = op_to_halfturns!(st.builder, wb)
                return WireVal(
                    op_from_halfturns!(st.builder, op_fmul!(st.builder, fa, hb))
                )
            end
        elseif op == :/
            ha = op_to_halfturns!(st.builder, wa)
            fb = _lift_to_wire!(st, b; target = HUGRFloat())
            return WireVal(
                op_from_halfturns!(st.builder, op_fdiv!(st.builder, ha, fb))
            )
        end
    end

    # Promote Int + Float -> Float (and `/` always promotes to Float in Julia!)
    if op == :/ || wa.ty == HUGRFloat() || wb.ty == HUGRFloat()
        fa = wa.ty == HUGRFloat() ? wa :
            _lift_to_wire!(st, a; target = HUGRFloat())
        fb = wb.ty == HUGRFloat() ? wb :
            _lift_to_wire!(st, b; target = HUGRFloat())
        if op == :+
            return WireVal(op_fadd!(st.builder, fa, fb))
        elseif op == :-
            return WireVal(op_fsub!(st.builder, fa, fb))
        elseif op == :*
            return WireVal(op_fmul!(st.builder, fa, fb))
        elseif op == :/
            return WireVal(op_fdiv!(st.builder, fa, fb))
        elseif op == :(==)
            return WireVal(op_feq!(st.builder, fa, fb))
        elseif op == :(!=)
            return WireVal(op_fne!(st.builder, fa, fb))
        elseif op == :(<)
            return WireVal(op_flt!(st.builder, fa, fb))
        elseif op == :(<=)
            return WireVal(op_fle!(st.builder, fa, fb))
        elseif op == :(>)
            return WireVal(op_fgt!(st.builder, fa, fb))
        elseif op == :(>=)
            return WireVal(op_fge!(st.builder, fa, fb))
        else
            _err(st, "Unsupported Float64 binary operator `$op`")
        end
    end

    # Bool ops
    if wa.ty == HUGRBool && wb.ty == HUGRBool
        if op == :&
            return WireVal(op_and!(st.builder, wa, wb))
        elseif op == :|
            return WireVal(op_or!(st.builder, wa, wb))
        elseif op == :⊻
            return WireVal(op_xor!(st.builder, wa, wb))
        elseif op == :(==)
            return WireVal(op_beq!(st.builder, wa, wb))
        elseif op == :(!=)
            return WireVal(op_xor!(st.builder, wa, wb))
        end
        # Allow Bool arithmetic promotion to Int64 for + / - / *
        wa = op_bool_to_int!(st.builder, wa)
        wb = op_bool_to_int!(st.builder, wb)
    end

    # Int64 ops (also promote Bool + Int64 -> Int64)
    if wa.ty == HUGRInt64 || wb.ty == HUGRInt64
        ia = wa.ty == HUGRInt64 ? wa :
            _lift_to_wire!(st, a; target = HUGRInt64)
        ib = wb.ty == HUGRInt64 ? wb :
            _lift_to_wire!(st, b; target = HUGRInt64)
        if op == :+
            return WireVal(op_iadd!(st.builder, ia, ib))
        elseif op == :-
            return WireVal(op_isub!(st.builder, ia, ib))
        elseif op == :*
            return WireVal(op_imul!(st.builder, ia, ib))
        elseif op == :÷
            return WireVal(op_idiv_s!(st.builder, ia, ib))
        elseif op == :%
            return WireVal(op_imod_s!(st.builder, ia, ib))
        elseif op == :&
            return WireVal(op_iand!(st.builder, ia, ib))
        elseif op == :|
            return WireVal(op_ior!(st.builder, ia, ib))
        elseif op == :⊻
            return WireVal(op_ixor!(st.builder, ia, ib))
        elseif op == :(==)
            return WireVal(op_ieq!(st.builder, ia, ib))
        elseif op == :(!=)
            return WireVal(op_ine!(st.builder, ia, ib))
        elseif op == :(<)
            return WireVal(op_ilt_s!(st.builder, ia, ib))
        elseif op == :(<=)
            return WireVal(op_ile_s!(st.builder, ia, ib))
        elseif op == :(>)
            return WireVal(op_igt_s!(st.builder, ia, ib))
        elseif op == :(>=)
            return WireVal(op_ige_s!(st.builder, ia, ib))
        else
            _err(st, "Unsupported Int64 binary operator `$op`")
        end
    end

    _err(st, "Unsupported binary operator `$op` on types ($(wa.ty), $(wb.ty))")
end

# ---------------------------------------------------------------------------
# Built-in Function Calls
# ---------------------------------------------------------------------------

const _1Q_GATE_MAP = Dict{Symbol,String}(
    :h => "H", :dual!  => "H",
    :x => "X", :not!   => "X",
    :y => "Y",
    :z => "Z", :phase! => "Z",
    :s => "S", :sdg    => "Sdg",
    :t => "T", :tdg    => "Tdg",
    :v => "V", :vdg    => "Vdg"
)

const _2Q_GATE_MAP = Dict{Symbol,String}(
    :cx => "CX", :cnot => "CX",
    :cy => "CY",
    :cz => "CZ"
)

const _ROT_GATE_MAP = Dict{Symbol,String}(
    :rx => "Rx",
    :ry => "Ry",
    :rz => "Rz"
)

const _BINARY_OPS = Set{Symbol}([
    :+, :-, :*, :/, :÷, :%, :(==), :(!=), :(<), :(<=), :(>), :(>=),
    :&, :|, :⊻, :^
])

function _eval_call!(st::BlockState, fn_expr, arg_exprs::Vector{Any})
    # Handle binary/unary operator calls directly
    if fn_expr isa Symbol
        if fn_expr in (:!, :-, :+) && length(arg_exprs) == 1
            return _eval_unary_op!(st, fn_expr, _eval_expr!(st, arg_exprs[1]))
        elseif fn_expr in _BINARY_OPS && length(arg_exprs) == 2
            a = _eval_expr!(st, arg_exprs[1])
            b = _eval_expr!(st, arg_exprs[2])
            if fn_expr == :^ && a isa HostVal && b isa HostVal
                return HostVal(a.val ^ b.val)
            end
            return _eval_binary_op!(st, fn_expr, a, b)
        end
    end

    # Handle range `a:b` or `a:s:b`
    if fn_expr == :(:)
        vals = GValue[_eval_expr!(st, ae) for ae in arg_exprs]
        if all(v -> v isa HostVal, vals)
            raw = [v.val for v in vals]
            r = length(raw) == 2 ? (raw[1]:raw[2]) : (raw[1]:raw[2]:raw[3])
            return HostVal(r)
        else
            return TupleVal(vcat(GValue[HostVal(:__runtime_range__)], vals))
        end
    end

    # Evaluate arguments eagerly
    args = GValue[_eval_expr!(st, ae) for ae in arg_exprs]

    if fn_expr isa Symbol
        # Qubit allocation
        if fn_expr == :qubit
            isempty(args) || _err(st, "`qubit()` takes no arguments")
            w = op_qalloc!(st.builder)
            return _alloc_slot!(st, w, "qubit")
        elseif fn_expr == :qubits
            if !(length(args) == 1 && args[1] isa HostVal &&
                    args[1].val isa Integer)
                _err(st, "`qubits(n)` requires a compile-time integer `n`")
            end
            n = Int(args[1].val)
            n >= 0 || _err(st, "`qubits(n)` requires n >= 0, got $n")
            elems = GValue[
                _alloc_slot!(st, op_qalloc!(st.builder), "q[$i]")
                for i in 1:n
            ]
            return RegVal(elems)
        elseif fn_expr == :QBool || fn_expr == :qbool
            return _qbool_alloc!(st, args)

        # Sturm conjugate-basis view
        elseif fn_expr == :dual
            length(args) == 1 || _err(st, "`dual(q)` expects 1 argument")
            s, is_d = _extract_qubit_arg(st, args[1], "dual")
            _require_live_slot(st, s, "dual")
            return is_d ? QubitSlot(s) : DualQubit(s)

        # Measurement & lifecycle
        elseif fn_expr == :measure || fn_expr == :Bool
            length(args) == 1 || _err(st, "`$fn_expr(q)` expects 1 argument")
            is_q = args[1] isa QubitSlot || args[1] isa DualQubit ||
                args[1] isa RegVal
            if fn_expr == :Bool && !is_q
                if args[1] isa HostVal
                    return HostVal(Bool(args[1].val))
                end
                return WireVal(_lift_to_wire!(st, args[1]; target = HUGRBool))
            end
            return _measure_value!(st, args[1], string(fn_expr))
        elseif fn_expr == :dual_measure
            if length(args) != 1
                _err(st, "`dual_measure(q)` expects 1 argument")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "dual_measure")
            target = is_d ? QubitSlot(s) : DualQubit(s)
            return _measure_value!(st, target, "dual_measure")
        elseif fn_expr == :lazy_measure
            if length(args) != 1
                _err(st, "`lazy_measure(q)` expects 1 argument")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "lazy_measure")
            w = _consume_slot!(st, s, "lazily measured")
            is_d && (w = op_1q!(st.builder, "H", w))
            return WireVal(op_measure_free!(st.builder, w))
        elseif fn_expr == :read
            if length(args) != 1
                _err(st, "`read(m)` expects 1 Measurement argument")
            end
            is_meas = args[1] isa WireVal &&
                args[1].wire.ty == HUGRMeasurement()
            is_meas || _err(st, "`read(m)` expects a Measurement value")
            return WireVal(op_read_measurement!(st.builder, args[1].wire))
        elseif fn_expr == :project_z
            if length(args) != 1
                _err(st, "`project_z(q)` expects 1 Qubit argument")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "project_z")
            w = _require_live_slot(st, s, "project_z")
            is_d && (w = op_1q!(st.builder, "H", w))
            w_out, bit = op_project_z!(st.builder, w)
            is_d && (w_out = op_1q!(st.builder, "H", w_out))
            _update_slot!(st, s, w_out)
            return WireVal(bit)
        elseif fn_expr == :measure_and_reset
            if length(args) != 1
                _err(st, "`measure_and_reset(q)` expects 1 Qubit argument")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "measure_and_reset")
            w = _require_live_slot(st, s, "measure_and_reset")
            is_d && (w = op_1q!(st.builder, "H", w))
            w_out, bit = op_helios_measure_reset!(st.builder, w)
            is_d && (w_out = op_1q!(st.builder, "H", w_out))
            _update_slot!(st, s, w_out)
            return WireVal(bit)
        elseif fn_expr == :discard
            length(args) == 1 || _err(st, "`discard(q)` expects 1 argument")
            return _discard_value!(st, args[1])
        elseif fn_expr == :reset
            length(args) == 1 || _err(st, "`reset(q)` expects 1 argument")
            s, is_d = _extract_qubit_arg(st, args[1], "reset")
            w = _require_live_slot(st, s, "reset")
            w = op_reset!(st.builder, w)
            is_d && (w = op_1q!(st.builder, "H", w))
            _update_slot!(st, s, w)
            return UNIT_VAL

        # Standard 1-qubit gates
        elseif haskey(_1Q_GATE_MAP, fn_expr)
            if length(args) != 1
                _err(st, "`$fn_expr(q)` expects 1 argument")
            end
            return _apply_1q_gate!(
                st, _1Q_GATE_MAP[fn_expr], args[1], string(fn_expr)
            )

        # Standard 1-qubit rotation gates
        elseif haskey(_ROT_GATE_MAP, fn_expr)
            if length(args) != 2
                _err(st, "`$fn_expr(q, θ)` expects 2 arguments")
            end
            return _apply_rot_1q!(
                st, _ROT_GATE_MAP[fn_expr], args[1], args[2], string(fn_expr)
            )

        # u3(q, θ, ϕ, λ) = Rz(ϕ) * Ry(θ) * Rz(λ)
        elseif fn_expr == :u3
            if length(args) != 4
                _err(st, "`u3(q, θ, ϕ, λ)` expects 4 arguments")
            end
            _apply_rot_1q!(st, "Rz", args[1], args[4], "u3")
            _apply_rot_1q!(st, "Ry", args[1], args[2], "u3")
            _apply_rot_1q!(st, "Rz", args[1], args[3], "u3")
            return UNIT_VAL

        # Standard 2-qubit gates
        elseif haskey(_2Q_GATE_MAP, fn_expr)
            if length(args) != 2
                _err(st, "`$fn_expr(c, t)` expects 2 arguments")
            end
            return _apply_2q_gate!(
                st, _2Q_GATE_MAP[fn_expr], args[1], args[2], string(fn_expr)
            )

        # CRz(c, t, θ)
        elseif fn_expr == :crz
            if length(args) != 3
                _err(st, "`crz(c, t, θ)` expects 3 arguments")
            end
            s1, d1 = _extract_qubit_arg(st, args[1], "crz")
            s2, d2 = _extract_qubit_arg(st, args[2], "crz")
            _check_distinct_slots!(st, Int[s1, s2], "crz")
            w1 = _require_live_slot(st, s1, "crz")
            w2 = _require_live_slot(st, s2, "crz")
            rw = _to_rotation_wire!(st, args[3])
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            w1, w2 = op_crz!(st.builder, w1, w2, rw)
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            _update_slot!(st, s1, w1)
            _update_slot!(st, s2, w2)
            return UNIT_VAL

        # Toffoli / CCX
        elseif fn_expr == :toffoli || fn_expr == :ccx
            if length(args) != 3
                _err(st, "`$fn_expr(c1, c2, t)` expects 3 arguments")
            end
            name = string(fn_expr)
            s1, d1 = _extract_qubit_arg(st, args[1], name)
            s2, d2 = _extract_qubit_arg(st, args[2], name)
            s3, d3 = _extract_qubit_arg(st, args[3], name)
            _check_distinct_slots!(st, Int[s1, s2, s3], name)
            w1 = _require_live_slot(st, s1, name)
            w2 = _require_live_slot(st, s2, name)
            w3 = _require_live_slot(st, s3, name)
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            d3 && (w3 = op_1q!(st.builder, "H", w3))
            w1, w2, w3 = op_toffoli!(st.builder, w1, w2, w3)
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            d3 && (w3 = op_1q!(st.builder, "H", w3))
            _update_slot!(st, s1, w1)
            _update_slot!(st, s2, w2)
            _update_slot!(st, s3, w3)
            return UNIT_VAL

        # Composite 2-qubit gates: swap, rxx, ryy, rzz
        elseif fn_expr == :swap
            if length(args) != 2
                _err(st, "`swap(q1, q2)` expects 2 arguments")
            end
            _apply_2q_gate!(st, "CX", args[1], args[2], "swap")
            _apply_2q_gate!(st, "CX", args[2], args[1], "swap")
            _apply_2q_gate!(st, "CX", args[1], args[2], "swap")
            return UNIT_VAL
        elseif fn_expr == :rxx
            if length(args) != 3
                _err(st, "`rxx(q1, q2, θ)` expects 3 arguments")
            end
            pair = TupleVal(GValue[args[1], args[2]])
            return _apply_pauli_exp!(st, pair, HostVal("XX"), args[3])
        elseif fn_expr == :ryy
            if length(args) != 3
                _err(st, "`ryy(q1, q2, θ)` expects 3 arguments")
            end
            pair = TupleVal(GValue[args[1], args[2]])
            return _apply_pauli_exp!(st, pair, HostVal("YY"), args[3])
        elseif fn_expr == :rzz
            if length(args) != 3
                _err(st, "`rzz(q1, q2, θ)` expects 3 arguments")
            end
            pair = TupleVal(GValue[args[1], args[2]])
            return _apply_pauli_exp!(st, pair, HostVal("ZZ"), args[3])

        # Quantinuum Helios native gates (radians!)
        elseif fn_expr == :phased_x
            if length(args) != 3
                _err(st, "`phased_x(q, θ, ϕ)` expects 3 arguments")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "phased_x")
            w = _require_live_slot(st, s, "phased_x")
            t1 = _to_radians_wire!(st, args[2])
            t2 = _to_radians_wire!(st, args[3])
            is_d && (w = op_1q!(st.builder, "H", w))
            w = op_helios_phased_x!(st.builder, w, t1, t2)
            is_d && (w = op_1q!(st.builder, "H", w))
            _update_slot!(st, s, w)
            return UNIT_VAL
        elseif fn_expr == :zz_phase
            if length(args) != 3
                _err(st, "`zz_phase(q1, q2, θ)` expects 3 arguments")
            end
            s1, d1 = _extract_qubit_arg(st, args[1], "zz_phase")
            s2, d2 = _extract_qubit_arg(st, args[2], "zz_phase")
            _check_distinct_slots!(st, Int[s1, s2], "zz_phase")
            w1 = _require_live_slot(st, s1, "zz_phase")
            w2 = _require_live_slot(st, s2, "zz_phase")
            tw = _to_radians_wire!(st, args[3])
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            w1, w2 = op_helios_zz_phase!(st.builder, w1, w2, tw)
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            _update_slot!(st, s1, w1)
            _update_slot!(st, s2, w2)
            return UNIT_VAL
        elseif fn_expr == :zz_max
            if length(args) != 2
                _err(st, "`zz_max(q1, q2)` expects 2 arguments")
            end
            s1, d1 = _extract_qubit_arg(st, args[1], "zz_max")
            s2, d2 = _extract_qubit_arg(st, args[2], "zz_max")
            _check_distinct_slots!(st, Int[s1, s2], "zz_max")
            w1 = _require_live_slot(st, s1, "zz_max")
            w2 = _require_live_slot(st, s2, "zz_max")
            tw = emit_const!(st.builder, ConstFloat(Float64(π / 2)))
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            w1, w2 = op_helios_zz_phase!(st.builder, w1, w2, tw)
            d1 && (w1 = op_1q!(st.builder, "H", w1))
            d2 && (w2 = op_1q!(st.builder, "H", w2))
            _update_slot!(st, s1, w1)
            _update_slot!(st, s2, w2)
            return UNIT_VAL
        elseif fn_expr == :helios_rz
            if length(args) != 2
                _err(st, "`helios_rz(q, θ)` expects 2 arguments")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "helios_rz")
            w = _require_live_slot(st, s, "helios_rz")
            tw = _to_radians_wire!(st, args[2])
            is_d && (w = op_1q!(st.builder, "H", w))
            w = op_helios_rz!(st.builder, w, tw)
            is_d && (w = op_1q!(st.builder, "H", w))
            _update_slot!(st, s, w)
            return UNIT_VAL

        # High-level mathematical / VQE / MPS operations
        elseif fn_expr == :pauli_exp
            if length(args) != 3
                _err(st, "`pauli_exp(qs, pauli_str, θ)` expects 3 arguments")
            end
            return _apply_pauli_exp!(st, args[1], args[2], args[3])
        elseif fn_expr == :unitary1q!
            if length(args) != 2
                _err(st, "`unitary1q!(q, U)` expects 2 arguments")
            end
            s, is_d = _extract_qubit_arg(st, args[1], "unitary1q!")
            if !(args[2] isa HostVal && args[2].val isa AbstractMatrix)
                _err(
                    st,
                    "`unitary1q!(q, U)` requires a compile-time 2×2 unitary " *
                    "matrix `U`"
                )
            end
            U = ComplexF64.(args[2].val)
            if is_d
                H2 = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
                U = H2 * U * H2
            end
            e = zyz_decompose(U)
            gates = Tuple[]
            abs(mod2pi(e.δ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.δ))
            abs(mod2pi(e.β + π) - π) > 1e-10 && push!(gates, (:ry, 1, e.β))
            abs(mod2pi(e.γ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.γ))
            _apply_decomp_gates!(st, Int[s], gates)
            return UNIT_VAL
        elseif fn_expr == :unitary2q!
            if length(args) != 3
                _err(st, "`unitary2q!(q0, q1, U)` expects 3 arguments")
            end
            s0, d0 = _extract_qubit_arg(st, args[1], "unitary2q!")
            s1, d1 = _extract_qubit_arg(st, args[2], "unitary2q!")
            _check_distinct_slots!(st, Int[s0, s1], "unitary2q!")
            if !(args[3] isa HostVal && args[3].val isa AbstractMatrix)
                _err(
                    st,
                    "`unitary2q!(q0, q1, U)` requires a compile-time 4×4 " *
                    "unitary matrix `U`"
                )
            end
            U = ComplexF64.(args[3].val)
            if d0 || d1
                I2 = Matrix{ComplexF64}(I, 2, 2)
                H2 = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
                conj_m = kron(d0 ? H2 : I2, d1 ? H2 : I2)
                U = conj_m * U * conj_m
            end
            gates = kak_to_circuit_gates(U)
            _apply_decomp_gates!(st, Int[s0, s1], gates)
            return UNIT_VAL
        elseif fn_expr == :global_phase
            if length(args) != 1
                _err(st, "`global_phase(θ)` expects 1 argument")
            end
            rw = _to_rotation_wire!(st, args[1])
            op_global_phase!(st.builder, rw)
            return UNIT_VAL
        elseif fn_expr == :symbolic_angle
            if !(length(args) == 1 && args[1] isa HostVal &&
                    args[1].val isa AbstractString)
                _err(
                    st,
                    "`symbolic_angle(name)` expects 1 compile-time String"
                )
            end
            return HostVal(SymbolicAngle(String(args[1].val)))

        # Results
        elseif fn_expr == :result
            if length(args) != 2
                _err(st, "`result(tag, value)` expects 2 arguments")
            end
            return _emit_result!(st, args[1], args[2])

        # Angle / classical conversions & math
        elseif fn_expr == :angle || fn_expr == :Angle
            length(args) == 1 || _err(st, "`angle(ht)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(Angle(Float64(args[1].val)))
            else
                fw = _lift_to_wire!(st, args[1]; target = HUGRFloat())
                return WireVal(op_from_halfturns!(st.builder, fw))
            end
        elseif fn_expr == :halfturns
            length(args) == 1 || _err(st, "`halfturns(a)` expects 1 argument")
            if args[1] isa HostVal
                v = args[1].val
                ht = v isa Angle ? v.halfturns : Float64(v) / Float64(π)
                return HostVal(ht)
            else
                rw = _to_rotation_wire!(st, args[1])
                return WireVal(op_to_halfturns!(st.builder, rw))
            end
        elseif fn_expr == :float || fn_expr == :Float64
            length(args) == 1 || _err(st, "`$fn_expr(x)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(Float64(args[1].val))
            else
                return WireVal(_lift_to_wire!(st, args[1]; target = HUGRFloat()))
            end
        elseif fn_expr == :Int || fn_expr == :Int64
            length(args) == 1 || _err(st, "`$fn_expr(x)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(Int64(args[1].val))
            else
                return WireVal(_lift_to_wire!(st, args[1]; target = HUGRInt64))
            end
        elseif fn_expr == :abs
            length(args) == 1 || _err(st, "`abs(x)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(abs(args[1].val))
            end
            w = _lift_to_wire!(st, args[1])
            w.ty == HUGRInt64 && return WireVal(op_iabs!(st.builder, w))
            w.ty == HUGRFloat() && return WireVal(op_fabs!(st.builder, w))
            _err(st, "`abs` unsupported on $(w.ty)")
        elseif fn_expr == :floor
            length(args) == 1 || _err(st, "`floor(x)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(floor(args[1].val))
            end
            fw = _lift_to_wire!(st, args[1]; target = HUGRFloat())
            return WireVal(op_ffloor!(st.builder, fw))
        elseif fn_expr == :ceil
            length(args) == 1 || _err(st, "`ceil(x)` expects 1 argument")
            if args[1] isa HostVal
                return HostVal(ceil(args[1].val))
            end
            fw = _lift_to_wire!(st, args[1]; target = HUGRFloat())
            return WireVal(op_fceil!(st.builder, fw))

        # Collection helpers over RegVal / TupleVal
        elseif fn_expr == :length && length(args) == 1 &&
                (args[1] isa RegVal || args[1] isa TupleVal)
            return HostVal(length(args[1].elems))
        elseif fn_expr == :eachindex && length(args) == 1 &&
                (args[1] isa RegVal || args[1] isa TupleVal)
            return HostVal(1:length(args[1].elems))
        elseif fn_expr == :first && length(args) == 1 &&
                (args[1] isa RegVal || args[1] isa TupleVal)
            el = first(args[1].elems)
            el isa MovedVar && _own_err(
                st, "Use of moved qubit `$(el.name)`: $(el.reason)"
            )
            return el
        elseif fn_expr == :last && length(args) == 1 &&
                (args[1] isa RegVal || args[1] isa TupleVal)
            el = last(args[1].elems)
            el isa MovedVar && _own_err(
                st, "Use of moved qubit `$(el.name)`: $(el.reason)"
            )
            return el
        elseif fn_expr == :reverse && length(args) == 1 &&
                args[1] isa RegVal
            for el in args[1].elems
                el isa MovedVar && _own_err(
                    st, "Use of moved qubit `$(el.name)`: $(el.reason)"
                )
            end
            return RegVal(reverse(args[1].elems))
        elseif fn_expr == :push! && length(args) == 2 &&
                args[1] isa RegVal
            push!(args[1].elems, args[2])
            return args[1]
        end
    end

    # Resolve callable in env or source_mod (either another @guppy function OR
    # a Julia host function)
    callee_val = _resolve_callable(st, fn_expr)
    if callee_val isa GuppyFunction
        return _call_guppy_subroutine!(st, callee_val, args)
    elseif all(a -> a isa HostVal, args)
        raw_args = [a.val for a in args]
        return HostVal(callee_val(raw_args...))
    else
        _err(
            st,
            "Cannot call non-@guppy host function `$fn_expr` with runtime " *
            "quantum/classical arguments"
        )
    end
end

function _resolve_callable(st::BlockState, fn_expr)
    if fn_expr isa Symbol
        if haskey(st.env, fn_expr) && st.env[fn_expr] isa HostVal
            return st.env[fn_expr].val
        end
        if haskey(st.local_scope, fn_expr)
            return st.local_scope[fn_expr]
        end
        if isdefined(st.source_mod, fn_expr)
            return getfield(st.source_mod, fn_expr)
        end
        if isdefined(Base, fn_expr)
            return getfield(Base, fn_expr)
        end
        _err(st, "Undefined function `$fn_expr`")
    else
        # Qualified call like `LinearAlgebra.norm` or module-qualified Guppy fn
        v = _eval_expr!(st, fn_expr)
        v isa HostVal || _err(st, "Expression `$fn_expr` is not callable")
        return v.val
    end
end

# ---------------------------------------------------------------------------
# Subroutine Compilation (HUGR FuncDefn + CallNode OR Specialization/Inlining)
# ---------------------------------------------------------------------------

function _parse_type_annotation(mod::Module, ty_ex)
    ty_ex === nothing && return (nothing, false)
    if ty_ex == :Qubit || ty_ex == :QBool
        return (HUGRQubit(), false)
    elseif ty_ex isa Expr && ty_ex.head == :curly &&
            ty_ex.args[1] == :Owned && length(ty_ex.args) == 2
        inner, _ = _parse_type_annotation(mod, ty_ex.args[2])
        return (inner, true)
    elseif ty_ex == :Bool
        return (HUGRBool, false)
    elseif ty_ex == :Int || ty_ex == :Int64
        return (HUGRInt64, false)
    elseif ty_ex == :Float64 || ty_ex == :Float
        return (HUGRFloat(), false)
    elseif ty_ex == :Angle
        return (HUGRRotation(), false)
    elseif ty_ex == :Measurement
        return (HUGRMeasurement(), false)
    elseif ty_ex == :Nothing
        return (:nothing, false)
    else
        return (nothing, false)
    end
end

function _can_compile_as_hugr_call(gf::GuppyFunction, args::Vector{GValue})
    length(args) == length(gf.params) || return false
    for (p, a) in zip(gf.params, args)
        if a isa QubitSlot || a isa DualQubit
            continue
        elseif a isa WireVal
            continue
        elseif a isa HostVal && _is_liftable_host(a.val)
            # Only compile as HUGR call if the parameter has a runtime scalar
            # type annotation (otherwise keep as host/comptime specialization,
            # e.g. n::Int loop count or U matrix).
            pty, _ = _parse_type_annotation(gf.mod, p.type_expr)
            if pty isa HUGRType && !(pty isa HUGRQubit)
                continue
            else
                return false
            end
        else
            return false
        end
    end
    return true
end

function _call_guppy_subroutine!(
            st::BlockState, gf::GuppyFunction, args::Vector{GValue}
        )
    # Fill default arguments if omitted
    full_args = copy(args)
    if length(full_args) < length(gf.params)
        for i in (length(full_args) + 1):length(gf.params)
            p = gf.params[i]
            if !p.has_default
                n_exp = length(gf.params)
                n_got = length(args)
                _err(
                    st,
                    "Too few arguments to `@guppy function $(gf.name)`: " *
                    "expected $n_exp, got $n_got"
                )
            end
            push!(full_args, _eval_expr!(st, p.default_expr))
        end
    end
    if length(full_args) != length(gf.params)
        n_exp = length(gf.params)
        n_got = length(full_args)
        _err(
            st,
            "Too many arguments to `@guppy function $(gf.name)`: " *
            "expected $n_exp, got $n_got"
        )
    end

    if _can_compile_as_hugr_call(gf, full_args)
        return _emit_hugr_subroutine_call!(st, gf, full_args)
    else
        return _inline_guppy_subroutine!(st, gf, full_args)
    end
end

function _emit_hugr_subroutine_call!(
            st::BlockState, gf::GuppyFunction, args::Vector{GValue}
        )
    # Determine parameter types and qubit ownership (borrowed vs Owned{Qubit})
    in_types         = HUGRType[]
    param_owned      = Bool[]
    borrowed_indices = Int[]
    call_wires       = Wire[]
    borrowed_slots   = Int[]
    borrowed_duals   = Bool[]
    seen_slots       = Int[]

    for (i, (p, a)) in enumerate(zip(gf.params, args))
        pty, is_owned = _parse_type_annotation(gf.mod, p.type_expr)
        if a isa QubitSlot || a isa DualQubit
            if pty !== nothing && !(pty isa HUGRQubit)
                _err(
                    st,
                    "Parameter `$(p.name)` of `@guppy function $(gf.name)` " *
                    "expects $pty, got Qubit"
                )
            end
            s, is_d = _extract_qubit_arg(st, a, string(gf.name))
            push!(seen_slots, s)
            push!(in_types, HUGRQubit())
            push!(param_owned, is_owned)
            if is_owned
                cw = _consume_slot!(st, s, "moved into `$(gf.name)`")
                is_d && (cw = op_1q!(st.builder, "H", cw))
                push!(call_wires, cw)
            else
                cw = _require_live_slot(st, s, string(gf.name))
                is_d && (cw = op_1q!(st.builder, "H", cw))
                push!(call_wires, cw)
                push!(borrowed_indices, i)
                push!(borrowed_slots, s)
                push!(borrowed_duals, is_d)
            end
        else
            target = (pty isa HUGRType) ? pty : nothing
            w = _lift_to_wire!(st, a; target = target)
            push!(in_types, w.ty)
            push!(param_owned, false)
            push!(call_wires, w)
        end
    end
    _check_distinct_slots!(st, seen_slots, string(gf.name))

    cache_key = (gf, in_types, param_owned)
    if !haskey(st.mc.subroutines, cache_key)
        safe_name = replace(String(gf.name), r"[^A-Za-z0-9_]" => "_")
        sym = "_fn_$(st.mc.next_fn_id)_$(safe_name)"
        st.mc.next_fn_id += 1

        # Determine return type upfront if annotated (enables recursion)
        rty, _ = _parse_type_annotation(gf.mod, gf.return_type_expr)
        known_ret = (rty isa HUGRType || rty == :nothing)
        if known_ret
            exp_ret_ty = rty == :nothing ? nothing : rty::HUGRType
            out_types = HUGRType[]
            exp_ret_ty !== nothing && push!(out_types, exp_ret_ty)
            for _ in borrowed_indices
                push!(out_types, HUGRQubit())
            end
            st.mc.subroutines[cache_key] = CompiledSubroutine(
                sym, in_types, out_types,
                borrowed_indices, exp_ret_ty !== nothing, exp_ret_ty
            )
        end

        if cache_key in st.mc.compiling_subroutines
            _err(
                st,
                "Recursive `@guppy function $(gf.name)` requires an " *
                "explicit return type annotation (e.g. `::Bool`, `::Int`, " *
                "`::Qubit`, or `::Nothing`)"
            )
        end
        push!(st.mc.compiling_subroutines, cache_key)
        try
            # Compile callee body in its own DFGBuilder
            callee_builder = DFGBuilder(st.mc.alloc, in_types, HUGRType[])
            callee_st = BlockState(
                st.mc, callee_builder, gf.mod;
                line = gf.line, local_scope = _func_local_scope(gf)
            )
            callee_param_slots = Dict{Int,Int}() # arg_idx -> callee slot id
            for (i, (p, ty)) in enumerate(zip(gf.params, in_types))
                in_w = callee_builder.dfg.inputs[i]
                if ty == HUGRQubit()
                    qs = _alloc_slot!(callee_st, in_w, string(p.name))
                    callee_st.env[p.name] = qs
                    callee_param_slots[i] = qs.slot
                else
                    callee_st.env[p.name] = WireVal(in_w)
                end
            end

            res_val = _eval_expr!(callee_st, gf.body; tail_pos = true)
            if callee_st.returned
                res_val = callee_st.return_val
            end

            # Collect outputs: explicit return (if any) + borrowed qubit wires
            out_wires        = Wire[]
            out_types_final  = HUGRType[]
            exp_ret_ty_final = nothing
            returned_slot    = nothing

            has_val = res_val !== UNIT_VAL &&
                !(res_val isa HostVal && res_val.val === nothing)
            if has_val
                if res_val isa DualQubit
                    _err(
                        callee_st,
                        "Cannot return a `dual(q)` view from HUGR " *
                        "subroutine `$(gf.name)`"
                    )
                elseif res_val isa QubitSlot
                    rw = _consume_slot!(
                        callee_st, res_val.slot, "returned from `$(gf.name)`"
                    )
                    returned_slot = res_val.slot
                    push!(out_wires, rw)
                    push!(out_types_final, HUGRQubit())
                    exp_ret_ty_final = HUGRQubit()
                else
                    rw = _lift_to_wire!(callee_st, res_val)
                    push!(out_wires, rw)
                    push!(out_types_final, rw.ty)
                    exp_ret_ty_final = rw.ty
                end
            end

            # Append borrowed qubits in parameter order
            borrowed_callee_slots = Set{Int}()
            for bi in borrowed_indices
                cs = callee_param_slots[bi]
                push!(borrowed_callee_slots, cs)
                if get(callee_st.slot_wire, cs, nothing) === nothing
                    pname = gf.params[bi].name
                    _own_err(
                        callee_st,
                        "Borrowed qubit parameter `$pname` in `$(gf.name)` " *
                        "was consumed. Annotate `$pname::Owned{Qubit}` if " *
                        "this function should consume it."
                    )
                end
                push!(out_wires, callee_st.slot_wire[cs]::Wire)
                push!(out_types_final, HUGRQubit())
            end

            # Verify no other qubits leaked in callee
            for (sid, w) in callee_st.slot_wire
                if w !== nothing && !(sid in borrowed_callee_slots) &&
                        sid != returned_slot
                    lbl = get(callee_st.slot_name, sid, "qubit#$sid")
                    _own_err(
                        callee_st,
                        "Qubit `$lbl` is leaked at end of `@guppy function " *
                        "$(gf.name)`. Call `measure` or `discard`, or " *
                        "return it."
                    )
                end
            end

            callee_builder.dfg.out_types = out_types_final
            finish_dfg!(callee_builder, out_wires)
            fn_defn = FuncDefn(
                sym, string(gf.name), false, false,
                in_types, out_types_final, callee_builder.dfg
            )
            push!(st.mc.functions, fn_defn)

            sub = CompiledSubroutine(
                sym, in_types, out_types_final,
                borrowed_indices, exp_ret_ty_final !== nothing,
                exp_ret_ty_final
            )
            if known_ret &&
                    st.mc.subroutines[cache_key].out_types != out_types_final
                _err(
                    st,
                    "Return type of `@guppy function $(gf.name)` does not " *
                    "match annotation $(gf.return_type_expr)"
                )
            end
            st.mc.subroutines[cache_key] = sub
        finally
            delete!(st.mc.compiling_subroutines, cache_key)
        end
    end

    sub = st.mc.subroutines[cache_key]
    ret_wires = emit_call!(
        st.builder, sub.sym, call_wires, sub.out_types; ordered = true
    )
    idx = 1
    ret_val::GValue = UNIT_VAL
    if sub.has_explicit_return
        w = ret_wires[idx]
        idx += 1
        ret_val = if w.ty == HUGRQubit()
            _alloc_slot!(st, w, "$(gf.name)_ret")
        else
            WireVal(w)
        end
    end
    for (bs, is_d) in zip(borrowed_slots, borrowed_duals)
        rw = ret_wires[idx]
        is_d && (rw = op_1q!(st.builder, "H", rw))
        _update_slot!(st, bs, rw)
        idx += 1
    end
    return ret_val
end

# Inline/specialize a @guppy helper called with host arguments or qubit
# registers (e.g. VQE / MPS layers)
function _inline_guppy_subroutine!(
            st::BlockState, gf::GuppyFunction, args::Vector{GValue}
        )
    saved_env   = st.env
    saved_mod   = st.source_mod
    saved_scope = st.local_scope
    saved_ret   = st.returned
    saved_rval  = st.return_val

    inner_env = Dict{Symbol,GValue}()
    for (p, a) in zip(gf.params, args)
        inner_env[p.name] = a
    end

    st.env = inner_env
    st.source_mod = gf.mod
    st.local_scope = _func_local_scope(gf)
    st.returned = false
    st.return_val = UNIT_VAL

    res = _eval_expr!(st, gf.body; tail_pos = true)
    if st.returned
        res = st.return_val
    end

    st.env = saved_env
    st.source_mod = saved_mod
    st.local_scope = saved_scope
    st.returned = saved_ret
    st.return_val = saved_rval
    return res
end

# ---------------------------------------------------------------------------
# Control Flow Lowering: `if / elseif / else`, `while`, `for`, `&&`, `||`
# ---------------------------------------------------------------------------

function _promote_assigned_host_vars!(st::BlockState, assigned::Set{Symbol})
    for v in sort!(collect(assigned))
        if haskey(st.env, v) && st.env[v] isa HostVal
            hv = st.env[v].val
            if _is_liftable_host(hv)
                st.env[v] = WireVal(_lift_to_wire!(st, st.env[v]))
            elseif hv isa AbstractVector && !isempty(hv) &&
                    all(_is_liftable_host, hv)
                elems = GValue[
                    WireVal(_lift_to_wire!(st, HostVal(e))) for e in hv
                ]
                st.env[v] = RegVal(elems)
            end
        end
    end
end

function _clone_state_for_block(
            st::BlockState, builder::DFGBuilder, live_slots::Vector{Int},
            var_paths::Vector{WirePath}, start_offset::Int
        )
    new_env = Dict{Symbol,GValue}(k => _clone_gvalue(v) for (k, v) in st.env)
    new_slot_wire = Dict{Int,Union{Wire,Nothing}}()
    for (s, w) in st.slot_wire
        new_slot_wire[s] = nothing
    end
    idx = start_offset
    for s in live_slots
        new_slot_wire[s] = builder.dfg.inputs[idx]
        idx += 1
    end
    for wp in var_paths
        _set_wire_at_path!(new_env, wp.var, wp.indices, builder.dfg.inputs[idx])
        idx += 1
    end
    return BlockState(
        st.mc, builder, new_env, new_slot_wire,
        copy(st.slot_name), copy(st.slot_consumed),
        st.source_mod, st.cur_line, false, UNIT_VAL, true, st.local_scope
    )
end

function _eval_if!(
            st::BlockState, cond_ex, then_ex, else_ex;
            need_value::Bool = true,
            tail_pos::Bool   = false
        )
    cond_val = _eval_expr!(st, cond_ex)
    return _eval_if_with_cond!(
        st, cond_val, then_ex, else_ex;
        need_value = need_value, tail_pos = tail_pos
    )
end

function _merge_scalar_type(vt::GValue, ve::GValue)::Union{HUGRType,Nothing}
    tt = if vt isa WireVal
        vt.wire.ty
    elseif vt isa HostVal
        _host_to_hugr_type(vt.val)
    else
        nothing
    end
    te = if ve isa WireVal
        ve.wire.ty
    elseif ve isa HostVal
        _host_to_hugr_type(ve.val)
    else
        nothing
    end
    if tt !== nothing && te !== nothing
        if tt == HUGRFloat() || te == HUGRFloat()
            return HUGRFloat()
        elseif tt == te
            return tt
        end
    end
    return nothing
end

function _is_bool_gvalue(gv::GValue)::Bool
    return (gv isa WireVal && gv.wire.ty == HUGRBool) ||
        (gv isa HostVal && gv.val isa Bool)
end

function _eval_if_with_cond!(
            st::BlockState, cond_val::GValue, then_ex, else_ex;
            need_value::Bool      = true,
            short_circuit::Symbol = :none,
            tail_pos::Bool        = false
        )
    # Compile-time static folding when condition is known on the host!
    if cond_val isa HostVal
        cond_val.val isa Bool || _err(
            st,
            "`if` condition must be Bool, got $(typeof(cond_val.val))"
        )
        if cond_val.val
            return _eval_expr!(st, then_ex; tail_pos = tail_pos)
        elseif else_ex !== nothing
            return _eval_expr!(st, else_ex; tail_pos = tail_pos)
        else
            return UNIT_VAL
        end
    end

    cond_w = _lift_to_wire!(st, cond_val; target = HUGRBool)

    # Promote outer HostVal variables assigned in either branch to wires
    assigned = _assigned_vars(then_ex)
    else_ex !== nothing && union!(assigned, _assigned_vars(else_ex))
    _promote_assigned_host_vars!(st, assigned)

    live_slots = sort!([s for (s, w) in st.slot_wire if w !== nothing])
    live_slot_set = Set(live_slots)
    var_paths = _collect_wire_paths(st.env)

    carry_types = HUGRType[HUGRQubit() for _ in live_slots]
    for wp in var_paths
        push!(carry_types, wp.wire.ty)
    end
    entry_in_types = vcat(HUGRType[HUGRBool], carry_types)

    alloc = st.mc.alloc
    entry_c = fresh_ctrl!(alloc)
    else_c  = fresh_ctrl!(alloc)
    then_c  = fresh_ctrl!(alloc)
    exit_c  = fresh_ctrl!(alloc)

    # Entry block branches on cond_w (tag 0 -> else_c, tag 1 -> then_c)
    eb = DFGBuilder(alloc, entry_in_types, entry_in_types)
    finish_dfg!(eb, copy(eb.dfg.inputs))
    b_entry = BasicBlock(
        entry_c, Int[else_c, then_c], entry_in_types,
        Vector{HUGRType}[carry_types, carry_types], eb.dfg
    )

    # Compile then & else blocks
    tb = DFGBuilder(alloc, carry_types, HUGRType[])
    st_then = _clone_state_for_block(st, tb, live_slots, var_paths, 1)
    val_then = if short_circuit == :or
        HostVal(true)
    else
        _eval_expr!(st_then, then_ex; tail_pos = tail_pos)
    end

    fb = DFGBuilder(alloc, carry_types, HUGRType[])
    st_else = _clone_state_for_block(st, fb, live_slots, var_paths, 1)
    val_else = if short_circuit == :and
        _is_bool_gvalue(val_then) ? HostVal(false) : UNIT_VAL
    elseif else_ex === nothing
        UNIT_VAL
    else
        _eval_expr!(st_else, else_ex; tail_pos = tail_pos)
    end

    eff_need_value = if short_circuit == :and
        _is_bool_gvalue(val_then)
    elseif short_circuit == :or
        _is_bool_gvalue(val_else)
    else
        need_value
    end
    if short_circuit == :or && !eff_need_value
        val_then = UNIT_VAL
    end

    # Handle early `return` inside runtime `if`/`else` branches
    both_returned = st_then.returned && st_else.returned
    if st_then.returned != st_else.returned
        if !tail_pos || short_circuit != :none
            _err(
                st,
                "Early `return` inside a single branch of a runtime `if` " *
                "is only supported at statement position inside a function body"
            )
        end
        if else_ex === nothing && st_then.returned &&
                st_then.return_val !== UNIT_VAL
            _err(
                st,
                "Early `return` with a value inside a runtime `if` without " *
                "an `else` branch requires trailing statements or an `else` " *
                "branch"
            )
        end
    end
    if st_then.returned
        val_then = st_then.return_val
    end
    if st_else.returned
        val_else = st_else.return_val
    end
    if st_then.returned != st_else.returned && else_ex !== nothing
        if (val_then === UNIT_VAL) != (val_else === UNIT_VAL)
            _err(
                st,
                "Inconsistent return value across `if`/`else` branches"
            )
        end
        both_returned = true
    end
    if both_returned
        eff_need_value = true
    end

    # 1. Check linear ownership consistency on pre-existing live qubit slots
    surviving_slots = Int[]
    consumed_slots = Int[]
    for s in live_slots
        t_live = get(st_then.slot_wire, s, nothing) !== nothing
        e_live = get(st_else.slot_wire, s, nothing) !== nothing
        if t_live != e_live
            lbl = get(st.slot_name, s, "qubit#$s")
            which = t_live ? "else" : "if"
            _own_err(
                st,
                "Inconsistent qubit ownership across `if`/`else`: " *
                "qubit `$lbl` is consumed in the `$which` branch but " *
                "still alive in the other branch"
            )
        end
        if t_live
            push!(surviving_slots, s)
        else
            push!(consumed_slots, s)
        end
    end

    # 2. Newly defined vars common to both branches (`if b; y=1; else; y=2; end`)
    existing_vars = Set(keys(st.env))
    new_common_vars = Symbol[]
    new_common_types = HUGRType[]
    new_common_is_qubit = Bool[]
    aliased_outer_vars = Tuple{Symbol,Int}[]
    merged_new_slots_then = Set{Int}()
    merged_new_slots_else = Set{Int}()

    for v in sort!(collect(intersect(keys(st_then.env), keys(st_else.env))))
        v in existing_vars && continue
        vt, ve = st_then.env[v], st_else.env[v]
        if vt isa QubitSlot && ve isa QubitSlot
            t_in_outer = vt.slot in live_slot_set
            e_in_outer = ve.slot in live_slot_set
            if t_in_outer || e_in_outer
                if vt.slot == ve.slot && t_in_outer && e_in_outer &&
                        get(st_then.slot_wire, vt.slot, nothing) !== nothing &&
                        get(st_else.slot_wire, ve.slot, nothing) !== nothing
                    push!(aliased_outer_vars, (v, vt.slot))
                else
                    _own_err(
                        st,
                        "Inconsistent outer qubit move into `$v` across " *
                        "`if`/`else` branches"
                    )
                end
            elseif get(st_then.slot_wire, vt.slot, nothing) !== nothing &&
                    get(st_else.slot_wire, ve.slot, nothing) !== nothing &&
                    !(vt.slot in merged_new_slots_then) &&
                    !(ve.slot in merged_new_slots_else)
                push!(new_common_vars, v)
                push!(new_common_types, HUGRQubit())
                push!(new_common_is_qubit, true)
                push!(merged_new_slots_then, vt.slot)
                push!(merged_new_slots_else, ve.slot)
            end
        else
            mt = _merge_scalar_type(vt, ve)
            if mt !== nothing
                push!(new_common_vars, v)
                push!(new_common_types, mt)
                push!(new_common_is_qubit, false)
            end
        end
    end

    # 3. Check expression result value (`m ? a : b`, `y = if m ... end`, or
    #    both-branch `return`)
    expr_ret_ty = nothing
    expr_ret_is_qubit = false
    expr_ret_outer_slot = nothing
    has_else_branch = (else_ex !== nothing) || (short_circuit != :none)
    if eff_need_value && has_else_branch &&
            val_then !== UNIT_VAL && val_else !== UNIT_VAL
        if val_then isa QubitSlot && val_else isa QubitSlot
            t_in_outer = val_then.slot in live_slot_set
            e_in_outer = val_else.slot in live_slot_set
            if t_in_outer || e_in_outer
                if val_then.slot == val_else.slot && t_in_outer && e_in_outer
                    expr_ret_outer_slot = val_then.slot
                else
                    _own_err(
                        st,
                        "Inconsistent outer qubit returned across " *
                        "`if`/`else` branches"
                    )
                end
            elseif get(st_then.slot_wire, val_then.slot, nothing) !== nothing &&
                    get(st_else.slot_wire, val_else.slot, nothing) !== nothing &&
                    !(val_then.slot in merged_new_slots_then) &&
                    !(val_else.slot in merged_new_slots_else)
                expr_ret_ty = HUGRQubit()
                expr_ret_is_qubit = true
                push!(merged_new_slots_then, val_then.slot)
                push!(merged_new_slots_else, val_else.slot)
            end
        else
            expr_ret_ty = _merge_scalar_type(val_then, val_else)
        end
    end

    # 4. Check NO branch-local qubit was leaked
    branches = (
        ("if", st_then, merged_new_slots_then),
        ("else", st_else, merged_new_slots_else)
    )
    for (branch_name, bst, allowed_new) in branches
        for (sid, w) in bst.slot_wire
            if w !== nothing && !(sid in live_slot_set) &&
                    !(sid in allowed_new)
                lbl = get(bst.slot_name, sid, "qubit#$sid")
                _own_err(
                    bst,
                    "Qubit `$lbl` allocated inside `$branch_name` branch " *
                    "is leaked. Call `measure` or `discard` before leaving " *
                    "the branch."
                )
            end
        end
    end

    # 5. Build merged output wires for both branches
    out_types = HUGRType[]
    then_outs = Wire[emit_const!(tb, ConstUnitSum(1, 0))]
    else_outs = Wire[emit_const!(fb, ConstUnitSum(1, 0))]

    for s in surviving_slots
        push!(out_types, HUGRQubit())
        push!(then_outs, st_then.slot_wire[s]::Wire)
        push!(else_outs, st_else.slot_wire[s]::Wire)
    end
    for wp in var_paths
        push!(out_types, wp.wire.ty)
        t_val = _get_val_at_path(st_then.env, wp.var, wp.indices)
        e_val = _get_val_at_path(st_else.env, wp.var, wp.indices)
        push!(then_outs, _lift_to_wire!(st_then, t_val; target = wp.wire.ty))
        push!(else_outs, _lift_to_wire!(st_else, e_val; target = wp.wire.ty))
    end
    for (v, mt, is_q) in zip(
        new_common_vars, new_common_types, new_common_is_qubit
    )
        push!(out_types, mt)
        if is_q
            t_slot = (st_then.env[v]::QubitSlot).slot
            e_slot = (st_else.env[v]::QubitSlot).slot
            push!(then_outs, st_then.slot_wire[t_slot]::Wire)
            push!(else_outs, st_else.slot_wire[e_slot]::Wire)
        else
            push!(then_outs, _lift_to_wire!(st_then, st_then.env[v]; target = mt))
            push!(else_outs, _lift_to_wire!(st_else, st_else.env[v]; target = mt))
        end
    end
    if expr_ret_ty !== nothing
        push!(out_types, expr_ret_ty)
        if expr_ret_is_qubit
            t_slot = (val_then::QubitSlot).slot
            e_slot = (val_else::QubitSlot).slot
            push!(then_outs, st_then.slot_wire[t_slot]::Wire)
            push!(else_outs, st_else.slot_wire[e_slot]::Wire)
        else
            push!(
                then_outs,
                _lift_to_wire!(st_then, val_then; target = expr_ret_ty)
            )
            push!(
                else_outs,
                _lift_to_wire!(st_else, val_else; target = expr_ret_ty)
            )
        end
    end

    tb.dfg.out_types = vcat(HUGRType[HUGRUnit], out_types)
    fb.dfg.out_types = vcat(HUGRType[HUGRUnit], out_types)
    finish_dfg!(tb, then_outs)
    finish_dfg!(fb, else_outs)

    b_then = BasicBlock(
        then_c, Int[exit_c], carry_types, Vector{HUGRType}[out_types], tb.dfg
    )
    b_else = BasicBlock(
        else_c, Int[exit_c], carry_types, Vector{HUGRType}[out_types], fb.dfg
    )

    cfg_inputs = Wire[cond_w]
    for s in live_slots
        push!(cfg_inputs, st.slot_wire[s]::Wire)
    end
    for wp in var_paths
        push!(cfg_inputs, wp.wire)
    end

    cfg_outs = emit_cfg!(
        st.builder, cfg_inputs, out_types, entry_c, exit_c,
        BasicBlock[b_entry, b_else, b_then]; ordered = true
    )

    # 6. Update parent state from CFG outputs
    for s in consumed_slots
        st.slot_wire[s] = nothing
        st.slot_consumed[s] = get(
            st_then.slot_consumed, s, "consumed in if/else"
        )
    end
    oi = 1
    for s in surviving_slots
        st.slot_wire[s] = cfg_outs[oi]
        oi += 1
    end
    for wp in var_paths
        _set_wire_at_path!(st.env, wp.var, wp.indices, cfg_outs[oi])
        oi += 1
    end
    for (v, is_q) in zip(new_common_vars, new_common_is_qubit)
        if is_q
            st.env[v] = _alloc_slot!(st, cfg_outs[oi], string(v))
        else
            st.env[v] = WireVal(cfg_outs[oi])
        end
        oi += 1
    end
    for (v, outer_slot) in aliased_outer_vars
        st.env[v] = QubitSlot(outer_slot)
        st.slot_name[outer_slot] = string(v)
    end
    # Propagate MovedVar when an outer variable was moved in both branches
    for v in existing_vars
        vt = get(st_then.env, v, nothing)
        ve = get(st_else.env, v, nothing)
        if vt isa MovedVar && ve isa MovedVar
            st.env[v] = vt
        elseif vt isa MovedVar || ve isa MovedVar
            mv = vt isa MovedVar ? vt : ve
            st.env[v] = MovedVar(v, "may have been $(mv.reason) in branch")
        end
    end
    ret_gv::GValue = if expr_ret_outer_slot !== nothing
        QubitSlot(expr_ret_outer_slot)
    elseif expr_ret_ty !== nothing
        expr_ret_is_qubit ?
            _alloc_slot!(st, cfg_outs[oi], "if_val") : WireVal(cfg_outs[oi])
    else
        UNIT_VAL
    end
    if both_returned
        st.returned = true
        st.return_val = ret_gv
    end
    return ret_gv
end

function _eval_while!(st::BlockState, cond_ex, body_ex)
    assigned = union(_assigned_vars(cond_ex), _assigned_vars(body_ex))
    _promote_assigned_host_vars!(st, assigned)

    live_slots = sort!([s for (s, w) in st.slot_wire if w !== nothing])
    live_slot_set = Set(live_slots)
    var_paths = _collect_wire_paths(st.env)

    carry_types = HUGRType[HUGRQubit() for _ in live_slots]
    for wp in var_paths
        push!(carry_types, wp.wire.ty)
    end

    alloc  = st.mc.alloc
    hdr_c  = fresh_ctrl!(alloc)
    body_c = fresh_ctrl!(alloc)
    exit_c = fresh_ctrl!(alloc)

    # Header block: `cond_ex` -> tag 0 (false -> exit_c), tag 1 (true -> body_c)
    hb = DFGBuilder(alloc, carry_types, vcat(HUGRType[HUGRBool], carry_types))
    st_hdr = _clone_state_for_block(st, hb, live_slots, var_paths, 1)
    cond_val = _eval_expr!(st_hdr, cond_ex)
    cond_w = _lift_to_wire!(st_hdr, cond_val; target = HUGRBool)

    # Verify header neither returned early, consumed outer qubits, nor leaked
    if st_hdr.returned
        _err(
            st_hdr,
            "Early `return` inside a runtime `while` loop is not supported; " *
            "use a loop condition flag instead"
        )
    end
    for s in live_slots
        if get(st_hdr.slot_wire, s, nothing) === nothing
            lbl = get(st.slot_name, s, "qubit#$s")
            _own_err(
                st_hdr,
                "Outer qubit `$lbl` cannot be consumed inside a `while` " *
                "loop condition"
            )
        end
    end
    for (sid, w) in st_hdr.slot_wire
        if w !== nothing && !(sid in live_slot_set)
            lbl = get(st_hdr.slot_name, sid, "qubit#$sid")
            _own_err(
                st_hdr,
                "Qubit `$lbl` allocated inside `while` condition is leaked"
            )
        end
    end
    hdr_outs = Wire[cond_w]
    for s in live_slots
        push!(hdr_outs, st_hdr.slot_wire[s]::Wire)
    end
    for wp in var_paths
        v = _get_val_at_path(st_hdr.env, wp.var, wp.indices)
        push!(hdr_outs, _lift_to_wire!(st_hdr, v; target = wp.wire.ty))
    end
    finish_dfg!(hb, hdr_outs)
    b_hdr = BasicBlock(
        hdr_c, Int[exit_c, body_c], carry_types,
        Vector{HUGRType}[carry_types, carry_types], hb.dfg
    )

    # Body block: executes `body_ex`, then jumps unconditionally back to `hdr_c`
    bb = DFGBuilder(alloc, carry_types, vcat(HUGRType[HUGRUnit], carry_types))
    st_body = _clone_state_for_block(st, bb, live_slots, var_paths, 1)
    _eval_expr!(st_body, body_ex)
    if st_body.returned
        _err(
            st_body,
            "Early `return` inside a runtime `while` loop is not supported; " *
            "use a loop condition flag instead"
        )
    end

    for s in live_slots
        if get(st_body.slot_wire, s, nothing) === nothing
            lbl = get(st.slot_name, s, "qubit#$s")
            _own_err(
                st_body,
                "Outer qubit `$lbl` cannot be consumed inside a `while` " *
                "loop (loop may execute 0 or multiple times)"
            )
        end
    end
    for (sid, w) in st_body.slot_wire
        if w !== nothing && !(sid in live_slot_set)
            lbl = get(st_body.slot_name, sid, "qubit#$sid")
            _own_err(
                st_body,
                "Qubit `$lbl` allocated inside `while` loop body is " *
                "leaked. Call `measure` or `discard` before the end of " *
                "each iteration."
            )
        end
    end

    body_outs = Wire[emit_const!(bb, ConstUnitSum(1, 0))]
    for s in live_slots
        push!(body_outs, st_body.slot_wire[s]::Wire)
    end
    for wp in var_paths
        v = _get_val_at_path(st_body.env, wp.var, wp.indices)
        push!(body_outs, _lift_to_wire!(st_body, v; target = wp.wire.ty))
    end
    finish_dfg!(bb, body_outs)
    b_body = BasicBlock(
        body_c, Int[hdr_c], carry_types, Vector{HUGRType}[carry_types], bb.dfg
    )

    cfg_inputs = Wire[st.slot_wire[s]::Wire for s in live_slots]
    for wp in var_paths
        push!(cfg_inputs, wp.wire)
    end

    cfg_outs = emit_cfg!(
        st.builder, cfg_inputs, carry_types, hdr_c, exit_c,
        BasicBlock[b_hdr, b_body]; ordered = true
    )

    oi = 1
    for s in live_slots
        st.slot_wire[s] = cfg_outs[oi]
        oi += 1
    end
    for wp in var_paths
        _set_wire_at_path!(st.env, wp.var, wp.indices, cfg_outs[oi])
        oi += 1
    end
    return UNIT_VAL
end

function _collect_binding_syms!(syms::Vector{Symbol}, lhs)
    if lhs isa Symbol
        lhs != :_ && push!(syms, lhs)
    elseif lhs isa Expr && lhs.head == :tuple
        for a in lhs.args
            _collect_binding_syms!(syms, a)
        end
    end
end

function _save_env_bindings(env::Dict{Symbol,GValue}, syms::Vector{Symbol})
    saved = Dict{Symbol,Union{GValue,Nothing}}()
    for s in syms
        saved[s] = haskey(env, s) ? env[s] : nothing
    end
    return saved
end

function _restore_env_bindings!(
            env::Dict{Symbol,GValue}, saved::Dict{Symbol,Union{GValue,Nothing}}
        )
    for (s, val) in saved
        if val === nothing
            delete!(env, s)
        else
            env[s] = val
        end
    end
end

function _eval_for!(st::BlockState, spec_ex, body_ex)
    spec_ex isa Expr && spec_ex.head == :(=) ||
        _err(st, "Unsupported `for` loop header: $spec_ex")
    lhs = spec_ex.args[1]
    iter_val = _eval_expr!(st, spec_ex.args[2])

    # Runtime range `for i in a:b` or `for i in a:s:b` -> desugar into `while`
    if iter_val isa TupleVal && !isempty(iter_val.elems) &&
            iter_val.elems[1] == HostVal(:__runtime_range__)
        lhs isa Symbol || _err(
            st, "Runtime `for` loop requires a simple loop variable symbol"
        )
        length(iter_val.elems) in (3, 4) || _err(
            st, "Invalid runtime range in `for` loop"
        )
        start_w = _lift_to_wire!(st, iter_val.elems[2]; target = HUGRInt64)
        has_step = length(iter_val.elems) == 4
        step_gv = has_step ? iter_val.elems[3] : HostVal(Int64(1))
        step_w = _lift_to_wire!(st, step_gv; target = HUGRInt64)
        stop_w = _lift_to_wire!(st, iter_val.elems[end]; target = HUGRInt64)

        cur_sym  = gensym(:for_cur)
        stop_sym = gensym(:for_stop)
        step_sym = gensym(:for_step)
        saved = _save_env_bindings(st.env, Symbol[lhs])

        st.env[cur_sym]  = WireVal(start_w)
        st.env[stop_sym] = WireVal(stop_w)
        st.env[step_sym] = WireVal(step_w)

        cond_ex = if step_gv isa HostVal && step_gv.val isa Integer
            sv = Int64(step_gv.val)
            sv == 0 && _err(st, "`for` loop range step cannot be zero")
            sv > 0 ?
                Expr(:call, :(<=), cur_sym, stop_sym) :
                Expr(:call, :(>=), cur_sym, stop_sym)
        else
            pos = Expr(
                :call, :&,
                Expr(:call, :(>), step_sym, 0),
                Expr(:call, :(<=), cur_sym, stop_sym)
            )
            neg = Expr(
                :call, :&,
                Expr(:call, :(<), step_sym, 0),
                Expr(:call, :(>=), cur_sym, stop_sym)
            )
            Expr(:call, :|, pos, neg)
        end

        bind_ex = Expr(:(=), lhs, cur_sym)
        step_ex = Expr(:(=), cur_sym, Expr(:call, :+, cur_sym, step_sym))
        desugared_body = Expr(:block, bind_ex, body_ex, step_ex)
        try
            _eval_while!(st, cond_ex, desugared_body)
        finally
            delete!(st.env, cur_sym)
            delete!(st.env, stop_sym)
            delete!(st.env, step_sym)
            _restore_env_bindings!(st.env, saved)
        end
        return UNIT_VAL
    end

    # Compile-time unrolling over host iterables OR RegVal / TupleVal!
    items = if iter_val isa HostVal
        [HostVal(x) for x in iter_val.val]
    elseif iter_val isa RegVal || iter_val isa TupleVal
        iter_val.elems
    else
        _err(
            st,
            "Unsupported `for` loop iterable of type $(typeof(iter_val))"
        )
    end

    bound_syms = Symbol[]
    _collect_binding_syms!(bound_syms, lhs)
    saved = _save_env_bindings(st.env, bound_syms)
    try
        for item in items
            _bind_loop_var!(st, lhs, item)
            _eval_expr!(st, body_ex)
            st.returned && break
        end
    finally
        _restore_env_bindings!(st.env, saved)
    end
    return UNIT_VAL
end

function _bind_loop_var!(st::BlockState, lhs, val::GValue)
    if lhs isa Symbol
        lhs == :_ && return
        st.env[lhs] = val
    elseif lhs isa Expr && lhs.head == :tuple
        if val isa HostVal && (val.val isa Tuple || val.val isa AbstractVector)
            length(lhs.args) == length(val.val) || _err(
                st, "Tuple destructuring length mismatch in `for` loop"
            )
            for (a, x) in zip(lhs.args, val.val)
                _bind_loop_var!(st, a, HostVal(x))
            end
        elseif val isa TupleVal || val isa RegVal
            length(lhs.args) == length(val.elems) || _err(
                st, "Tuple destructuring length mismatch in `for` loop"
            )
            for (a, x) in zip(lhs.args, val.elems)
                _bind_loop_var!(st, a, x)
            end
        else
            _err(st, "Cannot destructure $(typeof(val)) into tuple $lhs")
        end
    else
        _err(st, "Unsupported `for` loop binding pattern: $lhs")
    end
end

# ---------------------------------------------------------------------------
# Main Expression Evaluator
# ---------------------------------------------------------------------------

function _always_returns(ex)::Bool
    ex isa Expr || return false
    if ex.head == :return
        return true
    elseif ex.head == :block
        return any(_always_returns, ex.args)
    elseif ex.head == :if || ex.head == :elseif
        return length(ex.args) >= 3 &&
            _always_returns(ex.args[2]) &&
            _always_returns(ex.args[3])
    end
    return false
end

function _may_return(ex)::Bool
    ex isa Expr || return false
    if ex.head == :return
        return true
    elseif ex.head == :block
        return any(_may_return, ex.args)
    elseif ex.head == :if || ex.head == :elseif
        return any(_may_return, ex.args[2:end])
    elseif ex.head == :let
        return _may_return(ex.args[2])
    end
    return false
end

function _append_tail_to_nonreturning(ex, tail_blk::Expr)
    _always_returns(ex) && return ex
    if ex isa Expr && (ex.head == :if || ex.head == :elseif)
        then_br = _append_tail_to_nonreturning(ex.args[2], tail_blk)
        else_br = if length(ex.args) >= 3
            _append_tail_to_nonreturning(ex.args[3], tail_blk)
        else
            deepcopy(tail_blk)
        end
        return Expr(ex.head, ex.args[1], then_br, else_br)
    elseif ex isa Expr && ex.head == :block
        ret_idx = findfirst(_may_return, ex.args)
        if ret_idx === nothing
            return Expr(:block, ex.args..., deepcopy(tail_blk))
        end
        inner_tail = Expr(
            :block, ex.args[(ret_idx + 1):end]..., deepcopy(tail_blk)
        )
        new_stmt = _append_tail_to_nonreturning(ex.args[ret_idx], inner_tail)
        return Expr(:block, ex.args[1:(ret_idx - 1)]..., new_stmt)
    end
    return Expr(:block, ex, deepcopy(tail_blk))
end

function _mark_source_moved!(
            st::BlockState, src_ex, reason::String;
            skip_sym::Union{Symbol,Nothing} = nothing,
            eval_idx = nothing
        )
    if src_ex isa Symbol
        src_ex == skip_sym && return
        gv = get(st.env, src_ex, nothing)
        if gv isa QubitSlot || gv isa DualQubit
            st.env[src_ex] = MovedVar(src_ex, reason)
        elseif (gv isa RegVal || gv isa TupleVal) &&
                any(e -> e isa QubitSlot || e isa DualQubit, gv.elems)
            st.env[src_ex] = MovedVar(src_ex, reason)
        end
    elseif src_ex isa Expr && src_ex.head == :ref && length(src_ex.args) == 2
        base_sym = src_ex.args[1]
        base_gv = base_sym isa Symbol ? get(st.env, base_sym, nothing) : nothing
        if base_gv isa RegVal || base_gv isa TupleVal
            idx_v = if eval_idx !== nothing
                eval_idx
            else
                try
                    _eval_expr!(st, src_ex.args[2])
                catch
                    return
                end
            end
            if idx_v isa HostVal
                idxs = if idx_v.val isa Integer
                    Int[Int(idx_v.val)]
                elseif idx_v.val isa AbstractVector{<:Integer}
                    Int[Int(x) for x in idx_v.val]
                elseif idx_v.val isa Colon
                    collect(1:length(base_gv.elems))
                else
                    Int[]
                end
                for ii in idxs
                    if 1 <= ii <= length(base_gv.elems) &&
                            (base_gv.elems[ii] isa QubitSlot ||
                             base_gv.elems[ii] isa DualQubit)
                        base_gv.elems[ii] = MovedVar(
                            Symbol("$(base_sym)[$ii]"), reason
                        )
                    end
                end
            end
        end
    elseif src_ex isa Expr && (src_ex.head == :tuple || src_ex.head == :vect)
        for a in src_ex.args
            _mark_source_moved!(st, a, reason; skip_sym = skip_sym)
        end
    elseif src_ex isa Expr && src_ex.head == :call && length(src_ex.args) == 2
        fn = src_ex.args[1]
        if fn == :dual || fn == :reverse
            _mark_source_moved!(
                st, src_ex.args[2], reason; skip_sym = skip_sym
            )
        elseif fn == :first || fn == :last
            base_sym = src_ex.args[2]
            if base_sym isa Symbol
                base_gv = get(st.env, base_sym, nothing)
                if (base_gv isa RegVal || base_gv isa TupleVal) &&
                        !isempty(base_gv.elems)
                    ii = fn == :first ? 1 : length(base_gv.elems)
                    if base_gv.elems[ii] isa QubitSlot ||
                            base_gv.elems[ii] isa DualQubit
                        base_gv.elems[ii] = MovedVar(
                            Symbol("$(base_sym)[$ii]"), reason
                        )
                    end
                end
            end
        end
    end
end

function _eval_ref_with_idx!(st::BlockState, arr::GValue, idx_v::GValue)::GValue
    idx_v isa HostVal || _err(st, "Array indexing requires compile-time indices")
    idx = idx_v.val
    if arr isa RegVal || arr isa TupleVal
        if idx isa Integer
            el = arr.elems[Int(idx)]
            el isa MovedVar && _own_err(
                st, "Use of moved qubit `$(el.name)`: $(el.reason)"
            )
            return el
        else
            sub = arr.elems[idx]
            for el in sub
                el isa MovedVar && _own_err(
                    st, "Use of moved qubit `$(el.name)`: $(el.reason)"
                )
            end
            return RegVal(sub)
        end
    elseif arr isa HostVal
        return HostVal(arr.val[idx])
    else
        _err(st, "Cannot index into $(typeof(arr))")
    end
end

function _assign_var!(
            st::BlockState, lhs, rhs::GValue;
            rhs_ex = nothing,
            eval_idx = nothing
        )
    if lhs isa Symbol
        lhs == :_ && return rhs
        # Linear ownership move when assigning a qubit / dual / container
        if rhs isa QubitSlot || rhs isa DualQubit
            if rhs isa QubitSlot
                st.slot_name[rhs.slot] = string(lhs)
            end
            if rhs_ex !== nothing
                _mark_source_moved!(
                    st, rhs_ex, "moved to `$lhs`";
                    skip_sym = lhs, eval_idx = eval_idx
                )
            end
        elseif (rhs isa RegVal || rhs isa TupleVal) && rhs_ex !== nothing
            has_q = any(e -> e isa QubitSlot || e isa DualQubit, rhs.elems)
            if has_q && rhs_ex != lhs &&
                    !(rhs_ex isa Expr && rhs_ex.head == :call &&
                      rhs_ex.args[1] == :qubits)
                _mark_source_moved!(
                    st, rhs_ex, "moved into `$lhs`";
                    skip_sym = lhs, eval_idx = eval_idx
                )
            end
        end
        st.env[lhs] = rhs
        return rhs
    elseif lhs isa Expr && lhs.head == :tuple
        if rhs isa TupleVal || rhs isa RegVal
            length(lhs.args) == length(rhs.elems) || _err(
                st,
                "Tuple unpacking length mismatch: expected " *
                "$(length(lhs.args)), got $(length(rhs.elems))"
            )
            elems_copy = copy(rhs.elems)
            if rhs_ex !== nothing
                _mark_source_moved!(
                    st, rhs_ex, "unpacked into $(lhs)"; eval_idx = eval_idx
                )
            end
            for (a, v) in zip(lhs.args, elems_copy)
                _assign_var!(st, a, v)
            end
            return rhs
        elseif rhs isa HostVal &&
               (rhs.val isa Tuple || rhs.val isa AbstractVector)
            length(lhs.args) == length(rhs.val) || _err(
                st, "Tuple unpacking length mismatch"
            )
            for (a, v) in zip(lhs.args, rhs.val)
                _assign_var!(st, a, HostVal(v))
            end
            return rhs
        else
            _err(st, "Cannot unpack $(typeof(rhs)) into tuple $lhs")
        end
    elseif lhs isa Expr && lhs.head == :ref
        arr = _eval_expr!(st, lhs.args[1])
        idx = _eval_expr!(st, lhs.args[2])
        idx isa HostVal && idx.val isa Integer || _err(
            st, "Indexed assignment requires compile-time integer index"
        )
        if arr isa RegVal
            if (rhs isa QubitSlot || rhs isa DualQubit) && rhs_ex !== nothing
                _mark_source_moved!(
                    st, rhs_ex, "moved into `$(lhs)`"; eval_idx = eval_idx
                )
            end
            arr.elems[Int(idx.val)] = rhs
            return rhs
        elseif arr isa HostVal && rhs isa HostVal
            if st.in_runtime_branch
                _err(
                    st,
                    "Cannot mutate compile-time host array `$(lhs.args[1])` " *
                    "inside a runtime `if`/`while` branch"
                )
            end
            arr.val[Int(idx.val)] = rhs.val
            return rhs
        else
            _err(st, "Unsupported indexed assignment on $(typeof(arr))")
        end
    else
        _err(st, "Unsupported assignment target: $lhs")
    end
end

function _eval_expr!(
            st::BlockState, ex; tail_pos::Bool = false
        )::GValue
    if ex isa LineNumberNode
        st.cur_line[] = ex
        return UNIT_VAL
    elseif ex isa QuoteNode
        return HostVal(ex.value)
    elseif ex isa Symbol
        if haskey(st.env, ex)
            v = st.env[ex]
            v isa MovedVar && _own_err(
                st, "Use of moved qubit `$(v.name)`: $(v.reason)"
            )
            return v
        elseif haskey(st.local_scope, ex)
            return HostVal(st.local_scope[ex])
        elseif ex == :π || ex == :pi
            return HostVal(Float64(π))
        elseif isdefined(st.source_mod, ex)
            return HostVal(getfield(st.source_mod, ex))
        elseif isdefined(Base, ex)
            return HostVal(getfield(Base, ex))
        else
            _err(st, "Undefined variable `$ex`")
        end
    elseif !(ex isa Expr)
        return HostVal(ex)
    end

    h = ex.head
    if h == :block
        res::GValue = UNIT_VAL
        last_real_idx = findlast(s -> !(s isa LineNumberNode), ex.args)
        for (i, stmt) in enumerate(ex.args)
            if stmt isa LineNumberNode
                st.cur_line[] = stmt
                continue
            end
            # Recursively pull trailing statements into all non-returning
            # leaves of an `if`/`elseif`/`else` tree that may return early.
            if stmt isa Expr && (stmt.head == :if || stmt.head == :elseif) &&
                    last_real_idx !== nothing && i < last_real_idx &&
                    _may_return(stmt) && !_always_returns(stmt)
                tail_blk = Expr(:block, ex.args[(i + 1):end]...)
                norm_if = _append_tail_to_nonreturning(stmt, tail_blk)
                return _eval_expr!(st, norm_if; tail_pos = tail_pos)
            end
            is_last = (last_real_idx !== nothing && i == last_real_idx)
            res = _eval_expr!(st, stmt; tail_pos = (tail_pos && is_last))
            st.returned && return st.return_val
        end
        return res

    elseif h == :(=)
        lhs = ex.args[1]
        rhs_ex = ex.args[2]
        if rhs_ex isa Expr && rhs_ex.head == :ref && length(rhs_ex.args) == 2
            arr = _eval_expr!(st, rhs_ex.args[1])
            idx_v = _eval_expr!(st, rhs_ex.args[2])
            rhs_val = _eval_ref_with_idx!(st, arr, idx_v)
            return _assign_var!(
                st, lhs, rhs_val; rhs_ex = rhs_ex, eval_idx = idx_v
            )
        end
        rhs_val = _eval_expr!(st, rhs_ex)
        return _assign_var!(st, lhs, rhs_val; rhs_ex = rhs_ex)

    # Compound assignments: `+=`, `-=`, `*=`, `/=`, `÷=`, `%=`, `⊻=` (Sturm)
    elseif h in (
        :(+=), :(-=), :(*=), :(/=), :(÷=), :(%=), :(&=), :(|=), :(⊻=)
    )
        op_map = Dict(
            :(+=) => :+, :(-=) => :-, :(*=) => :*, :(/=) => :/,
            :(÷=) => :÷, :(%=) => :%, :(&=) => :&, :(|=) => :|, :(⊻=) => :⊻
        )
        op = op_map[h]
        lhs_val = _eval_expr!(st, ex.args[1])
        rhs_val = _eval_expr!(st, ex.args[2])
        # Sturm-style in-place quantum CNOT: `target ⊻= control`!
        if op == :⊻ && (lhs_val isa QubitSlot || lhs_val isa DualQubit)
            if rhs_val isa QubitSlot || rhs_val isa DualQubit
                return _apply_2q_gate!(st, "CX", rhs_val, lhs_val, "⊻=")
            elseif rhs_val isa HostVal && rhs_val.val isa Bool
                rhs_val.val && _apply_1q_gate!(st, "X", lhs_val, "⊻=")
                return UNIT_VAL
            elseif rhs_val isa WireVal && rhs_val.wire.ty == HUGRBool
                s, is_d = _extract_qubit_arg(st, lhs_val, "⊻=")
                if is_d
                    w = op_1q!(
                        st.builder, "H", _require_live_slot(st, s, "⊻=")
                    )
                    _update_slot!(st, s, w)
                end
                _emit_cond_x_on_slot!(st, rhs_val.wire, s)
                if is_d
                    w = op_1q!(
                        st.builder, "H", _require_live_slot(st, s, "⊻=")
                    )
                    _update_slot!(st, s, w)
                end
                return UNIT_VAL
            end
        end
        new_val = _eval_binary_op!(st, op, lhs_val, rhs_val)
        return _assign_var!(st, ex.args[1], new_val)

    elseif h == :call
        args = Any[ex.args[i] for i in 2:length(ex.args)]
        return _eval_call!(st, ex.args[1], args)

    elseif h == :if || h == :elseif
        cond_ex = ex.args[1]
        then_ex = ex.args[2]
        else_ex = length(ex.args) >= 3 ? ex.args[3] : nothing
        return _eval_if!(
            st, cond_ex, then_ex, else_ex;
            need_value = (else_ex !== nothing), tail_pos = tail_pos
        )

    elseif h == :(&&)
        lhs_val = _eval_expr!(st, ex.args[1])
        if lhs_val isa HostVal
            lhs_val.val isa Bool || _err(st, "`&&` left operand must be Bool")
            return lhs_val.val ? _eval_expr!(st, ex.args[2]) : HostVal(false)
        end
        return _eval_if_with_cond!(
            st, lhs_val, ex.args[2], nothing;
            need_value = true, short_circuit = :and
        )

    elseif h == :(||)
        lhs_val = _eval_expr!(st, ex.args[1])
        if lhs_val isa HostVal
            lhs_val.val isa Bool || _err(st, "`||` left operand must be Bool")
            return lhs_val.val ? HostVal(true) : _eval_expr!(st, ex.args[2])
        end
        return _eval_if_with_cond!(
            st, lhs_val, nothing, ex.args[2];
            need_value = true, short_circuit = :or
        )

    elseif h == :while
        return _eval_while!(st, ex.args[1], ex.args[2])

    elseif h == :for
        return _eval_for!(st, ex.args[1], ex.args[2])

    elseif h == :return
        rv = isempty(ex.args) ? UNIT_VAL : _eval_expr!(st, ex.args[1])
        st.returned = true
        st.return_val = rv
        return rv

    elseif h == :tuple
        elems = GValue[_eval_expr!(st, a) for a in ex.args]
        if all(e -> e isa HostVal, elems)
            return HostVal(Tuple(e.val for e in elems))
        end
        return TupleVal(elems)

    elseif h == :vect
        elems = GValue[_eval_expr!(st, a) for a in ex.args]
        if all(e -> e isa HostVal, elems)
            return HostVal([e.val for e in elems])
        end
        return RegVal(elems)

    elseif h == :typed_vcat || h == :vcat
        is_typed = (h == :typed_vcat)
        T = is_typed ? _eval_expr!(st, ex.args[1]).val : nothing
        row_args = is_typed ? ex.args[2:end] : ex.args
        rows = Vector{Any}[]
        for r in row_args
            if r isa Expr && r.head == :row
                vs = [_eval_expr!(st, a) for a in r.args]
                all(v -> v isa HostVal, vs) || _err(
                    st, "Matrix literals inside `@guppy` require host values"
                )
                push!(rows, Any[v.val for v in vs])
            else
                v = _eval_expr!(st, r)
                v isa HostVal || _err(
                    st, "Vector literals with type require host values"
                )
                push!(rows, Any[v.val])
            end
        end
        isempty(rows) && return HostVal(is_typed ? T[] : Any[])
        nrows = length(rows)
        ncols = length(rows[1])
        all(r -> length(r) == ncols, rows) || _err(
            st, "Matrix literal rows must have equal length"
        )
        if ncols == 1 && !any(r -> r isa Expr && r.head == :row, row_args)
            vec = Any[r[1] for r in rows]
            return HostVal(is_typed ? T[x for x in vec] : vec)
        end
        ET = is_typed ? T : reduce(promote_type, typeof.(vcat(rows...)))
        mat = Matrix{ET}(undef, nrows, ncols)
        for i in 1:nrows, j in 1:ncols
            mat[i, j] = rows[i][j]
        end
        return HostVal(mat)

    elseif h == :comprehension
        gen = ex.args[1]
        gen isa Expr && gen.head == :generator ||
            _err(st, "Unsupported comprehension form: $ex")
        body_ex = gen.args[1]
        spec_ex = gen.args[2]
        spec_ex isa Expr && spec_ex.head == :(=) ||
            _err(st, "Unsupported comprehension iterator: $spec_ex")
        lhs = spec_ex.args[1]
        iter_val = _eval_expr!(st, spec_ex.args[2])
        items = if iter_val isa HostVal
            [HostVal(x) for x in iter_val.val]
        elseif iter_val isa RegVal || iter_val isa TupleVal
            iter_val.elems
        else
            _err(
                st,
                "Comprehension requires a compile-time iterable or qubit " *
                "register"
            )
        end
        bound_syms = Symbol[]
        _collect_binding_syms!(bound_syms, lhs)
        saved = _save_env_bindings(st.env, bound_syms)
        elems = GValue[]
        try
            for item in items
                _bind_loop_var!(st, lhs, item)
                push!(elems, _eval_expr!(st, body_ex))
            end
        finally
            _restore_env_bindings!(st.env, saved)
        end
        if all(e -> e isa HostVal, elems)
            return HostVal([e.val for e in elems])
        end
        return RegVal(elems)

    elseif h == :ref
        arr = _eval_expr!(st, ex.args[1])
        if length(ex.args) == 2
            idx_v = _eval_expr!(st, ex.args[2])
            return _eval_ref_with_idx!(st, arr, idx_v)
        end
        idxs = GValue[_eval_expr!(st, ex.args[i]) for i in 2:length(ex.args)]
        all(i -> i isa HostVal, idxs) ||
            _err(st, "Array indexing requires compile-time indices")
        raw_idxs = [i.val for i in idxs]
        if arr isa RegVal || arr isa TupleVal
            _err(st, "1D register indexing expects 1 index")
        elseif arr isa HostVal
            return HostVal(arr.val[raw_idxs...])
        else
            _err(st, "Cannot index into $(typeof(arr))")
        end

    elseif h == :string
        parts = String[]
        for a in ex.args
            v = _eval_expr!(st, a)
            v isa HostVal || _err(
                st,
                "String interpolation inside `@guppy` requires " *
                "compile-time values"
            )
            push!(parts, string(v.val))
        end
        return HostVal(join(parts))

    elseif h == :.
        obj = _eval_expr!(st, ex.args[1])
        field = ex.args[2]
        fname = field isa QuoteNode ? field.value : field
        obj isa HostVal || _err(
            st,
            "Field access `.$fname` only supported on compile-time host values"
        )
        return HostVal(getproperty(obj.val, fname))

    elseif h == :let
        # Scoped `let x = ...; body end`
        binds = ex.args[1]
        body = ex.args[2]
        bind_list = if binds isa Expr && binds.head == :block
            Any[b for b in binds.args if !(b isa LineNumberNode)]
        else
            Any[binds]
        end
        let_syms = Symbol[]
        for b in bind_list
            if b isa Expr && b.head == :(=)
                _collect_binding_syms!(let_syms, b.args[1])
            elseif b isa Symbol
                push!(let_syms, b)
            end
        end
        saved = _save_env_bindings(st.env, let_syms)
        try
            for b in bind_list
                _eval_expr!(st, b)
            end
            return _eval_expr!(st, body; tail_pos = tail_pos)
        finally
            _restore_env_bindings!(st.env, saved)
        end

    elseif h == :comparison
        # Chained comparison `a < b < c`: evaluate each operand exactly once
        prev = _eval_expr!(st, ex.args[1])
        curr = _eval_expr!(st, ex.args[3])
        res = _eval_binary_op!(st, ex.args[2], prev, curr)
        for i in 3:2:(length(ex.args) - 2)
            if res isa HostVal && res.val === false
                return HostVal(false)
            end
            prev = curr
            curr = _eval_expr!(st, ex.args[i + 2])
            nxt = _eval_binary_op!(st, ex.args[i + 1], prev, curr)
            res = _eval_binary_op!(st, :&, res, nxt)
        end
        return res

    else
        _err(st, "Unsupported Julia syntax in `@guppy`: Expr(:$h, ...)")
    end
end

# ---------------------------------------------------------------------------
# Top-Level Entrypoint Compilation (`compile`)
# ---------------------------------------------------------------------------

"""
    compile(f::GuppyFunction, args...; module_name="main") -> HUGRPackage

Compile a `@guppy` function `f` with optional compile-time host arguments
`args...` (such as VQE parameter vectors `θ::Vector{Float64}`, MPS tensors
`Vector{Matrix{ComplexF64}}`, qubit counts `n::Int`, or Hamiltonian Pauli
strings) into a validated, self-contained `HUGRPackage` with entrypoint
`main() -> ()`, ready for Quantinuum Nexus, Helios, Selene, or local
pure-Julia simulation via `simulate(pkg)`.
"""
function compile(
            gf::GuppyFunction, args...;
            module_name::AbstractString = string(gf.name)
        )
    mc = ModuleCompiler()
    entry_builder = DFGBuilder(mc.alloc, HUGRType[], HUGRType[])
    st = BlockState(
        mc, entry_builder, gf.mod;
        line = gf.line, local_scope = _func_local_scope(gf)
    )

    # Bind host arguments to parameters (applying defaults if omitted)
    n_given = length(args)
    n_params = length(gf.params)
    n_given <= n_params || throw(GuppyCompileError(
        "Too many arguments to `compile($(gf.name), ...)`: " *
        "expected at most $n_params, got $n_given",
        gf.line
    ))

    for i in 1:n_params
        p = gf.params[i]
        if i <= n_given
            st.env[p.name] = HostVal(args[i])
        elseif p.has_default
            st.env[p.name] = _eval_expr!(st, p.default_expr)
        else
            throw(GuppyCompileError(
                "Missing required argument `$(p.name)` for " *
                "`compile($(gf.name), ...)`",
                gf.line
            ))
        end
    end

    _eval_expr!(st, gf.body; tail_pos = true)

    # Strict linearity check at exit: every allocated qubit MUST be consumed!
    for sid in sort!(collect(keys(st.slot_wire)))
        if st.slot_wire[sid] !== nothing
            lbl = get(st.slot_name, sid, "qubit#$sid")
            _own_err(
                st,
                "Qubit `$lbl` is leaked at the end of " *
                "`@guppy function $(gf.name)`. Call `measure($lbl)` or " *
                "`discard($lbl)` before exiting."
            )
        end
    end

    finish_dfg!(entry_builder, Wire[])
    main_fn = FuncDefn(
        "main", string(gf.name), true, true,
        HUGRType[], HUGRType[], entry_builder.dfg
    )
    # Place entrypoint first, followed by any private helper subroutines
    all_funcs = vcat(FuncDefn[main_fn], mc.functions)
    pkg = HUGRPackage(HUGRModule(String(module_name), all_funcs))
    validate(pkg)
    return pkg
end
