# Pure-Julia Aaronson–Gottesman (2004) CHP Stabilizer Tableau Simulator
# Enables O(n²) Clifford + mid-circuit measurement simulation at 100+ qubits.

mutable struct StabilizerState
    n::Int                  # Total tableau qubit capacity
    x::Matrix{Bool}         # (2n + 1) × n X-bits (rows 1:n destab, n+1:2n stab)
    z::Matrix{Bool}         # (2n + 1) × n Z-bits
    r::Vector{Bool}         # (2n + 1) sign bits (false = +1, true = -1)
    next_qid::Int
    qid_to_pos::Dict{Int,Int} # qid -> 1-based column index
    free_pos::Vector{Int}     # decoupled |0⟩ columns ready for reuse
end

function StabilizerState()
    return StabilizerState(
        0, Matrix{Bool}(undef, 1, 0), Matrix{Bool}(undef, 1, 0),
        Bool[false], 1, Dict{Int,Int}(), Int[]
    )
end

function stab_alloc!(st::StabilizerState)::SimQubit
    qid = st.next_qid
    st.next_qid += 1
    if !isempty(st.free_pos)
        pos = pop!(st.free_pos)
        st.qid_to_pos[qid] = pos
        return SimQubit(qid)
    end
    old_n = st.n
    new_n = old_n + 1
    new_x = falses(2 * new_n + 1, new_n)
    new_z = falses(2 * new_n + 1, new_n)
    new_r = falses(2 * new_n + 1)

    if old_n > 0
        # Copy old destabilizers (1:old_n) -> (1:old_n)
        new_x[1:old_n, 1:old_n] = st.x[1:old_n, 1:old_n]
        new_z[1:old_n, 1:old_n] = st.z[1:old_n, 1:old_n]
        new_r[1:old_n]          = st.r[1:old_n]
        # Copy old stabilizers (old_n+1:2*old_n) -> (new_n+1:new_n+old_n)
        new_x[(new_n + 1):(new_n + old_n), 1:old_n] =
            st.x[(old_n + 1):(2 * old_n), 1:old_n]
        new_z[(new_n + 1):(new_n + old_n), 1:old_n] =
            st.z[(old_n + 1):(2 * old_n), 1:old_n]
        new_r[(new_n + 1):(new_n + old_n)] = st.r[(old_n + 1):(2 * old_n)]
    end
    # New qubit initialized in |0⟩: destab = +X_new, stab = +Z_new
    new_x[new_n, new_n]     = true
    new_z[2 * new_n, new_n] = true

    st.n = new_n
    st.x = new_x
    st.z = new_z
    st.r = new_r
    st.qid_to_pos[qid] = new_n
    return SimQubit(qid)
end

@inline function _chp_g(x1::Bool, z1::Bool, x2::Bool, z2::Bool)::Int
    if !x1 && !z1
        return 0
    elseif x1 && z1
        return Int(z2) - Int(x2)
    elseif x1 && !z1
        return Int(z2) * (2 * Int(x2) - 1)
    else
        return Int(x2) * (1 - 2 * Int(z2))
    end
end

function _stab_rowsum!(st::StabilizerState, h::Int, i::Int)
    acc = 2 * Int(st.r[h]) + 2 * Int(st.r[i])
    @inbounds for q in 1:st.n
        acc += _chp_g(st.x[i, q], st.z[i, q], st.x[h, q], st.z[h, q])
        st.x[h, q] = xor(st.x[h, q], st.x[i, q])
        st.z[h, q] = xor(st.z[h, q], st.z[i, q])
    end
    st.r[h] = (mod(acc, 4) == 2)
end

function _stab_h_pos!(st::StabilizerState, a::Int)
    @inbounds for i in 1:(2 * st.n)
        xi = st.x[i, a]
        zi = st.z[i, a]
        st.r[i] = xor(st.r[i], xi & zi)
        st.x[i, a] = zi
        st.z[i, a] = xi
    end
end

function _stab_s_pos!(st::StabilizerState, a::Int)
    @inbounds for i in 1:(2 * st.n)
        xi = st.x[i, a]
        zi = st.z[i, a]
        st.r[i] = xor(st.r[i], xi & zi)
        st.z[i, a] = xor(zi, xi)
    end
end

function _stab_cx_pos!(st::StabilizerState, a::Int, b::Int)
    @inbounds for i in 1:(2 * st.n)
        xa = st.x[i, a]
        za = st.z[i, a]
        xb = st.x[i, b]
        zb = st.z[i, b]
        st.r[i] = xor(st.r[i], xa & zb & xor(xb, xor(za, true)))
        st.x[i, b] = xor(xb, xa)
        st.z[i, a] = xor(za, zb)
    end
end

function _stab_x_pos!(st::StabilizerState, a::Int)
    _stab_h_pos!(st, a)
    _stab_s_pos!(st, a)
    _stab_s_pos!(st, a)
    _stab_h_pos!(st, a)
end

function _stab_z_pos!(st::StabilizerState, a::Int)
    _stab_s_pos!(st, a)
    _stab_s_pos!(st, a)
end

function _stab_y_pos!(st::StabilizerState, a::Int)
    _stab_x_pos!(st, a)
    _stab_z_pos!(st, a)
end

function _stab_sdg_pos!(st::StabilizerState, a::Int)
    _stab_s_pos!(st, a)
    _stab_s_pos!(st, a)
    _stab_s_pos!(st, a)
end

function _stab_v_pos!(st::StabilizerState, a::Int)
    _stab_h_pos!(st, a)
    _stab_s_pos!(st, a)
    _stab_h_pos!(st, a)
end

function _stab_vdg_pos!(st::StabilizerState, a::Int)
    _stab_h_pos!(st, a)
    _stab_sdg_pos!(st, a)
    _stab_h_pos!(st, a)
end

function _stab_cz_pos!(st::StabilizerState, a::Int, b::Int)
    _stab_h_pos!(st, b)
    _stab_cx_pos!(st, a, b)
    _stab_h_pos!(st, b)
end

function _stab_cy_pos!(st::StabilizerState, a::Int, b::Int)
    _stab_sdg_pos!(st, b)
    _stab_cx_pos!(st, a, b)
    _stab_s_pos!(st, b)
end

function _stab_rz_k!(st::StabilizerState, a::Int, k::Int)
    m = mod(k, 4)
    m == 1 && _stab_s_pos!(st, a)
    m == 2 && _stab_z_pos!(st, a)
    m == 3 && _stab_sdg_pos!(st, a)
end

function _stab_rx_k!(st::StabilizerState, a::Int, k::Int)
    m = mod(k, 4)
    m == 1 && _stab_v_pos!(st, a)
    m == 2 && _stab_x_pos!(st, a)
    m == 3 && _stab_vdg_pos!(st, a)
end

function _stab_ry_k!(st::StabilizerState, a::Int, k::Int)
    m = mod(k, 4)
    if m == 1
        # Ry(π/2) = H * Z
        _stab_z_pos!(st, a)
        _stab_h_pos!(st, a)
    elseif m == 2
        _stab_y_pos!(st, a)
    elseif m == 3
        # Ry(-π/2) = Z * H
        _stab_h_pos!(st, a)
        _stab_z_pos!(st, a)
    end
end

function _stab_zz_phase_k!(st::StabilizerState, a::Int, b::Int, k::Int)
    m = mod(k, 4)
    if m == 1
        # exp(-i π/4 ZZ) = e^{-iπ/4} CZ (S ⊗ S)
        _stab_s_pos!(st, a)
        _stab_s_pos!(st, b)
        _stab_cz_pos!(st, a, b)
    elseif m == 2
        _stab_z_pos!(st, a)
        _stab_z_pos!(st, b)
    elseif m == 3
        # exp(+i π/4 ZZ) = e^{iπ/4} CZ (Sdg ⊗ Sdg)
        _stab_sdg_pos!(st, a)
        _stab_sdg_pos!(st, b)
        _stab_cz_pos!(st, a, b)
    end
end

function _stab_decouple_zero!(st::StabilizerState, a::Int)
    # Precondition: qubit `a` is in the separable |0⟩ state (+Z_a ∈ S),
    # so x[s, a] == false for all stabilizers s ∈ (n+1):2n.
    n = st.n
    xs = Int[i for i in 1:n if st.x[i, a]]
    if isempty(xs)
        return
    end
    k = xs[1]
    for idx in 2:length(xs)
        i = xs[idx]
        _stab_rowsum!(st, k + n, i + n)
        _stab_rowsum!(st, i, k)
    end
    # Now row (k + n) is literally +Z_a; clear column `a` elsewhere
    @inbounds for row in 1:(2 * n)
        row == k + n && continue
        st.z[row, a] = false
    end
    @inbounds for q in 1:n
        st.x[k, q] = false
        st.z[k, q] = false
    end
    st.r[k]    = false
    st.x[k, a] = true
end

function stab_measure!(
            st::StabilizerState, q::SimQubit, rng::AbstractRNG;
            remove::Bool     = false,
            reset_zero::Bool = false
        )::Bool
    a = st.qid_to_pos[q.id]
    n = st.n
    p = 0
    @inbounds for row in (n + 1):(2 * n)
        if st.x[row, a]
            p = row
            break
        end
    end

    outcome = false
    if p > 0
        # Random outcome
        for i in 1:(2 * n)
            if i != p && st.x[i, a]
                _stab_rowsum!(st, i, p)
            end
        end
        d = p - n
        @inbounds for col in 1:n
            st.x[d, col] = st.x[p, col]
            st.z[d, col] = st.z[p, col]
            st.x[p, col] = false
            st.z[p, col] = false
        end
        st.r[d]    = st.r[p]
        st.z[p, a] = true
        outcome    = rand(rng, Bool)
        st.r[p]    = outcome
    else
        # Deterministic outcome via scratch row (2n + 1)
        scratch = 2 * n + 1
        @inbounds for col in 1:n
            st.x[scratch, col] = false
            st.z[scratch, col] = false
        end
        st.r[scratch] = false
        for i in 1:n
            if st.x[i, a]
                _stab_rowsum!(st, scratch, i + n)
            end
        end
        outcome = st.r[scratch]
    end

    if (reset_zero || remove) && outcome
        _stab_x_pos!(st, a)
    end
    if remove
        _stab_decouple_zero!(st, a)
        delete!(st.qid_to_pos, q.id)
        push!(st.free_pos, a)
    end
    return outcome
end

# ---------------------------------------------------------------------------
# Clifford Check (`is_clifford`) & Stabilizer HUGR Interpreter
# ---------------------------------------------------------------------------

function _clifford_k_halfturns(ht::Float64)::Union{Int,Nothing}
    twice = ht * 2.0
    rk = round(Int, twice)
    return abs(twice - rk) < 1e-10 ? mod(rk, 4) : nothing
end

const _CLIFFORD_TKET_OPS = Set{String}([
    "QAlloc", "QFree", "Reset",
    "H", "X", "Y", "Z", "S", "Sdg", "V", "Vdg",
    "CX", "CY", "CZ",
    "MeasureFree", "Measure"
])

const _CLIFFORD_HELIOS_OPS = Set{String}([
    "Reset", "QFree", "LazyMeasure", "LazyMeasureReset",
    "LazyMeasureLeaked", "FutureToMeasurement", "RuntimeBarrier"
])

function _is_clifford_dfg(
            dfg::DFGRegion, cmap::Dict{Int,Float64},
            pmap::Dict{String,Float64}
        )::Bool
    local_cmap = copy(cmap)
    for nd in dfg.nodes
        if nd isa LoadConstNode
            if nd.value isa ConstRotation
                local_cmap[nd.output.id] = nd.value.half_turns
            elseif nd.value isa ConstFloat
                local_cmap[nd.output.id] = nd.value.value
            end
        elseif nd isa CFGNode
            for b in nd.blocks
                _is_clifford_dfg(b.dfg, local_cmap, pmap) || return false
            end
        elseif nd isa ExtOpNode
            ext, op = nd.extension, nd.name
            if ext == "tket.quantum"
                if op in _CLIFFORD_TKET_OPS
                    continue
                elseif op == "symbolic_angle"
                    nm = (nd.args[1]::StringArg).s
                    if haskey(pmap, nm)
                        local_cmap[nd.outputs[1].id] = pmap[nm] / Float64(π)
                    else
                        return false
                    end
                elseif op in ("Rx", "Ry", "Rz")
                    aid = nd.inputs[2].id
                    haskey(local_cmap, aid) || return false
                    _clifford_k_halfturns(local_cmap[aid]) === nothing &&
                        return false
                else
                    return false
                end
            elseif ext == "tket.qsystem.helios"
                if op in _CLIFFORD_HELIOS_OPS
                    continue
                elseif op == "Rz"
                    aid = nd.inputs[2].id
                    haskey(local_cmap, aid) || return false
                    _clifford_k_halfturns(local_cmap[aid] / Float64(π)) ===
                        nothing && return false
                elseif op == "PhasedX"
                    a1, a2 = nd.inputs[2].id, nd.inputs[3].id
                    (haskey(local_cmap, a1) && haskey(local_cmap, a2)) ||
                        return false
                    _clifford_k_halfturns(local_cmap[a1] / Float64(π)) ===
                        nothing && return false
                    _clifford_k_halfturns(local_cmap[a2] / Float64(π)) ===
                        nothing && return false
                elseif op == "ZZPhase"
                    aid = nd.inputs[3].id
                    haskey(local_cmap, aid) || return false
                    _clifford_k_halfturns(local_cmap[aid] / Float64(π)) ===
                        nothing && return false
                else
                    return false
                end
            elseif ext == "tket.rotation"
                if op in (
                    "to_halfturns", "from_halfturns_unchecked",
                    "from_halfturns"
                )
                    aid = nd.inputs[1].id
                    if haskey(local_cmap, aid)
                        local_cmap[nd.outputs[1].id] = local_cmap[aid]
                    end
                elseif op == "radd"
                    a1, a2 = nd.inputs[1].id, nd.inputs[2].id
                    if haskey(local_cmap, a1) && haskey(local_cmap, a2)
                        local_cmap[nd.outputs[1].id] =
                            local_cmap[a1] + local_cmap[a2]
                    end
                end
            elseif ext == "arithmetic.float"
                if op == "fneg" && haskey(local_cmap, nd.inputs[1].id)
                    local_cmap[nd.outputs[1].id] = -local_cmap[nd.inputs[1].id]
                elseif op == "fabs" && haskey(local_cmap, nd.inputs[1].id)
                    local_cmap[nd.outputs[1].id] =
                        abs(local_cmap[nd.inputs[1].id])
                elseif length(nd.inputs) == 2 &&
                        haskey(local_cmap, nd.inputs[1].id) &&
                        haskey(local_cmap, nd.inputs[2].id)
                    a = local_cmap[nd.inputs[1].id]
                    b = local_cmap[nd.inputs[2].id]
                    if op == "fadd"
                        local_cmap[nd.outputs[1].id] = a + b
                    elseif op == "fsub"
                        local_cmap[nd.outputs[1].id] = a - b
                    elseif op == "fmul"
                        local_cmap[nd.outputs[1].id] = a * b
                    elseif op == "fdiv" && b != 0.0
                        local_cmap[nd.outputs[1].id] = a / b
                    end
                end
            end
        end
    end
    return true
end

"""
    is_clifford(pkg::HUGRPackage; params = Dict()) -> Bool

Return `true` if every quantum operation in `pkg` is a Clifford gate (including
Clifford-angle rotations, `PhasedX`, and `ZZPhase`), measurement, reset, or
allocation/free — making it eligible for [`simulate_stabilizer`](@ref).
"""
function is_clifford(
            pkg::HUGRPackage;
            params::AbstractDict = Dict{String,Float64}()
        )::Bool
    pmap = _normalize_params(params)
    for f in pkg.mod.functions
        _is_clifford_dfg(f.body, Dict{Int,Float64}(), pmap) || return false
    end
    return true
end

mutable struct StabContext
    stab::StabilizerState
    funcs::Dict{String,FuncDefn}
    rng::AbstractRNG
    results::Vector{Pair{String,Any}}
    params::Dict{String,Float64}
    env_size::Int
end

function _eval_stab_dfg!(
            ctx::StabContext, dfg::DFGRegion, in_vals::Vector{Any}
        )::Vector{Any}
    env = Vector{Any}(undef, max(ctx.env_size, 1))
    for (w, v) in zip(dfg.inputs, in_vals)
        env[w.id] = v
    end
    for node in dfg.nodes
        if node isa LoadConstNode
            env[node.output.id] = _eval_const(node.value)
        elseif node isa ExtOpNode
            ins = Any[env[w.id] for w in node.inputs]
            outs = _eval_stab_ext_op!(ctx, node, ins)
            for (w, v) in zip(node.outputs, outs)
                env[w.id] = v
            end
        elseif node isa CallNode
            ins = Any[env[w.id] for w in node.inputs]
            callee = ctx.funcs[node.func_sym]
            outs = _eval_stab_dfg!(ctx, callee.body, ins)
            for (w, v) in zip(node.outputs, outs)
                env[w.id] = v
            end
        elseif node isa CFGNode
            ins = Any[env[w.id] for w in node.inputs]
            outs = _eval_stab_cfg!(ctx, node, ins)
            for (w, v) in zip(node.outputs, outs)
                env[w.id] = v
            end
        end
    end
    return Any[env[w.id] for w in dfg.outputs]
end

function _eval_stab_cfg!(
            ctx::StabContext, cfg::CFGNode, in_vals::Vector{Any}
        )::Vector{Any}
    block_map = Dict{Int,BasicBlock}(b.ctrl_in => b for b in cfg.blocks)
    cur_ctrl = cfg.entry_ctrl
    cur_vals = in_vals
    while cur_ctrl != cfg.exit_ctrl
        b = block_map[cur_ctrl]
        dfg_outs = _eval_stab_dfg!(ctx, b.dfg, cur_vals)
        branch_val = dfg_outs[1]
        branch_idx = branch_val isa Bool ? (branch_val ? 2 : 1) :
            Int(branch_val) + 1
        cur_ctrl = b.ctrl_outs[branch_idx]
        cur_vals = dfg_outs[2:end]
    end
    return cur_vals
end

function _require_clifford_k(ht::Float64, opname::String)::Int
    k = _clifford_k_halfturns(ht)
    if k === nothing
        error(
            "simulate_stabilizer: non-Clifford angle $(ht)π in `$opname`"
        )
    end
    return k
end

function _eval_stab_ext_op!(
            ctx::StabContext, node::ExtOpNode, ins::Vector{Any}
        )::Vector{Any}
    ext, op = node.extension, node.name
    st = ctx.stab

    if ext == "tket.quantum"
        if op == "QAlloc"
            return Any[stab_alloc!(st)]
        elseif op == "QFree"
            stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = true)
            return Any[]
        elseif op == "Reset"
            stab_measure!(
                st, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true
            )
            return Any[ins[1]]
        elseif op == "H"
            _stab_h_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "X"
            _stab_x_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "Y"
            _stab_y_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "Z"
            _stab_z_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "S"
            _stab_s_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "Sdg"
            _stab_sdg_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "V"
            _stab_v_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "Vdg"
            _stab_vdg_pos!(st, st.qid_to_pos[(ins[1]::SimQubit).id])
            return Any[ins[1]]
        elseif op == "Rx"
            k = _require_clifford_k(Float64(ins[2]), "Rx")
            _stab_rx_k!(st, st.qid_to_pos[(ins[1]::SimQubit).id], k)
            return Any[ins[1]]
        elseif op == "Ry"
            k = _require_clifford_k(Float64(ins[2]), "Ry")
            _stab_ry_k!(st, st.qid_to_pos[(ins[1]::SimQubit).id], k)
            return Any[ins[1]]
        elseif op == "Rz"
            k = _require_clifford_k(Float64(ins[2]), "Rz")
            _stab_rz_k!(st, st.qid_to_pos[(ins[1]::SimQubit).id], k)
            return Any[ins[1]]
        elseif op == "CX"
            _stab_cx_pos!(
                st,
                st.qid_to_pos[(ins[1]::SimQubit).id],
                st.qid_to_pos[(ins[2]::SimQubit).id]
            )
            return Any[ins[1], ins[2]]
        elseif op == "CY"
            _stab_cy_pos!(
                st,
                st.qid_to_pos[(ins[1]::SimQubit).id],
                st.qid_to_pos[(ins[2]::SimQubit).id]
            )
            return Any[ins[1], ins[2]]
        elseif op == "CZ"
            _stab_cz_pos!(
                st,
                st.qid_to_pos[(ins[1]::SimQubit).id],
                st.qid_to_pos[(ins[2]::SimQubit).id]
            )
            return Any[ins[1], ins[2]]
        elseif op == "MeasureFree"
            b = stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = true)
            return Any[SimMeasurement(b)]
        elseif op == "Measure"
            b = stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = false)
            return Any[ins[1], b]
        elseif op == "symbolic_angle"
            nm = (node.args[1]::StringArg).s
            if !haskey(ctx.params, nm)
                error(
                    "simulate_stabilizer: missing value for symbolic_angle " *
                    "$(repr(nm)); pass `params = Dict($(repr(nm)) => val)`"
                )
            end
            return Any[ctx.params[nm] / Float64(π)]
        else
            error("simulate_stabilizer: non-Clifford op `tket.quantum.$op`")
        end

    elseif ext == "tket.qsystem.helios"
        if op == "PhasedX"
            kθ = _require_clifford_k(Float64(ins[2]) / Float64(π), "PhasedX")
            kϕ = _require_clifford_k(Float64(ins[3]) / Float64(π), "PhasedX")
            a = st.qid_to_pos[(ins[1]::SimQubit).id]
            _stab_rz_k!(st, a, -kϕ)
            _stab_rx_k!(st, a, kθ)
            _stab_rz_k!(st, a, kϕ)
            return Any[ins[1]]
        elseif op == "ZZPhase"
            k = _require_clifford_k(Float64(ins[3]) / Float64(π), "ZZPhase")
            _stab_zz_phase_k!(
                st,
                st.qid_to_pos[(ins[1]::SimQubit).id],
                st.qid_to_pos[(ins[2]::SimQubit).id],
                k
            )
            return Any[ins[1], ins[2]]
        elseif op == "Rz"
            k = _require_clifford_k(Float64(ins[2]) / Float64(π), "helios.Rz")
            _stab_rz_k!(st, st.qid_to_pos[(ins[1]::SimQubit).id], k)
            return Any[ins[1]]
        elseif op == "Reset"
            stab_measure!(
                st, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true
            )
            return Any[ins[1]]
        elseif op == "QFree"
            stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = true)
            return Any[]
        elseif op == "LazyMeasure"
            b = stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = true)
            return Any[SimFuture(b)]
        elseif op == "LazyMeasureLeaked"
            b = stab_measure!(st, ins[1]::SimQubit, ctx.rng; remove = true)
            return Any[SimFuture(Int64(b ? 1 : 0))]
        elseif op == "LazyMeasureReset"
            b = stab_measure!(
                st, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true
            )
            return Any[ins[1], SimFuture(b)]
        elseif op == "FutureToMeasurement"
            return Any[SimMeasurement((ins[1]::SimFuture).val::Bool)]
        elseif op == "RuntimeBarrier"
            return Any[ins[1]]
        end

    elseif ext == "tket.global_phase"
        return Any[]
    end

    # Reuse statevector simulator's classical/result/measurement/future handlers
    dummy_sv_ctx = SimContext(
        DynamicStatevector(), ctx.funcs, ctx.rng, ctx.results;
        params = ctx.params, env_size = ctx.env_size
    )
    return _eval_ext_op!(dummy_sv_ctx, node, ins)
end

"""
    simulate_stabilizer(pkg::HUGRPackage; shots = 1000, rng = ..., params = Dict()) -> SimulationResult
    simulate_stabilizer(f::GuppyFunction, args...; shots = 1000, rng = ..., params = Dict())

Execute a Clifford HUGR package using the pure-Julia Aaronson–Gottesman CHP
stabilizer tableau simulator (`O(n²)` memory and time per gate), supporting
100+ qubits, dynamic allocation/deallocation, and mid-circuit measurement
feed-forward.
"""
function simulate_stabilizer(
            pkg::HUGRPackage;
            shots::Int           = 1000,
            rng::AbstractRNG     = Random.default_rng(),
            params::AbstractDict = Dict{String,Float64}()
        )::SimulationResult
    shots >= 0 || throw(ArgumentError("shots must be >= 0, got $shots"))
    validate(pkg)
    funcs = Dict{String,FuncDefn}(f.sym => f for f in pkg.mod.functions)
    ep_idx = findfirst(f -> f.entrypoint, pkg.mod.functions)
    ep_idx === nothing && error("HUGRPackage has no entrypoint function")
    ep = pkg.mod.functions[ep_idx]
    env_sz = max(max_wire_id(pkg), 1)
    pmap = _normalize_params(params)

    all_shots = Vector{Vector{Pair{String,Any}}}(undef, shots)
    for s in 1:shots
        ctx = StabContext(
            StabilizerState(), funcs, rng, Pair{String,Any}[], pmap, env_sz
        )
        _eval_stab_dfg!(ctx, ep.body, Any[])
        all_shots[s] = ctx.results
    end
    return SimulationResult(all_shots)
end

function simulate_stabilizer(
            gf::GuppyFunction, args...;
            shots::Int           = 1000,
            rng::AbstractRNG     = Random.default_rng(),
            params::AbstractDict = Dict{String,Float64}()
        )::SimulationResult
    return simulate_stabilizer(
        compile(gf, args...); shots = shots, rng = rng, params = params
    )
end
