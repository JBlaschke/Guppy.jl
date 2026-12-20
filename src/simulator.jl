# Pure-Julia Dynamic Statevector Simulator for Compiled HUGRPackages
# Executes the compiled HUGR IR directly (DFG, CFG, Call, dynamic QAlloc/QFree,
# mid-circuit measurement, symbolic parameters, and optional noise models).
# Includes deterministic prefix caching and direct CDF sampling for fast
# multi-shot simulation of VQE, QAOA, and MPS circuits.

struct SimQubit
    id::Int
end

struct SimMeasurement
    bit::Bool
end

struct SimFuture
    val::Any
end

mutable struct DynamicStatevector
    n_qubits::Int
    state::Vector{ComplexF64}
    next_qid::Int
    qid_to_pos::Dict{Int,Int} # qid -> 0-based bit position
    pos_to_qid::Vector{Int}   # 1-based vector: pos_to_qid[pos + 1] == qid
    leaked::Set{Int}
end

function DynamicStatevector()
    return DynamicStatevector(
        0, ComplexF64[1.0 + 0.0im], 1, Dict{Int,Int}(), Int[], Set{Int}()
    )
end

function Base.copy(sv::DynamicStatevector)::DynamicStatevector
    return DynamicStatevector(
        sv.n_qubits, copy(sv.state), sv.next_qid,
        copy(sv.qid_to_pos), copy(sv.pos_to_qid), copy(sv.leaked)
    )
end

function sv_alloc!(sv::DynamicStatevector)::SimQubit
    qid = sv.next_qid
    sv.next_qid += 1
    pos = sv.n_qubits
    old_len = length(sv.state)
    new_state = zeros(ComplexF64, old_len * 2)
    @inbounds for i in 1:old_len
        new_state[i] = sv.state[i]
    end
    sv.state = new_state
    sv.n_qubits += 1
    sv.qid_to_pos[qid] = pos
    push!(sv.pos_to_qid, qid)
    return SimQubit(qid)
end

# Zero-allocation scalar-tuple 1-qubit gate kernel
function sv_apply_1q!(
            sv::DynamicStatevector, q::SimQubit,
            u00::ComplexF64, u01::ComplexF64,
            u10::ComplexF64, u11::ComplexF64
        )
    !isempty(sv.leaked) && (q.id in sv.leaked) && return
    pos = sv.qid_to_pos[q.id]
    step = 1 << pos
    stride = step << 1
    n_amp = length(sv.state)
    st = sv.state
    @inbounds for base in 0:stride:(n_amp - 1)
        for off in 0:(step - 1)
            i0 = base + off + 1
            i1 = i0 + step
            a0 = st[i0]
            a1 = st[i1]
            st[i0] = u00 * a0 + u01 * a1
            st[i1] = u10 * a0 + u11 * a1
        end
    end
end

function sv_apply_1q!(sv::DynamicStatevector, q::SimQubit, U::Matrix{ComplexF64})
    sv_apply_1q!(sv, q, U[1, 1], U[1, 2], U[2, 1], U[2, 2])
end

@inline function _rx_tuple(θ::Float64)
    c = ComplexF64(cos(θ * 0.5))
    s = -im * sin(θ * 0.5)
    return (c, s, s, c)
end

@inline function _ry_tuple(θ::Float64)
    c = ComplexF64(cos(θ * 0.5))
    s = ComplexF64(sin(θ * 0.5))
    return (c, -s, s, c)
end

@inline function _rz_tuple(θ::Float64)
    e0 = exp(-0.5im * θ)
    e1 = exp(0.5im * θ)
    z = 0.0 + 0.0im
    return (e0, z, z, e1)
end

@inline function _phased_x_tuple(θ::Float64, ϕ::Float64)
    c  = ComplexF64(cos(θ * 0.5))
    s  = sin(θ * 0.5)
    u01 = -im * exp(-im * ϕ) * s
    u10 = -im * exp(im * ϕ) * s
    return (c, u01, u10, c)
end

# Zero-allocation scalar-tuple controlled 1-qubit gate kernel
function sv_apply_ctrl_1q!(
            sv::DynamicStatevector, c::SimQubit, t::SimQubit,
            u00::ComplexF64, u01::ComplexF64,
            u10::ComplexF64, u11::ComplexF64
        )
    if !isempty(sv.leaked) && (c.id in sv.leaked || t.id in sv.leaked)
        return
    end
    pc    = sv.qid_to_pos[c.id]
    pt    = sv.qid_to_pos[t.id]
    cmask = 1 << pc
    tmask = 1 << pt
    n_amp = length(sv.state)
    st = sv.state
    @inbounds for idx in 0:(n_amp - 1)
        if (idx & cmask) != 0 && (idx & tmask) == 0
            i0 = idx + 1
            i1 = (idx | tmask) + 1
            a0 = st[i0]
            a1 = st[i1]
            st[i0] = u00 * a0 + u01 * a1
            st[i1] = u10 * a0 + u11 * a1
        end
    end
end

function sv_apply_ctrl_1q!(
            sv::DynamicStatevector, c::SimQubit, t::SimQubit,
            U::Matrix{ComplexF64}
        )
    sv_apply_ctrl_1q!(sv, c, t, U[1, 1], U[1, 2], U[2, 1], U[2, 2])
end

function sv_apply_toffoli!(
            sv::DynamicStatevector, c1::SimQubit, c2::SimQubit, t::SimQubit
        )
    if !isempty(sv.leaked) &&
            (c1.id in sv.leaked || c2.id in sv.leaked || t.id in sv.leaked)
        return
    end
    m1   = 1 << sv.qid_to_pos[c1.id]
    m2   = 1 << sv.qid_to_pos[c2.id]
    mt   = 1 << sv.qid_to_pos[t.id]
    both = m1 | m2
    n_amp = length(sv.state)
    st = sv.state
    @inbounds for idx in 0:(n_amp - 1)
        if (idx & both) == both && (idx & mt) == 0
            i0 = idx + 1
            i1 = (idx | mt) + 1
            st[i0], st[i1] = st[i1], st[i0]
        end
    end
end

function sv_apply_zz_phase!(
            sv::DynamicStatevector, q1::SimQubit, q2::SimQubit, θ_rad::Float64
        )
    if !isempty(sv.leaked) && (q1.id in sv.leaked || q2.id in sv.leaked)
        return
    end
    m1     = 1 << sv.qid_to_pos[q1.id]
    m2     = 1 << sv.qid_to_pos[q2.id]
    p_same = exp(-0.5im * θ_rad)
    p_diff = exp(0.5im * θ_rad)
    st     = sv.state
    n_amp  = length(st)
    @inbounds for idx in 0:(n_amp - 1)
        b1 = (idx & m1) != 0
        b2 = (idx & m2) != 0
        st[idx + 1] *= (b1 == b2 ? p_same : p_diff)
    end
end

# Constant gate tuples (zero allocation during simulation)
const _SIM_INV_SQRT2 = 1.0 / sqrt(2.0)
const _SIM_C0 = 0.0 + 0.0im
const _SIM_C1 = 1.0 + 0.0im
const _SIM_CM1 = -1.0 + 0.0im
const _SIM_CI = 0.0 + 1.0im
const _SIM_CMI = 0.0 - 1.0im
const _SIM_H_T   = (_SIM_INV_SQRT2 + 0im, _SIM_INV_SQRT2 + 0im,
                    _SIM_INV_SQRT2 + 0im, -_SIM_INV_SQRT2 + 0im)
const _SIM_X_T   = (_SIM_C0, _SIM_C1, _SIM_C1, _SIM_C0)
const _SIM_Y_T   = (_SIM_C0, _SIM_CMI, _SIM_CI, _SIM_C0)
const _SIM_Z_T   = (_SIM_C1, _SIM_C0, _SIM_C0, _SIM_CM1)
const _SIM_S_T   = (_SIM_C1, _SIM_C0, _SIM_C0, _SIM_CI)
const _SIM_SDG_T = (_SIM_C1, _SIM_C0, _SIM_C0, _SIM_CMI)
const _SIM_T_T   = (_SIM_C1, _SIM_C0, _SIM_C0, exp(im * π / 4))
const _SIM_TDG_T = (_SIM_C1, _SIM_C0, _SIM_C0, exp(-im * π / 4))
const _SIM_V_T   = (_SIM_INV_SQRT2 + 0im, -_SIM_INV_SQRT2 * im,
                    -_SIM_INV_SQRT2 * im, _SIM_INV_SQRT2 + 0im)
const _SIM_VDG_T = (_SIM_INV_SQRT2 + 0im, _SIM_INV_SQRT2 * im,
                    _SIM_INV_SQRT2 * im, _SIM_INV_SQRT2 + 0im)

const _SIM_PAULI_1Q = (_SIM_X_T, _SIM_Y_T, _SIM_Z_T)

function _apply_pauli_idx!(
            sv::DynamicStatevector, q::SimQubit, p_idx::Int
        )
    if p_idx == 1
        sv_apply_1q!(sv, q, _SIM_X_T...)
    elseif p_idx == 2
        sv_apply_1q!(sv, q, _SIM_Y_T...)
    elseif p_idx == 3
        sv_apply_1q!(sv, q, _SIM_Z_T...)
    end
end

function _apply_noise_1q!(
            sv::DynamicStatevector, q::SimQubit,
            noise::Union{NoiseModel,Nothing}, rng::AbstractRNG
        )
    noise === nothing && return
    q.id in sv.leaked && return
    if noise.p1q > 0.0 && rand(rng) < noise.p1q
        _apply_pauli_idx!(sv, q, rand(rng, 1:3))
    end
    if noise.p_dephase > 0.0 && rand(rng) < noise.p_dephase
        sv_apply_1q!(sv, q, _SIM_Z_T...)
    end
end

function _apply_noise_2q!(
            sv::DynamicStatevector, q1::SimQubit, q2::SimQubit,
            noise::Union{NoiseModel,Nothing}, rng::AbstractRNG
        )
    noise === nothing && return
    if noise.p_leak > 0.0
        if rand(rng) < noise.p_leak
            push!(sv.leaked, q1.id)
        end
        if rand(rng) < noise.p_leak
            push!(sv.leaked, q2.id)
        end
    end
    if noise.p2q > 0.0 && rand(rng) < noise.p2q
        # Uniform over 15 non-identity 2-qubit Paulis: k ∈ 1:15
        k = rand(rng, 1:15)
        p1 = k & 0x03
        p2 = k >> 2
        !(q1.id in sv.leaked) && _apply_pauli_idx!(sv, q1, p1)
        !(q2.id in sv.leaked) && _apply_pauli_idx!(sv, q2, p2)
    end
end

function _apply_noise_3q!(
            sv::DynamicStatevector,
            q1::SimQubit, q2::SimQubit, q3::SimQubit,
            noise::Union{NoiseModel,Nothing}, rng::AbstractRNG
        )
    noise === nothing && return
    if noise.p_leak > 0.0
        rand(rng) < noise.p_leak && push!(sv.leaked, q1.id)
        rand(rng) < noise.p_leak && push!(sv.leaked, q2.id)
        rand(rng) < noise.p_leak && push!(sv.leaked, q3.id)
    end
    if noise.p2q > 0.0 && rand(rng) < noise.p2q
        # Uniform over 63 non-identity 3-qubit Paulis: k ∈ 1:63
        k = rand(rng, 1:63)
        p1 = k & 0x03
        p2 = (k >> 2) & 0x03
        p3 = (k >> 4) & 0x03
        !(q1.id in sv.leaked) && _apply_pauli_idx!(sv, q1, p1)
        !(q2.id in sv.leaked) && _apply_pauli_idx!(sv, q2, p2)
        !(q3.id in sv.leaked) && _apply_pauli_idx!(sv, q3, p3)
    end
end

function _sv_remove_qubit!(
            sv::DynamicStatevector, q::SimQubit, outcome::Bool,
            inv_norm::Float64
        )
    pos = sv.qid_to_pos[q.id]
    mask = 1 << pos
    st = sv.state
    new_n = sv.n_qubits - 1
    new_state = Vector{ComplexF64}(undef, 1 << new_n)
    low_mask = mask - 1
    @inbounds for new_idx in 0:((1 << new_n) - 1)
        low = new_idx & low_mask
        high = (new_idx & ~low_mask) << 1
        old_idx = high | low | (outcome ? mask : 0)
        new_state[new_idx + 1] = st[old_idx + 1] * inv_norm
    end
    sv.state = new_state
    sv.n_qubits = new_n
    delete!(sv.qid_to_pos, q.id)
    deleteat!(sv.pos_to_qid, pos + 1)
    delete!(sv.leaked, q.id)
    for p in pos:(new_n - 1)
        sv.qid_to_pos[sv.pos_to_qid[p + 1]] = p
    end
end

function _sv_sample_and_project!(
            sv::DynamicStatevector, q::SimQubit, rng::AbstractRNG;
            remove::Bool     = false,
            reset_zero::Bool = false,
            noise::Union{NoiseModel,Nothing} = nothing
        )::Bool
    pos = sv.qid_to_pos[q.id]
    mask = 1 << pos
    st = sv.state
    n_amp = length(st)

    p1 = 0.0
    @inbounds for idx in 0:(n_amp - 1)
        if (idx & mask) != 0
            p1 += abs2(st[idx + 1])
        end
    end
    outcome = rand(rng) < p1
    prob = outcome ? p1 : (1.0 - p1)
    inv_norm = prob > 0.0 ? (1.0 / sqrt(prob)) : 1.0

    if remove
        _sv_remove_qubit!(sv, q, outcome, inv_norm)
    else
        @inbounds for idx in 0:(n_amp - 1)
            bit = (idx & mask) != 0
            if bit == outcome
                st[idx + 1] *= inv_norm
            else
                st[idx + 1] = _SIM_C0
            end
        end
        if reset_zero
            delete!(sv.leaked, q.id)
            if outcome
                sv_apply_1q!(sv, q, _SIM_X_T...)
            end
            if noise !== nothing && noise.p_reset > 0.0 &&
                    rand(rng) < noise.p_reset
                sv_apply_1q!(sv, q, _SIM_X_T...)
            end
        end
    end

    if noise !== nothing && noise.p_meas > 0.0 && rand(rng) < noise.p_meas
        return !outcome
    end
    return outcome
end

# ---------------------------------------------------------------------------
# HUGR Graph Interpreter (Dense Wire Table)
# ---------------------------------------------------------------------------

mutable struct SimContext
    sv::DynamicStatevector
    funcs::Dict{String,FuncDefn}
    rng::AbstractRNG
    results::Vector{Pair{String,Any}}
    params::Dict{String,Float64}
    noise::Union{NoiseModel,Nothing}
    env_size::Int
end

function SimContext(
            sv::DynamicStatevector, funcs::Dict{String,FuncDefn},
            rng::AbstractRNG, results::Vector{Pair{String,Any}};
            params::Dict{String,Float64}   = Dict{String,Float64}(),
            noise::Union{NoiseModel,Nothing} = nothing,
            env_size::Int                    = 0
        )
    return SimContext(sv, funcs, rng, results, params, noise, env_size)
end

_eval_const(c::ConstBool)     = c.value
_eval_const(c::ConstUnitSum)  = c.tag
_eval_const(c::ConstInt)      = c.value
_eval_const(c::ConstFloat)    = c.value
_eval_const(c::ConstRotation) = c.half_turns

function _alloc_env(ctx::SimContext, dfg::DFGRegion)::Vector{Any}
    n = ctx.env_size
    if n == 0
        n = _max_wire_id_dfg(dfg)
    end
    return Vector{Any}(undef, max(n, 1))
end

function _eval_node!(ctx::SimContext, node::DFGNode, env::Vector{Any})
    if node isa LoadConstNode
        env[node.output.id] = _eval_const(node.value)
    elseif node isa ExtOpNode
        ins = Any[env[w.id] for w in node.inputs]
        outs = _eval_ext_op!(ctx, node, ins)
        for (w, v) in zip(node.outputs, outs)
            env[w.id] = v
        end
    elseif node isa CallNode
        ins = Any[env[w.id] for w in node.inputs]
        callee = ctx.funcs[node.func_sym]
        outs = _eval_dfg!(ctx, callee.body, ins)
        for (w, v) in zip(node.outputs, outs)
            env[w.id] = v
        end
    elseif node isa CFGNode
        ins = Any[env[w.id] for w in node.inputs]
        outs = _eval_cfg!(ctx, node, ins)
        for (w, v) in zip(node.outputs, outs)
            env[w.id] = v
        end
    end
end

function _eval_dfg!(
            ctx::SimContext, dfg::DFGRegion, in_vals::Vector{Any}
        )::Vector{Any}
    env = _alloc_env(ctx, dfg)
    for (w, v) in zip(dfg.inputs, in_vals)
        env[w.id] = v
    end
    for node in dfg.nodes
        _eval_node!(ctx, node, env)
    end
    return Any[env[w.id] for w in dfg.outputs]
end

function _eval_cfg!(
            ctx::SimContext, cfg::CFGNode, in_vals::Vector{Any}
        )::Vector{Any}
    block_map = Dict{Int,BasicBlock}(b.ctrl_in => b for b in cfg.blocks)
    cur_ctrl = cfg.entry_ctrl
    cur_vals = in_vals

    while cur_ctrl != cfg.exit_ctrl
        b = block_map[cur_ctrl]
        dfg_outs = _eval_dfg!(ctx, b.dfg, cur_vals)
        branch_val = dfg_outs[1]
        branch_idx = if branch_val isa Bool
            branch_val ? 2 : 1
        else
            Int(branch_val) + 1
        end
        cur_ctrl = b.ctrl_outs[branch_idx]
        cur_vals = dfg_outs[2:end]
    end
    return cur_vals
end

function _eval_ext_op!(
            ctx::SimContext, node::ExtOpNode, ins::Vector{Any}
        )::Vector{Any}
    ext = node.extension
    op = node.name
    sv = ctx.sv
    noise = ctx.noise

    if ext == "tket.quantum"
        if op == "QAlloc"
            return Any[sv_alloc!(sv)]
        elseif op == "QFree"
            _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng; remove = true, noise = noise
            )
            return Any[]
        elseif op == "Reset"
            _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true, noise = noise
            )
            return Any[ins[1]]
        elseif op == "H"
            sv_apply_1q!(sv, ins[1], _SIM_H_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "X"
            sv_apply_1q!(sv, ins[1], _SIM_X_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Y"
            sv_apply_1q!(sv, ins[1], _SIM_Y_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Z"
            sv_apply_1q!(sv, ins[1], _SIM_Z_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "S"
            sv_apply_1q!(sv, ins[1], _SIM_S_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Sdg"
            sv_apply_1q!(sv, ins[1], _SIM_SDG_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "T"
            sv_apply_1q!(sv, ins[1], _SIM_T_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Tdg"
            sv_apply_1q!(sv, ins[1], _SIM_TDG_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "V"
            sv_apply_1q!(sv, ins[1], _SIM_V_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Vdg"
            sv_apply_1q!(sv, ins[1], _SIM_VDG_T...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Rx"
            sv_apply_1q!(sv, ins[1], _rx_tuple(Float64(ins[2]) * π)...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Ry"
            sv_apply_1q!(sv, ins[1], _ry_tuple(Float64(ins[2]) * π)...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Rz"
            sv_apply_1q!(sv, ins[1], _rz_tuple(Float64(ins[2]) * π)...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "CX"
            sv_apply_ctrl_1q!(sv, ins[1], ins[2], _SIM_X_T...)
            _apply_noise_2q!(sv, ins[1], ins[2], noise, ctx.rng)
            return Any[ins[1], ins[2]]
        elseif op == "CY"
            sv_apply_ctrl_1q!(sv, ins[1], ins[2], _SIM_Y_T...)
            _apply_noise_2q!(sv, ins[1], ins[2], noise, ctx.rng)
            return Any[ins[1], ins[2]]
        elseif op == "CZ"
            sv_apply_ctrl_1q!(sv, ins[1], ins[2], _SIM_Z_T...)
            _apply_noise_2q!(sv, ins[1], ins[2], noise, ctx.rng)
            return Any[ins[1], ins[2]]
        elseif op == "CRz"
            sv_apply_ctrl_1q!(
                sv, ins[1], ins[2], _rz_tuple(Float64(ins[3]) * π)...
            )
            _apply_noise_2q!(sv, ins[1], ins[2], noise, ctx.rng)
            return Any[ins[1], ins[2]]
        elseif op == "Toffoli"
            sv_apply_toffoli!(sv, ins[1], ins[2], ins[3])
            _apply_noise_3q!(sv, ins[1], ins[2], ins[3], noise, ctx.rng)
            return Any[ins[1], ins[2], ins[3]]
        elseif op == "MeasureFree"
            bit = _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng; remove = true, noise = noise
            )
            return Any[SimMeasurement(bit)]
        elseif op == "Measure"
            bit = _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng; remove = false, noise = noise
            )
            return Any[ins[1], bit]
        elseif op == "symbolic_angle"
            pname = (node.args[1]::StringArg).s
            if !haskey(ctx.params, pname)
                error(
                    "Simulator: missing value for symbolic_angle " *
                    "$(repr(pname)); pass `params = Dict($(repr(pname)) => val)`"
                )
            end
            # Store symbolic angles in radians inside params; convert to
            # half-turns for tket.rotation.
            return Any[ctx.params[pname] / Float64(π)]
        end

    elseif ext == "tket.measurement"
        if op == "Read"
            return Any[(ins[1]::SimMeasurement).bit]
        end

    elseif ext == "tket.rotation"
        if op == "from_halfturns_unchecked" || op == "from_halfturns"
            return Any[Float64(ins[1])]
        elseif op == "to_halfturns"
            return Any[Float64(ins[1])]
        elseif op == "radd"
            return Any[Float64(ins[1]) + Float64(ins[2])]
        end

    elseif ext == "tket.global_phase"
        if op == "global_phase"
            ph = exp(im * Float64(ins[1]) * π)
            sv.state .*= ph
            return Any[]
        end

    elseif ext == "tket.futures"
        if op == "Read"
            return Any[(ins[1]::SimFuture).val]
        elseif op == "Dup"
            f = ins[1]::SimFuture
            return Any[f, SimFuture(f.val)]
        elseif op == "Free"
            return Any[]
        end

    elseif ext == "tket.qsystem.helios"
        if op == "PhasedX"
            θ, ϕ = Float64(ins[2]), Float64(ins[3])
            sv_apply_1q!(sv, ins[1], _phased_x_tuple(θ, ϕ)...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "ZZPhase"
            sv_apply_zz_phase!(sv, ins[1], ins[2], Float64(ins[3]))
            _apply_noise_2q!(sv, ins[1], ins[2], noise, ctx.rng)
            return Any[ins[1], ins[2]]
        elseif op == "Rz"
            sv_apply_1q!(sv, ins[1], _rz_tuple(Float64(ins[2]))...)
            _apply_noise_1q!(sv, ins[1], noise, ctx.rng)
            return Any[ins[1]]
        elseif op == "Reset"
            _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true, noise = noise
            )
            return Any[ins[1]]
        elseif op == "QFree"
            _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng; remove = true, noise = noise
            )
            return Any[]
        elseif op == "LazyMeasure"
            bit = _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng; remove = true, noise = noise
            )
            return Any[SimFuture(bit)]
        elseif op == "LazyMeasureLeaked"
            q = ins[1]::SimQubit
            is_leaked = q.id in sv.leaked
            if is_leaked
                _sv_sample_and_project!(
                    sv, q, ctx.rng; remove = true, noise = nothing
                )
                return Any[SimFuture(Int64(2))]
            end
            bit = _sv_sample_and_project!(
                sv, q, ctx.rng; remove = true, noise = noise
            )
            return Any[SimFuture(Int64(bit ? 1 : 0))]
        elseif op == "LazyMeasureReset"
            bit = _sv_sample_and_project!(
                sv, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true, noise = noise
            )
            return Any[ins[1], SimFuture(bit)]
        elseif op == "FutureToMeasurement"
            return Any[SimMeasurement((ins[1]::SimFuture).val::Bool)]
        elseif op == "RuntimeBarrier"
            return Any[ins[1]]
        end

    elseif ext == "tket.result"
        tag = (node.args[1]::StringArg).s
        if op == "result_bool"
            push!(ctx.results, tag => Bool(ins[1]))
            return Any[]
        elseif op == "result_int" || op == "result_uint"
            push!(ctx.results, tag => Int64(ins[1]))
            return Any[]
        elseif op == "result_f64"
            push!(ctx.results, tag => Float64(ins[1]))
            return Any[]
        elseif op == "result_array_bool"
            push!(ctx.results, tag => Bool[Bool(x) for x in ins[1]])
            return Any[]
        elseif op == "result_array_int" || op == "result_array_uint"
            push!(ctx.results, tag => Int64[Int64(x) for x in ins[1]])
            return Any[]
        elseif op == "result_array_f64"
            push!(ctx.results, tag => Float64[Float64(x) for x in ins[1]])
            return Any[]
        end

    elseif ext == "collections.array"
        if op == "new_array"
            return Any[copy(ins)]
        end

    elseif ext == "arithmetic.int"
        a = Int64(ins[1])
        b = length(ins) >= 2 ? Int64(ins[2]) : Int64(0)
        if op == "iadd"
            return Any[a + b]
        elseif op == "isub"
            return Any[a - b]
        elseif op == "imul"
            return Any[a * b]
        elseif op == "idiv_s"
            return Any[div(a, b)]
        elseif op == "imod_s"
            return Any[rem(a, b)]
        elseif op == "iand"
            return Any[a & b]
        elseif op == "ior"
            return Any[a | b]
        elseif op == "ixor"
            return Any[xor(a, b)]
        elseif op == "ineg"
            return Any[-a]
        elseif op == "iabs"
            return Any[abs(a)]
        elseif op == "ieq"
            return Any[a == b]
        elseif op == "ine"
            return Any[a != b]
        elseif op == "ilt_s"
            return Any[a < b]
        elseif op == "ile_s"
            return Any[a <= b]
        elseif op == "igt_s"
            return Any[a > b]
        elseif op == "ige_s"
            return Any[a >= b]
        elseif op == "iwiden_u"
            return Any[Int64(ins[1])]
        end

    elseif ext == "arithmetic.float"
        a = Float64(ins[1])
        b = length(ins) >= 2 ? Float64(ins[2]) : 0.0
        if op == "fadd"
            return Any[a + b]
        elseif op == "fsub"
            return Any[a - b]
        elseif op == "fmul"
            return Any[a * b]
        elseif op == "fdiv"
            return Any[a / b]
        elseif op == "fneg"
            return Any[-a]
        elseif op == "fabs"
            return Any[abs(a)]
        elseif op == "ffloor"
            return Any[floor(a)]
        elseif op == "fceil"
            return Any[ceil(a)]
        elseif op == "feq"
            return Any[a == b]
        elseif op == "fne"
            return Any[a != b]
        elseif op == "flt"
            return Any[a < b]
        elseif op == "fle"
            return Any[a <= b]
        elseif op == "fgt"
            return Any[a > b]
        elseif op == "fge"
            return Any[a >= b]
        end

    elseif ext == "arithmetic.conversions"
        if op == "convert_s"
            return Any[Float64(Int64(ins[1]))]
        elseif op == "ifrombool"
            return Any[Int64(Bool(ins[1]) ? 1 : 0)]
        end

    elseif ext == "logic"
        if op == "Not"
            return Any[!Bool(ins[1])]
        elseif op == "And"
            return Any[Bool(ins[1]) && Bool(ins[2])]
        elseif op == "Or"
            return Any[Bool(ins[1]) || Bool(ins[2])]
        elseif op == "Xor"
            return Any[xor(Bool(ins[1]), Bool(ins[2]))]
        elseif op == "Eq"
            return Any[Bool(ins[1]) == Bool(ins[2])]
        end
    end

    error("Simulator: unsupported HUGR operation `$(ext).$(op)`")
end

# ---------------------------------------------------------------------------
# Deterministic Prefix Caching & Terminal Measurement CDF Sampling
# ---------------------------------------------------------------------------

function _is_stochastic_op(
            nd::DFGNode,
            funcs::Dict{String,FuncDefn} = Dict{String,FuncDefn}(),
            visiting::Set{String}        = Set{String}()
        )::Bool
    if nd isa CFGNode
        return true
    elseif nd isa CallNode
        if !haskey(funcs, nd.func_sym) || nd.func_sym in visiting
            return true
        end
        push!(visiting, nd.func_sym)
        stoch = any(
            sub -> _is_stochastic_op(sub, funcs, visiting),
            funcs[nd.func_sym].body.nodes
        )
        delete!(visiting, nd.func_sym)
        return stoch
    elseif nd isa ExtOpNode
        ext, op = nd.extension, nd.name
        if ext == "tket.quantum" &&
                op in ("MeasureFree", "Measure", "Reset", "QFree")
            return true
        elseif ext == "tket.qsystem.helios" &&
                op in (
                    "LazyMeasure", "LazyMeasureReset", "LazyMeasureLeaked",
                    "Reset", "QFree"
                )
            return true
        elseif ext == "tket.result"
            return true
        end
    end
    return false
end

function _is_terminal_measurement_suffix(
            nodes::Vector{DFGNode}, start_idx::Int
        )::Bool
    for i in start_idx:length(nodes)
        nd = nodes[i]
        if nd isa CFGNode || nd isa CallNode
            return false
        elseif nd isa ExtOpNode
            ext, op = nd.extension, nd.name
            if ext == "tket.quantum"
                op in ("MeasureFree", "QFree") || return false
            elseif ext == "tket.qsystem.helios"
                op in ("LazyMeasure", "FutureToMeasurement", "QFree") ||
                    return false
            elseif ext == "tket.measurement" || ext == "tket.futures" ||
                    ext == "tket.result" || ext == "collections.array" ||
                    ext == "logic" || ext == "arithmetic.int" ||
                    ext == "arithmetic.float" || ext == "arithmetic.conversions"
                continue
            else
                return false
            end
        end
    end
    return true
end

function _sample_terminal_cdf_shots(
            prefix_sv::DynamicStatevector, prefix_env::Vector{Any},
            ep::FuncDefn, start_idx::Int,
            shots::Int, rng::AbstractRNG,
            params::Dict{String,Float64} = Dict{String,Float64}()
        )::Vector{Vector{Pair{String,Any}}}
    # Build CDF over computational basis states of prefix_sv once
    amps = prefix_sv.state
    n_amp = length(amps)
    cdf = Vector{Float64}(undef, n_amp)
    acc = 0.0
    @inbounds for i in 1:n_amp
        acc += abs2(amps[i])
        cdf[i] = acc
    end
    cdf[end] = 1.0

    # Pre-record which wire ID maps to which bit position for each MeasureFree
    qid_to_pos = prefix_sv.qid_to_pos
    nodes = ep.body.nodes
    n_nodes = length(nodes)
    env = copy(prefix_env)
    all_shots = Vector{Vector{Pair{String,Any}}}(undef, shots)
    res_buf = Pair{String,Any}[]

    for s in 1:shots
        u = rand(rng)
        basis_idx = searchsortedfirst(cdf, u) - 1 # 0-based
        empty!(res_buf)
        for i in start_idx:n_nodes
            nd = nodes[i]
            if nd isa LoadConstNode
                env[nd.output.id] = _eval_const(nd.value)
            elseif nd isa ExtOpNode
                ext, op = nd.extension, nd.name
                if ext == "tket.quantum" && op == "MeasureFree"
                    q = env[nd.inputs[1].id]::SimQubit
                    bit = (basis_idx & (1 << qid_to_pos[q.id])) != 0
                    env[nd.outputs[1].id] = SimMeasurement(bit)
                elseif ext == "tket.qsystem.helios" && op == "LazyMeasure"
                    q = env[nd.inputs[1].id]::SimQubit
                    bit = (basis_idx & (1 << qid_to_pos[q.id])) != 0
                    env[nd.outputs[1].id] = SimFuture(bit)
                elseif ext == "tket.qsystem.helios" &&
                        op == "FutureToMeasurement"
                    f = env[nd.inputs[1].id]::SimFuture
                    env[nd.outputs[1].id] = SimMeasurement(f.val::Bool)
                elseif ext == "tket.measurement" && op == "Read"
                    env[nd.outputs[1].id] =
                        (env[nd.inputs[1].id]::SimMeasurement).bit
                elseif ext == "tket.futures" && op == "Read"
                    env[nd.outputs[1].id] = (env[nd.inputs[1].id]::SimFuture).val
                elseif ext == "tket.futures" && op == "Dup"
                    f = env[nd.inputs[1].id]::SimFuture
                    env[nd.outputs[1].id] = f
                    env[nd.outputs[2].id] = SimFuture(f.val)
                elseif ext == "tket.futures" && op == "Free"
                    continue
                elseif ext == "collections.array" && op == "new_array"
                    env[nd.outputs[1].id] = Any[env[w.id] for w in nd.inputs]
                elseif (ext == "tket.quantum" ||
                        ext == "tket.qsystem.helios") && op == "QFree"
                    continue
                elseif ext == "tket.result"
                    tag = (nd.args[1]::StringArg).s
                    val = env[nd.inputs[1].id]
                    if op == "result_bool"
                        push!(res_buf, tag => Bool(val))
                    elseif op == "result_int" || op == "result_uint"
                        push!(res_buf, tag => Int64(val))
                    elseif op == "result_f64"
                        push!(res_buf, tag => Float64(val))
                    elseif op == "result_array_bool"
                        push!(res_buf, tag => Bool[Bool(x) for x in val])
                    elseif op == "result_array_int" ||
                            op == "result_array_uint"
                        push!(res_buf, tag => Int64[Int64(x) for x in val])
                    elseif op == "result_array_f64"
                        push!(res_buf, tag => Float64[Float64(x) for x in val])
                    end
                else
                    dummy_ctx = SimContext(
                        prefix_sv, Dict{String,FuncDefn}(), rng, res_buf;
                        params = params
                    )
                    ins = Any[env[w.id] for w in nd.inputs]
                    outs = _eval_ext_op!(dummy_ctx, nd, ins)
                    for (w, v) in zip(nd.outputs, outs)
                        env[w.id] = v
                    end
                end
            end
        end
        all_shots[s] = copy(res_buf)
    end
    return all_shots
end

# ---------------------------------------------------------------------------
# Public Simulation API & Result Helpers
# ---------------------------------------------------------------------------

"""
    SimulationResult

Results collected from executing a compiled `HUGRPackage` over `shots`
trajectories in the pure-Julia HUGR statevector simulator (mirrors Quantinuum
Nexus / Selene `QsysResult`).
"""
struct SimulationResult
    shots::Vector{Vector{Pair{String,Any}}}
end

Base.length(r::SimulationResult)         = length(r.shots)
Base.getindex(r::SimulationResult, i::Int) = r.shots[i]
Base.iterate(r::SimulationResult, s...)  = iterate(r.shots, s...)

function Base.show(io::IO, r::SimulationResult)
    tags = String[]
    seen = Set{String}()
    for shot in r.shots
        for p in shot
            if !(p.first in seen)
                push!(seen, p.first)
                push!(tags, p.first)
            end
        end
    end
    print(io, "SimulationResult(shots=$(length(r.shots)), tags=$tags)")
end

function _normalize_params(params)::Dict{String,Float64}
    out = Dict{String,Float64}()
    for (k, v) in params
        out[String(k)] = Float64(v)
    end
    return out
end

"""
    simulate(pkg::HUGRPackage; shots = 1000, rng = ..., params = Dict(), noise = nothing) -> SimulationResult
    simulate(f::GuppyFunction, args...; shots = 1000, rng = ..., params = Dict(), noise = nothing)

Execute a compiled `HUGRPackage` (or compile and run a `@guppy` function) on the
built-in pure-Julia dynamic statevector simulator. Supports deterministic prefix
caching with direct CDF sampling, symbolic rotation angle bindings via `params`,
and optional stochastic noise models via [`NoiseModel`](@ref) /
[`HeliosNoiseModel`](@ref).
"""
function simulate(
            pkg::HUGRPackage;
            shots::Int                       = 1000,
            rng::AbstractRNG                 = Random.default_rng(),
            params::AbstractDict             = Dict{String,Float64}(),
            noise::Union{NoiseModel,Nothing} = nothing
        )
    shots >= 0 || throw(ArgumentError("shots must be >= 0, got $shots"))
    validate(pkg)
    funcs = Dict{String,FuncDefn}(f.sym => f for f in pkg.mod.functions)
    ep_idx = findfirst(f -> f.entrypoint, pkg.mod.functions)
    ep_idx === nothing && error("HUGRPackage has no entrypoint function")
    ep = pkg.mod.functions[ep_idx]
    env_sz = max(max_wire_id(pkg), 1)
    pmap = _normalize_params(params)

    if shots == 0
        return SimulationResult(Vector{Pair{String,Any}}[])
    end

    # Deterministic prefix caching (exact noiseless multi-shot acceleration)
    if noise === nothing && shots > 1
        nodes = ep.body.nodes
        split_idx = findfirst(nd -> _is_stochastic_op(nd, funcs), nodes)
        if split_idx === nothing
            # Purely deterministic circuit (no measurements/results/CFGs)
            ctx = SimContext(
                DynamicStatevector(), funcs, rng, Pair{String,Any}[];
                params = pmap, noise = nothing, env_size = env_sz
            )
            _eval_dfg!(ctx, ep.body, Any[])
            return SimulationResult([copy(ctx.results) for _ in 1:shots])
        elseif split_idx > 1
            prefix_sv = DynamicStatevector()
            prefix_ctx = SimContext(
                prefix_sv, funcs, rng, Pair{String,Any}[];
                params = pmap, noise = nothing, env_size = env_sz
            )
            prefix_env = Vector{Any}(undef, env_sz)
            for i in 1:(split_idx - 1)
                _eval_node!(prefix_ctx, nodes[i], prefix_env)
            end
            if _is_terminal_measurement_suffix(nodes, split_idx)
                return SimulationResult(_sample_terminal_cdf_shots(
                    prefix_sv, prefix_env, ep, split_idx, shots, rng, pmap
                ))
            else
                all_shots = Vector{Vector{Pair{String,Any}}}(undef, shots)
                for s in 1:shots
                    sv_copy = copy(prefix_sv)
                    env_copy = copy(prefix_env)
                    ctx = SimContext(
                        sv_copy, funcs, rng, Pair{String,Any}[];
                        params = pmap, noise = nothing, env_size = env_sz
                    )
                    for i in split_idx:length(nodes)
                        _eval_node!(ctx, nodes[i], env_copy)
                    end
                    all_shots[s] = ctx.results
                end
                return SimulationResult(all_shots)
            end
        end
    end

    all_shots = Vector{Vector{Pair{String,Any}}}(undef, shots)
    for s in 1:shots
        ctx = SimContext(
            DynamicStatevector(), funcs, rng, Pair{String,Any}[];
            params = pmap, noise = noise, env_size = env_sz
        )
        _eval_dfg!(ctx, ep.body, Any[])
        all_shots[s] = ctx.results
    end
    return SimulationResult(all_shots)
end

function simulate(
            gf::GuppyFunction, args...;
            shots::Int                       = 1000,
            rng::AbstractRNG                 = Random.default_rng(),
            params::AbstractDict             = Dict{String,Float64}(),
            noise::Union{NoiseModel,Nothing} = nothing
        )
    return simulate(
        compile(gf, args...);
        shots = shots, rng = rng, params = params, noise = noise
    )
end

"""
    counts(res::SimulationResult, tag::AbstractString) -> Dict{Any,Int}
    counts(res::SimulationResult) -> Dict{Vector{Pair{String,Any}},Int}

Tabulate outcome frequencies for a specific result `tag` (or full shot tuples).
"""
function counts(res::SimulationResult, tag::AbstractString)
    hist = Dict{Any,Int}()
    for shot in res.shots
        for (k, v) in shot
            if k == tag
                hist[v] = get(hist, v, 0) + 1
            end
        end
    end
    return hist
end

function counts(res::SimulationResult)
    hist = Dict{Vector{Pair{String,Any}},Int}()
    for shot in res.shots
        hist[shot] = get(hist, shot, 0) + 1
    end
    return hist
end

"""
    bitstring_counts(res::SimulationResult, tags) -> Dict{String,Int}
    bitstring_counts(res::SimulationResult, tag::AbstractString)

Format boolean result tags (or an array-of-bool tag) as `"010..."` bitstring
histograms.
"""
function bitstring_counts(
            res::SimulationResult, tags::AbstractVector{<:AbstractString}
        )
    hist = Dict{String,Int}()
    nt = length(tags)
    chars = Vector{Char}(undef, nt)
    for shot in res.shots
        for ti in 1:nt
            t = tags[ti]
            found = false
            for (k, v) in shot
                if k == t
                    chars[ti] = Bool(v) ? '1' : '0'
                    found = true
                    break
                end
            end
            found || error("Tag $(repr(t)) not found in shot results")
        end
        bs = String(chars)
        hist[bs] = get(hist, bs, 0) + 1
    end
    return hist
end

function bitstring_counts(res::SimulationResult, tag::AbstractString)
    hist = Dict{String,Int}()
    for shot in res.shots
        for (k, v) in shot
            if k == tag
                bs = if v isa AbstractVector
                    join(Bool(b) ? '1' : '0' for b in v)
                else
                    Bool(v) ? "1" : "0"
                end
                hist[bs] = get(hist, bs, 0) + 1
            end
        end
    end
    return hist
end

"""
    z_expectation(res::SimulationResult, tag::AbstractString) -> Float64

Estimate the Pauli-Z (or multi-qubit Z⊗⋯⊗Z parity) expectation value in `[-1, +1]`
from a `Bool` or `Vector{Bool}` result tag (`false` → `+1`, `true` → `-1`).
"""
function z_expectation(res::SimulationResult, tag::AbstractString)
    total = 0.0
    n = 0
    for shot in res.shots
        for (k, v) in shot
            if k == tag
                parity = if v isa AbstractVector
                    isodd(count(Bool, v)) ? -1.0 : 1.0
                else
                    Bool(v) ? -1.0 : 1.0
                end
                total += parity
                n += 1
            end
        end
    end
    n == 0 && error("No results found for tag $(repr(tag))")
    return total / n
end

"""
    mean_result(res::SimulationResult, tag::AbstractString) -> Float64

Compute the sample mean of numeric (`Bool`, `Int64`, `Float64`) outcomes
recorded under `tag`.
"""
function mean_result(res::SimulationResult, tag::AbstractString)
    total = 0.0
    n = 0
    for shot in res.shots
        for (k, v) in shot
            if k == tag
                total += Float64(v)
                n += 1
            end
        end
    end
    n == 0 && error("No results found for tag $(repr(tag))")
    return total / n
end
