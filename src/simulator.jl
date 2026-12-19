# Pure-Julia Dynamic Statevector Simulator for Compiled HUGRPackages
# Executes the compiled HUGR IR directly (DFG, CFG, Call, dynamic QAlloc/QFree,
# and mid-circuit measurement).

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
end

function DynamicStatevector()
    return DynamicStatevector(
        0, ComplexF64[1.0 + 0.0im], 1, Dict{Int,Int}(), Int[]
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

function sv_apply_1q!(sv::DynamicStatevector, q::SimQubit, U::Matrix{ComplexF64})
    pos = sv.qid_to_pos[q.id]
    step = 1 << pos
    stride = step << 1
    n_amp = length(sv.state)
    u00, u01 = U[1, 1], U[1, 2]
    u10, u11 = U[2, 1], U[2, 2]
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

function sv_apply_ctrl_1q!(
            sv::DynamicStatevector, c::SimQubit, t::SimQubit,
            U::Matrix{ComplexF64}
        )
    pc    = sv.qid_to_pos[c.id]
    pt    = sv.qid_to_pos[t.id]
    cmask = 1 << pc
    tmask = 1 << pt
    n_amp = length(sv.state)
    u00, u01 = U[1, 1], U[1, 2]
    u10, u11 = U[2, 1], U[2, 2]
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

function sv_apply_toffoli!(
            sv::DynamicStatevector, c1::SimQubit, c2::SimQubit, t::SimQubit
        )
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

function _sv_sample_and_project!(
            sv::DynamicStatevector, q::SimQubit, rng::AbstractRNG;
            remove::Bool     = false,
            reset_zero::Bool = false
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
        # Collapse onto outcome and shrink statevector by removing bit `pos`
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
        for p in pos:(new_n - 1)
            sv.qid_to_pos[sv.pos_to_qid[p + 1]] = p
        end
    else
        @inbounds for idx in 0:(n_amp - 1)
            bit = (idx & mask) != 0
            if bit == outcome
                st[idx + 1] *= inv_norm
            else
                st[idx + 1] = 0.0 + 0.0im
            end
        end
        if reset_zero && outcome
            sv_apply_1q!(sv, q, _SIM_X)
        end
    end
    return outcome
end

# Constant gate matrices
const _SIM_H   = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
const _SIM_X   = ComplexF64[0 1; 1 0]
const _SIM_Y   = ComplexF64[0 -im; im 0]
const _SIM_Z   = ComplexF64[1 0; 0 -1]
const _SIM_S   = ComplexF64[1 0; 0 im]
const _SIM_SDG = ComplexF64[1 0; 0 -im]
const _SIM_T   = ComplexF64[1 0; 0 exp(im * π / 4)]
const _SIM_TDG = ComplexF64[1 0; 0 exp(-im * π / 4)]
const _SIM_V   = (1 / sqrt(2)) * ComplexF64[1 -im; -im 1]
const _SIM_VDG = (1 / sqrt(2)) * ComplexF64[1 im; im 1]

# ---------------------------------------------------------------------------
# HUGR Graph Interpreter
# ---------------------------------------------------------------------------

mutable struct SimContext
    sv::DynamicStatevector
    funcs::Dict{String,FuncDefn}
    rng::AbstractRNG
    results::Vector{Pair{String,Any}}
end

_eval_const(c::ConstBool)     = c.value
_eval_const(c::ConstUnitSum)  = c.tag
_eval_const(c::ConstInt)      = c.value
_eval_const(c::ConstFloat)    = c.value
_eval_const(c::ConstRotation) = c.half_turns

function _eval_dfg!(
            ctx::SimContext, dfg::DFGRegion, in_vals::Vector{Any}
        )::Vector{Any}
    env = Dict{Int,Any}()
    for (w, v) in zip(dfg.inputs, in_vals)
        env[w.id] = v
    end

    for node in dfg.nodes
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
        # HUGR Bool: false -> tag 0 (index 1), true -> tag 1 (index 2)
        # UnitSum: tag 0 (index 1)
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

    if ext == "tket.quantum"
        if op == "QAlloc"
            return Any[sv_alloc!(ctx.sv)]
        elseif op == "QFree"
            _sv_sample_and_project!(
                ctx.sv, ins[1]::SimQubit, ctx.rng; remove = true
            )
            return Any[]
        elseif op == "Reset"
            _sv_sample_and_project!(
                ctx.sv, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true
            )
            return Any[ins[1]]
        elseif op == "H"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_H)
            return Any[ins[1]]
        elseif op == "X"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_X)
            return Any[ins[1]]
        elseif op == "Y"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_Y)
            return Any[ins[1]]
        elseif op == "Z"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_Z)
            return Any[ins[1]]
        elseif op == "S"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_S)
            return Any[ins[1]]
        elseif op == "Sdg"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_SDG)
            return Any[ins[1]]
        elseif op == "T"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_T)
            return Any[ins[1]]
        elseif op == "Tdg"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_TDG)
            return Any[ins[1]]
        elseif op == "V"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_V)
            return Any[ins[1]]
        elseif op == "Vdg"
            sv_apply_1q!(ctx.sv, ins[1], _SIM_VDG)
            return Any[ins[1]]
        elseif op == "Rx"
            sv_apply_1q!(ctx.sv, ins[1], _rx_mat(Float64(ins[2]) * π))
            return Any[ins[1]]
        elseif op == "Ry"
            sv_apply_1q!(ctx.sv, ins[1], _ry_mat(Float64(ins[2]) * π))
            return Any[ins[1]]
        elseif op == "Rz"
            sv_apply_1q!(ctx.sv, ins[1], _rz_mat(Float64(ins[2]) * π))
            return Any[ins[1]]
        elseif op == "CX"
            sv_apply_ctrl_1q!(ctx.sv, ins[1], ins[2], _SIM_X)
            return Any[ins[1], ins[2]]
        elseif op == "CY"
            sv_apply_ctrl_1q!(ctx.sv, ins[1], ins[2], _SIM_Y)
            return Any[ins[1], ins[2]]
        elseif op == "CZ"
            sv_apply_ctrl_1q!(ctx.sv, ins[1], ins[2], _SIM_Z)
            return Any[ins[1], ins[2]]
        elseif op == "CRz"
            sv_apply_ctrl_1q!(
                ctx.sv, ins[1], ins[2], _rz_mat(Float64(ins[3]) * π)
            )
            return Any[ins[1], ins[2]]
        elseif op == "Toffoli"
            sv_apply_toffoli!(ctx.sv, ins[1], ins[2], ins[3])
            return Any[ins[1], ins[2], ins[3]]
        elseif op == "MeasureFree"
            bit = _sv_sample_and_project!(
                ctx.sv, ins[1]::SimQubit, ctx.rng; remove = true
            )
            return Any[SimMeasurement(bit)]
        elseif op == "Measure"
            bit = _sv_sample_and_project!(
                ctx.sv, ins[1]::SimQubit, ctx.rng; remove = false
            )
            return Any[ins[1], bit]
        end

    elseif ext == "tket.measurement"
        if op == "Read"
            return Any[(ins[1]::SimMeasurement).bit]
        end

    elseif ext == "tket.rotation"
        if op == "from_halfturns_unchecked"
            return Any[Float64(ins[1])]
        elseif op == "to_halfturns"
            return Any[Float64(ins[1])]
        elseif op == "radd"
            return Any[Float64(ins[1]) + Float64(ins[2])]
        end

    elseif ext == "tket.qsystem.helios"
        if op == "PhasedX"
            θ, ϕ = Float64(ins[2]), Float64(ins[3])
            U = _rz_mat(ϕ) * _rx_mat(θ) * _rz_mat(-ϕ)
            sv_apply_1q!(ctx.sv, ins[1], U)
            return Any[ins[1]]
        elseif op == "ZZPhase"
            sv_apply_zz_phase!(ctx.sv, ins[1], ins[2], Float64(ins[3]))
            return Any[ins[1], ins[2]]
        elseif op == "Rz"
            sv_apply_1q!(ctx.sv, ins[1], _rz_mat(Float64(ins[2])))
            return Any[ins[1]]
        elseif op == "LazyMeasureReset"
            bit = _sv_sample_and_project!(
                ctx.sv, ins[1]::SimQubit, ctx.rng;
                remove = false, reset_zero = true
            )
            return Any[ins[1], SimFuture(bit)]
        elseif op == "FutureToMeasurement"
            return Any[SimMeasurement((ins[1]::SimFuture).val::Bool)]
        end

    elseif ext == "tket.result"
        tag = (node.args[1]::StringArg).s
        if op == "result_bool"
            push!(ctx.results, tag => Bool(ins[1]))
            return Any[]
        elseif op == "result_int"
            push!(ctx.results, tag => Int64(ins[1]))
            return Any[]
        elseif op == "result_f64"
            push!(ctx.results, tag => Float64(ins[1]))
            return Any[]
        elseif op == "result_array_bool"
            push!(ctx.results, tag => Bool[Bool(x) for x in ins[1]])
            return Any[]
        elseif op == "result_array_int"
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
    tags = isempty(r.shots) ? String[] : unique([p.first for p in r.shots[1]])
    print(io, "SimulationResult(shots=$(length(r.shots)), tags=$tags)")
end

"""
    simulate(pkg::HUGRPackage; shots = 1000, rng = ...) -> SimulationResult
    simulate(f::GuppyFunction, args...; shots = 1000, rng = ...)

Execute a compiled `HUGRPackage` (or compile and run a `@guppy` function) on the
built-in pure-Julia dynamic statevector simulator.
"""
function simulate(
            pkg::HUGRPackage;
            shots::Int        = 1000,
            rng::AbstractRNG  = Random.default_rng()
        )
    validate(pkg)
    funcs = Dict{String,FuncDefn}(f.sym => f for f in pkg.mod.functions)
    ep_idx = findfirst(f -> f.entrypoint, pkg.mod.functions)
    ep_idx === nothing && error("HUGRPackage has no entrypoint function")
    ep = pkg.mod.functions[ep_idx]

    all_shots = Vector{Vector{Pair{String,Any}}}(undef, shots)
    for s in 1:shots
        ctx = SimContext(DynamicStatevector(), funcs, rng, Pair{String,Any}[])
        _eval_dfg!(ctx, ep.body, Any[])
        all_shots[s] = ctx.results
    end
    return SimulationResult(all_shots)
end

function simulate(
            gf::GuppyFunction, args...;
            shots::Int       = 1000,
            rng::AbstractRNG = Random.default_rng()
        )
    return simulate(compile(gf, args...); shots = shots, rng = rng)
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
    for shot in res.shots
        d = Dict{String,Any}(shot)
        bs = join(Bool(d[t]) ? '1' : '0' for t in tags)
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
