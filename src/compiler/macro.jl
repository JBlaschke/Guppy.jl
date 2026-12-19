# `@guppy` Macro & Programmatic `CircuitBuilder` API

function _parse_guppy_param(arg)
    if arg isa Symbol
        return GuppyParam(arg, nothing, nothing, false)
    elseif arg isa Expr && arg.head == :(::)
        return GuppyParam(arg.args[1]::Symbol, arg.args[2], nothing, false)
    elseif arg isa Expr && arg.head == :kw
        p = _parse_guppy_param(arg.args[1])
        return GuppyParam(p.name, p.type_expr, arg.args[2], true)
    else
        error("@guppy: unsupported parameter syntax: $arg")
    end
end

"""
    @guppy function name(args...) ... end
    @guppy name(args...) = expr

Define a Guppy quantum program or subroutine in native Julia syntax.
Compile it to a Quantinuum HUGR package via `compile(name, host_args...)`.

Supports:
- Linear qubit ownership (`qubit()`, `qubits(n)`, `measure`, `discard`, `reset`, `project_z`, `measure_and_reset`)
- Standard `tket.quantum` gates (`h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `v`, `vdg`, `cx`, `cy`, `cz`, `rx`, `ry`, `rz`, `crz`, `toffoli`, `swap`, `rxx`, `ryy`, `rzz`, `u3`)
- Quantinuum Helios native gates (`phased_x`, `zz_phase`, `zz_max`, `helios_rz`)
- Sturm.jl-inspired natural quantum syntax (`QBool`, `target ⊻= control`, `false ⊻ q`, `not!`, `phase!`, `dual!`, `dual(q)`, `Bool(q)`, `Bool(dual(q))`, `cond && op`)
- Mathematical VQE/MPS primitives (`pauli_exp`, `unitary1q!`, `unitary2q!`)
- Real quantum-classical control flow (`if`/`elseif`/`else`, `while`, `for`, `&&`, `||`) lowered to HUGR `CFG`
- Subroutines and recursion (`@guppy` calling `@guppy`)
- Results (`result("tag", val)` for `Bool`, `Int64`, `Float64`, and fixed arrays)
"""
macro guppy(ex)
    ex isa Expr || error("@guppy expects a function definition")
    sig = nothing
    body = nothing
    if ex.head == :function && length(ex.args) == 2
        sig, body = ex.args[1], ex.args[2]
    elseif ex.head == :(=) && length(ex.args) == 2 && ex.args[1] isa Expr && (ex.args[1].head == :call || ex.args[1].head == :(::))
        sig, body = ex.args[1], ex.args[2]
    else
        error("@guppy expects a function definition `function f(...) ... end` or `f(...) = ...`")
    end

    ret_ty = nothing
    if sig isa Expr && sig.head == :(::)
        ret_ty = sig.args[2]
        sig = sig.args[1]
    end
    sig isa Expr && sig.head == :call || error("@guppy: invalid function signature: $sig")

    fname = sig.args[1]
    fname isa Symbol || error("@guppy: function name must be a simple identifier, got $fname")
    params = GuppyParam[_parse_guppy_param(a) for a in sig.args[2:end]]

    qbody = QuoteNode(body)
    qret = QuoteNode(ret_ty)
    qline = QuoteNode(__source__)
    param_exprs = [
        :($GuppyParam($(QuoteNode(p.name)), $(QuoteNode(p.type_expr)), $(QuoteNode(p.default_expr)), $(p.has_default)))
        for p in params
    ]

    return esc(quote
        const $fname = $GuppyFunction(
            $(QuoteNode(fname)),
            $GuppyParam[$(param_exprs...)],
            $qret,
            $qbody,
            $__module__,
            $qline,
        )
    end)
end

# ---------------------------------------------------------------------------
# Direct Programmatic `CircuitBuilder` API (for library backends like Sturm.jl / VQE / MPS)
# ---------------------------------------------------------------------------

"""
    CircuitBuilder

Imperative pure-Julia HUGR builder for constructing quantum circuits programmatically
(useful for library authors building custom DSLs, compilers, or MPS/VQE circuit generators
that emit Quantinuum HUGR directly without macros).

Example:
```julia
pkg = build_hugr("bell") do cb
    q0 = alloc_qubit!(cb)
    q1 = alloc_qubit!(cb)
    h!(cb, q0)
    cx!(cb, q0, q1)
    result!(cb, "c0", measure!(cb, q0))
    result!(cb, "c1", measure!(cb, q1))
end
```
"""
mutable struct CircuitBuilder
    st::BlockState
end

function build_hugr(f::Function, module_name::AbstractString="circuit")::HUGRPackage
    mc = ModuleCompiler()
    b = DFGBuilder(mc.alloc, HUGRType[], HUGRType[])
    st = BlockState(mc, b, Main)
    cb = CircuitBuilder(st)
    f(cb)
    for sid in sort!(collect(keys(st.slot_wire)))
        if st.slot_wire[sid] !== nothing
            lbl = get(st.slot_name, sid, "qubit#$sid")
            _own_err(st, "Qubit `$lbl` leaked in `build_hugr`: call `measure!` or `discard!`")
        end
    end
    finish_dfg!(b, Wire[])
    main_fn = FuncDefn("main", String(module_name), true, true, HUGRType[], HUGRType[], b.dfg)
    pkg = HUGRPackage(HUGRModule(String(module_name), vcat(FuncDefn[main_fn], mc.functions)))
    validate(pkg)
    return pkg
end

alloc_qubit!(cb::CircuitBuilder; name::String="q") = _alloc_slot!(cb.st, op_qalloc!(cb.st.builder), name)
alloc_qubits!(cb::CircuitBuilder, n::Int) = QubitSlot[alloc_qubit!(cb; name="q[$i]") for i in 1:n]

h!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "H", q, "h!")
x!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "X", q, "x!")
y!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Y", q, "y!")
z!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Z", q, "z!")
s!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "S", q, "s!")
sdg!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Sdg", q, "sdg!")
t!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "T", q, "t!")
tdg!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Tdg", q, "tdg!")
rx!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle}) = _apply_rot_1q!(cb.st, "Rx", q, HostVal(θ), "rx!")
ry!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle}) = _apply_rot_1q!(cb.st, "Ry", q, HostVal(θ), "ry!")
rz!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle}) = _apply_rot_1q!(cb.st, "Rz", q, HostVal(θ), "rz!")
cx!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot) = _apply_2q_gate!(cb.st, "CX", c, t, "cx!")
cy!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot) = _apply_2q_gate!(cb.st, "CY", c, t, "cy!")
cz!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot) = _apply_2q_gate!(cb.st, "CZ", c, t, "cz!")
phased_x!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle}, ϕ::Union{Real,Angle}) = begin
    w = _require_live_slot(cb.st, q.slot, "phased_x!")
    t1 = _to_radians_wire!(cb.st, HostVal(θ))
    t2 = _to_radians_wire!(cb.st, HostVal(ϕ))
    _update_slot!(cb.st, q.slot, op_helios_phased_x!(cb.st.builder, w, t1, t2))
end
zz_phase!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ::Union{Real,Angle}) = begin
    _check_distinct_slots!(cb.st, Int[q1.slot, q2.slot], "zz_phase!")
    w1 = _require_live_slot(cb.st, q1.slot, "zz_phase!")
    w2 = _require_live_slot(cb.st, q2.slot, "zz_phase!")
    tw = _to_radians_wire!(cb.st, HostVal(θ))
    w1, w2 = op_helios_zz_phase!(cb.st.builder, w1, w2, tw)
    _update_slot!(cb.st, q1.slot, w1)
    _update_slot!(cb.st, q2.slot, w2)
end
pauli_exp!(cb::CircuitBuilder, qs::Vector{QubitSlot}, pauli::AbstractString, θ::Union{Real,Angle}) =
    _apply_pauli_exp!(cb.st, RegVal(GValue[q for q in qs]), HostVal(String(pauli)), HostVal(θ))
unitary1q!(cb::CircuitBuilder, q::QubitSlot, U::AbstractMatrix) = begin
    e = zyz_decompose(U)
    gates = Tuple[]
    abs(mod2pi(e.δ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.δ))
    abs(mod2pi(e.β + π) - π) > 1e-10 && push!(gates, (:ry, 1, e.β))
    abs(mod2pi(e.γ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.γ))
    _apply_decomp_gates!(cb.st, Int[q.slot], gates)
end
unitary2q!(cb::CircuitBuilder, q0::QubitSlot, q1::QubitSlot, U::AbstractMatrix) = begin
    _check_distinct_slots!(cb.st, Int[q0.slot, q1.slot], "unitary2q!")
    _apply_decomp_gates!(cb.st, Int[q0.slot, q1.slot], kak_to_circuit_gates(U))
end
measure!(cb::CircuitBuilder, q::QubitSlot) = _measure_value!(cb.st, q, "measure!")
measure!(cb::CircuitBuilder, qs::Vector{QubitSlot}) = RegVal(GValue[measure!(cb, q) for q in qs])
discard!(cb::CircuitBuilder, q::QubitSlot) = _discard_value!(cb.st, q)
reset!(cb::CircuitBuilder, q::QubitSlot) = _update_slot!(cb.st, q.slot, op_reset!(cb.st.builder, _require_live_slot(cb.st, q.slot, "reset!")))
result!(cb::CircuitBuilder, tag::AbstractString, val::GValue) = _emit_result!(cb.st, HostVal(String(tag)), val)
result!(cb::CircuitBuilder, tag::AbstractString, val) = _emit_result!(cb.st, HostVal(String(tag)), HostVal(val))
