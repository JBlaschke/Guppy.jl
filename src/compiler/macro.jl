# `@guppy` Macro & Programmatic `CircuitBuilder` API

function _parse_guppy_param(arg)
    if arg isa Symbol
        return GuppyParam(arg, nothing, nothing, false)
    elseif arg isa Expr && arg.head == :(::)
        return GuppyParam(arg.args[1]::Symbol, arg.args[2], nothing, false)
    elseif arg isa Expr && arg.head == :kw
        p = _parse_guppy_param(arg.args[1])
        return GuppyParam(p.name, p.type_expr, arg.args[2], true)
    elseif arg isa Expr && arg.head == :parameters
        throw(GuppyCompileError(
            "@guppy does not support keyword arguments yet; " *
            "use positional arguments with optional defaults instead"
        ))
    else
        throw(GuppyCompileError("@guppy: unsupported parameter syntax: $arg"))
    end
end

"""
    @guppy function name(args...) ... end
    @guppy name(args...) = expr

Define a Guppy quantum program or subroutine in native Julia syntax.
Compile it to a Quantinuum HUGR package via `compile(name, host_args...)`.

Supports:
- Linear qubit ownership (`qubit()`, `qubits(n)`, `measure`, `discard`, `reset`,
  `project_z`, `measure_and_reset`)
- Standard `tket.quantum` gates (`h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`,
  `v`, `vdg`, `cx`, `cy`, `cz`, `rx`, `ry`, `rz`, `crz`, `toffoli`, `swap`,
  `rxx`, `ryy`, `rzz`, `u3`)
- Quantinuum Helios native gates (`phased_x`, `zz_phase`, `zz_max`, `helios_rz`)
- Sturm.jl-inspired natural quantum syntax (`QBool`, `target ⊻= control`,
  `false ⊻ q`, `not!`, `phase!`, `dual!`, `dual(q)`, `Bool(q)`,
  `Bool(dual(q))`, `cond && op`)
- Mathematical VQE/MPS primitives (`pauli_exp`, `unitary1q!`, `unitary2q!`)
- Real quantum-classical control flow (`if`/`elseif`/`else`, `while`, `for`,
  `&&`, `||`) lowered to HUGR `CFG`
- Subroutines and recursion (`@guppy` calling `@guppy`)
- Results (`result("tag", val)` for `Bool`, `Int64`, `Float64`, and fixed
  arrays)
"""
macro guppy(ex)
    ex isa Expr || error("@guppy expects a function definition")
    sig = nothing
    body = nothing
    if ex.head == :function && length(ex.args) == 2
        sig, body = ex.args[1], ex.args[2]
    elseif ex.head == :(=) && length(ex.args) == 2 &&
            ex.args[1] isa Expr &&
            (ex.args[1].head == :call || ex.args[1].head == :(::))
        sig, body = ex.args[1], ex.args[2]
    else
        error(
            "@guppy expects a function definition `function f(...) ... end` " *
            "or `f(...) = ...`"
        )
    end

    ret_ty = nothing
    if sig isa Expr && sig.head == :(::)
        ret_ty = sig.args[2]
        sig = sig.args[1]
    end
    if !(sig isa Expr && sig.head == :call)
        error("@guppy: invalid function signature: $sig")
    end

    fname = sig.args[1]
    if !(fname isa Symbol)
        error("@guppy: function name must be a simple identifier, got $fname")
    end
    params = GuppyParam[_parse_guppy_param(a) for a in sig.args[2:end]]

    qbody = QuoteNode(body)
    qret  = QuoteNode(ret_ty)
    qline = QuoteNode(__source__)
    param_exprs = [
        :(
            $GuppyParam(
                $(QuoteNode(p.name)), $(QuoteNode(p.type_expr)),
                $(QuoteNode(p.default_expr)), $(p.has_default)
            )
        )
        for p in params
    ]

    return esc(:(
        Core.@__doc__ $fname = $GuppyFunction(
            $(QuoteNode(fname)),
            $GuppyParam[$(param_exprs...)],
            $qret, $qbody, $__module__, $qline,
            Dict{Symbol,Any}(
                k => v for (k, v) in Base.@locals() if v isa $GuppyFunction
            )
        )
    ))
end

# ---------------------------------------------------------------------------
# Direct Programmatic `CircuitBuilder` API (for DSL backends / VQE / MPS)
# ---------------------------------------------------------------------------

"""
    CircuitBuilder

Imperative pure-Julia HUGR builder for constructing quantum circuits
programmatically (useful for library authors building custom DSLs, compilers,
or MPS/VQE circuit generators that emit Quantinuum HUGR directly without
macros).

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

"""
    build_hugr(f::Function, module_name::AbstractString = "circuit") -> HUGRPackage

Construct and validate a [`HUGRPackage`](@ref) imperatively by passing a
[`CircuitBuilder`](@ref) to `f(cb)`. Every allocated qubit must be consumed
with [`measure!`](@ref) or [`discard!`](@ref) before `f` returns.
"""
function build_hugr(
            f::Function, module_name::AbstractString = "circuit"
        )::HUGRPackage
    mc = ModuleCompiler()
    b  = DFGBuilder(mc.alloc, HUGRType[], HUGRType[])
    st = BlockState(mc, b, Main)
    cb = CircuitBuilder(st)
    f(cb)
    for sid in sort!(collect(keys(st.slot_wire)))
        if st.slot_wire[sid] !== nothing
            lbl = get(st.slot_name, sid, "qubit#$sid")
            _own_err(
                st,
                "Qubit `$lbl` leaked in `build_hugr`: " *
                "call `measure!` or `discard!`"
            )
        end
    end
    finish_dfg!(b, Wire[])
    main_fn = FuncDefn(
        "main", String(module_name), true, true,
        HUGRType[], HUGRType[], b.dfg
    )
    funcs = vcat(FuncDefn[main_fn], mc.functions)
    pkg = HUGRPackage(HUGRModule(String(module_name), funcs))
    validate(pkg)
    return pkg
end

"""
    alloc_qubit!(cb::CircuitBuilder; name::String = "q") -> QubitSlot

Allocate a fresh qubit initialized in `|0⟩` inside a [`CircuitBuilder`](@ref).
"""
function alloc_qubit!(cb::CircuitBuilder; name::String = "q")
    return _alloc_slot!(cb.st, op_qalloc!(cb.st.builder), name)
end

"""
    alloc_qubits!(cb::CircuitBuilder, n::Int) -> Vector{QubitSlot}

Allocate `n` fresh qubits initialized in `|0⟩` inside a
[`CircuitBuilder`](@ref).
"""
function alloc_qubits!(cb::CircuitBuilder, n::Int)
    return QubitSlot[alloc_qubit!(cb; name = "q[$i]") for i in 1:n]
end

"""
    h!(cb::CircuitBuilder, q::QubitSlot)

Apply a Hadamard gate (`H`) to qubit `q`.
"""
h!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "H", q, "h!")

"""
    x!(cb::CircuitBuilder, q::QubitSlot)

Apply a Pauli-X gate (`X`) to qubit `q`.
"""
x!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "X", q, "x!")

"""
    y!(cb::CircuitBuilder, q::QubitSlot)

Apply a Pauli-Y gate (`Y`) to qubit `q`.
"""
y!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Y", q, "y!")

"""
    z!(cb::CircuitBuilder, q::QubitSlot)

Apply a Pauli-Z gate (`Z`) to qubit `q`.
"""
z!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Z", q, "z!")

"""
    s!(cb::CircuitBuilder, q::QubitSlot)

Apply a phase gate (`S`) to qubit `q`.
"""
s!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "S", q, "s!")

"""
    sdg!(cb::CircuitBuilder, q::QubitSlot)

Apply an inverse phase gate (`S†`) to qubit `q`.
"""
sdg!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Sdg", q, "sdg!")

"""
    t!(cb::CircuitBuilder, q::QubitSlot)

Apply a `T` gate (`π/8` gate) to qubit `q`.
"""
t!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "T", q, "t!")

"""
    tdg!(cb::CircuitBuilder, q::QubitSlot)

Apply an inverse `T†` gate to qubit `q`.
"""
tdg!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Tdg", q, "tdg!")

const BuilderAngle = Union{Real,Angle,SymbolicAngle}

"""
    v!(cb::CircuitBuilder, q::QubitSlot)

Apply a `V` (`√X`) gate to qubit `q`.
"""
v!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "V", q, "v!")

"""
    vdg!(cb::CircuitBuilder, q::QubitSlot)

Apply a `V†` (`√X†`) gate to qubit `q`.
"""
vdg!(cb::CircuitBuilder, q::QubitSlot) = _apply_1q_gate!(cb.st, "Vdg", q, "vdg!")

"""
    rx!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle,SymbolicAngle})

Apply an X-axis rotation `Rx(θ)` to qubit `q` (`Real` in radians,
[`Angle`](@ref) in half-turns, or [`SymbolicAngle`](@ref)).
"""
function rx!(cb::CircuitBuilder, q::QubitSlot, θ::BuilderAngle)
    return _apply_rot_1q!(cb.st, "Rx", q, HostVal(θ), "rx!")
end

"""
    ry!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle,SymbolicAngle})

Apply a Y-axis rotation `Ry(θ)` to qubit `q` (`Real` in radians,
[`Angle`](@ref) in half-turns, or [`SymbolicAngle`](@ref)).
"""
function ry!(cb::CircuitBuilder, q::QubitSlot, θ::BuilderAngle)
    return _apply_rot_1q!(cb.st, "Ry", q, HostVal(θ), "ry!")
end

"""
    rz!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle,SymbolicAngle})

Apply a Z-axis rotation `Rz(θ)` to qubit `q` (`Real` in radians,
[`Angle`](@ref) in half-turns, or [`SymbolicAngle`](@ref)).
"""
function rz!(cb::CircuitBuilder, q::QubitSlot, θ::BuilderAngle)
    return _apply_rot_1q!(cb.st, "Rz", q, HostVal(θ), "rz!")
end

"""
    u3!(cb::CircuitBuilder, q::QubitSlot, θ, ϕ, λ)

Apply `U3(θ, ϕ, λ) = Rz(ϕ) Ry(θ) Rz(λ)` to qubit `q`.
"""
function u3!(
            cb::CircuitBuilder, q::QubitSlot,
            θ::BuilderAngle, ϕ::BuilderAngle, λ::BuilderAngle
        )
    rz!(cb, q, λ)
    ry!(cb, q, θ)
    rz!(cb, q, ϕ)
    return UNIT_VAL
end

"""
    cx!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)

Apply a controlled-X (CNOT) gate with control `c` and target `t`.
"""
function cx!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)
    return _apply_2q_gate!(cb.st, "CX", c, t, "cx!")
end

"""
    cy!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)

Apply a controlled-Y gate with control `c` and target `t`.
"""
function cy!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)
    return _apply_2q_gate!(cb.st, "CY", c, t, "cy!")
end

"""
    cz!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)

Apply a controlled-Z gate with control `c` and target `t`.
"""
function cz!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot)
    return _apply_2q_gate!(cb.st, "CZ", c, t, "cz!")
end

"""
    crz!(cb::CircuitBuilder, c::QubitSlot, t::QubitSlot, θ)

Apply a controlled-`Rz(θ)` gate with control `c` and target `t`.
"""
function crz!(
            cb::CircuitBuilder, c::QubitSlot, t::QubitSlot, θ::BuilderAngle
        )
    _check_distinct_slots!(cb.st, Int[c.slot, t.slot], "crz!")
    wc = _require_live_slot(cb.st, c.slot, "crz!")
    wt = _require_live_slot(cb.st, t.slot, "crz!")
    rw = _to_rotation_wire!(cb.st, HostVal(θ))
    wc, wt = op_crz!(cb.st.builder, wc, wt, rw)
    _update_slot!(cb.st, c.slot, wc)
    _update_slot!(cb.st, t.slot, wt)
    return UNIT_VAL
end

"""
    toffoli!(cb::CircuitBuilder, c1::QubitSlot, c2::QubitSlot, t::QubitSlot)

Apply a 3-qubit Toffoli (`CCX`) gate with controls `(c1, c2)` and target `t`.
"""
function toffoli!(
            cb::CircuitBuilder, c1::QubitSlot, c2::QubitSlot, t::QubitSlot
        )
    _check_distinct_slots!(cb.st, Int[c1.slot, c2.slot, t.slot], "toffoli!")
    w1 = _require_live_slot(cb.st, c1.slot, "toffoli!")
    w2 = _require_live_slot(cb.st, c2.slot, "toffoli!")
    w3 = _require_live_slot(cb.st, t.slot, "toffoli!")
    w1, w2, w3 = op_toffoli!(cb.st.builder, w1, w2, w3)
    _update_slot!(cb.st, c1.slot, w1)
    _update_slot!(cb.st, c2.slot, w2)
    _update_slot!(cb.st, t.slot, w3)
    return UNIT_VAL
end

"""
    ccx!(cb::CircuitBuilder, c1::QubitSlot, c2::QubitSlot, t::QubitSlot)

Alias for [`toffoli!`](@ref).
"""
ccx!(cb::CircuitBuilder, c1::QubitSlot, c2::QubitSlot, t::QubitSlot) =
    toffoli!(cb, c1, c2, t)

"""
    swap!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot)

Apply a 2-qubit `SWAP` gate (decomposed into 3 CNOTs) to `q1` and `q2`.
"""
function swap!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot)
    cx!(cb, q1, q2)
    cx!(cb, q2, q1)
    cx!(cb, q1, q2)
    return UNIT_VAL
end

"""
    rxx!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ)

Apply `exp(-i (θ/2) X⊗X)` to `(q1, q2)`.
"""
function rxx!(
            cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ::BuilderAngle
        )
    return pauli_exp!(cb, QubitSlot[q1, q2], "XX", θ)
end

"""
    ryy!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ)

Apply `exp(-i (θ/2) Y⊗Y)` to `(q1, q2)`.
"""
function ryy!(
            cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ::BuilderAngle
        )
    return pauli_exp!(cb, QubitSlot[q1, q2], "YY", θ)
end

"""
    rzz!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ)

Apply `exp(-i (θ/2) Z⊗Z)` to `(q1, q2)`.
"""
function rzz!(
            cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ::BuilderAngle
        )
    return pauli_exp!(cb, QubitSlot[q1, q2], "ZZ", θ)
end

"""
    phased_x!(cb::CircuitBuilder, q::QubitSlot, θ, ϕ)

Apply a Quantinuum Helios native `PhasedX(θ, ϕ)` gate to qubit `q` (`Real` in
radians, [`Angle`](@ref) in half-turns, or [`SymbolicAngle`](@ref)).
"""
function phased_x!(
            cb::CircuitBuilder, q::QubitSlot,
            θ::BuilderAngle, ϕ::BuilderAngle
        )
    w  = _require_live_slot(cb.st, q.slot, "phased_x!")
    t1 = _to_radians_wire!(cb.st, HostVal(θ))
    t2 = _to_radians_wire!(cb.st, HostVal(ϕ))
    _update_slot!(cb.st, q.slot, op_helios_phased_x!(cb.st.builder, w, t1, t2))
end

"""
    zz_phase!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ)

Apply a Quantinuum Helios native `ZZPhase(θ)` gate to qubits `q1` and `q2`
(`Real` in radians, [`Angle`](@ref) in half-turns, or [`SymbolicAngle`](@ref)).
"""
function zz_phase!(
            cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot,
            θ::BuilderAngle
        )
    _check_distinct_slots!(cb.st, Int[q1.slot, q2.slot], "zz_phase!")
    w1 = _require_live_slot(cb.st, q1.slot, "zz_phase!")
    w2 = _require_live_slot(cb.st, q2.slot, "zz_phase!")
    tw = _to_radians_wire!(cb.st, HostVal(θ))
    w1, w2 = op_helios_zz_phase!(cb.st.builder, w1, w2, tw)
    _update_slot!(cb.st, q1.slot, w1)
    _update_slot!(cb.st, q2.slot, w2)
end

"""
    zz_max!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot)

Apply a Quantinuum Helios native `ZZMax` (`ZZPhase(π/2)`) gate to `(q1, q2)`.
"""
function zz_max!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot)
    return zz_phase!(cb, q1, q2, Float64(π / 2))
end

"""
    helios_rz!(cb::CircuitBuilder, q::QubitSlot, θ)

Apply a Quantinuum Helios native `Rz(θ)` gate to qubit `q`.
"""
function helios_rz!(cb::CircuitBuilder, q::QubitSlot, θ::BuilderAngle)
    w = _require_live_slot(cb.st, q.slot, "helios_rz!")
    tw = _to_radians_wire!(cb.st, HostVal(θ))
    _update_slot!(cb.st, q.slot, op_helios_rz!(cb.st.builder, w, tw))
    return UNIT_VAL
end

"""
    global_phase!(cb::CircuitBuilder, θ)

Emit a `tket.global_phase.global_phase` operation for angle `θ`.
"""
function global_phase!(cb::CircuitBuilder, θ::BuilderAngle)
    rw = _to_rotation_wire!(cb.st, HostVal(θ))
    op_global_phase!(cb.st.builder, rw)
    return UNIT_VAL
end

"""
    pauli_exp!(cb::CircuitBuilder, qs::AbstractVector{QubitSlot}, pauli::AbstractString, θ)

Apply a multi-qubit Pauli exponential `exp(-i (θ/2) P)` to `qs`, where `pauli`
is a string of `'I'`, `'X'`, `'Y'`, `'Z'` characters matching `length(qs)`.
"""
function pauli_exp!(
            cb::CircuitBuilder, qs::AbstractVector{QubitSlot},
            pauli::AbstractString, θ::BuilderAngle
        )
    return _apply_pauli_exp!(
        cb.st, RegVal(GValue[q for q in qs]),
        HostVal(String(pauli)), HostVal(θ)
    )
end

"""
    unitary1q!(cb::CircuitBuilder, q::QubitSlot, U::AbstractMatrix)

Synthesize an arbitrary 2×2 unitary matrix `U` on qubit `q` via
[`zyz_decompose`](@ref).
"""
function unitary1q!(cb::CircuitBuilder, q::QubitSlot, U::AbstractMatrix)
    e = zyz_decompose(U)
    gates = Tuple[]
    abs(mod2pi(e.δ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.δ))
    abs(mod2pi(e.β + π) - π) > 1e-10 && push!(gates, (:ry, 1, e.β))
    abs(mod2pi(e.γ + π) - π) > 1e-10 && push!(gates, (:rz, 1, e.γ))
    _apply_decomp_gates!(cb.st, Int[q.slot], gates)
end

"""
    unitary2q!(cb::CircuitBuilder, q0::QubitSlot, q1::QubitSlot, U::AbstractMatrix)

Synthesize an arbitrary 4×4 unitary matrix `U` on qubits `(q0, q1)` via exact
≤3-CNOT Cartan/KAK decomposition ([`kak_to_circuit_gates`](@ref)).
"""
function unitary2q!(
            cb::CircuitBuilder, q0::QubitSlot, q1::QubitSlot,
            U::AbstractMatrix
        )
    _check_distinct_slots!(cb.st, Int[q0.slot, q1.slot], "unitary2q!")
    _apply_decomp_gates!(cb.st, Int[q0.slot, q1.slot], kak_to_circuit_gates(U))
end

"""
    measure!(cb::CircuitBuilder, q::QubitSlot)
    measure!(cb::CircuitBuilder, qs::AbstractVector{QubitSlot})

Measure and consume a qubit (or register of qubits) in the computational basis,
returning the classical outcome handle(s).
"""
function measure!(cb::CircuitBuilder, q::QubitSlot)
    return _measure_value!(cb.st, q, "measure!")
end

function measure!(cb::CircuitBuilder, qs::AbstractVector{QubitSlot})
    return RegVal(GValue[measure!(cb, q) for q in qs])
end

"""
    lazy_measure!(cb::CircuitBuilder, q::QubitSlot)

Consume `q` and return a lazy `Measurement` wire handle.
"""
function lazy_measure!(cb::CircuitBuilder, q::QubitSlot)
    w = _consume_slot!(cb.st, q.slot, "lazily measured")
    return WireVal(op_measure_free!(cb.st.builder, w))
end

"""
    read_measurement!(cb::CircuitBuilder, m::GValue)

Read a lazy `Measurement` wire handle produced by [`lazy_measure!`](@ref) into
a `Bool` wire handle.
"""
function read_measurement!(cb::CircuitBuilder, m::GValue)
    if !(m isa WireVal && m.wire.ty == HUGRMeasurement())
        _err(cb.st, "`read_measurement!` expects a Measurement value")
    end
    return WireVal(op_read_measurement!(cb.st.builder, m.wire))
end

"""
    project_z!(cb::CircuitBuilder, q::QubitSlot)

Perform a non-destructive Z-basis projective measurement on `q`, keeping `q`
alive and returning the `Bool` outcome wire handle.
"""
function project_z!(cb::CircuitBuilder, q::QubitSlot)
    w = _require_live_slot(cb.st, q.slot, "project_z!")
    w_out, bit = op_project_z!(cb.st.builder, w)
    _update_slot!(cb.st, q.slot, w_out)
    return WireVal(bit)
end

"""
    measure_and_reset!(cb::CircuitBuilder, q::QubitSlot)

Emit a Helios `LazyMeasureReset` on `q`, returning the `Bool` outcome handle
while leaving `q` alive in `|0⟩`.
"""
function measure_and_reset!(cb::CircuitBuilder, q::QubitSlot)
    w = _require_live_slot(cb.st, q.slot, "measure_and_reset!")
    w_out, bit = op_helios_measure_reset!(cb.st.builder, w)
    _update_slot!(cb.st, q.slot, w_out)
    return WireVal(bit)
end

"""
    discard!(cb::CircuitBuilder, q::QubitSlot)
    discard!(cb::CircuitBuilder, qs::AbstractVector{QubitSlot})

Discard (free) a live qubit `q` (or register `qs`) without recording a
measurement result.
"""
function discard!(cb::CircuitBuilder, q::QubitSlot)
    return _discard_value!(cb.st, q)
end

function discard!(cb::CircuitBuilder, qs::AbstractVector{QubitSlot})
    for q in qs
        _discard_value!(cb.st, q)
    end
    return UNIT_VAL
end

"""
    reset!(cb::CircuitBuilder, q::QubitSlot)

Reset a live qubit `q` back to the `|0⟩` state.
"""
function reset!(cb::CircuitBuilder, q::QubitSlot)
    w = _require_live_slot(cb.st, q.slot, "reset!")
    return _update_slot!(cb.st, q.slot, op_reset!(cb.st.builder, w))
end

"""
    result!(cb::CircuitBuilder, tag::AbstractString, val::GValue)
    result!(cb::CircuitBuilder, tag::AbstractString, val)

Record a tagged classical output value (`Bool`, `Int64`, `Float64`, or fixed
array) in the compiled HUGR result stream under `tag`.
"""
function result!(cb::CircuitBuilder, tag::AbstractString, val::GValue)
    return _emit_result!(cb.st, HostVal(String(tag)), val)
end

function result!(cb::CircuitBuilder, tag::AbstractString, val)
    return _emit_result!(cb.st, HostVal(String(tag)), HostVal(val))
end
