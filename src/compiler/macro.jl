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

    return esc(quote
        const $fname = $GuppyFunction(
            $(QuoteNode(fname)),
            $GuppyParam[$(param_exprs...)],
            $qret, $qbody, $__module__, $qline
        )
    end)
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

"""
    rx!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})

Apply an X-axis rotation `Rx(θ)` to qubit `q` (`Real` in radians, or
[`Angle`](@ref) in half-turns).
"""
function rx!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})
    return _apply_rot_1q!(cb.st, "Rx", q, HostVal(θ), "rx!")
end

"""
    ry!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})

Apply a Y-axis rotation `Ry(θ)` to qubit `q` (`Real` in radians, or
[`Angle`](@ref) in half-turns).
"""
function ry!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})
    return _apply_rot_1q!(cb.st, "Ry", q, HostVal(θ), "ry!")
end

"""
    rz!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})

Apply a Z-axis rotation `Rz(θ)` to qubit `q` (`Real` in radians, or
[`Angle`](@ref) in half-turns).
"""
function rz!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle})
    return _apply_rot_1q!(cb.st, "Rz", q, HostVal(θ), "rz!")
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
    phased_x!(cb::CircuitBuilder, q::QubitSlot, θ::Union{Real,Angle}, ϕ::Union{Real,Angle})

Apply a Quantinuum Helios native `PhasedX(θ, ϕ)` gate to qubit `q` (`Real` in
radians, or [`Angle`](@ref) in half-turns).
"""
function phased_x!(
            cb::CircuitBuilder, q::QubitSlot,
            θ::Union{Real,Angle}, ϕ::Union{Real,Angle}
        )
    w  = _require_live_slot(cb.st, q.slot, "phased_x!")
    t1 = _to_radians_wire!(cb.st, HostVal(θ))
    t2 = _to_radians_wire!(cb.st, HostVal(ϕ))
    _update_slot!(cb.st, q.slot, op_helios_phased_x!(cb.st.builder, w, t1, t2))
end

"""
    zz_phase!(cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot, θ::Union{Real,Angle})

Apply a Quantinuum Helios native `ZZPhase(θ)` gate to qubits `q1` and `q2`
(`Real` in radians, or [`Angle`](@ref) in half-turns).
"""
function zz_phase!(
            cb::CircuitBuilder, q1::QubitSlot, q2::QubitSlot,
            θ::Union{Real,Angle}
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
    pauli_exp!(cb::CircuitBuilder, qs::Vector{QubitSlot}, pauli::AbstractString, θ::Union{Real,Angle})

Apply a multi-qubit Pauli exponential `exp(-i (θ/2) P)` to `qs`, where `pauli`
is a string of `'I'`, `'X'`, `'Y'`, `'Z'` characters matching `length(qs)`.
"""
function pauli_exp!(
            cb::CircuitBuilder, qs::Vector{QubitSlot},
            pauli::AbstractString, θ::Union{Real,Angle}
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
    measure!(cb::CircuitBuilder, qs::Vector{QubitSlot})

Measure and consume a qubit (or register of qubits) in the computational basis,
returning the classical outcome handle(s).
"""
function measure!(cb::CircuitBuilder, q::QubitSlot)
    return _measure_value!(cb.st, q, "measure!")
end

function measure!(cb::CircuitBuilder, qs::Vector{QubitSlot})
    return RegVal(GValue[measure!(cb, q) for q in qs])
end

"""
    discard!(cb::CircuitBuilder, q::QubitSlot)

Discard (free) a live qubit `q` without recording a measurement result.
"""
function discard!(cb::CircuitBuilder, q::QubitSlot)
    return _discard_value!(cb.st, q)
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
