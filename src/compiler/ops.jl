# Low-Level HUGR Operation Emitters for Quantum, Helios, Rotation, Result,
# Arithmetic, and Logic

# --- Quantum (tket.quantum v0.3.0) ---

function op_qalloc!(b::DFGBuilder)::Wire
    return emit_ext!(
        b, "tket.quantum", "QAlloc", Wire[], HUGRType[HUGRQubit()];
        ordered = true
    )[1]
end

function op_qfree!(b::DFGBuilder, q::Wire)
    emit_ext!(
        b, "tket.quantum", "QFree", Wire[q], HUGRType[]; ordered = true
    )
    return nothing
end

function op_reset!(b::DFGBuilder, q::Wire)::Wire
    return emit_ext!(
        b, "tket.quantum", "Reset", Wire[q], HUGRType[HUGRQubit()];
        ordered = false
    )[1]
end

function op_1q!(b::DFGBuilder, gate::String, q::Wire)::Wire
    return emit_ext!(
        b, "tket.quantum", gate, Wire[q], HUGRType[HUGRQubit()];
        ordered = false
    )[1]
end

function op_2q!(
            b::DFGBuilder, gate::String, q1::Wire, q2::Wire
        )::Tuple{Wire,Wire}
    outs = emit_ext!(
        b, "tket.quantum", gate, Wire[q1, q2],
        HUGRType[HUGRQubit(), HUGRQubit()]; ordered = false
    )
    return (outs[1], outs[2])
end

function op_toffoli!(
            b::DFGBuilder, c1::Wire, c2::Wire, t::Wire
        )::Tuple{Wire,Wire,Wire}
    outs = emit_ext!(
        b, "tket.quantum", "Toffoli", Wire[c1, c2, t],
        HUGRType[HUGRQubit(), HUGRQubit(), HUGRQubit()]; ordered = false
    )
    return (outs[1], outs[2], outs[3])
end

function op_rot_1q!(b::DFGBuilder, gate::String, q::Wire, rot::Wire)::Wire
    return emit_ext!(
        b, "tket.quantum", gate, Wire[q, rot], HUGRType[HUGRQubit()];
        ordered = false
    )[1]
end

function op_crz!(
            b::DFGBuilder, c::Wire, t::Wire, rot::Wire
        )::Tuple{Wire,Wire}
    outs = emit_ext!(
        b, "tket.quantum", "CRz", Wire[c, t, rot],
        HUGRType[HUGRQubit(), HUGRQubit()]; ordered = false
    )
    return (outs[1], outs[2])
end

# Destructive lazy measurement -> Measurement handle (tket.measurement)
function op_measure_free!(b::DFGBuilder, q::Wire)::Wire
    return emit_ext!(
        b, "tket.quantum", "MeasureFree", Wire[q],
        HUGRType[HUGRMeasurement()]; ordered = true
    )[1]
end

# Read Measurement handle -> Bool
function op_read_measurement!(b::DFGBuilder, m::Wire)::Wire
    return emit_ext!(
        b, "tket.measurement", "Read", Wire[m], HUGRType[HUGRBool];
        ordered = false
    )[1]
end

# Non-destructive Z projective measurement -> (Qubit, Bool)
function op_project_z!(b::DFGBuilder, q::Wire)::Tuple{Wire,Wire}
    outs = emit_ext!(
        b, "tket.quantum", "Measure", Wire[q],
        HUGRType[HUGRQubit(), HUGRBool]; ordered = true
    )
    return (outs[1], outs[2])
end

# --- Rotation (tket.rotation v0.2.0) ---

function op_const_rotation!(b::DFGBuilder, half_turns::Float64)::Wire
    return emit_const!(b, ConstRotation(half_turns))
end

function op_from_halfturns!(b::DFGBuilder, ht::Wire)::Wire
    return emit_ext!(
        b, "tket.rotation", "from_halfturns_unchecked", Wire[ht],
        HUGRType[HUGRRotation()]; ordered = true
    )[1]
end

function op_to_halfturns!(b::DFGBuilder, rot::Wire)::Wire
    return emit_ext!(
        b, "tket.rotation", "to_halfturns", Wire[rot],
        HUGRType[HUGRFloat()]; ordered = false
    )[1]
end

function op_radd!(b::DFGBuilder, r1::Wire, r2::Wire)::Wire
    return emit_ext!(
        b, "tket.rotation", "radd", Wire[r1, r2],
        HUGRType[HUGRRotation()]; ordered = false
    )[1]
end

function op_radians_to_rotation!(b::DFGBuilder, rad_wire::Wire)::Wire
    pi_w = emit_const!(b, ConstFloat(Float64(π)))
    ht_w = op_fdiv!(b, rad_wire, pi_w)
    return op_from_halfturns!(b, ht_w)
end

function op_symbolic_angle!(b::DFGBuilder, name::String)::Wire
    return emit_ext!(
        b, "tket.quantum", "symbolic_angle", Wire[],
        HUGRType[HUGRRotation()];
        args = TypeArg[StringArg(name)], ordered = false
    )[1]
end

function op_global_phase!(b::DFGBuilder, rot::Wire)
    emit_ext!(
        b, "tket.global_phase", "global_phase", Wire[rot], HUGRType[];
        ordered = false
    )
    return nothing
end

# --- Quantinuum Helios native ops (tket.qsystem.helios v0.6.0) ---

function op_helios_qfree!(b::DFGBuilder, q::Wire)
    emit_ext!(
        b, "tket.qsystem.helios", "QFree", Wire[q], HUGRType[]; ordered = true
    )
    return nothing
end

function op_helios_reset!(b::DFGBuilder, q::Wire)::Wire
    return emit_ext!(
        b, "tket.qsystem.helios", "Reset", Wire[q], HUGRType[HUGRQubit()];
        ordered = false
    )[1]
end

function op_helios_lazy_measure!(b::DFGBuilder, q::Wire)::Wire
    fut_ty = HUGRFuture(HUGRBool)
    return emit_ext!(
        b, "tket.qsystem.helios", "LazyMeasure", Wire[q], HUGRType[fut_ty];
        ordered = true
    )[1]
end

function op_helios_future_to_measurement!(b::DFGBuilder, fut::Wire)::Wire
    return emit_ext!(
        b, "tket.qsystem.helios", "FutureToMeasurement", Wire[fut],
        HUGRType[HUGRMeasurement()]; ordered = false
    )[1]
end

function op_future_read!(b::DFGBuilder, fut::Wire)::Wire
    elem_ty = (fut.ty::HUGRFuture).elem
    return emit_ext!(
        b, "tket.futures", "Read", Wire[fut], HUGRType[elem_ty];
        args = TypeArg[TypeTypeArg(elem_ty)], ordered = false
    )[1]
end

function op_helios_phased_x!(
            b::DFGBuilder, q::Wire, θ_rad::Wire, ϕ_rad::Wire
        )::Wire
    return emit_ext!(
        b, "tket.qsystem.helios", "PhasedX", Wire[q, θ_rad, ϕ_rad],
        HUGRType[HUGRQubit()]; ordered = false
    )[1]
end

function op_helios_zz_phase!(
            b::DFGBuilder, q1::Wire, q2::Wire, θ_rad::Wire
        )::Tuple{Wire,Wire}
    outs = emit_ext!(
        b, "tket.qsystem.helios", "ZZPhase", Wire[q1, q2, θ_rad],
        HUGRType[HUGRQubit(), HUGRQubit()]; ordered = false
    )
    return (outs[1], outs[2])
end

function op_helios_rz!(b::DFGBuilder, q::Wire, θ_rad::Wire)::Wire
    return emit_ext!(
        b, "tket.qsystem.helios", "Rz", Wire[q, θ_rad],
        HUGRType[HUGRQubit()]; ordered = false
    )[1]
end

function op_helios_measure_reset!(b::DFGBuilder, q::Wire)::Tuple{Wire,Wire}
    fut_ty = HUGRFuture(HUGRBool)
    outs = emit_ext!(
        b, "tket.qsystem.helios", "LazyMeasureReset", Wire[q],
        HUGRType[HUGRQubit(), fut_ty]; ordered = true
    )
    q_out, fut = outs[1], outs[2]
    meas = emit_ext!(
        b, "tket.qsystem.helios", "FutureToMeasurement", Wire[fut],
        HUGRType[HUGRMeasurement()]; ordered = false
    )[1]
    bit = op_read_measurement!(b, meas)
    return (q_out, bit)
end

# --- Results (tket.result v0.2.0) ---

function op_result_bool!(b::DFGBuilder, tag::String, val::Wire)
    emit_ext!(
        b, "tket.result", "result_bool", Wire[val], HUGRType[];
        args = TypeArg[StringArg(tag)], ordered = true
    )
    return nothing
end

function op_result_int!(b::DFGBuilder, tag::String, val::Wire)
    lw = (val.ty::HUGRInt).log_width
    emit_ext!(
        b, "tket.result", "result_int", Wire[val], HUGRType[];
        args = TypeArg[StringArg(tag), NatArg(lw)], ordered = true
    )
    return nothing
end

function op_result_f64!(b::DFGBuilder, tag::String, val::Wire)
    emit_ext!(
        b, "tket.result", "result_f64", Wire[val], HUGRType[];
        args = TypeArg[StringArg(tag)], ordered = true
    )
    return nothing
end

function op_new_array!(
            b::DFGBuilder, elem_ty::HUGRType, elems::Vector{Wire}
        )::Wire
    n = length(elems)
    arr_ty = HUGRArray(n, elem_ty)
    return emit_ext!(
        b, "collections.array", "new_array", elems, HUGRType[arr_ty];
        args = TypeArg[NatArg(n), TypeTypeArg(elem_ty)], ordered = false
    )[1]
end

function op_result_array_bool!(
            b::DFGBuilder, tag::String, elems::Vector{Wire}
        )
    arr = op_new_array!(b, HUGRBool, elems)
    emit_ext!(
        b, "tket.result", "result_array_bool", Wire[arr], HUGRType[];
        args = TypeArg[StringArg(tag), NatArg(length(elems))], ordered = true
    )
    return nothing
end

function op_result_array_int!(
            b::DFGBuilder, tag::String, elems::Vector{Wire}
        )
    arr = op_new_array!(b, HUGRInt64, elems)
    emit_ext!(
        b, "tket.result", "result_array_int", Wire[arr], HUGRType[];
        args = TypeArg[StringArg(tag), NatArg(length(elems)), NatArg(6)],
        ordered = true
    )
    return nothing
end

function op_result_array_f64!(
            b::DFGBuilder, tag::String, elems::Vector{Wire}
        )
    arr = op_new_array!(b, HUGRFloat(), elems)
    emit_ext!(
        b, "tket.result", "result_array_f64", Wire[arr], HUGRType[];
        args = TypeArg[StringArg(tag), NatArg(length(elems))], ordered = true
    )
    return nothing
end

# --- Classical Int64 Arithmetic (arithmetic.int v0.1.1) ---

function op_int_binop!(
            b::DFGBuilder, opname::String, a::Wire, c::Wire,
            out_ty::HUGRType = HUGRInt64
        )::Wire
    return emit_ext!(
        b, "arithmetic.int", opname, Wire[a, c], HUGRType[out_ty];
        args = TypeArg[NatArg(6)], ordered = false
    )[1]
end

op_iadd!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "iadd", a, c)
op_isub!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "isub", a, c)
op_imul!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "imul", a, c)

function op_idiv_s!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "arithmetic.int", "idiv_s", Wire[a, c], HUGRType[HUGRInt64];
        args = TypeArg[NatArg(6)], ordered = true
    )[1]
end

function op_imod_s!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "arithmetic.int", "imod_s", Wire[a, c], HUGRType[HUGRInt64];
        args = TypeArg[NatArg(6)], ordered = true
    )[1]
end

op_iand!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "iand", a, c)
op_ior!(b::DFGBuilder, a::Wire, c::Wire)  = op_int_binop!(b, "ior", a, c)
op_ixor!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "ixor", a, c)

function op_ineg!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.int", "ineg", Wire[a], HUGRType[HUGRInt64];
        args = TypeArg[NatArg(6)], ordered = false
    )[1]
end

function op_iabs!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.int", "iabs", Wire[a], HUGRType[HUGRInt64];
        args = TypeArg[NatArg(6)], ordered = false
    )[1]
end

op_ieq!(b::DFGBuilder, a::Wire, c::Wire)   = op_int_binop!(b, "ieq", a, c, HUGRBool)
op_ine!(b::DFGBuilder, a::Wire, c::Wire)   = op_int_binop!(b, "ine", a, c, HUGRBool)
op_ilt_s!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "ilt_s", a, c, HUGRBool)
op_ile_s!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "ile_s", a, c, HUGRBool)
op_igt_s!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "igt_s", a, c, HUGRBool)
op_ige_s!(b::DFGBuilder, a::Wire, c::Wire) = op_int_binop!(b, "ige_s", a, c, HUGRBool)

# --- Classical Float64 Arithmetic (arithmetic.float v0.1.2) ---

function op_float_binop!(
            b::DFGBuilder, opname::String, a::Wire, c::Wire,
            out_ty::HUGRType = HUGRFloat()
        )::Wire
    return emit_ext!(
        b, "arithmetic.float", opname, Wire[a, c], HUGRType[out_ty];
        ordered = false
    )[1]
end

op_fadd!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fadd", a, c)
op_fsub!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fsub", a, c)
op_fmul!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fmul", a, c)
op_fdiv!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fdiv", a, c)

function op_fneg!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.float", "fneg", Wire[a], HUGRType[HUGRFloat()];
        ordered = false
    )[1]
end

function op_fabs!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.float", "fabs", Wire[a], HUGRType[HUGRFloat()];
        ordered = false
    )[1]
end

function op_ffloor!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.float", "ffloor", Wire[a], HUGRType[HUGRFloat()];
        ordered = false
    )[1]
end

function op_fceil!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "arithmetic.float", "fceil", Wire[a], HUGRType[HUGRFloat()];
        ordered = false
    )[1]
end

op_feq!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "feq", a, c, HUGRBool)
op_fne!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fne", a, c, HUGRBool)
op_flt!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "flt", a, c, HUGRBool)
op_fle!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fle", a, c, HUGRBool)
op_fgt!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fgt", a, c, HUGRBool)
op_fge!(b::DFGBuilder, a::Wire, c::Wire) = op_float_binop!(b, "fge", a, c, HUGRBool)

# --- Conversions (arithmetic.conversions v0.1.1) ---

function op_int_to_float!(b::DFGBuilder, i::Wire)::Wire
    return emit_ext!(
        b, "arithmetic.conversions", "convert_s", Wire[i],
        HUGRType[HUGRFloat()]; args = TypeArg[NatArg(6)], ordered = false
    )[1]
end

function op_bool_to_int!(b::DFGBuilder, flag::Wire)::Wire
    # ifrombool converts Bool -> int(0) (1-bit), then iwiden_u widens to int(6)
    i1 = emit_ext!(
        b, "arithmetic.conversions", "ifrombool", Wire[flag],
        HUGRType[HUGRInt(0)]; ordered = false
    )[1]
    return emit_ext!(
        b, "arithmetic.int", "iwiden_u", Wire[i1], HUGRType[HUGRInt64];
        args = TypeArg[NatArg(0), NatArg(6)], ordered = false
    )[1]
end

# --- Boolean Logic (logic v0.1.0) ---

function op_not!(b::DFGBuilder, a::Wire)
    return emit_ext!(
        b, "logic", "Not", Wire[a], HUGRType[HUGRBool]; ordered = false
    )[1]
end

function op_and!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "logic", "And", Wire[a, c], HUGRType[HUGRBool]; ordered = false
    )[1]
end

function op_or!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "logic", "Or", Wire[a, c], HUGRType[HUGRBool]; ordered = false
    )[1]
end

function op_xor!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "logic", "Xor", Wire[a, c], HUGRType[HUGRBool]; ordered = false
    )[1]
end

function op_beq!(b::DFGBuilder, a::Wire, c::Wire)
    return emit_ext!(
        b, "logic", "Eq", Wire[a, c], HUGRType[HUGRBool]; ordered = false
    )[1]
end
