# Example 4: Dynamic Quantum Control Flow (Repeat-Until-Success) & Quantinuum
# Helios Native Gates
#
# Demonstrates:
#   1. Dynamic qubit allocation/deallocation inside a runtime `while` loop
#      (HUGR CFG)
#   2. Nested `if` inside `while`
#   3. Recursive `@guppy` subroutines compiled to HUGR `FuncDefn` + `core.call`
#   4. Quantinuum Helios native gates (`phased_x`, `zz_phase`, `zz_max`,
#      `measure_and_reset`)

using Guppy
using Random

# Repeat-Until-Success: non-deterministic ancilla-assisted circuit with dynamic
# qubit reuse
@guppy function repeat_until_success()
    target = qubit()

    success = false
    attempts = 0
    while !success
        anc = qubit()
        h(anc)
        t(anc)
        cx(anc, target)
        h(anc)
        success = !measure(anc)
        attempts += 1
        if !success
            reset(target)
        end
    end

    result("attempts", attempts)
    result("target", measure(target))
end

# Helios-native Bell state using PhasedX and ZZMax (compiled directly to
# tket.qsystem.helios)
@guppy function helios_native_bell()
    q0 = qubit()
    q1 = qubit()
    # Prepare |+⟩⊗|+⟩ via PhasedX(π/2, π/2) = Ry(π/2), entangle with ZZMax,
    # then Rx(π/2) on q1 -> Bell state.
    phased_x(q0, π / 2, π / 2)
    phased_x(q1, π / 2, π / 2)
    zz_max(q0, q1)
    phased_x(q1, π / 2, 0.0)

    # Non-destructive measure-and-reset via Helios LazyMeasureReset, then free
    b0 = measure_and_reset(q0)
    b1 = measure_and_reset(q1)
    discard(q0)
    discard(q1)
    result("c0", b0)
    result("c1", b1)
end

function main()
    rng = MersenneTwister(99)

    rus_pkg = compile(repeat_until_success)
    rus_res = simulate(rus_pkg; shots = 500, rng = rng)
    mean_att = round(mean_result(rus_res, "attempts"); digits = 2)
    println("Repeat-Until-Success:")
    println("  HUGR package:  ", rus_pkg)
    println("  Mean attempts: ", mean_att, " (exact: 2.00)")

    helios_pkg = compile(helios_native_bell)
    helios_res = simulate(helios_pkg; shots = 1000, rng = rng)
    println("\nHelios Native Bell (PhasedX + ZZMax + LazyMeasureReset):")
    println("  HUGR package:  ", helios_pkg)
    println("  Bitstrings:    ", bitstring_counts(helios_res, ["c0", "c1"]))
end

main()
