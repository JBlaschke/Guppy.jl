using Test
using Guppy
using LinearAlgebra
using Random

# ---------------------------------------------------------------------------
# Helper @guppy definitions (defined at module top-level)
# ---------------------------------------------------------------------------

@guppy function bell_prog()
    q0 = qubit()
    q1 = qubit()
    h(q0)
    cx(q0, q1)
    result("c0", measure(q0))
    result("c1", measure(q1))
end

@guppy function ghz_prog(n::Int)
    qs = qubits(n)
    h(qs[1])
    for i in 1:(n - 1)
        cx(qs[i], qs[i + 1])
    end
    result("bits", measure(qs))
end

@guppy function teleport_sturm_prog(θ::Float64)
    ψ = QBool(false)
    ry(ψ, θ)
    b = QBool(0.5)
    c = false ⊻ b
    b ⊻= ψ
    m_phase = Bool(dual(ψ))
    m_value = Bool(b)
    m_value && not!(c)
    m_phase && not!(dual(c))
    result("out", measure(c))
end

@guppy function rus_prog()
    q = qubit()
    ok = false
    attempts = 0
    while !ok
        a = qubit()
        h(a)
        t(a)
        cx(a, q)
        h(a)
        ok = !measure(a)
        attempts += 1
        if !ok
            reset(q)
        end
    end
    result("attempts", attempts)
    result("q", measure(q))
end

@guppy function all_gates_prog()
    q0 = qubit()
    q1 = qubit()
    q2 = qubit()
    # 1q gates
    h(q0)
    h(q0)
    x(q0)
    y(q0)
    z(q0)
    s(q0)
    sdg(q0)
    t(q0)
    tdg(q0)
    v(q0)
    vdg(q0)
    rx(q0, π / 4)
    rx(q0, -π / 4)
    ry(q0, angle(0.5))
    ry(q0, angle(-0.5))
    rz(q0, 0.3)
    rz(q0, -0.3)
    u3(q0, 0.0, 0.0, 0.0)
    # Undo X*Y*Z = iI (global phase only) -> q0 is |0⟩!
    # Test Toffoli: prepare |110⟩ -> |111⟩
    x(q0)
    x(q1)
    toffoli(q0, q1, q2)
    swap(q1, q2)
    cy(q0, q1)
    cy(q0, q1)
    cz(q0, q1)
    cz(q0, q1)
    crz(q0, q1, 0.5)
    crz(q0, q1, -0.5)
    rxx(q0, q1, 0.25)
    rxx(q0, q1, -0.25)
    ryy(q0, q1, 0.25)
    ryy(q0, q1, -0.25)
    rzz(q0, q1, 0.25)
    rzz(q0, q1, -0.25)
    # Lazy measurement + read + project_z
    pz = project_z(q2)
    m0 = lazy_measure(q0)
    m1 = lazy_measure(q1)
    result("q0", read(m0))
    result("q1", read(m1))
    result("pz", pz)
    result("q2", measure(q2))
end

@guppy function helios_gates_prog()
    q0 = qubit()
    q1 = qubit()
    # PhasedX(π, 0) = -i X -> |1⟩
    phased_x(q0, π, 0.0)
    helios_rz(q0, 0.4)
    zz_phase(q0, q1, π / 2)
    zz_max(q0, q1)
    b0 = measure_and_reset(q0)
    b0_after = measure(q0)
    b1 = measure(q1)
    result("b0", b0)
    result("b0_after", b0_after)
    result("b1", b1)
end

@guppy function classical_and_cf_prog()
    q = qubit()
    x(q)
    b = measure(q) # always true
    y = if b
        10
    else
        20
    end
    z = (y + 5) * 2 - 4   # (15)*2 - 4 = 26
    qdiv = z ÷ 5          # 5
    qmod = z % 5          # 1
    f = (Float64(qdiv) + 1.5) / 2.0 # 3.25
    # Dynamic runtime rotation: rotate |0⟩ by f*0 + π -> |1⟩
    q2 = qubit()
    θ_dyn = f - 3.25 + π
    ry(q2, θ_dyn)
    # Runtime for loop
    acc = 0
    for k in 1:qdiv
        acc += k
    end
    # Boolean logic
    l1 = (qmod == 1) && (qdiv > 3)
    l2 = !l1 || (z == 26)
    result("z", z)
    result("acc", acc)
    result("f", f)
    result("l2", l2)
    result("q2", measure(q2))
    result("iarr", [qdiv, qmod, acc])
    result("farr", [f, f * 2.0])
end

# Subroutines: borrowed, owned, qubit-returning, recursive, and host-inlined
@guppy function flip_borrowed(q::Qubit)::Nothing
    x(q)
end

@guppy function consume_measure(q::Owned{Qubit})::Bool
    return measure(q)
end

@guppy function make_one()::Qubit
    q = qubit()
    x(q)
    return q
end

@guppy function rec_x(q::Qubit, n::Int)::Nothing
    if n > 0
        x(q)
        rec_x(q, n - 1)
    end
end

@guppy function apply_layer_host(qs, θs)
    for i in eachindex(qs)
        ry(qs[i], θs[i])
    end
end

@guppy function subroutines_prog()
    q0 = make_one()        # |1⟩
    flip_borrowed(q0)      # |0⟩
    rec_x(q0, 3)           # 3 flips -> |1⟩
    b0 = consume_measure(q0)

    qs = [qubit() for _ in 1:2]
    apply_layer_host(qs, [π, 0.0])
    result("b0", b0)
    result("qs", measure(qs))
end

@guppy function mps_w4_prog(U_list::Vector{Matrix{ComplexF64}})
    n = length(U_list) + 1
    qs = qubits(n)
    x(qs[1])
    for k in 1:(n - 1)
        unitary2q!(qs[k], qs[k + 1], U_list[k])
    end
    result("w", measure(qs))
end

@guppy function pauli_and_1q_prog(U1::Matrix{ComplexF64})
    qs = qubits(2)
    unitary1q!(qs[1], U1) # X gate -> |10⟩
    pauli_exp(qs, "XX", π) # exp(-i π/2 XX) = -i XX -> |01⟩!
    result("bits", measure(qs))
end

# Negative-test @guppy programs (ownership violations!)
@guppy function bad_use_after_measure()
    q = qubit()
    b = measure(q)
    h(q)
    result("b", b)
end

@guppy function bad_use_after_discard()
    q = qubit()
    discard(q)
    x(q)
end

@guppy function bad_use_after_move()
    q = qubit()
    p = q
    h(q)
    discard(p)
end

@guppy function bad_alias_cx()
    q = qubit()
    cx(q, q)
    discard(q)
end

@guppy function bad_leak_exit()
    q = qubit()
    h(q)
end

@guppy function bad_branch_mismatch()
    a = qubit()
    q = qubit()
    h(a)
    if measure(a)
        discard(q)
    end
    result("ok", true)
end

@guppy function bad_branch_local_leak()
    a = qubit()
    h(a)
    if measure(a)
        tmp = qubit()
        h(tmp)
    end
end

@guppy function bad_while_consume_outer()
    q = qubit()
    ok = false
    while !ok
        ok = measure(q)
    end
end

@guppy function bad_while_local_leak()
    i = 0
    while i < 2
        tmp = qubit()
        h(tmp)
        i += 1
    end
end

@guppy function bad_consume_borrowed_helper(q::Qubit)::Bool
    return measure(q)
end

@guppy function bad_consume_borrowed_caller()
    q = qubit()
    result("b", bad_consume_borrowed_helper(q))
end

# Regression test @guppy definitions (top-level so subroutines resolve in module)
@guppy function helper_early_ret(q::Qubit, flag::Bool)::Bool
    if flag
        return true
    end
    x(q)
    return false
end

@guppy function test_early_ret()
    q = qubit()
    c = qubit()
    x(c)
    r = helper_early_ret(q, measure(c))
    result("r", r)
    result("q", measure(q))
end

@guppy function helper_for_ret()
    acc = 0
    for i in 1:5
        acc += i
        if i == 2
            return acc
        end
    end
    return acc
end

@guppy function test_for_ret()
    result("v", helper_for_ret())
end

@guppy function bad_rec(n::Int)
    if n > 0
        return bad_rec(n - 1)
    end
    return 0
end

@guppy function call_bad_rec()
    result("x", bad_rec(2))
end

@guppy function test_dual_all()
    q = QBool(0.5) # |+⟩ = dual |0⟩
    phased_x(dual(q), π, 0.0) # Z -> |-⟩ = dual |1⟩
    result("px", Bool(dual(q)))

    q2 = QBool(0.5)
    reset(dual(q2)) # resets to |+⟩
    result("rst", Bool(dual(q2)))

    q3 = QBool(0.5)
    phased_x(dual(q3), π, 0.0) # |-⟩
    m3 = measure_and_reset(dual(q3)) # measures 1, resets to |+⟩
    result("mr1", m3)
    result("mr2", Bool(dual(q3)))

    q4 = QBool(0.5)
    Xmat = ComplexF64[0 1; 1 0]
    unitary1q!(dual(q4), Xmat) # Z -> |-⟩
    result("u1", Bool(dual(q4)))

    q5 = QBool(0.5)
    pauli_exp(dual(q5), "X", π) # H exp(-i π/2 X) H = exp(-i π/2 Z) = -i Z -> |-⟩
    result("pe", Bool(dual(q5)))

    q5b = QBool(0.5)
    pauli_exp(dual(q5b), "Z", π) # H exp(-i π/2 Z) H = exp(-i π/2 X) = -i X -> |+⟩
    result("pez", Bool(dual(q5b)))

    q6 = QBool(0.5)
    flip_borrowed(dual(q6)) # H X H = Z -> |-⟩
    result("sub", Bool(dual(q6)))
end

@guppy function flip_bang!(q::Qubit)
    x(q)
end

@guppy function call_flip_bang()
    q = qubit()
    flip_bang!(q)
    result("q", measure(q))
end

@guppy function fact_early(n::Int)::Int
    if n <= 1
        return 1
    end
    return n * fact_early(n - 1)
end

@guppy function test_fact_early()
    result("f", fact_early(5))
end

"Docstring attached to a @guppy function."
@guppy function documented_prog()
    q = qubit()
    result("b", measure(q))
end

# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------

@testset "Guppy.jl" begin

    @testset "HUGR Envelope & Nexus Payload" begin
        pkg = compile(bell_prog)
        @test validate(pkg)
        raw = to_bytes(pkg)
        hdr = read_hugr_header(raw)
        @test hdr.format == UInt8(41) # S_EXPRESSION_WITH_EXTS
        @test hdr.zstd == false
        @test String(raw[1:10]) == "HUGRiHJv)@"

        # Minimal extension bundling: Bell uses quantum/measurement/result/
        # rotation, NOT helios.
        env_str = to_str(pkg)
        @test occursin("\"tket.quantum\"", env_str)
        @test occursin("\"tket.measurement\"", env_str)
        @test occursin("\"tket.result\"", env_str)
        @test !occursin("\"tket.qsystem.helios\"", env_str)

        # Round-trip file write
        tmp = tempname() * ".hugr"
        write_hugr(tmp, pkg)
        @test read(tmp) == raw
        rm(tmp; force = true)

        # QNexus JSON:API upload payload
        payload = nexus_upload_payload(
            pkg; name = "bell", project_id = "proj-123", description = "test"
        )
        @test payload["data"]["type"] == "hugr"
        @test payload["data"]["attributes"]["name"] == "bell"
        @test payload["data"]["attributes"]["description"] == "test"
        @test payload["data"]["attributes"]["properties"] == Dict{String,Any}()
        @test payload["data"]["attributes"]["contents"] == to_base64(pkg)
        proj_ref = payload["data"]["relationships"]["project"]["data"]["id"]
        @test proj_ref == "proj-123"
    end

    @testset "Linear Ownership Checker" begin
        @test_throws GuppyOwnershipError compile(bad_use_after_measure)
        @test_throws GuppyOwnershipError compile(bad_use_after_discard)
        @test_throws GuppyOwnershipError compile(bad_use_after_move)
        @test_throws GuppyOwnershipError compile(bad_alias_cx)
        @test_throws GuppyOwnershipError compile(bad_leak_exit)
        @test_throws GuppyOwnershipError compile(bad_branch_mismatch)
        @test_throws GuppyOwnershipError compile(bad_branch_local_leak)
        @test_throws GuppyOwnershipError compile(bad_while_consume_outer)
        @test_throws GuppyOwnershipError compile(bad_while_local_leak)
        @test_throws GuppyOwnershipError compile(bad_consume_borrowed_caller)
    end

    @testset "Bell & GHZ States" begin
        rng = MersenneTwister(1)
        res_bell = simulate(bell_prog; shots = 500, rng = rng)
        bc = bitstring_counts(res_bell, ["c0", "c1"])
        @test get(bc, "01", 0) == 0
        @test get(bc, "10", 0) == 0
        @test bc["00"] + bc["11"] == 500
        @test 180 < bc["00"] < 320

        res_ghz = simulate(ghz_prog, 4; shots = 400, rng = rng)
        gc = bitstring_counts(res_ghz, "bits")
        @test Set(keys(gc)) == Set(["0000", "1111"])
        @test gc["0000"] + gc["1111"] == 400
    end

    @testset "Sturm.jl-Style Teleportation" begin
        rng = MersenneTwister(2)
        for (θ, expected_p1) in [(0.0, 0.0), (Float64(π), 1.0), (2π / 3, 0.75)]
            res = simulate(teleport_sturm_prog, θ; shots = 1000, rng = rng)
            p1 = mean_result(res, "out")
            @test abs(p1 - expected_p1) < 0.05
        end
    end

    @testset "Repeat-Until-Success (while + nested if)" begin
        rng = MersenneTwister(3)
        res = simulate(rus_prog; shots = 500, rng = rng)
        @test all(Dict(s)["attempts"] >= 1 for s in res)
        @test 1.7 < mean_result(res, "attempts") < 2.3
    end

    @testset "All Standard & Helios Gates" begin
        rng = MersenneTwister(4)
        res = simulate(all_gates_prog; shots = 50, rng = rng)
        for s in res
            d = Dict(s)
            @test d["q0"] == true
            @test d["q1"] == true
            @test d["pz"] == true
            @test d["q2"] == true
        end

        res_h = simulate(helios_gates_prog; shots = 50, rng = rng)
        for s in res_h
            d = Dict(s)
            @test d["b0"] == true
            @test d["b0_after"] == false  # measure_and_reset reset q0 to |0⟩!
            @test d["b1"] == false
        end
    end

    @testset "Classical Arithmetic, Runtime For-Loop & Array Results" begin
        rng = MersenneTwister(5)
        res = simulate(classical_and_cf_prog; shots = 10, rng = rng)
        for s in res
            d = Dict(s)
            @test d["z"] == 26
            @test d["acc"] == 15   # 1+2+3+4+5
            @test d["f"] ≈ 3.25
            @test d["l2"] == true
            @test d["q2"] == true
            @test d["iarr"] == Int64[5, 1, 15]
            @test d["farr"] ≈ Float64[3.25, 6.5]
        end
    end

    @testset "Subroutines & Recursion (FuncDefn + Call)" begin
        pkg = compile(subroutines_prog)
        # Main + make_one + flip_borrowed + rec_x + consume_measure = 5
        @test length(pkg.mod.functions) == 5
        res = simulate(pkg; shots = 20, rng = MersenneTwister(6))
        for s in res
            d = Dict(s)
            @test d["b0"] == true
            @test d["qs"] == Bool[true, false]
        end
    end

    @testset "Unitary Decompositions (ZYZ, KAK SU(4), Pauli Exp & MPS)" begin
        rng = MersenneTwister(7)
        # Verify ZYZ on 50 random U(2)
        for _ in 1:50
            U = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
            e = zyz_decompose(U)
            R = exp(im * e.phase) *
                Guppy._rz_mat(e.γ) * Guppy._ry_mat(e.β) * Guppy._rz_mat(e.δ)
            @test norm(R - U) < 1e-11
        end

        # Verify KAK on special gates + 50 random U(4)
        I2    = Matrix{ComplexF64}(I, 2, 2)
        CX12  = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
        CX21  = ComplexF64[1 0 0 0; 0 0 0 1; 0 0 1 0; 0 1 0 0]
        SWAP  = ComplexF64[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
        iSWAP = ComplexF64[1 0 0 0; 0 0 im 0; 0 im 0 0; 0 0 0 1]
        function eval2q(gs)
            U = Matrix{ComplexF64}(I, 4, 4)
            for g in gs
                if g[1] == :rx
                    M = Guppy._rx_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :ry
                    M = Guppy._ry_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :rz
                    M = Guppy._rz_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :cx
                    U = (g[2] == 1 ? CX12 : CX21) * U
                end
            end
            return U
        end
        rand_u4 = [Matrix(qr(randn(rng, ComplexF64, 4, 4)).Q) for _ in 1:50]
        special = [Matrix{ComplexF64}(I, 4, 4), CX12, SWAP, iSWAP]
        for U in vcat(special, rand_u4)
            fid = abs(tr(U' * eval2q(kak_to_circuit_gates(U)))) / 4
            @test fid > 1 - 1e-11
        end

        # Verify unitary1q! + pauli_exp end-to-end
        Xmat = ComplexF64[0 1; 1 0]
        res_p = simulate(pauli_and_1q_prog, Xmat; shots = 20, rng = rng)
        @test bitstring_counts(res_p, "bits") == Dict("01" => 20)

        # Verify 4-qubit MPS W-state end-to-end
        U_list = Matrix{ComplexF64}[]
        for k in 1:3
            m = 4 - k + 1
            v0 = ComplexF64[1, 0, 0, 0]
            v2 = ComplexF64[0, sqrt((m - 1) / m), 1 / sqrt(m), 0]
            cols = [v0, v2]
            for j in 1:4
                length(cols) == 4 && break
                e = zeros(ComplexF64, 4)
                e[j] = 1.0
                for c in cols
                    e .-= dot(c, e) .* c
                end
                norm(e) > 1e-8 && push!(cols, e / norm(e))
            end
            push!(U_list, hcat(cols[1], cols[3], cols[2], cols[4]))
        end
        res_mps = simulate(mps_w4_prog, U_list; shots = 2000, rng = rng)
        hist = bitstring_counts(res_mps, "w")
        @test Set(keys(hist)) == Set(["1000", "0100", "0010", "0001"])
        for bs in ("1000", "0100", "0010", "0001")
            @test 400 < hist[bs] < 600
        end
    end

    @testset "Programmatic CircuitBuilder API" begin
        pkg = build_hugr("prog_bell") do cb
            qs = alloc_qubits!(cb, 2)
            h!(cb, qs[1])
            cx!(cb, qs[1], qs[2])
            result!(cb, "b", measure!(cb, qs))
        end
        @test validate(pkg)
        res = simulate(pkg; shots = 300, rng = MersenneTwister(8))
        bc = bitstring_counts(res, "b")
        @test Set(keys(bc)) == Set(["00", "11"])
        @test bc["00"] + bc["11"] == 300

        # Extended builder parity methods
        pkg2 = build_hugr("builder_parity") do cb
            q0 = alloc_qubit!(cb)
            q1 = alloc_qubit!(cb)
            q2 = alloc_qubit!(cb)
            v!(cb, q0)
            vdg!(cb, q0)
            u3!(cb, q0, Float64(π), 0.0, 0.0)
            crz!(cb, q0, q1, 0.25)
            crz!(cb, q0, q1, -0.25)
            x!(cb, q1)
            toffoli!(cb, q0, q1, q2)
            swap!(cb, q1, q2)
            rxx!(cb, q0, q1, 0.2)
            rxx!(cb, q0, q1, -0.2)
            ryy!(cb, q0, q1, 0.2)
            ryy!(cb, q0, q1, -0.2)
            rzz!(cb, q0, q1, 0.2)
            rzz!(cb, q0, q1, -0.2)
            zz_max!(cb, q0, q1)
            zz_max!(cb, q0, q1)
            helios_rz!(cb, q0, 0.1)
            helios_rz!(cb, q0, -0.1)
            global_phase!(cb, 0.25)
            pz = project_z!(cb, q2)
            mr = measure_and_reset!(cb, q2)
            m0 = lazy_measure!(cb, q0)
            result!(cb, "q0", read_measurement!(cb, m0))
            result!(cb, "pz", pz)
            result!(cb, "mr", mr)
            discard!(cb, [q1, q2])
        end
        @test validate(pkg2)
        res2 = simulate(pkg2; shots = 20, rng = MersenneTwister(9))
        @test all(Dict(s)["q0"] == true for s in res2)
        @test all(Dict(s)["pz"] == true for s in res2)
        @test all(Dict(s)["mr"] == true for s in res2)
    end

    @testset "Compiler & Ownership Regression Fixes" begin
        # 1. Early return inside runtime `if`
        res_er = simulate(test_early_ret; shots = 10, rng = MersenneTwister(10))
        @test all(Dict(s)["r"] == true && Dict(s)["q"] == false for s in res_er)

        # 2. Early return inside compile-time `for`
        @test Dict(simulate(test_for_ret; shots = 1)[1])["v"] == 3

        # 3. Unannotated recursion throws GuppyCompileError (not StackOverflow)
        @test_throws GuppyCompileError compile(call_bad_rec)

        # 4. Short-circuit `&&` with indexed RHS and measure_and_reset (also
        #    verifies standalone local `@guppy` definitions inside `@testset`!)
        @guppy function test_and_ref()
            qs = qubits(2)
            x(qs[1])
            x(qs[2])
            bits = measure(qs)
            result("both", bits[1] && bits[2])
        end
        @test Dict(simulate(test_and_ref; shots = 1)[1])["both"] == true

        @guppy function test_and_mr()
            c = qubit()
            q = qubit()
            x(c)
            x(q)
            m = measure(c)
            r = m && measure_and_reset(q)
            result("r", r)
            result("q", measure(q))
        end
        res_mr = simulate(test_and_mr; shots = 5, rng = MersenneTwister(11))
        @test all(Dict(s)["r"] == true && Dict(s)["q"] == false for s in res_mr)

        # 5. Host array mutation inside untaken runtime `if` branch
        @guppy function test_host_mut_if()
            q = qubit()
            m = measure(q)
            arr = [0, 0]
            if m
                arr[1] = 99
            end
            result("arr", arr)
        end
        @test Dict(simulate(test_host_mut_if; shots = 1)[1])["arr"] == Int64[0, 0]

        # 6. Runtime `for` with negative step and shadowed loop variable
        @guppy function test_neg_step_for()
            q = qubit()
            x(q)
            b = measure(q)
            n = b ? 4 : 2
            k = 999
            acc = 0
            for k in n:-1:1
                acc += k
            end
            result("acc", acc)
            result("k", k)
        end
        d_neg = Dict(simulate(test_neg_step_for; shots = 1)[1])
        @test d_neg["acc"] == 10
        @test d_neg["k"] == 999

        @guppy function test_zero_step_for()
            q = qubit()
            x(q)
            n = measure(q) ? 4 : 2
            acc = 0
            for k in 1:0:n
                acc += k
            end
            result("acc", acc)
        end
        @test_throws GuppyCompileError compile(test_zero_step_for)

        # 7. Moving outer qubit in both branches of `if/else`
        @guppy function test_if_move_both()
            c = qubit()
            h(c)
            m = measure(c)
            q = qubit()
            if m
                p = q
                x(p)
            else
                p = q
            end
            result("p", measure(p))
        end
        res_mv = simulate(test_if_move_both; shots = 50, rng = MersenneTwister(12))
        @test Set(keys(bitstring_counts(res_mv, "p"))) == Set(["0", "1"])

        # 8. Chained comparison evaluates middle expression exactly once
        @guppy function test_chained_cmp_once()
            q = qubit()
            x(q)
            ok = 0 < Int(measure(q)) < 2
            result("ok", ok)
        end
        @test Dict(simulate(test_chained_cmp_once; shots = 1)[1])["ok"] == true

        # 9. `dual(q)` consistency across Helios, unitary1q!/2q!, reset,
        #    measure_and_reset, pauli_exp, and subroutines
        d_dual = Dict(simulate(test_dual_all; shots = 1)[1])
        @test d_dual["px"] == true
        @test d_dual["rst"] == false
        @test d_dual["mr1"] == true
        @test d_dual["mr2"] == false
        @test d_dual["u1"] == true
        @test d_dual["pe"] == true
        @test d_dual["pez"] == false
        @test d_dual["sub"] == true

        # 10. Move tracking bypassed by tuple unpacking / indexing / dual
        @guppy function bad_tuple_move()
            q1 = qubit()
            q2 = qubit()
            a, b = q1, q2
            h(q1)
            discard(a)
            discard(b)
        end
        @test_throws GuppyOwnershipError compile(bad_tuple_move)

        @guppy function bad_index_move()
            qs = qubits(2)
            a = qs[1]
            h(qs[1])
            discard(a)
            discard(qs[2])
        end
        @test_throws GuppyOwnershipError compile(bad_index_move)

        # 11. Scope isolation for `let` and comprehensions
        @guppy function test_scope_isolation()
            i = 42
            qs = [qubit() for i in 1:2]
            let i = 99
                discard(qs)
            end
            result("i", i)
        end
        @test Dict(simulate(test_scope_isolation; shots = 1)[1])["i"] == 42

        # 12. Subroutine symbol sanitization (`!` and Unicode)
        pkg_bang = compile(call_flip_bang)
        @test validate(pkg_bang)
        @test all(
            f -> occursin(r"^[A-Za-z_][A-Za-z0-9_.-]*$", f.sym),
            pkg_bang.mod.functions
        )
        @test Dict(simulate(pkg_bang; shots = 1)[1])["q"] == true

        # 13. Direct call error, header-from-path, recursive early return & docs
        @test_throws GuppyCompileError bell_prog()
        tmp = tempname() * ".hugr"
        write_hugr(tmp, pkg_bang)
        @test read_hugr_header(tmp).format == UInt8(41)
        rm(tmp; force = true)
        @test Dict(simulate(test_fact_early; shots = 1)[1])["f"] == 120
        @test occursin("Docstring attached", string(@doc documented_prog))
    end

    @testset "HUGR Round-Trip Deserialization" begin
        for pkg in (
            compile(bell_prog),
            compile(rus_prog),
            compile(classical_and_cf_prog),
            compile(subroutines_prog),
            compile(helios_gates_prog)
        )
            raw = to_bytes(pkg)
            rt = from_bytes(raw)
            @test validate(rt)
            @test to_sexp(rt) == to_sexp(pkg)
        end

        # Negative Int64 round-trip
        pkg_neg = build_hugr("neg_int") do cb
            result!(cb, "n", -123456789)
        end
        rt_neg = from_str(to_str(pkg_neg))
        @test Dict(simulate(rt_neg; shots = 1)[1])["n"] == -123456789

        # File round-trip
        tmp = tempname() * ".hugr"
        write_hugr(tmp, compile(bell_prog))
        rt_file = read_hugr(tmp)
        rm(tmp; force = true)
        @test to_bytes(rt_file) == to_bytes(compile(bell_prog))
    end

    @testset "Optimal KAK (0/1/2/3 CNOT) & Helios KAK" begin
        rng = MersenneTwister(13)
        I2    = Matrix{ComplexF64}(I, 2, 2)
        H2    = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1]
        CX12  = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]
        CZ    = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 -1]
        SWAP  = ComplexF64[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
        iSWAP = ComplexF64[1 0 0 0; 0 0 im 0; 0 im 0 0; 0 0 0 1]

        function eval_std(gs)
            U = Matrix{ComplexF64}(I, 4, 4)
            for g in gs
                if g[1] == :rx
                    M = Guppy._rx_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :ry
                    M = Guppy._ry_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :rz
                    M = Guppy._rz_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :cx
                    U = CX12 * (g[2] == 1 ? I : SWAP) * U
                    if g[2] == 2
                        U = SWAP * U
                    end
                end
            end
            return U
        end

        function eval_helios(gs)
            ZZ = kron(ComplexF64[1 0; 0 -1], ComplexF64[1 0; 0 -1])
            U = Matrix{ComplexF64}(I, 4, 4)
            for g in gs
                if g[1] == :phased_x
                    M = Guppy._rz_mat(g[4]) * Guppy._rx_mat(g[3]) *
                        Guppy._rz_mat(-g[4])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :helios_rz
                    M = Guppy._rz_mat(g[3])
                    U = (g[2] == 1 ? kron(M, I2) : kron(I2, M)) * U
                elseif g[1] == :zz_phase
                    U = exp(-0.5im * g[4] * ZZ) * U
                end
            end
            return U
        end

        # Verify optimal CNOT counts
        @test count(g -> g[1] == :cx, kak_to_circuit_gates(kron(H2, H2))) == 0
        @test count(g -> g[1] == :cx, kak_to_circuit_gates(CX12)) == 1
        @test count(g -> g[1] == :cx, kak_to_circuit_gates(CZ)) == 1
        @test count(g -> g[1] == :cx, kak_to_circuit_gates(iSWAP)) == 2
        @test count(g -> g[1] == :cx, kak_to_circuit_gates(SWAP)) == 3

        # Verify axis-symmetric 2-CNOT cases (tx=0, tz=0)
        XX = kron(Guppy._PAULI_X, Guppy._PAULI_X)
        YY = kron(Guppy._PAULI_Y, Guppy._PAULI_Y)
        ZZ = kron(Guppy._PAULI_Z, Guppy._PAULI_Z)
        for U in (exp(im * (0.3 * YY + 0.5 * ZZ)),
                  exp(im * (0.3 * XX + 0.5 * YY)))
            gs = kak_to_circuit_gates(U)
            @test count(g -> g[1] == :cx, gs) == 2
            @test abs(tr(U' * eval_std(gs))) / 4 > 1 - 1e-11
        end

        # Verify kak_to_helios_gates on special + 30 random U(4)
        @test count(g -> g[1] == :zz_phase, kak_to_helios_gates(CX12)) == 1
        @test count(g -> g[1] == :zz_phase, kak_to_helios_gates(iSWAP)) == 2
        for _ in 1:30
            U = Matrix(qr(randn(rng, ComplexF64, 4, 4)).Q)
            gs = kak_to_helios_gates(U)
            @test count(g -> g[1] == :zz_phase, gs) <= 3
            @test abs(tr(U' * eval_helios(gs))) / 4 > 1 - 1e-11
        end
    end

    @testset "Optimize & Helios Lowering Passes" begin
        pkg_red = build_hugr("redundant") do cb
            q0 = alloc_qubit!(cb)
            q1 = alloc_qubit!(cb)
            h!(cb, q0)
            h!(cb, q0)
            s!(cb, q0)
            sdg!(cb, q0)
            t!(cb, q0)
            tdg!(cb, q0)
            v!(cb, q0)
            vdg!(cb, q0)
            rz!(cb, q0, 0.3)
            rz!(cb, q0, 0.4)
            cx!(cb, q0, q1)
            cx!(cb, q0, q1)
            ry!(cb, q1, 0.5)
            result!(cb, "b", measure!(cb, [q0, q1]))
        end
        pkg_opt = optimize(pkg_red)
        @test validate(pkg_opt)
        @test Guppy.count_ops(pkg_opt.mod.functions[1].body) <
            Guppy.count_ops(pkg_red.mod.functions[1].body)
        sv_orig = statevector(pkg_red)
        sv_opt  = statevector(pkg_opt)
        @test abs(dot(sv_orig, sv_opt)) > 1 - 1e-12

        # to_helios exact equivalence including Toffoli, CRz, CY, CZ, H, V
        @guppy function mixed_helios_src()
            qs = qubits(3)
            h(qs[1])
            ry(qs[2], 0.7)
            crz(qs[1], qs[2], 0.4)
            cy(qs[1], qs[2])
            cz(qs[2], qs[3])
            v(qs[3])
            toffoli(qs[1], qs[2], qs[3])
            result("bits", measure(qs))
        end
        pkg_src = compile(mixed_helios_src)
        pkg_hel = to_helios(pkg_src)
        @test validate(pkg_hel)
        @test abs(dot(statevector(pkg_src), statevector(pkg_hel))) > 1 - 1e-11
        @test occursin("tket.qsystem.helios", to_str(pkg_hel))

        # Helios lowering on CFG / Repeat-Until-Success
        pkg_rus_h = to_helios(compile(rus_prog))
        @test validate(pkg_rus_h)
        res_rh = simulate(pkg_rus_h; shots = 200, rng = MersenneTwister(14))
        @test 1.6 < mean_result(res_rh, "attempts") < 2.4
    end

    @testset "Statevector, Expectation, SymbolicAngle & Gradients" begin
        @guppy function sym_vqe()
            qs = qubits(2)
            ry(qs[1], symbolic_angle("t1"))
            ry(qs[2], symbolic_angle("t2"))
            cx(qs[1], qs[2])
            result("bits", measure(qs))
        end
        pkg_sym = compile(sym_vqe)
        H = [-1.0 => "ZZ", -0.7 => "XI", -0.7 => "IX"]
        θ = [0.35, 0.8]
        pmap = Dict("t1" => θ[1], "t2" => θ[2])

        sv = statevector(pkg_sym; params = pmap)
        @test length(sv) == 4
        @test norm(sv) ≈ 1.0

        E0 = expectation(pkg_sym, H; params = pmap)
        g_ps = parameter_shift_gradient(pkg_sym, ["t1", "t2"], θ, H)
        ε = 1e-6
        g_fd = Float64[]
        for k in 1:2
            θp = copy(θ)
            θm = copy(θ)
            θp[k] += ε
            θm[k] -= ε
            ep = expectation(pkg_sym, H; params = Dict("t1" => θp[1], "t2" => θp[2]))
            em = expectation(pkg_sym, H; params = Dict("t1" => θm[1], "t2" => θm[2]))
            push!(g_fd, (ep - em) / (2 * ε))
        end
        @test norm(g_ps - g_fd) < 1e-6

        # Host-parameterized parameter_shift_gradient overload
        @guppy function vec_vqe(ϕ::Vector{Float64})
            qs = qubits(2)
            ry(qs[1], ϕ[1])
            ry(qs[2], ϕ[2])
            cx(qs[1], qs[2])
            result("bits", measure(qs))
        end
        g_vec = parameter_shift_gradient(vec_vqe, θ, H)
        @test norm(g_vec - g_ps) < 1e-10
    end

    @testset "Noise Models & Stabilizer Backend" begin
        rng = MersenneTwister(15)
        pkg_bell = compile(bell_prog)
        noisy = HeliosNoiseModel(
            p1q = 0.05, p2q = 0.1, p_meas = 0.05, p_reset = 0.02, p_leak = 0.0
        )
        res_noisy = simulate(pkg_bell; shots = 1000, rng = rng, noise = noisy)
        bc_n = bitstring_counts(res_noisy, ["c0", "c1"])
        @test get(bc_n, "01", 0) + get(bc_n, "10", 0) > 20

        # LazyMeasureLeaked reports 2 under p_leak = 1.0
        alloc = Guppy.WireAllocator()
        b = Guppy.DFGBuilder(alloc, Guppy.HUGRType[], Guppy.HUGRType[])
        q0 = Guppy.op_qalloc!(b)
        q1 = Guppy.op_qalloc!(b)
        q0, q1 = Guppy.op_2q!(b, "CX", q0, q1)
        fut_ty = Guppy.HUGRFuture(Guppy.HUGRInt64)
        fut = Guppy.emit_ext!(
            b, "tket.qsystem.helios", "LazyMeasureLeaked",
            Guppy.Wire[q0], Guppy.HUGRType[fut_ty]; ordered = true
        )[1]
        lv = Guppy.op_future_read!(b, fut)
        Guppy.op_result_int!(b, "leak", lv)
        Guppy.op_qfree!(b, q1)
        Guppy.finish_dfg!(b, Guppy.Wire[])
        pkg_leak = HUGRPackage(HUGRModule(
            "leak_test",
            Guppy.FuncDefn[
                Guppy.FuncDefn(
                    "main", "leak_test", true, true,
                    Guppy.HUGRType[], Guppy.HUGRType[], b.dfg
                )
            ]
        ))
        res_leak = simulate(
            pkg_leak; shots = 5, rng = rng,
            noise = HeliosNoiseModel(p_leak = 1.0)
        )
        @test all(Dict(s)["leak"] == Int64(2) for s in res_leak)

        # Stabilizer backend checks
        @test is_clifford(pkg_bell)
        @test !is_clifford(compile(rus_prog)) # contains T gate
        res_stab = simulate_stabilizer(pkg_bell; shots = 500, rng = rng)
        bc_s = bitstring_counts(res_stab, ["c0", "c1"])
        @test get(bc_s, "01", 0) == 0
        @test get(bc_s, "10", 0) == 0
        @test bc_s["00"] + bc_s["11"] == 500

        # Stabilizer teleportation matches exact probability
        res_ts = simulate_stabilizer(
            teleport_sturm_prog, Float64(π); shots = 100, rng = rng
        )
        @test mean_result(res_ts, "out") == 1.0

        # 40-qubit GHZ state (impossible with dense statevector!)
        pkg_ghz40 = compile(ghz_prog, 40)
        @test is_clifford(pkg_ghz40)
        res_g40 = simulate_stabilizer(pkg_ghz40; shots = 100, rng = rng)
        gc40 = bitstring_counts(res_g40, "bits")
        @test issubset(Set(keys(gc40)), Set([repeat("0", 40), repeat("1", 40)]))
        @test sum(values(gc40)) == 100
    end

    @testset "Arbitrary Bond-Dimension MPS Synthesis" begin
        rng = MersenneTwister(16)
        # 4-qubit W-state via mps_to_hugr (χ = 2), both standard and Helios
        tensors_w = Array{ComplexF64,3}[]
        A1 = zeros(ComplexF64, 1, 2, 2)
        A1[1, 1, 2] = sqrt(3 / 4)
        A1[1, 2, 1] = 1 / 2
        push!(tensors_w, A1)
        for (m, χR) in ((3, 2), (2, 2))
            Ak = zeros(ComplexF64, 2, 2, χR)
            Ak[1, 1, 1] = 1.0
            Ak[2, 1, 2] = sqrt((m - 1) / m)
            Ak[2, 2, 1] = 1 / sqrt(m)
            push!(tensors_w, Ak)
        end
        A4 = zeros(ComplexF64, 2, 2, 1)
        A4[1, 1, 1] = 1.0
        A4[2, 2, 1] = 1.0
        push!(tensors_w, A4)

        target_w = zeros(ComplexF64, 16)
        for idx in (8, 4, 2, 1)
            target_w[idx + 1] = 0.5
        end
        pkg_w_std = mps_to_hugr(tensors_w)
        pkg_w_hel = mps_to_hugr(tensors_w; helios = true)
        @test abs(dot(statevector(pkg_w_std), target_w)) > 1 - 1e-10
        @test abs(dot(statevector(pkg_w_hel), target_w)) > 1 - 1e-10

        # χ = 4 random 4-qubit MPS via embed_isometry + two_level_unitary_gates
        t1 = randn(rng, ComplexF64, 1, 2, 2)
        t2 = randn(rng, ComplexF64, 2, 2, 4)
        t3 = randn(rng, ComplexF64, 4, 2, 2)
        t4 = randn(rng, ComplexF64, 2, 2, 1)
        mps4 = [t1, t2, t3, t4]
        target4 = zeros(ComplexF64, 16)
        for s1 in 1:2, s2 in 1:2, s3 in 1:2, s4 in 1:2
            val = (t1[1, s1, :] |> transpose) *
                t2[:, s2, :] * t3[:, s3, :] * t4[:, s4, 1]
            bidx = ((s1 - 1) << 3) | ((s2 - 1) << 2) |
                ((s3 - 1) << 1) | (s4 - 1)
            target4[bidx + 1] = val
        end
        target4 ./= norm(target4)
        pkg_m4 = mps_to_hugr(mps4)
        @test abs(dot(statevector(pkg_m4), target4)) > 1 - 1e-10
    end

    @testset "Follow-Up Review Regressions" begin
        # 1. to_helios CFG %_<id> disjointness & validate check
        function collect_wire_ctrl_overlap(dfg, wires, ctrls)
            for w in dfg.inputs
                push!(wires, w.id)
            end
            for nd in dfg.nodes
                if nd isa Guppy.LoadConstNode
                    push!(wires, nd.output.id)
                elseif nd isa Guppy.ExtOpNode || nd isa Guppy.CallNode
                    for w in nd.outputs
                        push!(wires, w.id)
                    end
                elseif nd isa Guppy.CFGNode
                    for w in nd.outputs
                        push!(wires, w.id)
                    end
                    push!(ctrls, nd.entry_ctrl, nd.exit_ctrl)
                    for blk in nd.blocks
                        push!(ctrls, blk.ctrl_in)
                        union!(ctrls, blk.ctrl_outs)
                        collect_wire_ctrl_overlap(blk.dfg, wires, ctrls)
                    end
                end
            end
            return intersect(wires, ctrls)
        end

        @guppy function reg_cond_flip()
            q = qubit()
            h(q)
            m = measure(q)
            t = qubit()
            if m
                x(t)
            end
            result("t", measure(t))
        end

        for pkg in (
            to_helios(compile(reg_cond_flip)),
            to_helios(compile(rus_prog))
        )
            @test validate(pkg)
            for f in pkg.mod.functions
                @test isempty(
                    collect_wire_ctrl_overlap(f.body, Set{Int}(), Set{Int}())
                )
            end
            rt = from_sexp(to_sexp(pkg))
            @test validate(rt)
        end

        # Synthetic wire/ctrl ID collision must be rejected by validate
        bad_alloc = Guppy.WireAllocator()
        bad_b = Guppy.DFGBuilder(
            bad_alloc, Guppy.HUGRType[], Guppy.HUGRType[]
        )
        c_val = Guppy.emit_const!(bad_b, Guppy.ConstBool(false))
        # Reuse c_val.id as CFG entry_ctrl to force collision
        coll_id = c_val.id
        exit_id = coll_id + 100
        blk_b = Guppy.DFGBuilder(
            bad_alloc, Guppy.HUGRType[Guppy.HUGRBool],
            Guppy.HUGRType[Guppy.HUGRUnit]
        )
        u_w = Guppy.emit_const!(blk_b, Guppy.ConstUnitSum(1, 0))
        Guppy.finish_dfg!(blk_b, Guppy.Wire[u_w])
        coll_blk = Guppy.BasicBlock(
            coll_id, Int[exit_id], Guppy.HUGRType[Guppy.HUGRBool],
            Vector{Guppy.HUGRType}[Guppy.HUGRType[]], blk_b.dfg
        )
        Guppy.emit_cfg!(
            bad_b, Guppy.Wire[c_val], Guppy.HUGRType[],
            coll_id, exit_id, Guppy.BasicBlock[coll_blk]
        )
        Guppy.finish_dfg!(bad_b, Guppy.Wire[])
        bad_fn = Guppy.FuncDefn(
            "main", "bad_coll", true, true,
            Guppy.HUGRType[], Guppy.HUGRType[], bad_b.dfg
        )
        bad_pkg = HUGRPackage(HUGRModule("bad_coll", Guppy.FuncDefn[bad_fn]))
        @test_throws HUGRValidationError validate(bad_pkg)

        # 2. Nested partial early `return` & `elseif` early `return`
        @guppy function reg_nested_ret_h(a::Bool, b::Bool)::Int
            if a
                if b
                    return 10
                else
                    20
                end
            else
                30
            end
            return 99
        end
        @guppy function reg_nested_ret_main(fa::Bool, fb::Bool)
            qa = qubit()
            qb = qubit()
            if fa
                x(qa)
            end
            if fb
                x(qb)
            end
            result("r", reg_nested_ret_h(measure(qa), measure(qb)))
        end
        @test Dict(
            simulate(reg_nested_ret_main, true, true; shots = 1)[1]
        )["r"] == 10
        @test Dict(
            simulate(reg_nested_ret_main, true, false; shots = 1)[1]
        )["r"] == 99
        @test Dict(
            simulate(reg_nested_ret_main, false, true; shots = 1)[1]
        )["r"] == 99
        @test Dict(
            simulate(reg_nested_ret_main, false, false; shots = 1)[1]
        )["r"] == 99

        @guppy function reg_elseif_ret_h(a::Bool, b::Bool)::Int
            if a
                1
            elseif b
                return 2
            end
            return 3
        end
        @guppy function reg_elseif_ret_main(fa::Bool, fb::Bool)
            qa = qubit()
            qb = qubit()
            if fa
                x(qa)
            end
            if fb
                x(qb)
            end
            result("r", reg_elseif_ret_h(measure(qa), measure(qb)))
        end
        @test Dict(
            simulate(reg_elseif_ret_main, false, true; shots = 1)[1]
        )["r"] == 2
        @test Dict(
            simulate(reg_elseif_ret_main, true, false; shots = 1)[1]
        )["r"] == 3
        @test Dict(
            simulate(reg_elseif_ret_main, false, false; shots = 1)[1]
        )["r"] == 3

        @guppy function reg_bad_while_ret()
            q = qubit()
            h(q)
            b = measure(q)
            while b
                if b
                    return 1
                end
                b = false
            end
            return 0
        end
        @test_throws GuppyCompileError compile(reg_bad_while_ret)

        @guppy function reg_bad_val_ret_no_else()
            q = qubit()
            h(q)
            if measure(q)
                return 7
            end
        end
        @test_throws GuppyCompileError compile(reg_bad_val_ret_no_else)

        # 3. Deterministic CallNode & terminal QFree in analytics/prefix cache
        @guppy function reg_bell_sub(q0::Qubit, q1::Qubit)
            h(q0)
            cx(q0, q1)
        end
        @guppy function reg_sub_sv_prog()
            q0 = qubit()
            q1 = qubit()
            reg_bell_sub(q0, q1)
            result("c0", measure(q0))
            result("c1", measure(q1))
        end
        pkg_sub_sv = compile(reg_sub_sv_prog)
        sv_sub = statevector(pkg_sub_sv)
        @test abs(sv_sub[1]) ≈ 1 / sqrt(2)
        @test abs(sv_sub[4]) ≈ 1 / sqrt(2)
        @test abs(expectation(pkg_sub_sv, "ZZ") - 1.0) < 1e-12
        res_sub_sv = simulate(
            pkg_sub_sv; shots = 50, rng = MersenneTwister(21)
        )
        @test length(res_sub_sv) == 50

        t_plus = reshape(ComplexF64[1 / sqrt(2), 1 / sqrt(2)], 1, 2, 1)
        pkg_qfree = mps_to_hugr([t_plus]; measure_tag = nothing)
        sv_qf = statevector(pkg_qfree)
        @test abs(sv_qf[1] - 1 / sqrt(2)) < 1e-12
        @test abs(sv_qf[2] - 1 / sqrt(2)) < 1e-12
        @test abs(expectation(pkg_qfree, "X") - 1.0) < 1e-12
        @test length(simulate(pkg_qfree; shots = 50)) == 50

        @guppy function reg_sym_cdf_prog()
            q = qubit()
            ry(q, symbolic_angle("θ"))
            result("m", measure(q))
        end
        res_sym_cdf = simulate(
            compile(reg_sym_cdf_prog); shots = 40,
            params = Dict("θ" => Float64(π)), rng = MersenneTwister(22)
        )
        @test mean_result(res_sym_cdf, "m") == 1.0

        # 4. HUGR deserializer edge cases
        sexp_edge = """
        (hugr 0)
        (mod)
        (meta bare_mod_flag)
        (define-func public main (core.fn [] [])
          (meta core.entrypoint)
          (dfg [] []
            (signature (core.fn [] []))
            (meta bare_dfg_flag)
            ((tket.result.result_bool "r") [%1] []
              (signature (core.fn [(core.adt [[] []])] []))
              (meta bare_node_flag))
            ((tket.measurement.Read) [%0] [%1]
              (signature (core.fn [tket.measurement.Measurement]
                                   [(core.adt [[] []])])))
            ((tket.quantum.MeasureFree) [%_0] [%0]
              (signature (core.fn [prelude.qubit]
                                   [tket.measurement.Measurement])))
            ((tket.quantum.X) [%q_a] [%_0]
              (signature (core.fn [prelude.qubit] [prelude.qubit])))
            ((tket.quantum.QAlloc) [] [%q_a]
              (signature (core.fn [] [prelude.qubit])))))
        """
        pkg_edge = from_sexp(sexp_edge)
        @test validate(pkg_edge)
        @test Dict(simulate(pkg_edge; shots = 1)[1])["r"] == true
        @test Dict(simulate_stabilizer(pkg_edge; shots = 1)[1])["r"] == true

        sexp_ver_const = """
        (hugr 0)
        (mod)
        (define-func public main (core.fn [] [])
          (meta core.entrypoint)
          (dfg [] []
            (signature (core.fn [] []))
            ((core.load_const (arithmetic.int.types.int 6)
              (arithmetic.int.const@0.1.0 6 42)) [] [%0]
              (signature (core.fn [] [(arithmetic.int.types.int 6)])))
            ((tket.result.result_int "n") [%0] []
              (signature (core.fn [(arithmetic.int.types.int 6)] [])))))
        """
        pkg_vc = from_sexp(sexp_ver_const)
        @test Dict(simulate(pkg_vc; shots = 1)[1])["n"] == 42

        # 5. Stabilizer LazyMeasureLeaked, TryQAlloc, symbolic_angle params
        b_lml = Guppy.DFGBuilder(
            Guppy.WireAllocator(), Guppy.HUGRType[], Guppy.HUGRType[]
        )
        ql = Guppy.op_qalloc!(b_lml)
        ql = Guppy.op_1q!(b_lml, "X", ql)
        fl = Guppy.emit_ext!(
            b_lml, "tket.qsystem.helios", "LazyMeasureLeaked",
            Guppy.Wire[ql], Guppy.HUGRType[Guppy.HUGRFuture(Guppy.HUGRInt64)];
            ordered = true
        )[1]
        vl = Guppy.op_future_read!(b_lml, fl)
        Guppy.op_result_int!(b_lml, "lm", vl)
        Guppy.finish_dfg!(b_lml, Guppy.Wire[])
        pkg_lml = HUGRPackage(HUGRModule("lml", Guppy.FuncDefn[
            Guppy.FuncDefn(
                "main", "lml", true, true,
                Guppy.HUGRType[], Guppy.HUGRType[], b_lml.dfg
            )
        ]))
        @test is_clifford(pkg_lml)
        @test Dict(
            simulate_stabilizer(pkg_lml; shots = 1)[1]
        )["lm"] == Int64(1)

        b_tqa = Guppy.DFGBuilder(
            Guppy.WireAllocator(), Guppy.HUGRType[], Guppy.HUGRType[]
        )
        opt_q = Guppy.emit_ext!(
            b_tqa, "tket.quantum", "TryQAlloc",
            Guppy.Wire[], Guppy.HUGRType[Guppy.HUGRSum(
                Vector{Guppy.HUGRType}[
                    Guppy.HUGRType[], Guppy.HUGRType[Guppy.HUGRQubit()]
                ]
            )]; ordered = true
        )[1]
        b_tqa.dfg.out_types = Guppy.HUGRType[opt_q.ty]
        Guppy.finish_dfg!(b_tqa, Guppy.Wire[opt_q])
        pkg_tqa = HUGRPackage(HUGRModule("tqa", Guppy.FuncDefn[
            Guppy.FuncDefn(
                "main", "tqa", true, true,
                Guppy.HUGRType[],
                Guppy.HUGRType[opt_q.ty], b_tqa.dfg
            )
        ]))
        @test !is_clifford(pkg_tqa)

        pkg_sym_hel = to_helios(compile(reg_sym_cdf_prog))
        @test is_clifford(pkg_sym_hel; params = Dict("θ" => Float64(π / 2)))
        res_sh = simulate_stabilizer(
            pkg_sym_hel; shots = 100,
            params = Dict("θ" => Float64(π)), rng = MersenneTwister(23)
        )
        @test mean_result(res_sh, "m") == 1.0
        err_sym = try
            simulate_stabilizer(compile(reg_sym_cdf_prog); shots = 1)
            nothing
        catch e
            e
        end
        @test err_sym !== nothing &&
            occursin("missing value for symbolic_angle", sprint(showerror, err_sym))

        # 6. Linear ownership move tracking (slices, tuples, reverse/first, ref)
        @guppy function bad_slice_alias()
            qs = qubits(2)
            sub = qs[1:2]
            h(qs[1])
            discard(sub)
        end
        @test_throws GuppyOwnershipError compile(bad_slice_alias)

        @guppy function bad_tuple_unpack_alias()
            t = (qubit(), qubit())
            a, b = t
            h(t[1])
            discard(a)
            discard(b)
        end
        @test_throws GuppyOwnershipError compile(bad_tuple_unpack_alias)

        @guppy function bad_reverse_alias()
            qs = qubits(2)
            rev = reverse(qs)
            h(qs[1])
            discard(rev)
        end
        @test_throws GuppyOwnershipError compile(bad_reverse_alias)

        @guppy function bad_first_alias()
            qs = qubits(2)
            q = first(qs)
            h(qs[1])
            discard(q)
            discard(qs[2])
        end
        @test_throws GuppyOwnershipError compile(bad_first_alias)

        @guppy function bad_reg_move_alias()
            qs = qubits(2)
            sub = qs
            h(qs[1])
            discard(sub)
        end
        @test_throws GuppyOwnershipError compile(bad_reg_move_alias)

        @guppy function reg_single_eval_ref()
            qs = qubits(2)
            i = 0
            q = qs[(i += 1)]
            discard(q)
            discard(qs[2])
            result("i", i)
        end
        @test Dict(simulate(reg_single_eval_ref; shots = 1)[1])["i"] == 1

        @guppy function reg_tuple_ref_branch(flag::Bool)
            qa = qubit()
            if flag
                x(qa)
            end
            qs = [0, 0]
            if measure(qa)
                qs[1], qs[2] = 1, 2
            end
            result("s", qs[1] + qs[2])
        end
        @test Dict(
            simulate(reg_tuple_ref_branch, true; shots = 1)[1]
        )["s"] == 3
        @test Dict(
            simulate(reg_tuple_ref_branch, false; shots = 1)[1]
        )["s"] == 0

        # 7. Helios peephole fusion & pre-lowering optimize
        pkg_hel_cancel = build_hugr("hel_cancel") do cb
            q0 = alloc_qubit!(cb)
            q1 = alloc_qubit!(cb)
            h!(cb, q0)
            h!(cb, q0)
            zz_max!(cb, q0, q1)
            zz_max!(cb, q0, q1)
            result!(cb, "b", measure!(cb, [q0, q1]))
        end
        pkg_hc_opt = to_helios(pkg_hel_cancel)
        hc_nodes = pkg_hc_opt.mod.functions[1].body.nodes
        @test count(
            nd -> nd isa Guppy.ExtOpNode &&
                nd.extension == "tket.qsystem.helios" &&
                nd.name == "PhasedX",
            hc_nodes
        ) == 0
        @test count(
            nd -> nd isa Guppy.ExtOpNode &&
                nd.extension == "tket.qsystem.helios" &&
                nd.name == "ZZPhase",
            hc_nodes
        ) == 0

        pkg_hel_fuse = build_hugr("hel_fuse") do cb
            q0 = alloc_qubit!(cb)
            q1 = alloc_qubit!(cb)
            phased_x!(cb, q0, 0.3, 0.5)
            phased_x!(cb, q0, 0.4, 0.5)
            zz_phase!(cb, q0, q1, 0.4)
            zz_phase!(cb, q1, q0, 0.3)
            result!(cb, "b", measure!(cb, [q0, q1]))
        end
        pkg_hf_opt = optimize(pkg_hel_fuse)
        hf_nodes = pkg_hf_opt.mod.functions[1].body.nodes
        @test count(
            nd -> nd isa Guppy.ExtOpNode &&
                nd.extension == "tket.qsystem.helios" &&
                nd.name == "PhasedX",
            hf_nodes
        ) == 1
        @test count(
            nd -> nd isa Guppy.ExtOpNode &&
                nd.extension == "tket.qsystem.helios" &&
                nd.name == "ZZPhase",
            hf_nodes
        ) == 1
        @test abs(
            dot(statevector(pkg_hel_fuse), statevector(pkg_hf_opt))
        ) > 1 - 1e-11

        pkg_zz_pi = build_hugr("zz_pi") do cb
            q0 = alloc_qubit!(cb)
            q1 = alloc_qubit!(cb)
            h!(cb, q0)
            h!(cb, q1)
            zz_phase!(cb, q0, q1, Float64(π / 2))
            zz_phase!(cb, q0, q1, Float64(π / 2))
            result!(cb, "b", measure!(cb, [q0, q1]))
        end
        pkg_zz_pi_h = to_helios(pkg_zz_pi)
        zz_nodes = pkg_zz_pi_h.mod.functions[1].body.nodes
        @test count(
            nd -> nd isa Guppy.ExtOpNode &&
                nd.extension == "tket.qsystem.helios" &&
                nd.name == "ZZPhase",
            zz_nodes
        ) == 0
        @test abs(
            dot(statevector(pkg_zz_pi), statevector(pkg_zz_pi_h))
        ) > 1 - 1e-11

        # 8. MPS rank trimming, full Helios lowering & Schur _sqrt_u2
        rng_m = MersenneTwister(24)
        p1 = randn(rng_m, ComplexF64, 1, 2, 8)
        p2 = randn(rng_m, ComplexF64, 8, 2, 8)
        p3 = randn(rng_m, ComplexF64, 8, 2, 8)
        p4 = randn(rng_m, ComplexF64, 8, 2, 1)
        mps_pad = [p1, p2, p3, p4]
        target_pad = zeros(ComplexF64, 16)
        for s1 in 1:2, s2 in 1:2, s3 in 1:2, s4 in 1:2
            val = transpose(p1[1, s1, :]) *
                p2[:, s2, :] * p3[:, s3, :] * p4[:, s4, 1]
            bidx = ((s1 - 1) << 3) | ((s2 - 1) << 2) |
                ((s3 - 1) << 1) | (s4 - 1)
            target_pad[bidx + 1] = val
        end
        target_pad ./= norm(target_pad)
        @test size.(Guppy._right_canonicalize_mps(mps_pad)) ==
            [(1, 2, 2), (2, 2, 4), (4, 2, 2), (2, 2, 1)]
        pkg_pad = mps_to_hugr(mps_pad)
        @test length(pkg_pad.mod.functions[1].body.nodes) < 6000
        @test abs(dot(statevector(pkg_pad), target_pad)) > 1 - 1e-10

        # Zero-padded χ=2 W-state at χ=8 trims directly to O(100) ops
        wp1 = zeros(ComplexF64, 1, 2, 8)
        wp1[1, 1, 2] = sqrt(3 / 4)
        wp1[1, 2, 1] = 0.5
        wp2 = zeros(ComplexF64, 8, 2, 8)
        wp2[1, 1, 1] = 1.0
        wp2[2, 1, 2] = sqrt(2 / 3)
        wp2[2, 2, 1] = 1 / sqrt(3)
        wp3 = zeros(ComplexF64, 8, 2, 8)
        wp3[1, 1, 1] = 1.0
        wp3[2, 1, 2] = sqrt(1 / 2)
        wp3[2, 2, 1] = 1 / sqrt(2)
        wp4 = zeros(ComplexF64, 8, 2, 1)
        wp4[1, 1, 1] = 1.0
        wp4[2, 2, 1] = 1.0
        target_wp = zeros(ComplexF64, 16)
        for idx in (8, 4, 2, 1)
            target_wp[idx + 1] = 0.5
        end
        pkg_wp = mps_to_hugr([wp1, wp2, wp3, wp4])
        @test length(pkg_wp.mod.functions[1].body.nodes) < 200
        @test abs(dot(statevector(pkg_wp), target_wp)) > 1 - 1e-10

        pkg_pad_hel = mps_to_hugr(mps_pad; helios = true)
        @test all(pkg_pad_hel.mod.functions[1].body.nodes) do nd
            if nd isa Guppy.ExtOpNode && nd.extension == "tket.quantum"
                return nd.name == "QAlloc"
            end
            return true
        end
        @test abs(dot(statevector(pkg_pad_hel), target_pad)) > 1 - 1e-10

        W_neg_i = Guppy._sqrt_u2(-Matrix{ComplexF64}(I, 2, 2))
        @test norm(W_neg_i' * W_neg_i - I) < 1e-12
        @test norm(W_neg_i * W_neg_i + I) < 1e-12

        # 9. Noise model (Toffoli + leaked qubits) & local @guppy sibling scope
        b_leak = Guppy.DFGBuilder(
            Guppy.WireAllocator(), Guppy.HUGRType[], Guppy.HUGRType[]
        )
        lq1 = Guppy.op_qalloc!(b_leak)
        lq2 = Guppy.op_qalloc!(b_leak)
        lq3 = Guppy.op_qalloc!(b_leak)
        lq1, lq2, lq3 = Guppy.emit_ext!(
            b_leak, "tket.quantum", "Toffoli",
            Guppy.Wire[lq1, lq2, lq3],
            Guppy.HUGRType[
                Guppy.HUGRQubit(), Guppy.HUGRQubit(), Guppy.HUGRQubit()
            ]
        )
        # Apply X/H after leakage; leaked qubits must remain inert
        lq2 = Guppy.op_1q!(b_leak, "X", lq2)
        lq2 = Guppy.op_1q!(b_leak, "H", lq2)
        for (tag, lw) in (("l1", lq1), ("l2", lq2), ("l3", lq3))
            lf = Guppy.emit_ext!(
                b_leak, "tket.qsystem.helios", "LazyMeasureLeaked",
                Guppy.Wire[lw],
                Guppy.HUGRType[Guppy.HUGRFuture(Guppy.HUGRInt64)];
                ordered = true
            )[1]
            lv = Guppy.op_future_read!(b_leak, lf)
            Guppy.op_result_int!(b_leak, tag, lv)
        end
        Guppy.finish_dfg!(b_leak, Guppy.Wire[])
        pkg_leak = HUGRPackage(HUGRModule("leak_tof", Guppy.FuncDefn[
            Guppy.FuncDefn(
                "main", "leak_tof", true, true,
                Guppy.HUGRType[], Guppy.HUGRType[], b_leak.dfg
            )
        ]))
        res_leak = simulate(
            pkg_leak; shots = 5,
            noise = NoiseModel(p_leak = 1.0), rng = MersenneTwister(25)
        )
        for shot in res_leak
            d = Dict(shot)
            @test d["l1"] == Int64(2)
            @test d["l2"] == Int64(2)
            @test d["l3"] == Int64(2)
        end

        # Verify a leaked qubit does not undergo coherent evolution on X gate
        sv_lk = Guppy.DynamicStatevector()
        qa = Guppy.sv_alloc!(sv_lk)
        push!(sv_lk.leaked, qa.id)
        st_before = copy(sv_lk.state)
        Guppy.sv_apply_1q!(sv_lk, qa, Guppy._SIM_X_T...)
        @test sv_lk.state == st_before

        # Local @guppy sibling and self-recursive calls inside @testset
        @guppy function local_sib_helper(q::Qubit)
            x(q)
        end
        @guppy function local_sib_rec(n::Int)::Int
            if n <= 0
                return 0
            end
            return n + local_sib_rec(n - 1)
        end
        @guppy function local_sib_main()
            q = qubit()
            local_sib_helper(q)
            result("q", measure(q))
            result("sum", local_sib_rec(4))
        end
        d_ls = Dict(simulate(local_sib_main; shots = 1)[1])
        @test d_ls["q"] == true
        @test d_ls["sum"] == 10
    end

    @testset "Package Hygiene" begin
        @test isempty(Test.detect_ambiguities(Guppy))
        @test isempty(Test.detect_unbound_args(Guppy))
    end

end
