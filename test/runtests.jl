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
    end

end
