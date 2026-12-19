# Example 2: Hybrid Quantum-HPC VQE (Transverse-Field Ising Model)
#
# Compiles parameterized @guppy ansatz circuits natively in Julia at every
# optimizer iteration — zero Python overhead — producing Quantinuum Nexus-ready
# HUGR packages.

using Guppy
using LinearAlgebra
using Random

# 2-qubit Transverse-Field Ising Hamiltonian: H = -J Z₁Z₂ - h (X₁ + X₂)
const J_COUP = 1.0
const H_FIELD = 0.7

# Exact ground state energy for verification
function exact_tfim_ground_energy(J::Float64, h::Float64)
    I2 = [1.0 0.0; 0.0 1.0]
    X  = [0.0 1.0; 1.0 0.0]
    Z  = [1.0 0.0; 0.0 -1.0]
    H = -J * kron(Z, Z) - h * (kron(X, I2) + kron(I2, X))
    return minimum(eigvals(Symmetric(H)))
end

# Hardware-efficient real-amplitude VQE ansatz parameterized by host
# Vector{Float64}.
@guppy function tfim_vqe_circuit(θ::Vector{Float64}, basis::String)
    qs = qubits(2)

    # Layer 1: Y rotations + CNOT entangler + Layer 2 Y rotations
    # (exact for real TFIM ground state)
    ry(qs[1], θ[1])
    ry(qs[2], θ[2])
    qs[2] ⊻= qs[1]
    ry(qs[1], θ[3])
    ry(qs[2], θ[4])

    # Basis rotation before measurement ("ZZ" or "XX")
    if basis == "XX"
        h(qs[1])
        h(qs[2])
    end

    result("bits", measure(qs))
end

# Evaluate ⟨H⟩ via compiled HUGR packages
# (swap `simulate` for `QNexus.execute` on Helios!)
function vqe_energy(θ::Vector{Float64}; shots::Int = 2000, seed::Int = 7)
    rng = MersenneTwister(seed)
    pkg_zz = compile(tfim_vqe_circuit, θ, "ZZ")
    pkg_xx = compile(tfim_vqe_circuit, θ, "XX")

    res_zz = simulate(pkg_zz; shots = shots, rng = rng)
    res_xx = simulate(pkg_xx; shots = shots, rng = rng)

    # ⟨Z₁Z₂⟩ is the 2-qubit bitstring parity
    e_zz = z_expectation(res_zz, "bits")

    # ⟨X₁⟩ and ⟨X₂⟩ from the X-basis shots
    e_x1 = mean_result_bit(res_xx, "bits", 1)
    e_x2 = mean_result_bit(res_xx, "bits", 2)

    return -J_COUP * e_zz - H_FIELD * (e_x1 + e_x2)
end

function mean_result_bit(res::SimulationResult, tag::String, idx::Int)
    total = 0.0
    for shot in res.shots
        for (k, v) in shot
            if k == tag
                total += (Bool(v[idx]) ? -1.0 : 1.0)
            end
        end
    end
    return total / length(res)
end

function main()
    exact_E0 = exact_tfim_ground_energy(J_COUP, H_FIELD)
    println("Exact TFIM ground energy E₀ = ", round(exact_E0; digits = 4))

    # Pure-Julia parameter-shift gradient descent loop
    θ = [0.3, 0.3, 0.2, 0.2]
    lr = 0.25
    for step in 1:20
        E = vqe_energy(θ; shots = 4000, seed = 100 + step)
        grad = zeros(length(θ))
        for k in eachindex(θ)
            θp = copy(θ)
            θp[k] += π / 2
            θm = copy(θ)
            θm[k] -= π / 2
            ep = vqe_energy(θp; shots = 2000, seed = 200 + k)
            em = vqe_energy(θm; shots = 2000, seed = 300 + k)
            grad[k] = 0.5 * (ep - em)
        end
        θ .-= lr .* grad
        if step == 1 || step % 5 == 0
            println("  step $(lpad(step, 2)): E = $(round(E; digits = 4))")
        end
    end
    final_E = vqe_energy(θ; shots = 8000, seed = 999)
    println(
        "Final VQE energy = ", round(final_E; digits = 4),
        " (exact: ", round(exact_E0; digits = 4), ")"
    )

    # Show Nexus-ready payload for the optimal circuit
    opt_pkg = compile(tfim_vqe_circuit, θ, "ZZ")
    payload = nexus_upload_payload(
        opt_pkg;
        name       = "tfim_vqe_opt",
        project_id = "00000000-0000-0000-0000-000000000000"
    )
    b64_len = length(payload["data"]["attributes"]["contents"])
    println(
        "Ready for QNexus POST /api/hugr/v1beta2: base64 length = ", b64_len
    )
end

main()
