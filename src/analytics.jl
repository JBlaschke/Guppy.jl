# Exact Shot-Free Statevector, Pauli Expectation & Parameter-Shift Gradients
# Pure Julia using stdlib LinearAlgebra — accelerates hybrid VQE/QAOA workflows.

function _extract_unitary_statevector(
            pkg::HUGRPackage, params::Dict{String,Float64}
        )::DynamicStatevector
    validate(pkg)
    funcs = Dict{String,FuncDefn}(f.sym => f for f in pkg.mod.functions)
    ep_idx = findfirst(f -> f.entrypoint, pkg.mod.functions)
    ep_idx === nothing && error("HUGRPackage has no entrypoint function")
    ep = pkg.mod.functions[ep_idx]
    env_sz = max(max_wire_id(pkg), 1)
    rng = Random.MersenneTwister(0)

    sv = DynamicStatevector()
    ctx = SimContext(
        sv, funcs, rng, Pair{String,Any}[];
        params = params, noise = nothing, env_size = env_sz
    )
    env = Vector{Any}(undef, env_sz)
    nodes = ep.body.nodes
    for (i, nd) in enumerate(nodes)
        if _is_stochastic_op(nd, funcs)
            if _is_terminal_measurement_suffix(nodes, i)
                return sv
            end
            error(
                "statevector/expectation requires a deterministic unitary " *
                "circuit with at most terminal measurements (found $(typeof(nd)) " *
                "before end of circuit)"
            )
        end
        _eval_node!(ctx, nd, env)
    end
    return sv
end

function _reorder_big_endian(sv::DynamicStatevector)::Vector{ComplexF64}
    n = sv.n_qubits
    n == 0 && return copy(sv.state)
    # In DynamicStatevector, qubit 1 (first allocated) is at bit pos 0 (LSB).
    # In big-endian order, qubit 1 is MSB (bit n - 1).
    out = similar(sv.state)
    n_amp = length(sv.state)
    @inbounds for idx in 0:(n_amp - 1)
        be_idx = 0
        for p in 0:(n - 1)
            if (idx & (1 << p)) != 0
                be_idx |= 1 << (n - 1 - p)
            end
        end
        out[be_idx + 1] = sv.state[idx + 1]
    end
    return out
end

"""
    statevector(pkg::HUGRPackage; params = Dict(), big_endian = true) -> Vector{ComplexF64}
    statevector(f::GuppyFunction, args...; params = Dict(), big_endian = true)

Compute the exact shot-free statevector of a deterministic unitary circuit (with
at most terminal measurements). When `big_endian == true` (default), qubit 1 is
the most significant bit — matching `kron` and [`bitstring_counts`](@ref).
"""
function statevector(
            pkg::HUGRPackage;
            params::AbstractDict = Dict{String,Float64}(),
            big_endian::Bool     = true
        )::Vector{ComplexF64}
    pmap = _normalize_params(params)
    sv = _extract_unitary_statevector(pkg, pmap)
    return big_endian ? _reorder_big_endian(sv) : copy(sv.state)
end

function statevector(
            gf::GuppyFunction, args...;
            params::AbstractDict = Dict{String,Float64}(),
            big_endian::Bool     = true
        )::Vector{ComplexF64}
    return statevector(
        compile(gf, args...); params = params, big_endian = big_endian
    )
end

# Matrix-free O(2^n) exact expectation value ⟨ψ|P|ψ⟩ (big-endian ψ)
function _pauli_expval(
            psi::Vector{ComplexF64}, pauli::AbstractString
        )::Float64
    pstr = uppercase(String(pauli))
    n = length(pstr)
    length(psi) == (1 << n) || throw(ArgumentError(
        "Pauli string length ($n) does not match statevector size " *
        "($(length(psi)) = 2^$(trailing_zeros(length(psi))))"
    ))

    x_mask  = 0
    yz_mask = 0
    y_count = 0
    for (q, ch) in enumerate(pstr)
        bit = 1 << (n - q)
        if ch == 'I'
            continue
        elseif ch == 'X'
            x_mask |= bit
        elseif ch == 'Y'
            x_mask  |= bit
            yz_mask |= bit
            y_count += 1
        elseif ch == 'Z'
            yz_mask |= bit
        else
            throw(ArgumentError(
                "Invalid Pauli character $(repr(ch)) in $(repr(pauli)); " *
                "expected I, X, Y, or Z"
            ))
        end
    end

    # P |k⟩ = i^(y_count) * (-1)^count_ones(k & yz_mask) |k ⊻ x_mask⟩
    y_phase = im^y_count
    total = 0.0 + 0.0im
    n_amp = length(psi)
    @inbounds for k in 0:(n_amp - 1)
        parity = isodd(count_ones(k & yz_mask)) ? -1.0 : 1.0
        target = xor(k, x_mask)
        total += conj(psi[target + 1]) * (parity * y_phase) * psi[k + 1]
    end
    return real(total)
end

function _eval_hamiltonian_expval(
            psi::Vector{ComplexF64}, hamiltonian
        )::Float64
    if hamiltonian isa AbstractString
        return _pauli_expval(psi, hamiltonian)
    end
    total = 0.0
    for term in hamiltonian
        if term isa Pair
            a, b = term.first, term.second
            if a isa AbstractString
                total += real(b) * _pauli_expval(psi, a)
            else
                total += real(a) * _pauli_expval(psi, b)
            end
        elseif term isa Tuple && length(term) == 2
            a, b = term
            if a isa AbstractString
                total += real(b) * _pauli_expval(psi, a)
            else
                total += real(a) * _pauli_expval(psi, b)
            end
        else
            throw(ArgumentError(
                "Unsupported Hamiltonian term $(repr(term)); expected " *
                "`coeff => pauli_str`, `pauli_str => coeff`, or `(coeff, pauli_str)`"
            ))
        end
    end
    return total
end

"""
    expectation(pkg::HUGRPackage, hamiltonian; params = Dict()) -> Float64
    expectation(f::GuppyFunction, args..., hamiltonian; ...) -> Float64

Compute the exact shot-free expectation value `real(⟨ψ|H|ψ⟩)` for a Pauli
string (e.g. `"ZZ"`) or a weighted sum of Pauli terms (vector of
`pauli => coeff` pairs or `(coeff, pauli)` tuples) in `O(2^n)` time.
"""
function expectation(
            pkg::HUGRPackage, hamiltonian;
            params::AbstractDict = Dict{String,Float64}()
        )::Float64
    psi = statevector(pkg; params = params, big_endian = true)
    return _eval_hamiltonian_expval(psi, hamiltonian)
end

function expectation(
            gf::GuppyFunction, args::Vararg{Any};
            params::AbstractDict = Dict{String,Float64}()
        )::Float64
    length(args) >= 1 || throw(ArgumentError(
        "expectation(gf, args..., hamiltonian) requires a Hamiltonian"
    ))
    comp_args = args[1:(end - 1)]
    hamiltonian = args[end]
    return expectation(compile(gf, comp_args...), hamiltonian; params = params)
end

"""
    parameter_shift_gradient(f::GuppyFunction, θ, hamiltonian; shift = π/2) -> Vector{Float64}
    parameter_shift_gradient(pkg::HUGRPackage, param_names, θ, hamiltonian; shift = π/2) -> Vector{Float64}

Compute the exact analytical gradient of `expectation(..., hamiltonian)` with
respect to variational parameters `θ` using the parameter-shift rule. The
`HUGRPackage` overload binds [`SymbolicAngle`](@ref) parameters via `params`
without recompiling the circuit.
"""
function parameter_shift_gradient(
            gf::GuppyFunction, θ::AbstractVector{<:Real}, hamiltonian;
            shift::Real = π / 2
        )::Vector{Float64}
    n = length(θ)
    grad = Vector{Float64}(undef, n)
    scale = 0.5 / sin(Float64(shift))
    θ_buf = Float64.(θ)
    for k in 1:n
        orig = θ_buf[k]
        θ_buf[k] = orig + Float64(shift)
        ep = expectation(compile(gf, θ_buf), hamiltonian)
        θ_buf[k] = orig - Float64(shift)
        em = expectation(compile(gf, θ_buf), hamiltonian)
        θ_buf[k] = orig
        grad[k] = scale * (ep - em)
    end
    return grad
end

function parameter_shift_gradient(
            pkg::HUGRPackage,
            param_names::AbstractVector{<:AbstractString},
            θ::AbstractVector{<:Real},
            hamiltonian;
            shift::Real = π / 2
        )::Vector{Float64}
    length(param_names) == length(θ) || throw(ArgumentError(
        "param_names length ($(length(param_names))) != θ length " *
        "($(length(θ)))"
    ))
    n = length(θ)
    grad = Vector{Float64}(undef, n)
    scale = 0.5 / sin(Float64(shift))
    pmap = Dict{String,Float64}(
        String(nm) => Float64(val) for (nm, val) in zip(param_names, θ)
    )
    for k in 1:n
        key = String(param_names[k])
        orig = pmap[key]
        pmap[key] = orig + Float64(shift)
        ep = expectation(pkg, hamiltonian; params = pmap)
        pmap[key] = orig - Float64(shift)
        em = expectation(pkg, hamiltonian; params = pmap)
        pmap[key] = orig
        grad[k] = scale * (ep - em)
    end
    return grad
end
