# Hardware Noise Models for Local Pure-Julia HUGR Simulation

"""
    NoiseModel(; p1q=0.0, p2q=0.0, p_meas=0.0, p_reset=0.0, p_leak=0.0, p_dephase=0.0)

Stochastic Pauli + readout + reset + leakage noise model for [`simulate`](@ref):
- `p1q`: 1-qubit depolarizing error probability per 1-qubit gate
- `p2q`: 2-qubit depolarizing error probability per 2-qubit gate
- `p_meas`: bit-flip readout error probability per measurement
- `p_reset`: bit-flip error probability after `Reset` / `LazyMeasureReset`
- `p_leak`: probability a qubit leaks out of the computational subspace per
  2-qubit gate (detected as `2` by `tket.qsystem.helios.LazyMeasureLeaked`)
- `p_dephase`: pure Z-dephasing probability per 1-qubit gate
"""
struct NoiseModel
    p1q::Float64
    p2q::Float64
    p_meas::Float64
    p_reset::Float64
    p_leak::Float64
    p_dephase::Float64

    function NoiseModel(
                p1q::Real, p2q::Real, p_meas::Real,
                p_reset::Real, p_leak::Real, p_dephase::Real
            )
        for (nm, val) in (
            (:p1q, p1q), (:p2q, p2q), (:p_meas, p_meas),
            (:p_reset, p_reset), (:p_leak, p_leak), (:p_dephase, p_dephase)
        )
            if !(0.0 <= Float64(val) <= 1.0)
                throw(ArgumentError(
                    "NoiseModel parameter `$nm` must be in [0, 1], got $val"
                ))
            end
        end
        return new(
            Float64(p1q), Float64(p2q), Float64(p_meas),
            Float64(p_reset), Float64(p_leak), Float64(p_dephase)
        )
    end
end

function NoiseModel(;
            p1q::Real       = 0.0,
            p2q::Real       = 0.0,
            p_meas::Real    = 0.0,
            p_reset::Real   = 0.0,
            p_leak::Real    = 0.0,
            p_dephase::Real = 0.0
        )
    return NoiseModel(p1q, p2q, p_meas, p_reset, p_leak, p_dephase)
end

"""
    HeliosNoiseModel(; p1q=2e-5, p2q=1e-3, p_meas=1e-3, p_reset=1e-3, p_leak=2e-4, p_dephase=0.0)

Construct a [`NoiseModel`](@ref) with representative Quantinuum Helios error
rates for pre-flight local simulation before submitting jobs via `QNexus.jl`.
"""
function HeliosNoiseModel(;
            p1q::Real       = 2e-5,
            p2q::Real       = 1e-3,
            p_meas::Real    = 1e-3,
            p_reset::Real   = 1e-3,
            p_leak::Real    = 2e-4,
            p_dephase::Real = 0.0
        )
    return NoiseModel(p1q, p2q, p_meas, p_reset, p_leak, p_dephase)
end

function Base.show(io::IO, nm::NoiseModel)
    print(
        io,
        "NoiseModel(p1q=$(nm.p1q), p2q=$(nm.p2q), p_meas=$(nm.p_meas), " *
        "p_reset=$(nm.p_reset), p_leak=$(nm.p_leak), " *
        "p_dephase=$(nm.p_dephase))"
    )
end
