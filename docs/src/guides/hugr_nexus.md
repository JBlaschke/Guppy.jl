# HUGR Format & QNexus.jl

## Envelope Format & Extension Bundling

`Guppy.jl` emits standard ASCII HUGR envelopes using
`EnvelopeFormat.S_EXPRESSION_WITH_EXTS` (10-byte header `HUGRiHJv)@`). Only the
transitive closure of extensions actually referenced by a compiled program is
bundled into the envelope:

- `tket.quantum` (0.3.0)
- `tket.rotation` (0.2.0)
- `tket.measurement` (0.1.0)
- `tket.result` (0.2.0)
- `tket.qsystem.helios` (0.6.0)
- `tket.futures` (0.2.0)
- `tket.global_phase` (0.1.0)

## Validation, Serialization & Inspection

Every compiled [`HUGRPackage`](@ref) is validated automatically by
[`validate`](@ref), which checks entrypoint existence, call signatures, wire
scoping, port types, linear ownership, and CFG connectivity (throwing
[`HUGRValidationError`](@ref) on failure).

Serialize or inspect a package using:

- [`to_sexp`](@ref) / [`from_sexp`](@ref): `hugr-model` S-expression body
  (debugging & round-tripping).
- [`to_str`](@ref) / [`from_str`](@ref): full ASCII envelope string.
- [`to_bytes`](@ref) / [`from_bytes`](@ref): raw `Vector{UInt8}` envelope bytes.
- [`to_base64`](@ref): Base64-encoded envelope string.
- [`write_hugr`](@ref) / [`read_hugr`](@ref) / [`read_hugr_header`](@ref):
  file I/O, deserialization, and header inspection.
- [`optimize`](@ref) / [`to_helios`](@ref): pure-Julia peephole optimization
  and Quantinuum Helios native lowering passes.

```@example hugr_ser
using Guppy

pkg = build_hugr("bell") do cb
    q0 = alloc_qubit!(cb)
    q1 = alloc_qubit!(cb)
    h!(cb, q0)
    cx!(cb, q0, q1)
    result!(cb, "c0", measure!(cb, q0))
    result!(cb, "c1", measure!(cb, q1))
end

validate(pkg)
bytes = to_bytes(pkg)
b64 = to_base64(pkg)
sexp = to_sexp(pkg)

(
    header      = read_hugr_header(bytes),
    env_bytes   = length(bytes),
    base64_len  = length(b64),
    sexp_prefix = first(sexp, 48)
)
```

## Quantinuum Nexus (`QNexus.jl`) Contract

[`nexus_upload_payload`](@ref) builds the JSON:API request body expected by
Quantinuum Nexus `POST /api/hugr/v1beta2`:

```@example hugr_nexus
using Guppy

pkg = build_hugr("bell_nexus") do cb
    q = alloc_qubit!(cb)
    h!(cb, q)
    result!(cb, "b", measure!(cb, q))
end

payload = nexus_upload_payload(
    pkg;
    name        = "bell_v1",
    project_id  = "00000000-0000-0000-0000-000000000000",
    description = "Compiled natively with Guppy.jl"
)

data = payload["data"]
attrs = data["attributes"]
(
    type       = data["type"],
    name       = attrs["name"],
    b64_length = length(attrs["contents"])
)
```

When implementing **`QNexus.jl`** on top of `Guppy.jl`:

1. Authenticate against Nexus (`/auth/...`) to obtain Bearer/cookie tokens.
2. `POST /api/hugr/v1beta2` with `nexus_upload_payload(pkg; name, project_id)`
   to receive a `HUGRRef` UUID.
3. `POST /api/jobs/v1beta3` with the `HUGRRef` UUID and a `HeliosConfig`
   (`Helios-1`, `Helios-1E`, `Helios-1SC`, etc.) to execute shots.
4. Poll job status and fetch `QsysResult` tagged shot streams matching your
   `result("tag", ...)` calls.
