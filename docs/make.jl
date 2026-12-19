using Documenter
using Guppy

DocMeta.setdocmeta!(Guppy, :DocTestSetup, :(using Guppy); recursive = true)

makedocs(;
    modules   = [Guppy],
    sitename  = "Guppy.jl",
    authors   = "Johannes Blaschke",
    repo      = Documenter.Remotes.GitHub("JBlaschke", "Guppy.jl"),
    checkdocs = :exports,
    format    = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical  = "https://JBlaschke.github.io/Guppy.jl",
        edit_link  = "main",
        assets     = String[]
    ),
    pages = [
        "Home" => "index.md",
        "Guides" => [
            "Getting Started"             => "guides/getting_started.md",
            "Language & Linear Ownership" => "guides/language.md",
            "Sturm.jl-Style Syntax"       => "guides/sturm.md",
            "VQE, MPS & Helios"           => "guides/vqe_mps_helios.md",
            "HUGR Format & QNexus.jl"     => "guides/hugr_nexus.md"
        ],
        "API Reference" => "api.md"
    ]
)

deploydocs(;
    repo         = "github.com/JBlaschke/Guppy.jl.git",
    devbranch    = "main",
    push_preview = true
)
