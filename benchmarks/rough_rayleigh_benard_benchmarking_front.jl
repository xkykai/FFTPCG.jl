using Oceananigans
using JLD2
using CUDA
using ArgParse
using Random

include("benchmark_utils.jl")
include("rough_rayleigh_benard_setup.jl")

function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table! s begin
      "--grid"
        help = "Grid type: one of $(join(GRID_TYPES, ", "))"
        default = "isotropic"
        range_tester = in(GRID_TYPES)
      "--layout"
        help = "Layout: square (Nx × Nx points) or strip (Nx × 32 points, Nx × 16 for anisotropic and stretched grids), defaulting to both"
        range_tester = in(("square", "strip"))
      "--nx"
        help = "Points in x, defaulting to the whole sweep"
        arg_type = Int
      "--preconditioners"
        help = "Comma-separated list drawn from $(join(PRECONDITIONERS, ", "))"
        default = join(PRECONDITIONERS, ',')
      "--warmup-steps"
        help = "Time steps taken before timing starts"
        arg_type = Int
        default = 10
      "--steps"
        help = "Time steps timed"
        arg_type = Int
        default = 20
      "--output"
        help = "Path of the JLD2 output file (one per grid type), defaulting to one named after the GPU and grid in ./reports/"
    end
    return parse_args(s)
end

args = parse_commandline()
grid_type = args["grid"]
preconditioners = split(args["preconditioners"], ',')

arch = GPU()

Nx_max, _, Nz = gpu_block_size(grid_type)

if grid_type == "isotropic"
    square_sides = (32, 64, 128, 256, 512, 600)
    strip_lengths, strip_width = (128, 512, 2048, 8192, 11250), 32
else
    square_sides = (32, 64, 128, 256, 300)
    strip_lengths, strip_width = (64, 256, 1024, 4096, 5625), 16
end

sizes = (square = [(Nx, Nx, Nz) for Nx in square_sides if Nx ≤ Nx_max],
         strip = [(Nx, strip_width, Nz) for Nx in strip_lengths])
layouts = isnothing(args["layout"]) ? ("square", "strip") : (args["layout"],)

warmup_nsteps = args["warmup-steps"]
nsteps = args["steps"]

FILE_PATH = something(args["output"],
                      joinpath("./reports/", "single_front_$(gpu_model())$(output_suffix(grid_type)).jld2"))
mkpath(dirname(FILE_PATH))

for layout in layouts, (Nx, Ny, Nz) in sizes[Symbol(layout)], precond_name in preconditioners
    isnothing(args["nx"]) || Nx == args["nx"] || continue

    if key_exists(FILE_PATH, "$layout/$Nx/times/$(precond_name)")
        @info "Skipping $precond_name for the $layout with Nx = $Nx (already benchmarked)"
        continue
    end
    @info "Benchmarking $precond_name for the $layout with Nx = $Nx"

    grid = setup_grid(arch, grid_type, Nx, Ny, Nz)
    model = setup_model(grid, build_solver(grid, precond_name))

    # Buoyancy front across the whole domain, so the flow has structure at the domain scale
    Lx = Nx * minimum_xspacing(grid)
    Random.seed!(1234)
    set!(model, b = (x, y, z) -> rand() * 1e-2 - z + 0.5 + tanh((x - Lx / 2) / (Lx / 20)) / 4)

    results = benchmark_time_steps!(model, stable_timestep(grid), nsteps; warmup=warmup_nsteps)
    save_benchmark!(FILE_PATH, results, precond_name; prefix="$layout/$Nx/")

    grid = nothing
    model = nothing
    GC.gc()
    CUDA.reclaim()
end
