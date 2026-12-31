using MPI
using Oceananigans
using JLD2
using CUDA
using ArgParse
using Pkg

include("benchmark_utils.jl")
include("rough_rayleigh_benard_setup.jl")
include("region_timers.jl")

MPI.Init()

# Every mode starts from the same initial condition. "none" runs the unmodified solvers, first and last ("none_repeat").
const MODES = ("none", "coarse", "detailed", "allreduce_barrier", "alltoall_barrier", "none_repeat")

function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table! s begin
      "--grid"
        help = "Grid type: one of $(join(GRID_TYPES, ", "))"
        default = "isotropic"
        range_tester = in(GRID_TYPES)
      "--solver"
        help = "FFT (FFT only) or FFT64 (CG preconditioned by the FFT)"
        range_tester = in(("FFT", "FFT64"))
        required = true
      "--modes"
        help = "Comma-separated list drawn from $(join(MODES, ", "))"
        default = join(MODES, ',')
      "--block"
        help = "N: each GPU gets N³ points, or N/2 × N/2 × 4N on anisotropic and stretched grids"
        arg_type = Int
        default = 448
      "--warmup-steps"
        arg_type = Int
        default = 10
      "--steps"
        arg_type = Int
        default = 20
      "--maxiter"
        help = "Cap on the CG iterations of a pressure solve"
        arg_type = Int
        default = 200
      "--output"
        help = "JLD2 file for the per-step, per-rank timings"
        required = true
      "--cpu"
        help = "Run on CPUs, to test the driver"
        action = :store_true
    end
    return parse_args(s)
end

args = parse_commandline()
grid_type = args["grid"]
N = args["block"]
Nx, Ny, Nz = grid_type == "isotropic" ? (N, N, N) : (N ÷ 2, N ÷ 2, 4N)
nsteps = args["steps"]

comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)
arch = !args["cpu"] ? benchmark_architecture() :
       nranks == 1 ? CPU() : Distributed(CPU(); partition = Partition(x = Equal()), synchronized_communication = false)

gather(values) = MPI.Gather(values, comm; root = 0)
gather_steps(values) = (all_values = gather(vec(values)); rank == 0 ? reshape(all_values, size(values)..., nranks) : nothing)

const UNTIMED = ("none", "none_repeat")

function build_pressure_solver(grid, solver_name, mode, maxiter)
    fft = nonhydrostatic_pressure_solver(grid.underlying_grid, nothing)
    mode in UNTIMED || (fft = TimedFFTSolver{mode != "coarse"}(fft))
    solver = solver_name == "FFT" ? fft : ConjugateGradientPoissonSolver(grid; preconditioner = fft, maxiter)
    return mode in UNTIMED ? solver : TimedPressureSolver(solver)
end

function run_mode(mode)
    grid = setup_grid(arch, grid_type, nranks * Nx, Ny, Nz)
    solver = build_pressure_solver(grid, args["solver"], mode, args["maxiter"])
    model = setup_model(grid, solver; seed = 1234 + rank)
    add_buoyancy_front!(model, nranks * Nx * minimum_xspacing(grid))
    Δt = stable_timestep(grid)

    TIMERS.detailed = !(mode in (UNTIMED..., "coarse"))
    TIMERS.barrier_before = mode == "allreduce_barrier" ? :allreduce : mode == "alltoall_barrier" ? :alltoall : :nothing

    function timed_step!()
        reset_timers!()
        timed(:step) do
            time_step!(model, Δt)
            timed(() -> GC.gc(false), :gc)
        end
        mode in UNTIMED && push!(TIMERS.iterations, solver_iterations(solver))
    end

    for _ in 1:args["warmup-steps"]
        timed_step!()
    end

    seconds = zeros(length(REGIONS), nsteps)
    calls = zeros(Int, length(REGIONS), nsteps)
    iterations = zeros(Int, mode in UNTIMED ? 1 : 3, nsteps) # only the last solve without timers
    MPI.Barrier(comm)
    for n in 1:nsteps
        timed_step!()
        seconds[:, n] = [TIMERS.seconds[region] for region in REGIONS]
        calls[:, n] = [TIMERS.calls[region] for region in REGIONS]
        iterations[:, n] = TIMERS.iterations
    end

    maximum_speed = maximum(abs, model.velocities.w)
    maximum_buoyancy = maximum(abs, model.tracers.b)

    return (; seconds = gather_steps(seconds), calls = gather_steps(calls), iterations = gather_steps(iterations),
            finite = isfinite(maximum_speed) && isfinite(maximum_buoyancy), maximum_speed, maximum_buoyancy)
end

output = args["output"]
rank == 0 && mkpath(dirname(output))

for mode in split(args["modes"], ',')
    key = "$grid_type/$(nranks)gpu/$(args["solver"])/$mode"
    if MPI.bcast(rank == 0 && key_exists(output, key), comm; root = 0)
        rank == 0 && @info "Skipping $key (already measured)"
        continue
    end

    results = run_mode(mode)
    devices = MPI.gather((; host = gethostname(), device = args["cpu"] ? "CPU" : CUDA.name(CUDA.device())), comm; root = 0)

    if rank == 0
        versions = Dict(p.name => string(p.version) for p in values(Pkg.dependencies()) if p.name in ("Oceananigans", "CUDA", "MPI"))
        commit = readchomp(`git rev-parse HEAD`)
        mkpidlock(output * ".lock"; stale_age = 60) do
            jldopen(output, "a") do file
                file[key] = (; results..., regions = REGIONS, block = (Nx, Ny, Nz), maxiter = args["maxiter"], devices, versions,
                             commit, julia = string(VERSION), mpi = MPI.Get_library_version(), job = get(ENV, "SLURM_JOB_ID", ""))
            end
        end
        capped = args["solver"] == "FFT64" && any(>=(args["maxiter"]), results.iterations)
        @info "$key: finite = $(results.finite), CG iterations per solve $(extrema(results.iterations)), reached maxiter: $capped"
    end

    GC.gc()
    CUDA.functional() && CUDA.reclaim()
end
