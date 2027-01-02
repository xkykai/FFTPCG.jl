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
# "isolated" times single operations outside the model.
const MODES = ("none", "coarse", "detailed", "allreduce_barrier", "alltoall_barrier", "all_barriers", "none_repeat", "isolated")

function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table! s begin
      "--scaling"
        help = "weak (one block per GPU) or strong (one block split between the GPUs)"
        range_tester = in(("weak", "strong"))
        required = true
      "--grids"
        help = "Comma-separated list drawn from $(join(GRID_TYPES, ", "))"
        default = "isotropic"
      "--solvers"
        help = "Comma-separated list drawn from FFT, FFT64, FFT32, no"
        required = true
      "--modes"
        help = "Comma-separated list drawn from $(join(MODES, ", "))"
        default = "none,coarse,detailed,allreduce_barrier,alltoall_barrier,none_repeat"
      "--block"
        help = "N: a block has N³ points, or N/2 × N/2 × 4N on anisotropic and stretched grids"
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
      "--sample-every"
        help = "Time one in this many CG iterations, scaled up to all of them"
        arg_type = Int
        default = 1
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
strong = args["scaling"] == "strong"
nsteps = args["steps"]

comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)
arch = !args["cpu"] ? benchmark_architecture() :
       nranks == 1 ? CPU() : Distributed(CPU(); partition = Partition(x = Equal()), synchronized_communication = false)

host_staged = DistributedComputations.stages_communication_through_host(arch)
rank == 0 && @info "MPI messages staged through host memory: $host_staged"

gather_ranks(values) = (all_values = MPI.Gather(vec(values), comm; root = 0); rank == 0 ? reshape(all_values, size(values)..., nranks) : nothing)

const UNTIMED = ("none", "none_repeat")

function global_size(grid_type)
    N = args["block"]
    Nx, Ny, Nz = grid_type == "isotropic" ? (N, N, N) : (N ÷ 2, N ÷ 2, 4N)
    return strong ? (Nx, Ny, Nz) : (nranks * Nx, Ny, Nz)
end

function build_fft(grid, solver_name)
    fft_grid = solver_name == "FFT32" ? with_number_type(Float32, grid.underlying_grid) : grid.underlying_grid
    return nonhydrostatic_pressure_solver(fft_grid, nothing)
end

function build_pressure_solver(grid, solver_name, mode)
    timed_regions = !(mode in UNTIMED)
    if solver_name == "no"
        fft = timed_regions && mode != "coarse" ? TimedIdentity() : nothing
    else
        fft = build_fft(grid, solver_name)
        timed_regions && (fft = TimedFFTSolver{mode != "coarse"}(fft))
    end
    solver = solver_name == "FFT" ? fft : ConjugateGradientPoissonSolver(grid; preconditioner = fft, maxiter = args["maxiter"])
    return timed_regions ? TimedPressureSolver(solver) : solver
end

function run_mode(grid_type, solver_name, mode)
    Nx, Ny, Nz = global_size(grid_type)
    grid = setup_grid(arch, grid_type, Nx, Ny, Nz)
    solver = build_pressure_solver(grid, solver_name, mode)
    model = strong ? setup_model(grid, solver; global_size = (Nx, Ny, Nz)) : setup_model(grid, solver; seed = 1234 + rank)
    add_buoyancy_front!(model, Nx * minimum_xspacing(grid))
    Δt = stable_timestep(grid)

    TIMERS.detailed = !(mode in (UNTIMED..., "coarse"))
    TIMERS.barrier_before = mode == "allreduce_barrier" ? :allreduce :
                            mode == "alltoall_barrier" ? :alltoall :
                            mode == "all_barriers" ? :all : :nothing
    TIMERS.sample_every = args["sample-every"]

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

    return (; seconds = gather_ranks(seconds), calls = gather_ranks(calls), iterations = gather_ranks(iterations),
            finite = isfinite(maximum_speed) && isfinite(maximum_buoyancy), maximum_speed, maximum_buoyancy)
end

"""
    time_isolated_operations(grid_type, solver_name; repetitions = 100, warmup = 10)

Seconds, by repetition and rank, of one FFT solve, one halo exchange of a CG field and one in-place
Allreduce of the four sums CG reduces, each started from an `MPI.Barrier`.
"""
function time_isolated_operations(grid_type, solver_name; repetitions = 100, warmup = 10)
    grid = setup_grid(arch, grid_type, global_size(grid_type)...)
    p = CenterField(grid)
    set!(p, (x, y, z) -> x - y + z)
    sums = zeros(grid, 4)

    function time_operation(operation!)
        seconds = zeros(repetitions)
        for n in 1-warmup:repetitions
            synchronize_device()
            MPI.Barrier(comm)
            t₀ = time_ns()
            operation!()
            synchronize_device()
            n > 0 && (seconds[n] = (time_ns() - t₀) * 1e-9)
        end
        return gather_ranks(seconds)
    end

    if solver_name == "no"
        fft = nothing
    else
        solver = build_fft(grid, solver_name)
        Solvers.compute_preconditioner_rhs!(solver, p)
        fft = time_operation(() -> solve!(p, solver))
    end

    halo = time_operation(() -> fill_halo_regions!(p))
    allreduce = time_operation(() -> all_reduce!(+, sums, arch))
    west_buffer = p.communication_buffers isa Nothing ? nothing : p.communication_buffers.west
    east_buffer = p.communication_buffers isa Nothing ? nothing : p.communication_buffers.east
    halo_bytes = sum(buffer -> hasproperty(buffer, :send) ? sizeof(buffer.send) : 0, (west_buffer, east_buffer))
    return (; fft, halo, allreduce, halo_bytes)
end

output = args["output"]
rank == 0 && mkpath(dirname(output))

for grid_type in split(args["grids"], ','), solver_name in split(args["solvers"], ','), mode in split(args["modes"], ',')
    key = "$grid_type/$(nranks)gpu/$solver_name/$mode"
    if MPI.bcast(rank == 0 && key_exists(output, key), comm; root = 0)
        rank == 0 && @info "Skipping $key (already measured)"
        continue
    end

    results = mode == "isolated" ? time_isolated_operations(grid_type, solver_name) : run_mode(grid_type, solver_name, mode)
    devices = MPI.gather((; host = gethostname(), device = args["cpu"] ? "CPU" : CUDA.name(CUDA.device())), comm; root = 0)

    if rank == 0
        versions = Dict(p.name => string(p.version) for p in values(Pkg.dependencies()) if p.name in ("Oceananigans", "CUDA", "MPI"))
        commit = readchomp(`git rev-parse HEAD`)
        mkpidlock(output * ".lock"; stale_age = 60) do
            jldopen(output, "a") do file
                file[key] = (; results..., regions = REGIONS, scaling = args["scaling"], global_size = global_size(grid_type),
                             maxiter = args["maxiter"], sample_every = args["sample-every"], devices, versions,
                             commit, julia = string(VERSION), mpi = MPI.Get_library_version(), host_staged,
                             job = get(ENV, "SLURM_JOB_ID", get(ENV, "PBS_JOBID", "")))
            end
        end
        summary = mode == "isolated" ? "done" : "finite = $(results.finite), CG iterations per solve $(extrema(results.iterations)), " *
                                                "reached maxiter: $(any(>=(args["maxiter"]), results.iterations))"
        @info "$key: $summary"
    end

    GC.gc()
    CUDA.functional() && CUDA.reclaim()
end
