using CUDA
using MPI
using Oceananigans
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: architecture, child_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.DistributedComputations: DistributedComputations, Distributed, TransposableField, all_reduce!, alltoall_transpose!
using Oceananigans.Fields: local_dot!
using Oceananigans.Models.NonhydrostaticModels: NonhydrostaticModels, compute_source_term!, solve_for_pressure!
using Oceananigans.Solvers: Solvers, ConjugateGradientSolver, VolumeInverseNorm, ZeroMeanGaugeCondition,
                            compute_preconditioner_rhs!, compute_symmetric_laplacian!, iterate!, iterating, launch_columns!,
                            number_of_active_cells, precondition!, reduce_partial_sums!, solve!, volume_inverse_weighted
using Oceananigans.Utils: launch!

# The timed `iterate!` below repeats the statements of the fused iteration in this version
pkgversion(Oceananigans) == v"0.121.0" || error("region_timers.jl requires Oceananigans 0.121.0")

const REGIONS = (:step, :gc, :pressure, :fft, :transpose, :alltoall, :alltoall_wait, :allreduce, :allreduce_wait, :local_sum,
                 :halo, :halo_wait, :preconditioner_rhs, :search_direction, :laplacian_with_sums, :update_with_sums, :readback)

mutable struct RegionTimers
    detailed :: Bool
    barrier_before :: Symbol # :allreduce, :alltoall, :all or :nothing
    sample_every :: Int # one in this many CG iterations is timed and stands for the others
    active :: Bool
    seconds :: Dict{Symbol, Float64}
    calls :: Dict{Symbol, Int}
    iterations :: Vector{Int} # CG iterations of every solve in the step
end

const TIMERS = RegionTimers(false, :nothing, 1, true, Dict(r => 0.0 for r in REGIONS), Dict(r => 0 for r in REGIONS), Int[])

function reset_timers!()
    map!(zero, values(TIMERS.seconds))
    map!(zero, values(TIMERS.calls))
    empty!(TIMERS.iterations)
    return nothing
end

synchronize_device() = CUDA.functional() && CUDA.synchronize()

function timed(f, region)
    TIMERS.active || return f()
    synchronize_device()
    t₀ = time_ns()
    result = f()
    synchronize_device()
    TIMERS.seconds[region] += (time_ns() - t₀) * 1e-9
    TIMERS.calls[region] += 1
    return result
end

function timed_barrier(region, comm)
    TIMERS.barrier_before in (region, :all) && timed(() -> MPI.Barrier(comm), Symbol(region, :_wait))
    return nothing
end

"""
    TimedPressureSolver(solver)

Pressure solver that charges the whole of `solve_for_pressure!` to `:pressure`.
"""
struct TimedPressureSolver{S}
    solver :: S
end

function NonhydrostaticModels.solve_for_pressure!(pressure, timed_solver::TimedPressureSolver, free_surface, Ũ, Δt)
    timed(() -> solve_for_pressure!(pressure, timed_solver.solver, free_surface, Ũ, Δt), :pressure)
    push!(TIMERS.iterations, solver_iterations(timed_solver.solver))
    return pressure
end

"""
    TimedFFTSolver{D}(solver)

FFT solver, used as a pressure solver or as a CG preconditioner, that charges its `solve!` to `:fft`.
With `D = true`, a conjugate gradient solver it preconditions also times the parts of its iteration.
"""
struct TimedFFTSolver{D, S}
    solver :: S
    TimedFFTSolver{D}(solver::S) where {D, S} = new{D, S}(solver)
end

Solvers.solve!(x, fft::TimedFFTSolver) = timed(() -> solve!(x, fft.solver), :fft)

NonhydrostaticModels.compute_source_term!(fft::TimedFFTSolver, free_surface, Ũ, Δt) =
    compute_source_term!(fft.solver, free_surface, Ũ, Δt)

function Solvers.precondition!(z, fft::TimedFFTSolver{D}, r, args...) where D
    rhs!() = compute_preconditioner_rhs!(fft.solver, r)
    D ? timed(rhs!, :preconditioner_rhs) : rhs!()
    solve!(z, fft)
    return z
end

function DistributedComputations.alltoall_transpose!(buffer, counts, comm::MPI.Comm)
    transpose!() = invoke(alltoall_transpose!, Tuple{Any, Any, Any}, buffer, counts, comm)
    TIMERS.detailed || return transpose!()
    timed_barrier(:alltoall, comm)
    return timed(transpose!, :alltoall)
end

for transpose! in (:transpose_z_to_y!, :transpose_y_to_x!, :transpose_x_to_y!, :transpose_y_to_z!)
    @eval function DistributedComputations.$transpose!(arch::Distributed, field::TransposableField)
        transpose!() = invoke(DistributedComputations.$transpose!, Tuple{Any, TransposableField}, arch, field)
        return TIMERS.detailed ? timed(transpose!, :transpose) : transpose!()
    end
end

"""
    TimedIdentity()

Preconditioner that leaves the residual unchanged and times the parts of the conjugate gradient iteration.
"""
struct TimedIdentity end

Solvers.precondition!(z, ::TimedIdentity, r, args...) = r
Solvers.initialize_precondition_product(::TimedIdentity, template_field) = nothing

#####
##### Fused conjugate gradient iteration with every part timed
#####

const TimedConjugateGradientSolver = ConjugateGradientSolver{<:Any, <:Any, typeof(compute_symmetric_laplacian!), <:Any, <:Any,
                                                             <:Union{TimedFFTSolver{true}, TimedIdentity}, <:Any, <:ZeroMeanGaugeCondition,
                                                             <:VolumeInverseNorm, <:Any}

function timed_all_reduce!(sums, arch)
    synchronize_device() # MPI reads the sums outside the GPU's stream, also when the timers are inactive
    arch isa Distributed && timed_barrier(:allreduce, arch.communicator)
    timed(() -> all_reduce!(+, sums, arch), :allreduce)
    return sums
end

function timed_fill_halo_regions!(c)
    arch = architecture(c.grid)
    arch isa Distributed && timed_barrier(:halo, arch.communicator)
    timed(() -> fill_halo_regions!(c), :halo)
    return nothing
end

function timed_reduce_partial_sums!(sums, partial_sums, arch)
    timed(() -> reduce_partial_sums!(sums, partial_sums, child_architecture(arch)), :local_sum)
    return timed_all_reduce!(sums, arch)
end

function timed_residual_norm(solver)
    r = solver.residual
    V⁻¹r = KernelFunctionOperation{Center, Center, Center}(volume_inverse_weighted, r.grid, r)
    n² = zeros(r.grid, 1)
    timed(() -> local_dot!(n², V⁻¹r, V⁻¹r), :local_sum)
    timed_all_reduce!(n², architecture(r.grid))
    return timed(() -> sqrt(CUDA.@allowscalar n²[1]), :readback)
end

function Solvers.solve!(x, solver::TimedConjugateGradientSolver, b)
    solver.iteration = 0
    r = solver.residual
    q = solver.linear_operator_product
    grid = r.grid
    arch = architecture(grid)
    gauge = solver.enforce_gauge_condition!
    partial_sums = gauge.residual_partial_sums

    timed_fill_halo_regions!(x)
    timed(:laplacian_with_sums) do
        launch!(arch, grid, :xyz, Solvers._symmetric_laplacian_operator!, q, grid, x, nothing)
    end
    timed(:update_with_sums) do
        launch_columns!(arch, grid, Solvers._initialize_residual!, partial_sums, r, grid, x, b, q)
    end
    timed_reduce_partial_sums!(gauge.residual_sums, partial_sums, arch)

    tolerance = max(solver.reltol * timed_residual_norm(solver), solver.abstol)

    seconds = copy(TIMERS.seconds)
    calls = copy(TIMERS.calls)
    sampled_iterations = 0

    while timed(() -> iterating(solver, tolerance), :readback)
        TIMERS.active = solver.iteration % TIMERS.sample_every == 0
        sampled_iterations += TIMERS.active
        iterate!(x, solver, b)
    end

    TIMERS.active = true
    sampled_iterations > 0 && scale_sampled_iterations!(seconds, calls, solver.iteration / sampled_iterations)

    return x
end

# Scale what was added to the timers since `seconds` and `calls` were copied from them
function scale_sampled_iterations!(seconds, calls, factor)
    for region in REGIONS
        TIMERS.seconds[region] = seconds[region] + factor * (TIMERS.seconds[region] - seconds[region])
        TIMERS.calls[region] = calls[region] + round(Int, factor * (TIMERS.calls[region] - calls[region]))
    end
    return nothing
end

function Solvers.iterate!(x, solver::TimedConjugateGradientSolver, b)
    r = solver.residual
    p = solver.search_direction
    q = solver.linear_operator_product
    grid = r.grid
    arch = architecture(grid)
    gauge = solver.enforce_gauge_condition!

    z = precondition!(solver.preconditioner_product, solver.preconditioner, r)

    if z === r
        ρ = view(gauge.residual_sums, 3:3)
    else
        partial_sums = view(gauge.laplacian_partial_sums, :, 1:1)
        timed(() -> launch_columns!(arch, grid, Solvers._column_dot!, partial_sums, grid, z, r), :local_sum)
        ρ = timed_reduce_partial_sums!(solver.ρ, partial_sums, arch)
    end

    timed(:search_direction) do
        launch!(arch, grid, :xyz, Solvers._update_search_direction!, p, z, ρ, solver.ρⁱ⁻¹, solver.iteration)
    end
    timed_fill_halo_regions!(p)

    partial_sums = gauge.laplacian_partial_sums
    timed(:laplacian_with_sums) do
        launch_columns!(arch, grid, Solvers._symmetric_laplacian_with_sums!, partial_sums, q, grid, p, nothing)
    end
    timed_reduce_partial_sums!(gauge.laplacian_sums, partial_sums, arch)

    partial_sums = gauge.residual_partial_sums
    timed(:update_with_sums) do
        launch_columns!(arch, grid, Solvers._update_solution_and_residual!, partial_sums, x, r, grid, p, q, ρ, solver.ρⁱ⁻¹,
                        gauge.laplacian_sums, gauge.residual_sums, number_of_active_cells(gauge))
    end
    timed_reduce_partial_sums!(gauge.residual_sums, partial_sums, arch)

    solver.iteration += 1

    return nothing
end
