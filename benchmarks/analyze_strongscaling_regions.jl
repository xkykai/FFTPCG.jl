# julia --project benchmarks/analyze_strongscaling_regions.jl <timings.jld2>
using JLD2
using Printf
using Statistics

file = jldopen(ARGS[1])
solvers = ("FFT", "FFT64", "FFT32", "no")

region(r, name, field = :seconds) = getfield(r, field)[findfirst(==(name), r.regions), :, :]
total(r, names...) = sum(region(r, name) for name in names)

# Seconds per step and rank. The parts of T_step add up to it; waits are nonzero only with barriers.
function parts(r)
    fft, transpose = region(r, :fft), region(r, :transpose)
    mpi = total(r, :alltoall, :alltoall_wait)
    halo = total(r, :halo, :halo_wait)
    allreduce = total(r, :allreduce, :allreduce_wait)
    sum_local = region(r, :local_sum)
    cg_local = total(r, :preconditioner_rhs, :search_direction, :laplacian_with_sums, :update_with_sums, :readback)
    pressure = region(r, :pressure)
    return ["FFT: local" => fft - transpose, "FFT: pack and unpack" => transpose - mpi, "FFT: MPI transpose" => mpi,
            "T_halo" => halo, "T_sum_local" => sum_local, "T_sum_mpi" => allreduce, "T_cg_local" => cg_local,
            "T_pressure, untimed rest" => pressure - fft - halo - sum_local - allreduce - cg_local,
            "T_rest" => region(r, :step) - pressure]
end

rank0(x) = median(x[:, 1])
slowest(x) = maximum(median(x; dims = 1))
iterations(r) = median(sum(r.iterations; dims = 1)[1, :, 1])

for grid_type in keys(file)
    measured(n, solver) = haskey(file, "$grid_type/$(n)gpu/$solver/detailed")
    result(n, solver, mode) = file["$grid_type/$(n)gpu/$solver/$mode"]
    all_gpus = sort([parse(Int, first(split(key, "gpu"))) for key in keys(file[grid_type])])

    println("\n# $grid_type\n\n## Timer overhead: rank 0 T_step (s)\n")
    println("| Solver | GPUs | none | none, repeated last | coarse | detailed | detailed / fastest none - 1 | iterations sampled |\n|---|---|---|---|---|---|---|---|")
    for solver in solvers, n in all_gpus
        measured(n, solver) || continue
        none, repeated, coarse, detailed = (rank0(region(result(n, solver, mode), :step)) for mode in ("none", "none_repeat", "coarse", "detailed"))
        @printf("| %s | %d | %.4f | %.4f | %.4f | %.4f | %+.1f%% | 1 in %d |\n", solver, n, none, repeated, coarse, detailed,
                100 * (detailed / min(none, repeated) - 1), result(n, solver, "detailed").sample_every)
    end

    for solver in solvers
        gpus = filter(n -> measured(n, solver), all_gpus)
        length(gpus) > 1 || continue
        n₁ = first(gpus)

        println("\n## $solver: seconds per step, rank 0 / slowest rank\n")
        println("| Region | ", join(("$n GPU" for n in gpus), " | "), " |\n|---|", "---|"^length(gpus))
        tables = [parts(result(n, solver, "detailed")) for n in gpus]
        steps = [region(result(n, solver, "detailed"), :step) for n in gpus]
        println("| T_step | ", join((@sprintf("%.4f / %.4f", rank0(s), slowest(s)) for s in steps), " | "), " |")
        for p in eachindex(tables[1])
            println("| ", tables[1][p].first, " | ", join((@sprintf("%.4f / %.4f", rank0(t[p].second), slowest(t[p].second)) for t in tables), " | "), " |")
        end

        # Baselines: 1 GPU for all n, and 4 GPUs for larger n, where the code path is the same
        for n₀ in intersect((n₁, 4), gpus)
            later = filter(>(n₀), gpus)
            isempty(later) && continue
            println("\n### $solver: lost time against $n₀ GPU, T(n) - T($n₀) $n₀/n, ms per step (share of the total), rank 0\n")
            println("| Region | ", join(("$n GPU" for n in later), " | "), " |\n|---|", "---|"^length(later))
            base = findfirst(==(n₀), gpus)
            lost(x₀, x, n) = 1e3 * (rank0(x) - rank0(x₀) * n₀ / n)
            totals = [lost(steps[base], steps[findfirst(==(n), gpus)], n) for n in later]
            println("| T_step | ", join((@sprintf("%.1f", t) for t in totals), " | "), " |")
            for p in eachindex(tables[1])
                times = [lost(tables[base][p].second, tables[findfirst(==(n), gpus)][p].second, n) for n in later]
                println("| ", tables[1][p].first, " | ", join((@sprintf("%.1f (%.0f%%)", t, 100t / T) for (t, T) in zip(times, totals)), " | "), " |")
            end
        end

        println("\n### $solver: isolated operations against the timers, ms per call, rank 0\n")
        println("Isolated: median of 100. In the model: median over steps. Without waiting: from the pass with barriers.\n")
        println("| GPUs | Operation | isolated | in the model | without waiting | waiting | calls per step | halo message, MB |\n|---|---|---|---|---|---|---|---|")
        for n in gpus, (operation, wait) in ((:fft, :alltoall_wait), (:halo, :halo_wait), (:allreduce, :allreduce_wait))
            detailed, barriers, isolated = (result(n, solver, mode) for mode in ("detailed", "all_barriers", "isolated"))
            calls = median(region(detailed, operation, :calls)[:, 1])
            (calls == 0 || isnothing(isolated[operation])) && continue
            waiting = 1e3 * rank0(region(barriers, wait)) / calls
            without = 1e3 * rank0(region(barriers, operation)) / calls - (operation == :fft ? waiting : 0)
            @printf("| %d | %s | %.4f | %.4f | %.4f | %.4f | %.0f | %.2f |\n", n, operation, 1e3 * rank0(isolated[operation]),
                    1e3 * rank0(region(detailed, operation)) / calls, without, waiting, calls, operation == :halo ? isolated.halo_bytes / 1e6 : 0)
        end

        solver == "FFT" && continue
        println("\n### $solver: ms per CG iteration, rank 0\n")
        println("| GPUs | iterations per step | T_step | halo | halo, no waiting | Allreduce | Allreduce, no waiting | local sums | local work |\n|---|---|---|---|---|---|---|---|---|")
        for n in gpus
            detailed, barriers = result(n, solver, "detailed"), result(n, solver, "all_barriers")
            m = iterations(detailed)
            cg_local = Dict(parts(detailed))["T_cg_local"]
            times = (region(detailed, :step), region(detailed, :halo), region(barriers, :halo), region(detailed, :allreduce),
                     region(barriers, :allreduce), region(detailed, :local_sum), cg_local)
            println("| $n | ", round(Int, m), " | ", join((@sprintf("%.4f", 1e3 * rank0(t) / m) for t in times), " | "), " |")
        end
    end

    println("\n## Checks\n")
    for n in all_gpus, solver in keys(file["$grid_type/$(n)gpu"]), mode in keys(file["$grid_type/$(n)gpu/$solver"])
        mode == "isolated" && continue
        r = result(n, solver, mode)
        @printf("%d GPU %-5s %-12s finite %s, iterations per solve %s, reached maxiter %s, max|w| %.12e\n", n, solver, mode, r.finite,
                extrema(r.iterations), any(>=(r.maxiter), r.iterations), r.maximum_speed)
    end
end
