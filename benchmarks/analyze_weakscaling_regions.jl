# julia --project benchmarks/analyze_weakscaling_regions.jl <timings.jld2> [grid type]
using JLD2
using Printf
using Statistics

file = jldopen(ARGS[1])
grid_type = length(ARGS) > 1 ? ARGS[2] : "isotropic"
gpus = sort([parse(Int, first(split(key, "gpu"))) for key in keys(file[grid_type])])
solvers = ("FFT", "FFT64")

result(n, solver, mode) = file["$grid_type/$(n)gpu/$solver/$mode"]

# Per-step, per-rank seconds (or calls) of a region; :pressure, :fft etc. are inclusive
region(r, name, field = :seconds) = getfield(r, field)[findfirst(==(name), r.regions), :, :]
total(r, names...) = sum(region(r, name) for name in names)

function quantities(r)
    step, pressure, fft = region(r, :step), region(r, :pressure), region(r, :fft)
    reduction = total(r, :allreduce, :allreduce_wait, :local_sum)
    halo = region(r, :halo)
    return ["T_step" => step, "T_pressure" => pressure, "T_fft" => fft, "  alltoall" => total(r, :alltoall, :alltoall_wait),
            "  rest of the FFT" => fft - total(r, :alltoall, :alltoall_wait),
            "T_reduce" => reduction, "  local sums" => region(r, :local_sum),
            "  Allreduce" => total(r, :allreduce, :allreduce_wait), "T_halo" => halo,
            "T_other_cg" => pressure - fft - reduction - halo, "T_rest" => step - pressure, "  gc" => region(r, :gc)]
end

rank0(x) = median(x[:, 1])
slowest(x) = maximum(median(x; dims = 1))
iterations(r) = median(sum(r.iterations; dims = 1)[1, :, 1])

function print_regions(statistic, title, mode)
    println("\n## $title, mode $mode: seconds per step (efficiency t_1/t_n)\n")
    println("| Solver | Region | ", join(("$n GPU" for n in gpus), " | "), " |")
    println("|---|---|", "---|"^length(gpus))
    for solver in solvers
        tables = [quantities(result(n, solver, mode)) for n in gpus]
        for q in eachindex(tables[1])
            times = [statistic(table[q].second) for table in tables]
            cells = [t < 1e-7 ? "0" : times[1] < 1e-7 ? @sprintf("%.4f", t) : @sprintf("%.4f (%.2f)", t, times[1] / t) for t in times]
            println("| $solver | ", tables[1][q].first, " | ", join(cells, " | "), " |")
        end
    end
end

print_regions(rank0, "Rank 0", "detailed")
print_regions(slowest, "Slowest rank", "detailed")

println("\n## Instrumentation overhead: rank 0 T_step\n")
println("| Solver | GPUs | none | none, repeated last | coarse | detailed | detailed / fastest none - 1 |\n|---|---|---|---|---|---|---|")
for solver in solvers, n in gpus
    none, repeated, coarse, detailed = (rank0(region(result(n, solver, mode), :step)) for mode in ("none", "none_repeat", "coarse", "detailed"))
    @printf("| %s | %d | %.4f | %.4f | %.4f | %.4f | %+.1f%% |\n", solver, n, none, repeated, coarse, detailed, 100 * (detailed / min(none, repeated) - 1))
end

for mode in ("coarse", "detailed")
    println("\n## FFT time per solve, rank 0, mode $mode\n")
    println("| Solver | GPUs | solves per step | ms per solve | efficiency | added ms over 1 GPU |\n|---|---|---|---|---|---|")
    for solver in solvers
        per_solve(n) = (r = result(n, solver, mode); 1e3 * median(region(r, :fft)[:, 1] ./ region(r, :fft, :calls)[:, 1]))
        for n in gpus
            solves = median(region(result(n, solver, mode), :fft, :calls)[:, 1])
            @printf("| %s | %d | %.0f | %.2f | %.3f | %.2f |\n", solver, n, solves, per_solve(n),
                    per_solve(first(gpus)) / per_solve(n), per_solve(n) - per_solve(first(gpus)))
        end
    end
end

println("\n## Waiting, seconds per step, rank 0 / slowest rank\n")
println("| Solver | GPUs | Allreduce wait | Allreduce | Alltoall wait | Alltoall |\n|---|---|---|---|---|---|")
for solver in solvers, n in filter(>(1), gpus)
    reductions = result(n, solver, "allreduce_barrier")
    transposes = result(n, solver, "alltoall_barrier")
    cells = [@sprintf("%.4f / %.4f", rank0(region(r, name)), slowest(region(r, name)))
             for (r, name) in ((reductions, :allreduce_wait), (reductions, :allreduce), (transposes, :alltoall_wait), (transposes, :alltoall))]
    println("| $solver | $n | ", join(cells, " | "), " |")
end

println("\n## Split of the efficiency gap, rank 0, mode detailed\n")
println("E = t_1/t_n of FFT64 after each change; closed = share of the gap to FFT-only that it removes\n")
println("| GPUs | FFT-only | FFT64 | gap | (a) T_reduce fixed | (b) T_halo fixed | (c) FFT-only T_rest share |\n|---|---|---|---|---|---|---|")
statistics = Dict((solver, n) => Dict(strip(name) => rank0(x) for (name, x) in quantities(result(n, solver, "detailed")))
                  for solver in solvers, n in gpus)
for n in filter(>(first(gpus)), gpus)
    fft₁, fftₙ, cg₁, cgₙ = (statistics[key] for key in (("FFT", first(gpus)), ("FFT", n), ("FFT64", first(gpus)), ("FFT64", n)))
    E(t₁, tₙ) = t₁["T_step"] / tₙ["T_step"]
    fixed(name) = cg₁["T_step"] / (cgₙ["T_step"] - cgₙ[name] + cg₁[name])

    # Scale T_rest of FFT64 by the factor that gives it the FFT-only share of the 1-GPU step
    share = fft₁["T_rest"] / fft₁["T_step"]
    scale = share / (1 - share) * cg₁["T_pressure"] / cg₁["T_rest"]
    diluted = (cg₁["T_pressure"] + scale * cg₁["T_rest"]) / (cgₙ["T_pressure"] + scale * cgₙ["T_rest"])

    gap = E(fft₁, fftₙ) - E(cg₁, cgₙ)
    cells = [@sprintf("%.3f, closed %.0f%%", e, 100 * (e - E(cg₁, cgₙ)) / gap) for e in (fixed("T_reduce"), fixed("T_halo"), diluted)]
    @printf("| %d | %.3f | %.3f | %.3f | %s |\n", n, E(fft₁, fftₙ), E(cg₁, cgₙ), gap, join(cells, " | "))
end

println("\n## FFT64 per CG iteration, rank 0, mode detailed\n")
println("| GPUs | iterations per step | reductions per step | T_pressure per iteration (ms) | efficiency |\n|---|---|---|---|---|")
per_iteration(r) = 1e3 * median(region(r, :pressure)[:, 1] ./ sum(r.iterations; dims = 1)[1, :, 1])
for n in gpus
    r = result(n, "FFT64", "detailed")
    @printf("| %d | %.0f | %.0f | %.2f | %.3f |\n", n, iterations(r), median(region(r, :allreduce, :calls)[:, 1]), per_iteration(r),
            per_iteration(result(first(gpus), "FFT64", "detailed")) / per_iteration(r))
end

println("\n## Checks\n")
for n in gpus, solver in solvers, mode in keys(file["$grid_type/$(n)gpu/$solver"])
    r = result(n, solver, mode)
    @printf("%d GPU %-5s %-17s finite %s, iterations per solve %s, max|w| %.12e\n", n, solver, mode, r.finite, extrema(r.iterations), r.maximum_speed)
end
