using JLD2
using Statistics

include("single_benchmark_medians.jl")

"""
    scaling_benchmark_medians(file_path)

GPU counts `ngpus`, the grid size on each GPU `local_sizes`, and the median wall time [s] per timed
step and CG iterations per pressure solve on rank 0 of every preconditioner in the scaling
benchmark `file_path`, ordered by GPU count; `NaN` where a preconditioner wasn't run at that GPU count.
"""
function scaling_benchmark_medians(file_path)
    jldopen(file_path, "r") do file
        ngpus = sort(parse.(Int, replace.(keys(file), "gpu" => "")))
        rank_0(group, name) = [file["$(n)gpu/rank_0/$group/$name"] for n in ngpus]
        rank_0_median(group, name, f) = [haskey(file, key) ? f(file[key]) : NaN
                                         for key in ("$(n)gpu/rank_0/$group/$name" for n in ngpus)]
        local_sizes = rank_0("size", "FFT")

        time = Dict(name => rank_0_median("times", name, stats -> median(t.time for t in stats))
                    for (name, _) in PRECONDITIONER_LABELS)
        iterations = Dict(name => rank_0_median("cg_iters", name, median) for (name, _) in PRECONDITIONER_LABELS)

        return (; ngpus, local_sizes, time, iterations)
    end
end
