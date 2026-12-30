using CairoMakie
using Makie

include("scaling_benchmark_medians.jl")

const GPUS_PER_NODE = 4

#%%
colors = [Makie.wong_colors()[1:5]; :gray50]
markers = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5]
linewidth = 4
markersize = 18

decades = (10.0 .^ (-2:9), [rich("10", superscript(replace(string(n), "-" => "−"))) for n in -2:9])
log_kw = (; yscale=log10, yticks=decades, yminorticks=IntervalsBetween(9), yminorticksvisible=true)
node_boundary = sqrt(2) * GPUS_PER_NODE

fig = Figure(size=(1500, 1050), fontsize=26)

for (row, kind) in enumerate(("weak", "strong"))
    data = scaling_benchmark_medians("./reports/$(kind)scaling_front_A100.jld2")
    points = join(data.local_sizes[1], " × ") * (kind == "weak" ? " grid points per GPU" : " grid points total")
    Label(fig[2row - 1, 1:3], "$(titlecase(kind)) scaling ($points)"; font=:bold, tellwidth=false)

    axis_kw = (; xlabel="Number of GPUs", xscale=log2, xticks=data.ngpus, xgridvisible=false, ygridvisible=false,
                 xminorticksvisible=false)
    axtime = Axis(fig[2row, 1]; axis_kw..., log_kw..., ylabel="Wall time per time step (s)")
    axiters = Axis(fig[2row, 2]; axis_kw..., log_kw..., ylabel="CG iterations per\npressure solve")
    axefficiency = Axis(fig[2row, 3]; axis_kw..., ylabel="$(titlecase(kind)) scaling efficiency",
                        limits=(nothing, (0, 1.2)), yticks=0:0.2:1)
    hlines!(axefficiency, 1; color=:gray60, linewidth=2, linestyle=:dash)
    lines!(axefficiency, [node_boundary, node_boundary], [0, 1.04]; color=:black, linewidth=4, linestyle=:dash)
    text!(axefficiency, node_boundary, 1.1; text="1 → 2 nodes", align=(:center, :center), fontsize=20, font=:bold)

    for (i, (name, label)) in enumerate(PRECONDITIONER_LABELS)
        fft_only = name == "FFT"
        kw = (; label, linewidth, color=colors[i], marker=markers[i],
              markersize=fft_only ? 1.5markersize : markersize, linestyle=fft_only ? :dot : :solid)
        time = data.time[name]
        efficiency = kind == "weak" ? time[1] ./ time : time[1] ./ (data.ngpus .* time)

        scatterlines!(axtime, data.ngpus, time; kw...)
        scatterlines!(axefficiency, data.ngpus, efficiency; kw...)
        fft_only || scatterlines!(axiters, data.ngpus, data.iterations[name]; kw...)
    end

    row == 1 && Legend(fig[5, 1:3], axtime; orientation=:horizontal, nbanks=3, framevisible=false, patchsize=(50, 20))
end

Label(fig[0, 1:3], "Multi-GPU scaling (NVIDIA A100, $GPUS_PER_NODE GPUs per node)"; font=:bold, fontsize=30)
rowgap!(fig.layout, 3, 30)

display(fig)
save("./Output/scaling_front_A100_agu.pdf", fig, pt_per_unit=1)
save("./Output/scaling_front_A100_agu.png", fig, px_per_unit=4)
#%%
