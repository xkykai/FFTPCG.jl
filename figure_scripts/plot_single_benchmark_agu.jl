using CairoMakie
using Makie

include("single_benchmark_medians.jl")

data = single_benchmark_medians("./reports/single_front_H100.jld2", "strip")
_, Ny, Nz = data.sizes[1]

#%%
colors = [Makie.wong_colors()[1:5]; :gray50]
markers = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5]
linewidth = 4
markersize = 18
xlabel = "Grid points (Nx × $Ny × $Nz)"

fig = Figure(size=(1500, 600), fontsize=26)
decades = (10.0 .^ (-2:9), [rich("10", superscript(replace(string(n), "-" => "−"))) for n in -2:9])
axis_kw = (; xlabel, xscale=log10, yscale=log10, xticks=decades, yticks=decades, xgridvisible=false, ygridvisible=false,
             xminorticks=IntervalsBetween(9), yminorticks=IntervalsBetween(9), xminorticksvisible=true, yminorticksvisible=true)
axtime = Axis(fig[1, 1]; axis_kw..., ylabel="Wall time per time step (s)")
axiters = Axis(fig[1, 2]; axis_kw..., ylabel="CG iterations per\npressure solve")
axratio = Axis(fig[1, 3]; axis_kw..., ylabel="Method time /\nFFT-only solve time")

for (i, (name, label)) in enumerate(PRECONDITIONER_LABELS)
    fft_only = name == "FFT"
    kw = (; label, linewidth, color=colors[i], marker=markers[i],
          markersize=fft_only ? 1.5markersize : markersize, linestyle=fft_only ? :dot : :solid)
    scatterlines!(axtime, data.N, data.time[name]; kw...)
    fft_only && continue
    scatterlines!(axiters, data.N, data.iterations[name]; kw...)
    scatterlines!(axratio, data.N, data.time[name] ./ data.time["FFT"]; kw...)
end

Legend(fig[2, :], axtime; orientation=:horizontal, nbanks=3, framevisible=false, patchsize=(50, 20))
Label(fig[0, :], "Single GPU (NVIDIA H100)"; font=:bold)

display(fig)
save("./Output/benchmark_single_front_H100_strip_agu.pdf", fig, pt_per_unit=1)
save("./Output/benchmark_single_front_H100_strip_agu.png", fig, px_per_unit=4)
#%%
