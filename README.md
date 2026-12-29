# FFTPCG.jl
An FFT-preconditioned Conjugate Gradient solver for the pressure Poisson equation for nonhydrostatic incompressible flows

## Benchmark environment

`Manifest-v1.13.toml` fixes the package versions used for the benchmarks. Use Julia 1.13.2 and install them with

```
julia +1.13.2 --project -e 'using Pkg; Pkg.instantiate()'
```

`LocalPreferences.toml` is specific to each machine, so it isn't tracked. The single-GPU benchmarks ran on an NVIDIA H100 with the CUDA 12.9 toolkit from NVHPC 26.5, `JULIA_CUDA_MEMORY_POOL=none`, `JULIA_NUM_THREADS=8` and this `LocalPreferences.toml`:

```toml
[CUDA_Compiler_jll]
local = "true"
version = "12.9"

[CUDA_Runtime_jll]
local = "true"
version = "12.9"

[MPIPreferences]
__clear__ = ["libmpi", "abi", "mpiexec", "cclibs", "preloads_env_switch"]
_format = "1.0"
binary = "MPItrampoline_jll"
preloads = []
```
