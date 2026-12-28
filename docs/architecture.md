# Architecture & Metal GPU Design

MANE separates **stateless, high-throughput C++20 + Metal execution** from a **thin, composable Python/MLX frontend**:

```mermaid
flowchart LR
    PY["Python / MLX Frontend<br/>(python/mane/*.py)<br/>CMAES, NEAT, MAPElites, NCA, WorldModel"]
    NB["Zero-Copy nanobind Bridge<br/>(csrc/bindings.cpp • NB_DOMAIN mlx)<br/>Shared mlx::core::array handles"]
    CPP["C++20 Functional Core<br/>(csrc/mane/*.cpp)<br/>Pure init / ask / tell & CSR graphs"]
    MTL["JIT Metal Kernels<br/>(mlx::core::fast::metal_kernel)<br/>Single-dispatch GPU rollouts & CPU fallback"]

    PY <--> NB <--> CPP <--> MTL
```

## Design Principles

### 1. Pure Functional Core (`mane.functional`)
Every C++20 strategy (`SimpleGA`, `OpenAIES`, `SNES`, `CMAES`, `MAPElites`, `NEAT`, `RtNEAT`, `POET`, `DFS Model Merge`) exposes pure functional `init` → `ask` → `tell` transitions over explicit state structs. The stateful Python classes in `python/mane/` are thin wrappers around `mane.functional`, giving users PyTorch/MLX ergonomics without hiding state.

### 2. Zero-Copy `NB_DOMAIN mlx` Bindings
`csrc/bindings.cpp` compiles with `nanobind` sharing MLX's exact `NB_DOMAIN mlx`. Passing `mlx.core.array` between Python and C++20 performs **zero memory copies** and preserves MLX's lazy computation graph — enabling hybrid neuroevolution + gradient methods such as:

- **CMA-MEGA / CMA-MAEGA** (Differentiable Quality Diversity via `mx.grad`)
- **Backprop NEAT & CoDeepNEAT** (Lamarckian `mx.value_and_grad` Adam inside NEAT speciation)
- **Growing NCA & Neural Turing Machines** (differentiable MLX modules paired with Metal evolutionary kernels)
- **World Models & LVE** (MLX Conv2d VAE + MDN-RNN paired with C++20 CMA-ES / MAP-Elites / A\*)

### 3. Single-Dispatch Fused Metal Kernels
Python-loop environment rollouts are bottlenecked by interpreter dispatch and kernel launch latency. MANE fuses entire physics loops, neural network forward passes, quadtree topology CSR evaluations, and lifetime Hebbian weight updates into single-dispatch JIT Metal kernels (`mlx::core::fast::metal_kernel`), with transparent C++ CPU fallbacks tested for numerical parity.

### 4. Rebuilding After C++ Edits
When developing inside `csrc/mane/`, incremental offline rebuilds take ~12–15 seconds:

```bash
uv pip install --python .venv/bin/python --offline --no-deps --no-build-isolation -e .
```
