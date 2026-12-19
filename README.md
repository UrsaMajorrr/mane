# MANE — MLX-Accelerated NeuroEvolution

A minimal, high-performance neuroevolution library for Apple Silicon built with the same two-layer architecture as PyTorch and MLX:

- **C++20 + JIT Metal Functional Core (`csrc/mane/`)**: Pure functional `init` / `ask` / `tell` strategies (`SimpleGA`, `OpenAIES`, `SNES`, `CMAES`), fused Metal kernels (`mlx::core::fast::metal_kernel` with transparent CPU fallback), black-box optimization suite (Sphere, Rosenbrock, Rastrigin), and a vectorized CartPole environment with a zero-Python-loop C++ MLP rollout engine.
- **Zero-Copy Python Bindings (`csrc/bindings.cpp`)**: Built with `nanobind` sharing MLX's `NB_DOMAIN mlx` so `mlx::core::array` passes between Python and C++ with zero copies and full lazy-graph preservation.
- **Thin OO Python Frontend (`python/mane/`)**: PyTorch/MLX-idiomatic strategy classes (`SimpleGA`, `OpenAIES`, `SNES`, `CMAES`) exposing `.ask()`, `.tell(solutions, fitness)`, and `.state`, plus `mane.Policy(mlx.nn.Module)` for flattening/unflattening and `mx.vmap` batched forward passes.

## Quickstart

```bash
# Install in editable mode (compiles the C++20 nanobind extension)
uv pip install --no-build-isolation -e .

# Run tests
pytest

# Run benchmarks
python examples/benchmark_blackbox.py
python examples/train_cartpole.py
```

## Minimal Example

```python
import mlx.core as mx
import mlx.nn as nn
import mane

model = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
policy = mane.Policy(model)

es = mane.OpenAIES(num_dims=policy.num_params, popsize=128, sigma=0.2, lr=0.1)
env = mane.CartPole(max_steps=500)
rng = mx.random.key(0)

for gen in range(50):
    rng, key = mx.random.split(rng)
    population = es.ask()
    fitness = env.evaluate_policy(policy, population, key, num_episodes=4)
    es.tell(population, fitness)
    mx.eval(es.state)
```
