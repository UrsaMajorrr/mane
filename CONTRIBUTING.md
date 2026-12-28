# Contributing to MANE

Thanks for your interest in contributing to **MANE**!

## Architecture at a Glance

MANE uses a strict two-layer design modeled on PyTorch and MLX:

1. **C++20 + JIT Metal Functional Core (`csrc/mane/`)**: Pure functional `init` / `ask` / `tell` kernels and fused single-dispatch `mlx::core::fast::metal_kernel` evaluators (with CPU fallbacks). Exposed to Python via zero-copy `nanobind` (`NB_DOMAIN mlx`) in `csrc/bindings.cpp`.
2. **Thin Python/MLX Frontend (`python/mane/`)**: Ergonomic stateful classes wrapping the functional core (`python/mane/functional.py`), MLX `nn.Module` bridges, and visualization helpers.

When adding a new algorithm:
- Keep performance-critical inner loops, graph/archive updates, and batch rollouts in `csrc/mane/`.
- Provide a transparent CPU fallback alongside any custom Metal kernel and test **Metal vs. CPU numerical parity**.
- Keep optional visualization (`matplotlib`, `pillow`) and Gym (`gymnasium[box2d]`) imports lazy so `import mane` only requires `mlx` and `numpy`.

## Local Development Setup (Apple Silicon macOS)

```bash
brew install cmake ninja
git clone https://github.com/UrsaMajorrr/mane.git
cd mane

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --no-build-isolation -e ".[dev]"
```

After editing C++ files in `csrc/`, rebuild the extension with:

```bash
uv pip install --python .venv/bin/python --offline --no-deps --no-build-isolation -e .
```

## Running Tests

```bash
SDL_VIDEODRIVER=dummy .venv/bin/pytest -q tests
```

## Pull Requests

- Keep PRs focused and include unit tests in `tests/` (covering edge cases and Metal/CPU parity where applicable).
- Update `README.md` if you add a new public algorithm or example script.
- Open an issue or GitHub Discussion first for large architectural changes.
