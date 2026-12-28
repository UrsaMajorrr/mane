# Getting Started

## Prerequisites

MANE targets **macOS on Apple Silicon (M1/M2/M3/M4)** with Python 3.11+ and Xcode Command Line Tools (`clang++`). Install `cmake` and `ninja` via Homebrew:

```bash
brew install cmake ninja
```

## Installation

Clone the repository and install with [`uv`](https://docs.astral.sh/uv/) or `pip` (this automatically compiles the C++20 + `nanobind` extension against your installed `mlx` version):

=== "uv (Recommended)"

    ```bash
    git clone https://github.com/UrsaMajorrr/mane.git
    cd mane
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e .
    ```

=== "pip"

    ```bash
    git clone https://github.com/UrsaMajorrr/mane.git
    cd mane
    python -m venv .venv && source .venv/bin/activate
    pip install -e .
    ```

=== "Pinned v0.1.0"

    ```bash
    uv pip install git+https://github.com/UrsaMajorrr/mane.git@v0.1.0
    ```

### Optional Extras

| Extra | Packages | Enables |
| :--- | :--- | :--- |
| `.[viz]` | `matplotlib`, `pillow` | `mane.viz`, `mane.nas_viz`, `mane.metalearn_viz`, `mane.genai_viz`, all `examples/animate_*.py` |
| `.[poet]` | `gymnasium[box2d]` | Authentic Box2D `BipedalWalkerPOET` (`env_backend="gym"`) |
| `.[all]` | `viz` + `poet` | Full visualization + Box2D POET suite |
| `.[dev]` | `pytest`, build tools, `viz` | Running the full 124-test suite & local C++20 rebuilds |

## Verify Your Install

```bash
SDL_VIDEODRIVER=dummy .venv/bin/pytest -q tests
```

All **124 tests** should pass on Apple Silicon Metal GPU in ~35 seconds.

## Your First Neuroevolution Loop

```python
import mlx.core as mx
import mlx.nn as nn
import mane

# Wrap any mlx.nn.Module for flat parameter vectorization + mx.vmap evaluation
model = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
policy = mane.Policy(model)

es = mane.OpenAIES(num_dims=policy.num_params, popsize=128, sigma=0.2, lr=0.1)
env = mane.CartPole(max_steps=500)
rng = mx.random.key(0)

for gen in range(50):
    rng, key = mx.random.split(rng)
    pop = es.ask()
    fitness = env.evaluate_policy(policy, pop, key, num_episodes=4)
    es.tell(pop, fitness)
    mx.eval(es.state)

print(f"Gen 50 best CartPole return: {float(mx.max(fitness).item()):.1f}")
```
