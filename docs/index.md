# MANE — MLX-Accelerated NeuroEvolution

**MANE** is a high-performance neuroevolution library for Apple Silicon built on the same two-layer architecture as PyTorch and MLX: a pure **C++20 + JIT Metal** functional core bridged via zero-copy `nanobind` (`NB_DOMAIN mlx`) to a thin, MLX-idiomatic Python frontend.

Inspired by [*Neuroevolution: Harnessing Creativity in AI Agent Design*](https://neuroevolutionbook.com/) (Risi, Tang, Ha & Miikkulainen), MANE brings Evolution Strategies, NEAT/HyperNEAT/ES-HyperNEAT, Quality-Diversity, Neural Cellular Automata & Developmental Programs, POET, ENAS, Evolutionary Meta-Learning & Hebbian Plasticity, and Generative AI Synergies natively to Apple Silicon unified memory.

<p align="center">
  <img src="assets/adaptive_es_hyperneat.gif" width="49%" alt="Adaptive ES-HyperNEAT on Dynamic T-Maze" />
  <img src="assets/nca_and_caneat.gif" width="49%" alt="Growing Self-Repairing NCA, CA-NEAT, and HyperNCA" />
</p>
<p align="center">
  <img src="assets/poet_enhanced.gif" width="49%" alt="POET and Enhanced POET Open-Ended Box2D Coevolution" />
  <img src="assets/model_merging.gif" width="49%" alt="Evolutionary Model Merging (TIES, DARE-TIES, DFS)" />
</p>

## Why MANE?

- **Unified Memory & Fused Metal Kernels**: Entire neuroevolution rollouts (CartPole, MazeRobot, PlanarWalker, OctopusArm, Dynamic T-Maze, Hebbian Plasticity, ES-MAML, CPPN rendering) execute in single-dispatch Metal GPU kernels with zero host-device copies.
- **Zero-Copy C++20 ↔ Python**: Shares MLX's `nanobind` domain (`NB_DOMAIN mlx`), passing `mlx::core::array` directly across C++ and Python while preserving lazy evaluation graphs and `mx.vmap` / `mx.grad`.
- **Comprehensive Research Coverage**: 60+ composable algorithms spanning 9 major neuroevolution families, verified by **124 tests** including Metal-vs-CPU numerical parity.

| Fused Metal Benchmark | Verified Apple Silicon Throughput |
| :--- | :---: |
| **CartPole-v1 MLP Rollouts** (`CartPole`) | **1.34B env steps/sec** |
| **2D CPPN Renderer** (`CPPN`) | **1.56B – 2.02B pixels/sec** |
| **HyperNEAT Substrate Rollouts** (`HyperNEAT`) | **64.5M env steps/sec** |
| **ES-MAML Inner-Loop Adaptation** (`ESMAMLNav`) | **6.2M episodes/sec** |
| **Multiagent HyperNEAT Pursuit** (`MultiAgentHyperNEAT`) | **513K+ episodes/sec** |

## Where to Start

- **[Getting Started](getting-started.md)** — Install on Apple Silicon, run the 124-test suite, and evolve your first policy.
- **[Architecture & Metal](architecture.md)** — How the C++20 core, zero-copy `nanobind` bridge, and JIT Metal kernels fit together.
- **[Tutorials](tutorials.md)** — Copy-pasteable guides for ES, Adaptive ES-HyperNEAT, MAP-Elites, NCA, and Evolutionary Model Merging.
- **[Visual Gallery](gallery.md)** — All 29 showcase animations across every algorithm family.
- **[API Reference](api/strategies.md)** — Full searchable API documentation generated directly from source docstrings.
