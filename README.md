# MANE — MLX-Accelerated NeuroEvolution

[![CI](https://github.com/UrsaMajorrr/mane/actions/workflows/ci.yml/badge.svg)](https://github.com/UrsaMajorrr/mane/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-526CFE?logo=materialformkdocs&logoColor=white)](https://ursamajorrr.github.io/mane/)
[![Apple Silicon Metal](https://img.shields.io/badge/Apple%20Silicon-Metal%20GPU-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![C++20 + nanobind](https://img.shields.io/badge/Core-C%2B%2B20%20%2B%20JIT%20Metal-00599C?logo=cplusplus)](csrc/mane)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-124%20Passing-2ea44f)](tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**MANE** is a high-performance neuroevolution library for Apple Silicon built with the same two-layer architecture as PyTorch and MLX: a pure **C++20 + JIT Metal** functional core (`csrc/mane/`) bridged via zero-copy `nanobind` (`NB_DOMAIN mlx`) to a thin, MLX-idiomatic Python frontend (`python/mane/`).

Inspired by [*Neuroevolution: Harnessing Creativity in AI Agent Design*](https://neuroevolutionbook.com/) (Risi, Tang, Ha & Miikkulainen), MANE implements algorithms spanning Evolution Strategies, NEAT/HyperNEAT/ES-HyperNEAT, Quality-Diversity, Neural Cellular Automata & Developmental Programs, POET, ENAS, Evolutionary Meta-Learning & Hebbian Plasticity, and Generative AI Synergies — all running natively on unified Apple Silicon memory.

<p align="center">
  <img src="assets/adaptive_es_hyperneat.gif" width="49%" alt="Adaptive ES-HyperNEAT (Risi & Stanley, 2012) on Dynamic T-Maze" />
  <img src="assets/nca_and_caneat.gif" width="49%" alt="Growing Self-Repairing NCA, CA-NEAT, and HyperNCA Morphogenesis" />
</p>
<p align="center">
  <img src="assets/poet_enhanced.gif" width="49%" alt="POET & Enhanced POET Open-Ended Box2D BipedalWalkerHardcore Coevolution" />
  <img src="assets/model_merging.gif" width="49%" alt="Evolutionary Model Merging: Task Arithmetic, SLERP, TIES, DARE-TIES, and DFS Layer-Stacking" />
</p>

> **[Jump to the Full Visual Gallery (All 29 Animations) ↓](#visual-gallery)** · **[Algorithm Catalog ↓](#algorithm-catalog)** · **[Quickstart ↓](#installation--quickstart)**

---

## Architecture & Metal GPU Throughput

- **C++20 + JIT Metal Functional Core (`csrc/mane/`)**: Pure functional `init` / `ask` / `tell` state transitions and fused single-dispatch `mlx::core::fast::metal_kernel` evaluators with transparent CPU fallback.
- **Zero-Copy Bindings (`csrc/bindings.cpp`)**: `nanobind` sharing MLX's `NB_DOMAIN mlx` so `mlx::core::array` passes between Python and C++ with zero copies and full lazy-graph preservation.
- **Thin MLX-Idiomatic Frontend (`python/mane/`)**: Composable strategy classes exposing `.ask()`, `.tell(...)`, and `.state`, `mane.Policy(mlx.nn.Module)` for `mx.vmap` batched forward passes, and built-in visualization suites (`mane.viz`, `mane.nas_viz`, `mane.metalearn_viz`, `mane.genai_viz`).

| Fused Metal Kernel / Benchmark | Verified Apple Silicon Throughput |
| :--- | :---: |
| **CartPole-v1 MLP Rollouts** (`CartPole`) | **1.34B env steps/sec** |
| **2D CPPN Zero-Coordinate-Buffer Renderer** (`CPPN`) | **1.56B – 2.02B pixels/sec** |
| **HyperNEAT Substrate Rollouts** (`HyperNEAT`) | **64.5M env steps/sec** |
| **Sodarace Mass-Spring-Muscle Rollouts** (`SodaraceEnv`) | **65.3M creature-steps/sec** |
| **ES-MAML Inner-Loop Adaptation Rollouts** (`ESMAMLNav`) | **6.2M episodes/sec** |
| **Multiagent HyperNEAT Cooperative Pursuit** (`MultiAgentHyperNEAT`) | **513K+ episodes/sec** |

---

## Algorithm Catalog

| Family | Implemented Classes & Primitives | Key References |
| :--- | :--- | :--- |
| **Evolution Strategies & GA** | `SimpleGA`, `OpenAIES`, `SNES`, `CMAES`, `Policy` (`mx.vmap`) | Salimans et al. 2017; Schaul et al. 2011; Hansen 2016 |
| **Topology & Indirect Encodings** | `NEAT`, `RtNEAT` (+ `RtNeatArena`), `CPPN`, `InteractiveCPPN3D` (3D Marching Tetrahedra + browser studio), `HyperNEAT`, `ESHyperNEAT` (quadtree discovery), `MultiAgentHyperNEAT` (3D `(x,y,z)` team substrates) | Stanley & Miikkulainen 2002; Stanley et al. 2005, 2009; Risi & Stanley 2010, 2012; D'Ambrosio & Stanley 2008; Clune & Lipson 2011 |
| **HyperNetworks & Compression** | `HyperNetwork`, `HyperRNN` (dynamic fast weights), `DCTEncoder` (2D/1D IDCT), `DPPN` (MLX-differentiable) | Ha, Dai & Le 2016; Koutník et al. 2010; Fernando et al. 2016 |
| **Quality-Diversity (QD)** | `NoveltySearch`, `NoveltyArchive`, `NSLC` (NSGA-II Pareto), `MAPElites` (Grid & CVT + Iso+LineDD), `MEES`, `CMAME`, `CMAMAE`, `CMAMEGA` / `CMA-MAEGA` (DQD via MLX gradients) | Lehman & Stanley 2008, 2011; Mouret & Clune 2015; Vassiliades et al. 2018; Colas et al. 2020; Fontaine et al. 2020, 2021, 2023 |
| **Deep Neuroevolution & ENAS** | `CoDeepNEAT` (`CdnMLXModel`), `DIP` (Deep Innovation Protection), `BackpropNEAT` (Lamarckian/Baldwinian MLX Adam), `RecurrentNAS`, `AmoebaNet`, `MultiObjectiveNAS` (NSGA-Net + 2D HV), `MultitaskNAS` (`SoftOrderMLXModel`) | Miikkulainen et al. 2019; Risi & Stanley 2021; Real et al. 2019; Meyerson & Miikkulainen 2018 |
| **Cellular & Developmental** | `NCA` (Growing & Self-Repairing), `CANEAT`, `HyperNCA`, `GCA` (Graph Cellular Automata), `NDP` (Cellular Mitosis), `LifelongNDP` (developmental Hebbian plasticity) | Mordvintsev et al. 2020; Grattarola et al. 2021; Najarro et al. 2022, 2023 |
| **Open-Ended Coevolution** | `POET`, `EnhancedPOET` (PATA-EC, unbounded 1D-CPPN terrains, ANNECS) with both authentic Box2D `BipedalWalkerPOET` (`env_backend="gym"`) and fused Metal `PoetEnv` (`env_backend="metal"`) | Wang et al. 2019, 2020 |
| **Meta-Learning & Plasticity** | `GLO`, `TaylorGLO`, `PANGAEA`, `PBT` (+ augmentation schedules), `HebbianMetaLearner` (fused Metal ABCD + OOD lifetime adaptation), `EvolvedOptimizer`, `ESMAML` (`ESMAMLNav`, `ESMAMLCartPole`), `AdaptiveESHyperNEAT` (unified CPPN quadtree + neuromodulated plasticity), `EvolvedNTM` / `NeuralTuringMachine` | Gonzalez & Miikkulainen 2020; Bingham et al. 2020; Jaderberg et al. 2017; Song et al. 2020; Risi & Stanley 2012; Graves et al. 2014; Greve et al. 2016 |
| **Generative AI Synergies** | `EvolutionaryModelMerge` (`merge_task_arithmetic`, `merge_slerp`, `merge_ties`, `merge_dare_ties`), `DataFlowModelMerge` (`DataFlowMergedModel` DFS layer-stacking), `WorldModel` (`VisionVAE`, `MDNRNN`, `VisualDodgeArena`), `LatentVariableEvolution` (`PlatformerLevelVAE` + C++20 jump-physics A\* + CMA-ES / MAP-Elites) | Akiba et al. 2024; Yadav et al. 2023; Yu et al. 2024; Ha & Schmidhuber 2018; Volz et al. 2018 |
| **Metal Benchmark Envs** | `CartPole`, `MazeRobot`, `PlanarWalker`, `OctopusArm`, `SodaraceEnv` (+ `SodaraceStudio`, `SodaraceInventionLab`, `SodaraceMuscleAdapter`, `CPPNSodaracer`, `SodaraceMorphologyEvolver`), `sphere`, `rosenbrock`, `rastrigin` | Fused single-dispatch Metal GPU kernels |

---

## Installation & Quickstart

### Prerequisites (Apple Silicon macOS)
- macOS on Apple Silicon (M1/M2/M3/M4), Python 3.11+, Xcode Command Line Tools (`clang++`), `cmake`, and `ninja`:
  ```bash
  brew install cmake ninja
  ```

### Install

```bash
git clone https://github.com/UrsaMajorrr/mane.git
cd mane

# Core install (compiles the C++20 + nanobind + Metal extension)
uv pip install -e .
# Or with pip: pip install -e .

# Optional extras:
uv pip install -e ".[viz]"   # matplotlib + pillow for animations
uv pip install -e ".[poet]"  # gymnasium[box2d] for authentic Box2D BipedalWalker POET
uv pip install -e ".[all]"   # everything
```

### Run the Test Suite (124 Tests)

```bash
SDL_VIDEODRIVER=dummy pytest -q tests
```

---

## Examples

### 1. OpenAI-ES on Fused Metal CartPole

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

### 2. Adaptive ES-HyperNEAT (Unified CPPN Quadtree + Neuromodulated Plasticity)

```python
import mane

in_coords = [(-0.75, -0.9), (-0.25, -0.9), (0.25, -0.9), (0.75, -0.9)]
out_coords = [(-0.5, 0.9), (0.5, 0.9)]

algo = mane.AdaptiveESHyperNEAT(in_coords, out_coords, popsize=48, seed=0)
for gen in range(40):
    stats = algo.step_tmaze(num_lifetimes=6, num_trials=10, switch_trial=5)
print(f"Best T-Maze fitness: {stats['best_fitness']:.3f} | Switch acc: {stats['best_switch_acc']:.3f}")
```

### 3. Zero-Gradient Evolutionary Model Merging (TIES & Data-Flow Space)

```python
import mane

# Merge two disjoint MLX specialists into one model with zero gradient steps
merger = mane.EvolutionaryModelMerge(base_model, [spec_a, spec_b], model_factory, method="ties", popsize=24)
for _ in range(24):
    rec = merger.step(eval_combined_accuracy)
merged_model = merger.build_model()

# Or evolve Data-Flow Space (DFS) layer-stacking without averaging hidden block weights
dfs = mane.DataFlowModelMerge([spec_a, spec_b], base_model=base_model, max_steps=6, popsize=32)
for _ in range(24):
    dfs.step(eval_combined_accuracy)
dfs_model = dfs.build_model()
```

### Runnable Scripts & Interactive 3D Studio

```bash
# Benchmarks & paper verification
python examples/benchmark_blackbox.py
python examples/train_cartpole.py
python examples/train_neat.py
python examples/train_hyperneat.py
python examples/train_es_hyperneat.py
python examples/train_multiagent_hyperneat.py
python examples/train_hypernetwork.py
python examples/verify_papers.py
python examples/verify_qd_and_deep_papers.py
python examples/profile_mane.py

# Interactive 3D CPPN breeding studio (EndlessForms-style in your browser)
python examples/interactive_3d_studio.py --serve

# Interactive SodaConstructor / Sodarace browser studio & Metal GPU evolution lab
python examples/sodarace_studio.py --serve

# Tabula-rasa AI hardware invention lab (zero human templates: chasm, wet ice, high-jump, cliffs)
python examples/invent_hardware.py

# Render any animation suite (requires `.[viz]`)
python examples/animate_2d.py
python examples/animate_neat.py
python examples/animate_hyperneat.py
python examples/animate_es_hyperneat.py
python examples/animate_multiagent_hyperneat.py
python examples/animate_cppn.py
python examples/animate_hypernetworks.py
python examples/animate_robots.py
python examples/animate_novelty_search.py
python examples/animate_qd_illumination.py
python examples/animate_map_elites_lineage.py
python examples/animate_deep_neuroevolution.py
python examples/animate_rtneat.py
python examples/animate_nca_ndp.py
python examples/animate_poet.py
python examples/animate_enas.py
python examples/animate_metalearn.py
python examples/animate_hebbian_ood.py
python examples/animate_es_maml.py
python examples/animate_adaptive_ntm.py
python examples/animate_genai.py
python examples/animate_sodarace.py
```

---

## Visual Gallery

<details>
<summary><b>1. Evolution Strategies, NEAT, CPPN, HyperNEAT, ES-HyperNEAT, Multiagent & HyperNetworks (8 animations)</b></summary>
<p align="center">
  <img src="assets/cmaes_rosenbrock.gif" width="49%" alt="CMA-ES on 2D Rosenbrock Valley" />
  <img src="assets/cartpole_evolution.gif" width="49%" alt="CartPole-v1 Neuroevolution on Metal GPU" />
</p>
<p align="center"><img src="assets/neat_evolution.gif" width="98%" alt="NEAT Structural & Decision-Boundary Evolution" /></p>
<p align="center"><img src="assets/hyperneat_evolution.gif" width="98%" alt="HyperNEAT CPPN, Receptive Field & Zero-Shot 16x16 Scaling" /></p>
<p align="center"><img src="assets/es_hyperneat_evolution.gif" width="98%" alt="ES-HyperNEAT Adaptive Quadtree Hidden-Neuron Discovery" /></p>
<p align="center"><img src="assets/multiagent_hyperneat_evolution.gif" width="98%" alt="Multiagent HyperNEAT 3D Team Formation & Zero-Shot K=4 to K=8 Scaling" /></p>
<p align="center"><img src="assets/cppn_evolution.gif" width="98%" alt="Standalone RGB CPPN Compositional Pattern Evolution" /></p>
<p align="center"><img src="assets/hypernetworks_showcase.gif" width="98%" alt="HyperNetworks, 2D DCT Compressed Network Search, DPPN, and Dynamic HyperRNN" /></p>
</details>

<details>
<summary><b>2. Quality-Diversity, Metal Robots, rtNEAT, Interactive 3D CPPN & Open-Ended POET (7 animations)</b></summary>
<p align="center"><img src="assets/robots_showcase.gif" width="98%" alt="Fused Metal Robot Environments: MazeRobot, PlanarWalker, and 8-DOF OctopusArm" /></p>
<p align="center"><img src="assets/novelty_search_maze.gif" width="98%" alt="Novelty Search vs Objective-Based NEAT on Deceptive Hard Maze" /></p>
<p align="center"><img src="assets/qd_illumination.gif" width="98%" alt="Pareto NSLC vs Grid MAP-Elites vs CVT-MAP-Elites" /></p>
<p align="center"><img src="assets/map_elites_lineage.gif" width="98%" alt="MAP-Elites, ME-ES, CMA-ME, CMA-MAE, and Differentiable CMA-MEGA" /></p>
<p align="center">
  <img src="assets/rtneat_arena.gif" width="49%" alt="rtNEAT Real-Time Neuroevolution in a Live NERO Arena" />
  <img src="assets/interactive_3d_cppn.gif" width="49%" alt="Interactive 3D CPPN Neuroevolution Watertight Artifacts" />
</p>
<p align="center"><img src="assets/poet_enhanced.gif" width="98%" alt="POET and Enhanced POET Box2D BipedalWalkerHardcore Terrain & Walker Coevolution" /></p>
</details>

<details>
<summary><b>3. Cellular & Developmental Neuroevolution: NCA, CA-NEAT, HyperNCA, GCA, NDP & Lifelong NDP (2 animations)</b></summary>
<p align="center"><img src="assets/nca_and_caneat.gif" width="98%" alt="Growing Self-Repairing NCA, CA-NEAT, and HyperNCA Morphogenesis" /></p>
<p align="center"><img src="assets/ndp_and_lifelong.gif" width="98%" alt="Graph Cellular Automata (GCA), NDP Cellular Mitosis, and Lifelong Hebbian NDP" /></p>
</details>

<details>
<summary><b>4. Deep Neuroevolution & ENAS: DIP, CoDeepNEAT, Backprop NEAT, Recurrent NAS, AmoebaNet, NSGA-Net & Multitask NAS (3 animations)</b></summary>
<p align="center"><img src="assets/deep_neuroevolution.gif" width="98%" alt="Deep Innovation Protection (DIP) and CoDeepNEAT 2D CNN NAS" /></p>
<p align="center"><img src="assets/enas_backprop_rnn.gif" width="98%" alt="Backprop NEAT (Lamarckian MLX Adam) and Evolved RNN / LSTM Cell DAGs" /></p>
<p align="center"><img src="assets/enas_amoeba_pareto_multitask.gif" width="98%" alt="AmoebaNet Regularized Evolution, Multi-Objective NSGA-Net, and Multitask Soft-Ordering NAS" /></p>
</details>

<details>
<summary><b>5. Evolutionary Meta-Learning & Plasticity: GLO, TaylorGLO, PANGAEA, PBT, Hebbian OOD, ES-MAML, Adaptive ES-HyperNEAT & NTM (6 animations)</b></summary>
<p align="center"><img src="assets/metalearn_loss_act_pbt.gif" width="98%" alt="GLO & TaylorGLO Evolved Loss Functions, PANGAEA Activations, and PBT Augmentation Schedules" /></p>
<p align="center"><img src="assets/metalearn_hebbian_optimizer.gif" width="98%" alt="Fused Metal GPU ABCD Hebbian Plasticity and CMA-ES Evolved Gradient Optimizer" /></p>
<p align="center"><img src="assets/hebbian_ood_adaptation.gif" width="98%" alt="OOD Lifetime Adaptation: Static MLP vs Neuromodulated ABCD Hebbian Plasticity" /></p>
<p align="center"><img src="assets/es_maml_showcase.gif" width="98%" alt="ES-MAML Hessian-Free Zero-Order Meta-RL Navigation and Few-Shot Sine Regression" /></p>
<p align="center"><img src="assets/adaptive_es_hyperneat.gif" width="98%" alt="Adaptive ES-HyperNEAT Unified CPPN Quadtree Geometry + Neuromodulated Plasticity" /></p>
<p align="center"><img src="assets/evolved_ntm.gif" width="98%" alt="Neural Turing Machine External Memory Tape, Marching Attention, and OOD Copy Generalization" /></p>
</details>

<details>
<summary><b>6. Synergies with Generative AI: Evolutionary Model Merging, World Models & Latent Variable Evolution (3 animations)</b></summary>
<p align="center"><img src="assets/model_merging.gif" width="98%" alt="Evolutionary Model Merging (Task Arithmetic, SLERP, TIES, DARE-TIES, DFS)" /></p>
<p align="center"><img src="assets/world_models.gif" width="98%" alt="World Models (Ha & Schmidhuber, 2018): Vision VAE, MDN-RNN Dream, CMA-ES Zero-Shot Transfer" /></p>
<p align="center"><img src="assets/latent_variable_evolution.gif" width="98%" alt="Latent Variable Evolution (MarioGAN): MLX Generator + C++20 A* + MAP-Elites" /></p>
</details>

---

## License & Citation

MANE is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
