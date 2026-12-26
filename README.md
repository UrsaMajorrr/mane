# MANE — MLX-Accelerated NeuroEvolution

A minimal, high-performance neuroevolution library for Apple Silicon built with the same two-layer architecture as PyTorch and MLX:

<p align="center">
  <img src="assets/cmaes_rosenbrock.gif" width="49%" alt="CMA-ES on 2D Rosenbrock Valley" />
  <img src="assets/cartpole_evolution.gif" width="49%" alt="CartPole-v1 Neuroevolution on Metal GPU" />
</p>
<p align="center">
  <img src="assets/neat_evolution.gif" width="98%" alt="NEAT Structural & Decision-Boundary Evolution on Metal GPU" />
</p>
<p align="center">
  <img src="assets/hyperneat_evolution.gif" width="98%" alt="HyperNEAT CPPN, Receptive Field & Zero-Shot 65,792-Weight 16x16 Scaling" />
</p>
<p align="center">
  <img src="assets/es_hyperneat_evolution.gif" width="98%" alt="ES-HyperNEAT Adaptive Quadtree Hidden-Neuron Discovery on Metal GPU" />
</p>
<p align="center">
  <img src="assets/multiagent_hyperneat_evolution.gif" width="98%" alt="Multiagent HyperNEAT Team Formation & Zero-Shot K=4 to K=8 Scaling on Metal GPU" />
</p>
<p align="center">
  <img src="assets/cppn_evolution.gif" width="98%" alt="Standalone RGB CPPN Compositional Pattern Evolution on Metal GPU" />
</p>
<p align="center">
  <img src="assets/hypernetworks_showcase.gif" width="98%" alt="HyperNetworks, 2D DCT Compressed Network Search, DPPN, and Dynamic HyperRNN on Metal GPU" />
</p>
<p align="center">
  <img src="assets/robots_showcase.gif" width="98%" alt="Fused Metal Robot Environments: MazeRobot, PlanarWalker Quadruped, and 8-DOF OctopusArm" />
</p>
<p align="center">
  <img src="assets/novelty_search_maze.gif" width="98%" alt="Novelty Search vs Objective-Based NEAT on Deceptive Hard Maze (Lehman & Stanley, 2011)" />
</p>
<p align="center">
  <img src="assets/qd_illumination.gif" width="98%" alt="Quality-Diversity Illumination: Pareto NSLC vs Grid MAP-Elites vs CVT-MAP-Elites on Metal GPU" />
</p>
<p align="center">
  <img src="assets/map_elites_lineage.gif" width="98%" alt="MAP-Elites Lineage: MAP-Elites, ME-ES, CMA-ME, CMA-MAE, and Differentiable CMA-MEGA on Metal GPU" />
</p>
<p align="center">
  <img src="assets/deep_neuroevolution.gif" width="98%" alt="Deep Neuroevolution: Deep Innovation Protection (DIP) and CoDeepNEAT 2D CNN NAS on Metal GPU" />
</p>
<p align="center">
  <img src="assets/rtneat_arena.gif" width="49%" alt="rtNEAT Real-Time Neuroevolution in a Live NERO Arena" />
  <img src="assets/interactive_3d_cppn.gif" width="49%" alt="Interactive 3D CPPN Neuroevolution (EndlessForms) Watertight Artifacts on Metal GPU" />
</p>
<p align="center">
  <img src="assets/nca_and_caneat.gif" width="98%" alt="Growing Self-Repairing NCA, CA-NEAT, and HyperNCA Morphogenesis on Metal GPU" />
</p>
<p align="center">
  <img src="assets/ndp_and_lifelong.gif" width="98%" alt="Graph Cellular Automata (GCA), NDP Cellular Mitosis, and Lifelong Hebbian NDP on Metal GPU" />
</p>
<p align="center">
  <img src="assets/poet_enhanced.gif" width="98%" alt="POET (2019) and Enhanced POET (2020) Open-Ended Box2D BipedalWalkerHardcore Terrain and Walker Coevolution" />
</p>
<p align="center">
  <img src="assets/enas_backprop_rnn.gif" width="98%" alt="Backprop NEAT (Lamarckian MLX Adam) and Evolved RNN / LSTM Cell DAGs on Metal GPU" />
</p>
<p align="center">
  <img src="assets/enas_amoeba_pareto_multitask.gif" width="98%" alt="AmoebaNet Regularized Evolution, Multi-Objective NSGA-Net Pareto Front, and Multitask Soft-Ordering NAS on Metal GPU" />
</p>
<p align="center">
  <img src="assets/metalearn_loss_act_pbt.gif" width="98%" alt="Chapter 11 Meta-Learning: GLO & TaylorGLO Evolved Loss Functions, PANGAEA Parametric Activations, and PBT Augmentation Schedules" />
</p>
<p align="center">
  <img src="assets/metalearn_hebbian_optimizer.gif" width="98%" alt="Chapter 11 Meta-Learning: Fused Metal GPU ABCD Hebbian Plasticity from Random Birth Weights and CMA-ES Evolved Gradient Optimizer" />
</p>
<p align="center">
  <img src="assets/hebbian_ood_adaptation.gif" width="98%" alt="OOD Lifetime Adaptation: Static Evolved MLP vs. Neuromodulated ABCD Hebbian Plasticity Under Sudden Motor Inversion & Unseen Physics" />
</p>
<p align="center">
  <img src="assets/es_maml_showcase.gif" width="98%" alt="ES-MAML (Song et al., 2020 ICLR): Hessian-Free Zero-Order 2D Meta-RL Navigation and Few-Shot Sine Regression on Metal GPU" />
</p>
<p align="center">
  <img src="assets/adaptive_es_hyperneat.gif" width="98%" alt="Adaptive ES-HyperNEAT (Risi & Stanley, 2012): Unified CPPN Quadtree Geometry + Neuromodulated Plasticity on Dynamic T-Maze" />
</p>
<p align="center">
  <img src="assets/evolved_ntm.gif" width="98%" alt="Neural Turing Machine (Graves et al. 2014 / Greve et al. 2016): External Memory Tape, Marching Head Attention, and OOD Copy Generalization" />
</p>
<p align="center">
  <img src="assets/model_merging.gif" width="98%" alt="Evolutionary Model Merging (Akiba et al., 2024): Zero-Gradient Parameter-Space (Task Arithmetic, SLERP, TIES, DARE-TIES) and Data-Flow Space Layer-Stacking" />
</p>
<p align="center">
  <img src="assets/world_models.gif" width="98%" alt="World Models (Ha & Schmidhuber, 2018): Vision VAE, MDN-RNN Latent Dream Rollouts, and CMA-ES Zero-Shot Real Transfer" />
</p>
<p align="center">
  <img src="assets/latent_variable_evolution.gif" width="98%" alt="Latent Variable Evolution (MarioGAN / Volz et al., 2018): MLX Platformer Generator, C++20 Jump-Physics A*, CMA-ES, and MAP-Elites QD Illumination" />
</p>

- **C++20 + JIT Metal Functional Core (`csrc/mane/`)**: Pure functional `init` / `ask` / `tell` strategies (`SimpleGA`, `OpenAIES`, `SNES`, `CMAES`), **Synergies with Generative AI (Chapter 13)** (`EvolutionaryModelMerge` & `DataFlowModelMerge` / `DataFlowMergedModel` implementing Akiba et al. 2024 Sakana AI zero-gradient Parameter-Space merging — C++20/MLX `merge_task_arithmetic`, `merge_slerp`, `merge_ties`, `merge_dare_ties` via `CMAES` — and C++20 Data-Flow Space layer-stacking graph evolution `dfs_merge_*`, recovering 91.7% TIES / 87.7% DFS combined accuracy vs. 47.0% naive 50/50 averaging; `WorldModel`, `VisionVAE`, `MDNRNN`, & `VisualDodgeArena` implementing Ha & Schmidhuber 2018 V–M–C latent-dream controller evolution via `CMAES` with zero-shot transfer to real RGB pixels; and `LatentVariableEvolution` & `PlatformerLevelVAE` implementing MarioGAN / Volz et al. 2018 latent-space level evolution backed by a fast C++20 jump-physics A\* evaluator `evaluate_platformer_batch` with `CMAES` + `MAPElites` illuminating 91/100 playable level niches in <1s), **Evolutionary Meta-Learning Suite (Chapter 11)** (`GLO` GP symbolic loss trees & `TaylorGLO` CMA-ES 3rd-order multivariate Taylor polynomial losses, `PANGAEA` evolved backprop-adaptable parametric activations, `PBT` Population-Based Training co-evolving live MLX weights, learning rates, and stochastic data augmentation schedules, `HebbianMetaLearner` backed by a **fused single-dispatch Metal GPU `hebbian_cartpole_rollout` kernel** solving CartPole to 500/500 from pure random birth weights via ABCD Hebbian plasticity, and `EvolvedOptimizer` CMA-ES symbolic gradient update rules, and `ESMAML` / `ESMAMLNav` / `ESMAMLCartPole` implementing Song et al. 2020 ICLR Hessian-Free Zero-Order & Hybrid ES-MAML with fused Metal GPU inner-loop adaptation kernels, `AdaptiveESHyperNEAT` implementing Risi & Stanley 2012 unified CPPN quadtree geometry + spatially targeted neuromodulated ABCD plasticity on a fused Metal GPU Dynamic T-Maze, and `EvolvedNTM` / `NeuralTuringMachine` implementing Graves et al. 2014 & Greve et al. 2016 external memory tape addressing with both a fused Metal GPU neuroevolution kernel and differentiable MLX `nn.Module` achieving 97% zero-shot OOD Copy accuracy), **Evolutionary Neural Architecture Search (ENAS) Suite** (`BackpropNEAT` combining NEAT structural speciation with MLX `mx.value_and_grad` Adam weight training in Lamarckian or Baldwinian mode, `RecurrentNAS` & `EvolvedRecurrentCell` evolving custom gated RNN/LSTM computation DAGs trained via BPTT, `AmoebaNet` & `AmoebaMLXModel` implementing Real et al. 2019 Regularized / Aging Evolution with FIFO oldest-eviction over Normal + Reduction 2D CNN cells, `MultiObjectiveNAS` NSGA-Net exact $M$-objective Pareto search with 2D Hypervolume over Accuracy vs. Parameters, and `MultitaskNAS` & `SoftOrderMLXModel` implementing Meyerson & Miikkulainen 2018 Soft-Ordering shared-module routing — paired with the reusable `mane.nas_viz` / `mane.viz` NAS visualization framework), **Open-Ended Coevolution: POET & Enhanced POET** (Wang et al. 2019 GECCO `POET` & Wang et al. 2020 ICML `EnhancedPOET` — supporting both the authentic Gymnasium Box2D `BipedalWalkerPOET` / `GymPoetEnv` from the papers via `env_backend="gym"` (`uv pip install -e '.[poet]'`) and a fused pure-Metal GPU `PoetEnv` backend via `env_backend="metal"`, with Minimal Criterion filtering, Direct + Proposal cross-environment transfers, **PATA-EC** rank-normalized behavioral novelty, **unbounded 1D-CPPN terrains**, and **ANNECS** tracking), **Cellular & Developmental Neuroevolution: NCA, CA-NEAT, HyperNCA, GCA, NDP & Lifelong NDP** (Mordvintsev et al. 2020 Growing & Self-Repairing `NCA` with differentiable `mx.grad` sample-pool training + fused zero-allocation Metal population kernels, variable-topology `CANEAT` evolved cellular automata on Metal GPU, Najarro et al. 2022 `HyperNCA` morphogenetic substrate-to-policy weight development, Grattarola et al. 2021 `GCA` Graph Cellular Automata, Najarro et al. 2023 `NDP` Neural Developmental Programs with cellular mitosis & self-assembling topologies, and `LifelongNDP` developmentally-encoded per-synapse ABCD neuromodulated Hebbian plasticity for online lifetime adaptation), **NEAT & rtNEAT** (Stanley & Miikkulainen 2002 topology-evolving networks with global innovation tracking, speciation, and topologically-sorted CSR Metal evaluation, plus Stanley, Bryant & Miikkulainen 2005 real-time steady-state `RtNEAT` with live NERO multi-agent adaptation), **Interactive 3D CPPN Evolution** (Clune & Lipson 2011 EndlessForms-style zero-coordinate-buffer Metal 3D volumetric `cppn_render_3d`, watertight Marching Tetrahedra mesh extraction with smooth normals & RGB vertex colors, Wavefront `.obj` / binary `.stl` export, and a built-in live browser 3D breeding studio), **Deep Neuroevolution: CoDeepNEAT & DIP** (Miikkulainen et al. 2019 two-population speciated Module + Blueprint cooperative coevolution assembling trainable MLX `Conv2d`/`DepthwiseSep`/`Residual`/`Linear` DAGs on Metal GPU, and Risi & Stanley 2021 `DIP` Deep Innovation Protection with $M$-objective NSGA-II over `(fitness, -age_k)` for end-to-end heterogeneous multi-component architectures), **Quality-Diversity Suite: Novelty Search, Pareto NSLC & Full MAP-Elites Lineage** (Lehman & Stanley 2008/2011 pure Novelty Search + exact NSGA-II non-dominated sorting/crowding `NSLC` with local niche replacement, Mouret & Clune 2015 Grid `MAPElites`, Vassiliades et al. 2018 `CVT-MAP-Elites` with Iso+LineDD & curiosity selection, Colas et al. 2020 `MEES` Fitness/Novelty ES emitters, Fontaine et al. 2020 `CMAME`, Fontaine & Nikolaidis 2023 `CMAMAE` soft-threshold MAP-Annealing, and Fontaine & Nikolaidis 2021 `CMAMEGA` / `CMA-MAEGA` Differentiable Quality Diversity via MLX Gradient Arborescence — backed by single-dispatch Metal $k$-NN & Voronoi kernels), **HyperNEAT** (Stanley et al. 2009 geometric CPPN-to-substrate encoding with single-dispatch Metal decoding, LEO gating, and zero-shot resolution scaling), **ES-HyperNEAT** (Risi & Stanley 2010/2012 adaptive quadtree hidden-neuron discovery with variance & band pruning compiled directly into variable-topology Metal CSR batches), **Multiagent HyperNEAT** (D'Ambrosio & Stanley 2008/2013 single-CPPN heterogeneous team encoding over 3D `(x, y, z)` stacked & coupled team substrates with zero-shot team-size scaling and a **513K+ episodes/sec** Metal Cooperative Pursuit engine), **HyperNetworks & Dynamic Indirect Encodings** (Ha, Dai & Le 2016 chunked & context-conditioned `HyperNetwork` and dynamic fast-weight `HyperRNN`, Koutník et al. 2010 2D/1D IDCT `DCTEncoder` Compressed Network Search, and Fernando et al. 2016 MLX-differentiable `DPPN`), **CPPN** (standalone compositional pattern producing networks with 11 geometric basis activations and a **1.56B–2.02B px/sec** zero-coordinate-buffer 2D Metal renderer), fused Metal kernels (`mlx::core::fast::metal_kernel` with transparent CPU fallback), black-box optimization suite (Sphere, Rosenbrock, Rastrigin), and single-dispatch Metal CartPole rollout engines (**1.34B env steps/sec** for MLPs, **64.5M env steps/sec** for HyperNEAT).
- **Zero-Copy Python Bindings (`csrc/bindings.cpp`)**: Built with `nanobind` sharing MLX's `NB_DOMAIN mlx` so `mlx::core::array` passes between Python and C++ with zero copies and full lazy-graph preservation.
- **Thin OO Python Frontend (`python/mane/`)**: PyTorch/MLX-idiomatic strategy classes (`SimpleGA`, `OpenAIES`, `SNES`, `CMAES`, `EvolutionaryModelMerge`, `DataFlowModelMerge`, `DataFlowMergedModel`, `WorldModel`, `VisionVAE`, `MDNRNN`, `VisualDodgeArena`, `LatentVariableEvolution`, `PlatformerLevelVAE`, `GLO`, `GLOLoss`, `TaylorGLO`, `TaylorGLOLoss`, `PANGAEA`, `PangaeaActivation`, `PBT`, `HebbianMetaLearner`, `EvolvedOptimizer`, `MetaLearnedOptimizer`, `ESMAML`, `ESMAMLNav`, `ESMAMLCartPole`, `AdaptiveESHyperNEAT`, `EvolvedNTM`, `NeuralTuringMachine`, `BackpropNEAT`, `RecurrentNAS`, `EvolvedRecurrentCell`, `AmoebaNet`, `AmoebaMLXModel`, `MultiObjectiveNAS`, `MultitaskNAS`, `SoftOrderMLXModel`, `POET`, `EnhancedPOET`, `BipedalWalkerPOET`, `GymPoetEnv`, `PoetEnv`, `NCA`, `CANEAT`, `HyperNCA`, `GCA`, `NDP`, `LifelongNDP`, `NEAT`, `RtNEAT`, `RtNeatArena`, `InteractiveCPPN3D`, `CoDeepNEAT`, `CdnMLXModel`, `DIP`, `NoveltySearch`, `NoveltyArchive`, `NSLC`, `MAPElites`, `MEES`, `CMAME`, `CMAMAE`, `CMAMEGA`, `HyperNEAT`, `ESHyperNEAT`, `Substrate`, `MultiAgentHyperNEAT`, `MultiAgentSubstrate`, `HyperNetwork`, `HyperRNN`, `DCTEncoder`, `DPPN`, `CPPN`) exposing `.ask()`, `.tell(...)`, and `.state`, fused Metal robot environments (`MazeRobot`, `PlanarWalker`, `OctopusArm`, `CartPole`), `mane.Policy(mlx.nn.Module)` for flattening/unflattening and `mx.vmap` batched forward passes, and `mane.viz` / `mane.nas_viz` / `mane.metalearn_viz` / `mane.genai_viz` for optimization, NAS Pareto/routing, meta-learning, generative AI, & topology animations.

## Quickstart

```bash
# Install in editable mode (compiles the C++20 nanobind extension)
uv pip install --no-build-isolation -e .

# Run tests
pytest

# Run benchmarks
python examples/benchmark_blackbox.py
python examples/train_cartpole.py
python examples/train_neat.py
python examples/train_hyperneat.py
python examples/train_es_hyperneat.py
python examples/train_multiagent_hyperneat.py
python examples/train_hypernetwork.py
python examples/verify_papers.py
python examples/profile_mane.py

# Render optimization animations (requires: uv pip install -e '.[viz]')
python examples/animate_2d.py
python examples/animate_cartpole.py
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
python examples/interactive_3d_studio.py --serve   # Live browser 3D CPPN breeding studio!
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
