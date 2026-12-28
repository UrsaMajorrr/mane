# Changelog

All notable changes to MANE are documented in this file.

## [0.1.0] - 2026-12-27

Initial public release of **MANE (MLX-Accelerated NeuroEvolution)** for Apple Silicon.

### Added
- **C++20 + JIT Metal Functional Core (`csrc/mane/`)** with zero-copy `nanobind` (`NB_DOMAIN mlx`) bindings and transparent CPU fallbacks.
- **Evolution Strategies & GA**: `SimpleGA`, `OpenAIES`, `SNES`, `CMAES`, `Policy` (`mx.vmap`).
- **Topology & Indirect Encodings**: `NEAT`, `RtNEAT`, `CPPN` (1.56B–2.02B px/s Metal renderer), `InteractiveCPPN3D` (3D Marching Tetrahedra + browser studio), `HyperNEAT` (64.5M steps/s), `ESHyperNEAT`, and `MultiAgentHyperNEAT` (513K+ eps/s).
- **HyperNetworks & Compression**: `HyperNetwork`, dynamic `HyperRNN`, `DCTEncoder`, and MLX-differentiable `DPPN`.
- **Quality-Diversity**: `NoveltySearch`, Pareto `NSLC`, Grid & CVT `MAPElites`, `MEES`, `CMAME`, `CMAMAE`, and differentiable `CMAMEGA` / `CMA-MAEGA`.
- **Deep Neuroevolution & ENAS**: `CoDeepNEAT`, `DIP`, `BackpropNEAT`, `RecurrentNAS`, `AmoebaNet`, `MultiObjectiveNAS`, and `MultitaskNAS`.
- **Cellular & Developmental**: Growing & Self-Repairing `NCA`, `CANEAT`, `HyperNCA`, `GCA`, `NDP`, and `LifelongNDP`.
- **Open-Ended Coevolution**: `POET` and `EnhancedPOET` (authentic Box2D `BipedalWalkerPOET` + fused Metal `PoetEnv`).
- **Evolutionary Meta-Learning & Plasticity**: `GLO`, `TaylorGLO`, `PANGAEA`, `PBT`, `HebbianMetaLearner` (fused Metal ABCD + OOD lifetime adaptation), `EvolvedOptimizer`, `ESMAML` (6.2M eps/s), `AdaptiveESHyperNEAT`, and `EvolvedNTM` / `NeuralTuringMachine`.
- **Generative AI Synergies**: `EvolutionaryModelMerge` (Task Arithmetic, SLERP, TIES, DARE-TIES) & `DataFlowModelMerge` (DFS layer-stacking), `WorldModel` (V–M–C latent dream evolution), and `LatentVariableEvolution` (MarioGAN-style MLX generator + C++20 jump-physics A\* + MAP-Elites).
- **Fused Metal Environments & Benchmarks**: `CartPole` (1.34B steps/s), `MazeRobot`, `PlanarWalker`, `OctopusArm`, and 124 passing unit/integration tests.
