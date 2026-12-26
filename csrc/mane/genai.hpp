#pragma once

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Chapter 13: Synergies with Generative AI — C++20 / MLX Functional Core
//
// 1. Evolutionary Model Merging (Akiba et al., 2024 Nature Machine Intelligence):
//    - Parameter-Space (PS): Task Arithmetic, SLERP, TIES-Merging (Yadav 2023),
//      and DARE-TIES (Yu 2024) directly on flat/per-layer MLX parameter arrays.
//    - Data-Flow Space (DFS): Evolutionary search over layer-execution routes
//      interleaving blocks across K specialist models.
// 2. Latent Variable Evolution (MarioGAN, Volz et al., 2018):
//    - Fast C++20 jump-physics A* platformer solvability & behavioral descriptor
//      evaluator returning exact playable jump paths, jump count, & tile density.
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Parameter-Space (PS) Model Merging Ops
// ----------------------------------------------------------------------------

/// Task Arithmetic: base + sum_k weights[k] * (models[k] - base).
/// `models` has shape `(K, ...)` matching `base` shape `(...)`; `weights` has shape `(K,)`.
mx::array merge_task_arithmetic(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights);

/// Spherical Linear Interpolation (SLERP) between two parameter tensors `w_a` and `w_b`.
/// Falls back smoothly to linear interpolation when vectors are nearly collinear.
mx::array merge_slerp(
    const mx::array& w_a,
    const mx::array& w_b,
    float t);

/// Exact TIES-Merging (Yadav et al., 2023 NeurIPS):
///   1. Trim each model's task vector (models[k] - base) keeping top `densities[k]` by |delta|.
///   2. Elect majority sign per parameter weighted by `weights[k]`.
///   3. Disjoint Merge: average only trimmed entries matching the elected sign.
mx::array merge_ties(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights,
    const mx::array& densities,
    float global_scale = 1.0f);

/// Exact DARE-TIES (Yu et al., 2024): random Bernoulli drop-and-rescale (drop_rate)
/// followed by TIES sign election & disjoint merge.
mx::array merge_dare_ties(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights,
    const mx::array& drop_rates,
    const mx::array& rng_key,
    float global_scale = 1.0f);

// ----------------------------------------------------------------------------
// 2. Data-Flow Space (DFS) Model Merging Evolution (Akiba et al., 2024)
// ----------------------------------------------------------------------------

struct DfsStepGene {
  int model_idx = 0;   // Which specialist model (0 .. K-1)
  int layer_idx = 0;   // Which block/layer inside that specialist (0 .. L-1)
  float scale = 1.0f;  // Residual / output scaling factor
  bool active = true;  // Whether this step is enabled (allows variable effective depth!)
};

struct DfsMergeGenome {
  int id = 0;
  std::vector<DfsStepGene> steps;
  // Blend weights for combining specialist classifier heads (size K, softmaxed)
  std::vector<float> head_logits;
  float fitness = -std::numeric_limits<float>::infinity();
};

struct DfsMergeConfig {
  int popsize = 24;
  int num_models = 2;
  int num_layers_per_model = 4;
  int max_steps = 6;
  int tournament_size = 4;
  int elitism = 2;
  float mutate_rate = 0.85f;
  float crossover_rate = 0.45f;
};

struct DfsMergeState {
  std::vector<DfsMergeGenome> population;
  DfsMergeGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

DfsMergeState dfs_merge_init(const DfsMergeConfig& config, uint64_t seed = 0);
std::vector<DfsMergeGenome> dfs_merge_ask(const DfsMergeState& state);
DfsMergeState dfs_merge_tell(
    const DfsMergeState& state,
    const std::vector<float>& fitness,
    const DfsMergeConfig& config);

// ----------------------------------------------------------------------------
// 3. MarioGAN-Style Platformer Level Jump-Physics A* Evaluator (LVE)
//    Tile codes: 0=Sky, 1=Ground/Brick, 2=Pipe/Block, 3=Coin, 4=Hazard/Enemy
// ----------------------------------------------------------------------------

struct PlatformerEvalResult {
  bool playable = false;
  float progress = 0.0f;      // Max x reached / (W - 1) in [0, 1]
  int path_length = 0;
  int num_jumps = 0;
  int coins_collected = 0;
  int num_hazards = 0;
  int num_gaps = 0;
  float solid_density = 0.0f; // Fraction of solid/pipe tiles
  float difficulty = 0.0f;    // Normalized difficulty descriptor in [0, 1]
  std::vector<std::pair<int, int>> path_xy;  // Winning (col, row) trajectory
};

/// Fast C++20 jump-physics BFS/A* playability & behavioral descriptor evaluator
/// for a 2D tile grid `(H, W)` int32 with tile IDs in `{0..4}`.
PlatformerEvalResult evaluate_platformer_level(const mx::array& tile_grid);

/// Batch evaluation over `(P, H, W)` int32 tile grids returning
/// `(playable (P,), progress (P,), difficulty (P,), density (P,), coins (P,))`.
std::vector<PlatformerEvalResult> evaluate_platformer_batch(const mx::array& tile_grids);

} // namespace mane
