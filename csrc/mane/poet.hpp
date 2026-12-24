#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "mane/neat.hpp"

namespace mx = mlx::core;

namespace mane {

// ============================================================================
// Parameterized 2D Bipedal/Quadruped Obstacle-Course Terrain (POET 2019 & 2020)
// ============================================================================

// Direct 5-factor POET (Wang et al., 2019 GECCO) obstacle-course encoding
struct PoetTerrainParams {
  float roughness = 0.0f;       // Surface jaggedness amplitude in [0, 3.0]
  float stump_height = 0.0f;    // Rectangular obstacle stump height in [0, 1.2]
  float stump_spacing = 4.0f;   // Mean spacing between stumps in [1.8, 6.0]
  float pit_width = 0.0f;       // Bottomless pit gap width in [0, 1.4]
  float stair_height = 0.0f;    // Ascending/descending stair step height in [0, 0.45]
  uint32_t terrain_seed = 0;    // Deterministic layout seed for procedural obstacles
};

// Rasterized 1D terrain heightfield + pit mask shared by BOTH direct POET terrains
// AND Enhanced POET (2020) unbounded 1D-CPPN terrains!
struct PoetTerrainField {
  mx::array heights;    // (num_samples,) float32 ground elevation h(x)
  mx::array pit_mask;   // (num_samples,) float32 1.0 where bottomless pit gap exists, else 0.0
  float dx = 0.25f;     // Horizontal spacing (meters) per heightfield sample
  float x_start = -2.0f;// World x coordinate of sample 0
  float course_len = 40.0f; // Target finish-line distance (meters)
};

// Full trajectory recording for visualizing a specialist agent crossing a POET obstacle course
struct PoetWalkerTrajectory {
  mx::array torso_xyth;  // (T, 3): [x, y, theta]
  mx::array keypoints;   // (T, 12): rear (hx,hy,kx,ky,fx,fy) + front (hx,hy,kx,ky,fx,fy)
  mx::array contacts;    // (T, 2): foot ground-contact flags
  mx::array rewards;     // (T,) per-step rewards
  float total_return = 0.0f;
  float distance_x = 0.0f;
  int steps = 0;
  bool fell = false;
};

// Build a rasterized POET terrain heightfield from direct 5-factor POET (2019) parameters.
PoetTerrainField poet_build_direct_terrain(
    const PoetTerrainParams& params,
    int num_samples = 220,
    float dx = 0.25f,
    float x_start = -2.0f,
    float course_len = 40.0f);

// Build an unbounded Enhanced POET (2020 ICML) terrain heightfield from a 1D CPPN NeatGenome!
//   CPPN inputs: [x_norm, sin_phase] (2 inputs) -> outputs: [elevation, pit_logit] (1 or 2 outputs).
//   `difficulty_scale` smoothly scales elevation amplitude & pit threshold from flat start (0 -> 1).
PoetTerrainField poet_build_cppn_terrain(
    const NeatGenome& cppn_genome,
    const NeatConfig& cppn_config,
    float difficulty_scale = 1.0f,
    float pit_threshold = 0.78f,
    int num_samples = 220,
    float dx = 0.25f,
    float x_start = -2.0f,
    float course_len = 40.0f);

// Single-dispatch fused Metal rollout for an MLP population `(P, num_params)` on a POET terrain!
//   Observation (24D): 16D proprioception (relative to local terrain height!) + 8 forward terrain/pit previews.
//   Action (4D): [rear_hip, rear_knee, front_hip, front_knee] joint torques via tanh.
//   Returns `(P,)` mean episode fitness across `num_episodes`.
mx::array poet_walker_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const PoetTerrainField& terrain,
    const mx::array& rng_key,
    int num_episodes = 2,
    int max_steps = 400);

// Record a single-episode trajectory for visualization & inspection.
PoetWalkerTrajectory poet_walker_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const PoetTerrainField& terrain,
    const mx::array& rng_key,
    int max_steps = 400);

// Compute Enhanced POET's PATA-EC (Performance of All Transferred Agents — Environment Characterization):
//   Given raw scores `(E, K)` of K agents across E environments:
//     1) Clip to `[mc_lower, mc_upper]`
//     2) Rank-normalize each environment's K scores into `[-0.5, +0.5]`
//   Returns `(E, K)` rank-normalized PATA-EC descriptor vectors!
mx::array poet_pata_ec_descriptors(
    const mx::array& score_matrix,
    float mc_lower,
    float mc_upper);

// Compute k-NN novelty of `candidate_vecs (C, D)` against `archive_vecs (A, D)` (used by both
// POET direct-parameter novelty and Enhanced POET PATA-EC novelty!).
mx::array poet_knn_novelty(
    const mx::array& candidate_vecs,
    const mx::array& archive_vecs,
    int k = 5);

} // namespace mane
