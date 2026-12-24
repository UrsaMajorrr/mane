#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

#include "mane/neat.hpp"

namespace mx = mlx::core;

namespace mane {

// ============================================================================
// 1. Growing Neural Cellular Automata (Mordvintsev et al., 2020 Distill)
// ============================================================================
struct NcaConfig {
  int channels = 16;             // Cell state vector size C (0..3 typically RGBA, 4..C-1 hidden)
  int hidden_dim = 64;           // Shared per-cell 2-layer update MLP hidden dimension
  float fire_rate = 0.5f;        // Stochastic asynchronous update probability in (0, 1]
  float alive_threshold = 0.1f;  // 3x3 max-pool alpha threshold (<= 0 disables alive masking)
  int alpha_channel = 3;         // Channel index representing cell life (< 0 disables alive masking)
  float step_size = 1.0f;        // Residual update multiplier: x <- x + step_size * dx
  bool use_laplacian = false;    // false: [id, sobel_x, sobel_y] (3*C); true: + laplacian (4*C)
  bool wrap_boundary = false;    // false: zero-padded boundary; true: toroidal periodic wrap
  float state_clamp = 10.0f;     // Clamp cell state magnitude to [-state_clamp, +state_clamp]
};

int nca_perception_dim(const NcaConfig& config);
int nca_num_params(const NcaConfig& config);

// Create canonical Mordvintsev seed grid (B, H, W, C): zeros everywhere except center cell
// has channels [alpha_channel..C-1] initialized to 1.0 (or channel 0..C-1 if alpha_channel < 0).
mx::array nca_seed_grid(
    int batch_size,
    int height,
    int width,
    int channels,
    int alpha_channel = 3);

// Punch a circular damage region of radius `radius` centered at (cx, cy) (zeroing all channels)
// to evaluate or train self-repairing regeneration.
mx::array nca_apply_damage(const mx::array& grid, float cx, float cy, float radius);

// Differentiable 3x3 Sobel (+ optional Laplacian) perception: (B, H, W, C) -> (B, H, W, perc_dim).
mx::array nca_perceive(const mx::array& grid, bool use_laplacian = false, bool wrap_boundary = false);

// Single NCA update step:
//   - If `params` is 1D (num_params,): differentiable MLX graph (works with mx.grad!) on grid (B, H, W, C).
//   - If `params` is 2D (P, num_params): fused Metal kernel across population grid (P, H, W, C).
mx::array nca_step(
    const mx::array& grid,
    const mx::array& params,
    const NcaConfig& config,
    const mx::array& rng_key);

// Multi-step NCA rollout for `steps` iterations (returns final grid, or all snapshots if return_trajectory).
mx::array nca_rollout(
    const mx::array& grid,
    const mx::array& params,
    int steps,
    const NcaConfig& config,
    const mx::array& rng_key);

// ============================================================================
// 2. CA-NEAT — Evolving Variable-Topology NEAT Rules as Cellular Automata
// ============================================================================
struct CaNeatConfig {
  int channels = 4;              // Cell channels C (e.g., 4 for RGBA or 2..8 for morphogenesis)
  bool use_sobel = true;         // true: [id, sobel_x, sobel_y] (3*C inputs); false: [id, mean_nbr] (2*C)
  float fire_rate = 1.0f;        // Stochastic update rate in (0, 1]
  float alive_threshold = 0.0f;  // Optional 3x3 alive masking threshold (<= 0 disables)
  int alpha_channel = 3;         // Alpha channel index when alive_threshold > 0
  float step_size = 0.25f;       // Residual update scale
  bool wrap_boundary = false;    // false: zero-pad; true: toroidal wrap
  float state_clamp = 4.0f;      // Clamp cell values to [-state_clamp, +state_clamp]
};

int ca_neat_input_dim(const CaNeatConfig& config);

// Single-dispatch fused Metal CA-NEAT step across an entire population of NeatBatch genomes!
//   grid: (P, H, W, C) -> (P, H, W, C)
mx::array ca_neat_step(
    const mx::array& grid,
    const NeatBatch& batch,
    const CaNeatConfig& config,
    const mx::array& rng_key);

// Multi-step CA-NEAT developmental rollout on Metal GPU.
mx::array ca_neat_rollout(
    const mx::array& grid,
    const NeatBatch& batch,
    int steps,
    const CaNeatConfig& config,
    const mx::array& rng_key);

// ============================================================================
// 3. HyperNCA — Growing Developmental Neural Networks (Najarro et al., 2022)
// ============================================================================
struct HyperNcaConfig {
  NcaConfig nca;                          // Developmental NCA rule configuration
  std::vector<int> target_layer_sizes;    // Target policy MLP architecture, e.g. {4, 32, 2}
  int grid_height = 8;                    // Developmental substrate height Gh
  int grid_width = 8;                     // Developmental substrate width Gw
  int dev_steps = 12;                     // Number of developmental NCA steps before weight readout
  float weight_scale = 1.0f;              // Scale factor applied to decoded target MLP weights
  bool coordinate_seed = true;            // Seed fixed (x, y) coordinates in channels [0, 1] at t=0
};

// Genome parameter count: nca_num_params(cfg.nca) + readout projection (C * out_per_cell + out_per_cell).
int hypernca_num_params(const HyperNcaConfig& config);

// Grow a population of (P, Gh, Gw, C) developmental substrates on Metal GPU and decode
// flat target MLP parameters (P, target_num_params) compatible with CartPole / MazeRobot / Walker!
mx::array hypernca_decode(
    const mx::array& hyper_params,
    const HyperNcaConfig& config,
    const mx::array& rng_key);

// Also return the grown (P, Gh, Gw, C) developmental grid alongside decoded weights (for visualization!).
std::pair<mx::array, mx::array> hypernca_develop_and_decode(
    const mx::array& hyper_params,
    const HyperNcaConfig& config,
    const mx::array& rng_key);

} // namespace mane
