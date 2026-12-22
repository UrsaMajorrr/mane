#pragma once

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Black-Box Optimization Benchmarks (fitness = -loss, global maximum = 0.0)
// Input x: (popsize, num_dims) or (num_dims,) float32
// Output:  (popsize,) or () float32
// ============================================================================

mx::array sphere_fitness(const mx::array& x);
mx::array rosenbrock_fitness(const mx::array& x);
mx::array rastrigin_fitness(const mx::array& x);

// ============================================================================
// Vectorized Pure-MLX C++ CartPole-v1 Environment
// ============================================================================

struct CartPoleState {
  mx::array obs;           // (B, 4) float32: [x, x_dot, theta, theta_dot]
  mx::array done;          // (B,) bool
  mx::array total_reward;  // (B,) float32
  mx::array steps;         // (B,) int32
};

/// Reset `batch_size` CartPole environments with uniform(-0.05, 0.05) initial state.
CartPoleState cartpole_reset(int batch_size, const mx::array& rng_key);

/// Advance `batch_size` CartPole environments by one timestep using the fused Metal kernel.
CartPoleState cartpole_step(const CartPoleState& state, const mx::array& action);

// ============================================================================
// Fast C++ Batched MLP Policy & Zero-Python-Loop CartPole Rollout
// ============================================================================

/// Compute total flat parameter count for an MLP with given layer sizes, e.g. {4, 32, 2}.
int mlp_num_params(const std::vector<int>& layer_sizes);

/// Vectorized forward pass over a population of MLPs:
///   params: (P, num_params) float32
///   x:      (P, E, in_dim) or (P, in_dim) float32
///   Returns logits of shape (P, E, out_dim) or (P, out_dim).
mx::array batched_mlp_forward(
    const mx::array& params,
    const mx::array& x,
    const std::vector<int>& layer_sizes);

/// Execute complete CartPole rollouts for an entire population of MLPs purely in C++/Metal.
///   params:       (P, num_params) float32
///   layer_sizes:  e.g. {4, 32, 2} (first must be 4, last must be 2)
///   rng_key:      (2,) uint32
///   num_episodes: parallel episodes averaged per individual
///   max_steps:    maximum steps per episode (CartPole-v1 = 500)
///   Returns mean episode return of shape (P,) float32.
mx::array cartpole_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 500);

// ============================================================================
// Multi-Agent Cooperative Pursuit / Predator-Prey Benchmark (Metal + CPU)
//   K predators (6D observation -> 2D velocity) cooperatively flank & capture
//   an evading prey in [-1, 1]^2. Rewards fast capture + angular encirclement.
// ============================================================================

struct MultiAgentPursuitTrajectory {
  mx::array agent_positions;  // (T, K, 2) float32
  mx::array prey_positions;   // (T, 2) float32
  bool captured = false;
  int capture_step = 0;
  float total_return = 0.0f;
};

/// Evaluate a population of multi-agent teams `(P, K, params_per_agent)` on
/// Cooperative Pursuit in a single Metal GPU dispatch (with exact CPU fallback).
/// Each agent MLP must have input size 6 and output size 2.
/// Returns mean episode return of shape `(P,)` float32.
mx::array multiagent_pursuit_rollout(
    const mx::array& team_params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 160);

/// Record a full single-episode trajectory for a single team `(K, params_per_agent)`
/// (or `(1, K, params_per_agent)`) for visualization and analysis.
MultiAgentPursuitTrajectory multiagent_pursuit_record(
    const mx::array& team_params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int max_steps = 160);

} // namespace mane
