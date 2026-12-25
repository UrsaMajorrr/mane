#pragma once

#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// ES-MAML — Simple Hessian-Free Meta-Learning
//   Song, Gao, Yang, Choromanski, Pacchiano & Tang (2020, ICLR):
//   "ES-MAML: Simple Hessian-Free Meta Learning"
//
// Fused Metal GPU zero-order ES-MAML kernels + C++20 outer-loop meta-optimizer:
//   - Outer loop: Antithetic OpenAI-ES with centered-rank shaping + Adam
//     updating meta-initialization theta_0 (and optional log inner step-size alpha).
//   - Inner loop (fused on Metal GPU!): Given meta-init theta^{(p)} and task tau,
//     samples M antithetic inner perturbations, rolls out the RL environment,
//     computes the zero-order ES inner gradient g_in, adapts theta' = theta + alpha * g_in
//     for K steps (pure Hessian-free!), and returns both pre- and post-adaptation returns!
// ============================================================================

/// Parameter count for the 2D Goal-Navigation MLP policy `[2, hidden_dim, 2]` with biases.
int es_maml_nav_num_params(int hidden_dim);

/// Fused single-dispatch Metal GPU Zero-Order ES-MAML evaluation on 2D Goal Navigation!
///
/// For each candidate `p in [0, P)` and each task goal `goals[b] = (gx, gy)` (`b in [0, B)`):
///   1. Evaluates pre-adaptation return `R_pre(theta_p, goal_b)`.
///   2. Runs `inner_steps` steps of zero-order antithetic ES adaptation (`inner_pop` perturbations,
///      std `inner_sigma`, step size `inner_lr`, optional z-score normalization) directly in
///      thread-private Metal registers!
///   3. Evaluates post-adaptation query return `R_post(theta'_p, goal_b)`.
///
/// Inputs:
///   `meta_params`: (P, D) float32 (or (D,) 1D)
///   `goals`:       (B, 2) float32 target (x, y) coordinates
///   `rng_key`:     (2,) uint32
/// Returns:
///   `(mean_post_return (P,), mean_pre_return (P,))`
std::pair<mx::array, mx::array> es_maml_nav_eval(
    const mx::array& meta_params,
    int hidden_dim,
    const mx::array& goals,
    const mx::array& rng_key,
    int inner_steps = 1,
    int inner_pop = 16,
    float inner_sigma = 0.25f,
    float inner_lr = 0.35f,
    int horizon = 30,
    bool hill_climb = false);

struct EsMamlNavTrace {
  mx::array pre_traj;       // (horizon + 1, 2) float32 trajectory BEFORE adaptation
  mx::array post_traj;      // (horizon + 1, 2) float32 trajectory AFTER adaptation
  mx::array adapted_params; // (D,) float32 adapted policy parameters theta'
  mx::array step_returns;   // (inner_steps + 1,) float32 return at inner step 0, 1, ..., K
  float pre_return = 0.0f;
  float post_return = 0.0f;
};

/// Run zero-order ES-MAML inner adaptation on a single 2D navigation goal and record both
/// pre-adaptation and post-adaptation trajectories + adapted parameters!
EsMamlNavTrace es_maml_nav_adapt_and_record(
    const mx::array& meta_params_1d,
    int hidden_dim,
    float goal_x,
    float goal_y,
    uint64_t seed = 0,
    int inner_steps = 1,
    int inner_pop = 24,
    float inner_sigma = 0.25f,
    float inner_lr = 0.35f,
    int horizon = 30,
    bool hill_climb = false);

/// Fused single-dispatch Metal GPU Zero-Order ES-MAML on variable-physics CartPole tasks!
/// Each task `tasks[b]` is a 4-tuple `[gravity, pole_length, wind_force, polarity_sign]`.
/// Evaluates `P` meta-initializations across `B` tasks with `inner_steps` zero-order ES steps.
/// Returns `(mean_post_return (P,), mean_pre_return (P,))`.
std::pair<mx::array, mx::array> es_maml_cartpole_eval(
    const mx::array& meta_params,
    int hidden_dim,
    const mx::array& tasks,
    const mx::array& rng_key,
    int inner_steps = 1,
    int inner_pop = 16,
    float inner_sigma = 0.25f,
    float inner_lr = 0.30f,
    int max_steps = 250);

} // namespace mane
