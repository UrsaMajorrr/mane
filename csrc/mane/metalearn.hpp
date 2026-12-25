#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Chapter 11: Evolutionary Meta-Learning C++20 + Metal GPU Core
//
// 1. Evolved Loss Functions: GLO (GP Expression Trees) & TaylorGLO
//    Gonzalez & Miikkulainen (2020 ICML / 2021 AAAI)
// 2. Evolved Parametric Activation Functions: PANGAEA
//    Bingham & Miikkulainen (2022)
// 3. Population-Based Training (PBT) + Evolved Data Augmentation Schedules
//    Jaderberg et al. (2017) & Ho et al. (2019 PBA)
// 4. Meta-Learned Local Plasticity (Najarro & Risi 2020 NeurIPS):
//    Fused Metal GPU ABCD Hebbian Plasticity from pure random birth weights
//    (including mid-episode perturbation / motor-inversion recovery!)
// 5. Evolved Gradient Optimizer (Bello et al. 2017 / Lion-Adam-SGD symbolic blend)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. GLO — Genetic Loss-Function Optimization (GP Expression Trees)
// ----------------------------------------------------------------------------

enum class GloOp : int32_t {
  // Terminals
  TargetY = 0,
  PredP = 1,
  Const = 2,
  // Unary ops
  Neg = 3,
  Abs = 4,
  Log = 5,     // log(|x| + eps)
  Exp = 6,     // exp(clamp(x, -4, 4))
  Square = 7,  // x^2
  Sqrt = 8,    // sqrt(|x| + eps)
  Tanh = 9,
  // Binary ops
  Add = 10,
  Sub = 11,
  Mul = 12,
  Div = 13,    // a / (|b| + eps)
  Max = 14,
  Min = 15,
};

struct GloNode {
  GloOp op = GloOp::PredP;
  int left = -1;
  int right = -1;
  float const_val = 1.0f;
};

struct GloGenome {
  int id = 0;
  int parent_id = -1;
  std::vector<GloNode> nodes;  // Root is always index 0
  float fitness = -std::numeric_limits<float>::infinity();
  float val_accuracy = 0.0f;
  std::string expr_str;
};

struct GloConfig {
  int popsize = 16;
  int max_depth = 4;
  int tournament_size = 3;
  int elitism = 2;
  float crossover_rate = 0.35f;
  float mutate_rate = 0.80f;
};

struct GloState {
  std::vector<GloGenome> population;
  GloGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

/// Canonical Cross-Entropy seed: -y * log(p)
GloGenome glo_ce_seed();

/// Canonical MSE seed: (y - p)^2
GloGenome glo_mse_seed();

/// Canonical Baikal-like GLO loss seed: -(log(p) - y / (|p| + eps))
GloGenome glo_baikal_seed();

std::string glo_format_expr(const GloGenome& genome);
GloState glo_init(const GloConfig& config, uint64_t seed = 0);
std::vector<GloGenome> glo_ask(const GloState& state);
GloState glo_tell(
    const GloState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const GloConfig& config);

// ----------------------------------------------------------------------------
// 2. PANGAEA — Evolved Parametric Activation Functions
// ----------------------------------------------------------------------------

enum class PangaeaOp : int32_t {
  InputX = 0,
  // Unary ops
  Neg = 1,
  Abs = 2,
  Square = 3,
  ReLU = 4,
  Sigmoid = 5,
  Tanh = 6,
  Sin = 7,
  Softplus = 8,
  Swish = 9,    // x * sigmoid(alpha * x)
  ELU = 10,     // x > 0 ? x : alpha * (exp(x) - 1)
  Erf = 11,
  // Binary ops
  Add = 12,
  Sub = 13,
  Mul = 14,
  Max = 15,
  Min = 16,
};

struct PangaeaNode {
  PangaeaOp op = PangaeaOp::InputX;
  int left = -1;
  int right = -1;
  float param = 1.0f;  // Learnable per-node scale/shape parameter alpha
};

struct PangaeaGenome {
  int id = 0;
  int parent_id = -1;
  std::vector<PangaeaNode> nodes;  // Root at index 0
  float fitness = -std::numeric_limits<float>::infinity();
  float val_accuracy = 0.0f;
  std::string expr_str;
};

struct PangaeaConfig {
  int popsize = 16;
  int max_depth = 3;
  int tournament_size = 3;
  int elitism = 2;
  float mutate_rate = 0.85f;
  float crossover_rate = 0.30f;
};

struct PangaeaState {
  std::vector<PangaeaGenome> population;
  PangaeaGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

PangaeaGenome pangaea_relu_seed();
PangaeaGenome pangaea_swish_seed();
PangaeaGenome pangaea_mish_seed();
std::string pangaea_format_expr(const PangaeaGenome& genome);

PangaeaState pangaea_init(const PangaeaConfig& config, uint64_t seed = 0);
std::vector<PangaeaGenome> pangaea_ask(const PangaeaState& state);
PangaeaState pangaea_tell(
    const PangaeaState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const PangaeaConfig& config);

// ----------------------------------------------------------------------------
// 3. Population-Based Training (PBT) + Evolved Data Augmentation Schedules
// ----------------------------------------------------------------------------

struct PbtHyperparams {
  float learning_rate = 3e-3f;
  float weight_decay = 1e-4f;
  float dropout = 0.05f;
  // Evolved data augmentation schedule parameters (PBA / AutoAugment style)
  float aug_noise_std = 0.05f;
  float aug_cutout_prob = 0.15f;
  float aug_shift_frac = 0.08f;
  float aug_mixup_alpha = 0.10f;
};

struct PbtMember {
  int id = 0;
  int donor_id = -1;
  PbtHyperparams hparams;
  float fitness = -std::numeric_limits<float>::infinity();
  float val_accuracy = 0.0f;
  int step = 0;
  bool exploited = false;
};

struct PbtConfig {
  int popsize = 12;
  float exploit_fraction = 0.25f;  // Bottom 25% copy top 25% weights & hparams
  float perturb_prob = 0.80f;
  float resample_prob = 0.15f;
  float lr_min = 3e-4f;
  float lr_max = 3e-2f;
  float wd_min = 1e-6f;
  float wd_max = 1e-2f;
  float max_dropout = 0.35f;
  float max_noise_std = 0.35f;
  float max_cutout_prob = 0.60f;
  float max_shift_frac = 0.25f;
  float max_mixup_alpha = 0.60f;
};

struct PbtStepResult {
  std::vector<int> donor_indices;  // donor_indices[i] == i if kept, else index to copy weights from
  std::vector<bool> exploited;
};

struct PbtState {
  std::vector<PbtMember> members;
  int best_idx = 0;
  float best_fitness = -std::numeric_limits<float>::infinity();
  int round = 0;
  uint64_t rng_state = 0;
};

PbtState pbt_init(const PbtConfig& config, uint64_t seed = 0);

/// Run one PBT exploit-and-explore round given current member fitnesses & accuracies.
/// Returns `(PbtStepResult, next_state)` telling the MLX trainer which member weights to copy.
std::pair<PbtStepResult, PbtState> pbt_exploit_and_explore(
    const PbtState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const PbtConfig& config);

// ----------------------------------------------------------------------------
// 4. Meta-Learned Hebbian Plasticity (Najarro & Risi, 2020 NeurIPS)
//    Fused Metal GPU Rollout from Pure Random Birth Weights!
// ----------------------------------------------------------------------------

/// Number of ABCD Hebbian plasticity parameters for a 2-layer plastic MLP
/// with layer sizes `[in_dim, hidden_dim, out_dim]` (5 coeffs per synapse: A, B, C, D, eta).
int hebbian_mlp_num_params(int in_dim, int hidden_dim, int out_dim);

/// Fused single-dispatch Metal GPU CartPole rollout where EVERY candidate policy
/// starts with completely RANDOM synaptic weights w ~ U(-init_scale, +init_scale)
/// and self-organizes purely via its evolved per-synapse ABCD Hebbian plasticity rule:
///     dw_ij = eta_ij * (A_ij * pre_i * post_j + B_ij * pre_i + C_ij * post_j + D_ij)
///
/// If `flip_step > 0`, the CartPole action force sign is inverted mid-episode at
/// `t == flip_step` to test true online lifetime re-adaptation without gradients!
///
/// Inputs:
///   `hebb_params`: (P, D_hebb) float32 where D_hebb = 5 * (in*H + H*out)
/// Returns:
///   `(mean_return (P,) float32, post_flip_return (P,) float32)`
std::pair<mx::array, mx::array> hebbian_cartpole_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 500,
    int flip_step = 0,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Record a single plastic CartPole episode (CPU trace) returning
/// `(states (T, 4), weight_norms (T, 2), actions (T,), total_return, steps)`
/// for visualizing live synaptic self-organization & mid-episode recovery!
struct HebbianEpisodeTrace {
  mx::array states;        // (T, 4) float32 [x, x_dot, theta, theta_dot]
  mx::array weight_norms;  // (T, 2) float32 [||W1||_F, ||W2||_F] over lifetime!
  mx::array w1_snapshots;  // (S, 4, H) float32 weight matrix snapshots across lifetime
  float total_return = 0.0f;
  int steps = 0;
};

HebbianEpisodeTrace hebbian_cartpole_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    uint64_t seed = 0,
    int max_steps = 500,
    int flip_step = 0,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Out-of-Distribution (OOD) physics & perturbation specification for CartPole.
struct CartPoleOodConfig {
  float gravity = 9.8f;
  float pole_length = 0.5f;
  float mass_pole = 0.1f;
  float force_left = 10.0f;
  float force_right = 10.0f;
  float wind_force = 0.0f;
  float obs_noise_std = 0.0f;
  float obs_theta_bias = 0.0f;
  int perturb_step = 0;       // If > 0, start nominal ID and switch to OOD physics at this step
  int flip_step = 0;          // If > 0, invert motor polarity at this step
  bool start_flipped = false; // Start episode with inverted motor polarity (-1)
  bool random_polarity = false; // Randomly sample +1/-1 polarity per episode (for meta-training)
};

/// Fused Metal GPU OOD rollout for Hebbian Plastic MLP (pure random birth weights).
/// Returns `(mean_return (P,), post_perturb_return (P,))`.
std::pair<mx::array, mx::array> hebbian_cartpole_ood_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 500,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Record a single OOD episode for a Hebbian Plastic MLP (CPU trace + live weight norms & W1 snapshots).
HebbianEpisodeTrace hebbian_cartpole_ood_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed = 0,
    int max_steps = 500,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Parameter count for an apples-to-apples static 2-layer tanh MLP (4 -> H -> 2, no bias, same as plastic net).
int static_cartpole_mlp_num_params(int hidden_dim);

/// Fused Metal GPU OOD rollout for a Static Evolved MLP (exact same 4->H->2 tanh architecture & physics).
/// Returns `(mean_return (P,), post_perturb_return (P,))`.
std::pair<mx::array, mx::array> static_cartpole_ood_rollout(
    const mx::array& static_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 500);

/// Record a single OOD episode for a Static Evolved MLP (returns same HebbianEpisodeTrace structure).
HebbianEpisodeTrace static_cartpole_ood_record(
    const mx::array& static_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed = 0,
    int max_steps = 500);

// ----------------------------------------------------------------------------
// 6. Neuromodulated Lifetime Hebbian Plasticity (Multi-Trial OOD Adaptation)
//    6D input [x, x_dot, theta, theta_dot, prev_action, prev_fail] -> H -> 3
//    Output 0,1: actions; Output 2: endogenous neuromodulator m_t in [-1, 1]!
//    Weights W1, W2 start random at birth and PERSIST across K trials so the
//    agent adapts online to unseen OOD polarity flips, sensor bias, & damage!
// ----------------------------------------------------------------------------

int lifetime_hebbian_num_params(int hidden_dim);
int lifetime_static_num_params(int hidden_dim);

struct LifetimeEpisodeTrace {
  mx::array trial_returns;   // (K,) float32 return per trial across the lifetime
  mx::array states;          // (total_steps, 4) float32
  mx::array trial_ids;       // (total_steps,) int32
  mx::array neuromod;        // (total_steps,) float32 endogenous m_t
  mx::array weight_norms;    // (total_steps, 2) float32 [||W1||_F, ||W2||_F]
  mx::array w1_trial_end;    // (K, 6, H) float32 W1 snapshot at end of each trial
  int total_steps = 0;
};

/// Fused Metal GPU multi-trial lifetime rollout for Neuromodulated ABCD Hebbian Plasticity.
/// If `flip_trial > 0`, motor polarity flips abruptly starting at trial `flip_trial`!
/// Returns `(mean_trial_return (P,), post_flip_trial_return (P,))`.
std::pair<mx::array, mx::array> lifetime_hebbian_cartpole_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_lifetimes = 4,
    int num_trials = 6,
    int max_steps = 400,
    int flip_trial = 0,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Exact apples-to-apples Static MLP (6 -> H -> 2) multi-trial lifetime rollout.
std::pair<mx::array, mx::array> lifetime_static_cartpole_rollout(
    const mx::array& static_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_lifetimes = 4,
    int num_trials = 6,
    int max_steps = 400,
    int flip_trial = 0);

/// Record a full K-trial lifetime trace for Neuromodulated Hebbian Plasticity.
LifetimeEpisodeTrace lifetime_hebbian_cartpole_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed = 0,
    int num_trials = 6,
    int max_steps = 400,
    int flip_trial = 0,
    float init_weight_scale = 0.15f,
    float weight_clamp = 4.0f);

/// Record a full K-trial lifetime trace for Static Evolved MLP (same 6D inputs & OOD physics).
LifetimeEpisodeTrace lifetime_static_cartpole_record(
    const mx::array& static_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed = 0,
    int num_trials = 6,
    int max_steps = 400,
    int flip_trial = 0);

} // namespace mane
