#pragma once

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "mane/map_elites.hpp"
#include "mane/novelty.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Advanced MAP-Elites Emitter Family (Pure C++20 + MLX/Metal)
//   1. ME-ES    — Colas, Madhavan, Huizinga & Clune (2020, GECCO):
//                 "Scaling MAP-Elites to Deep Neuroevolution"
//   2. CMA-ME   — Fontaine, Togelius, Nikolaidis & Hoover (2020, GECCO):
//                 "Covariance Matrix Adaptation for the Rapid Illumination of
//                 Behavior Space"
//   3. CMA-MAE  — Fontaine & Nikolaidis (2023, GECCO Best Paper):
//                 "Covariance Matrix Adaptation MAP-Annealing"
//   4. CMA-MEGA — Fontaine & Nikolaidis (2021, NeurIPS):
//                 "Differentiable Quality Diversity" (Gradient Arborescence)
//                 + CMA-MAEGA when archive_lr < 1.0!
// ============================================================================

// ----------------------------------------------------------------------------
// 1. ME-ES (OpenAI-ES Fitness & Explore/Novelty Emitters + MAP-Elites Archive)
// ----------------------------------------------------------------------------

enum class MeesEmitterType : int32_t {
  Fitness = 0,  // OpenAI-ES maximizing objective fitness
  Explore = 1,  // OpenAI-ES maximizing k-NN behavioral novelty
};

struct MeesConfig {
  MapElitesConfig archive;
  NoveltyConfig novelty;
  std::vector<MeesEmitterType> emitter_types = {
      MeesEmitterType::Fitness, MeesEmitterType::Explore};
  int batch_size = 32;            // Candidates per emitter per step (antithetic pairs)
  float sigma = 0.08f;            // ES perturbation std
  float lr = 0.05f;               // Adam learning rate
  float adam_beta1 = 0.9f;
  float adam_beta2 = 0.999f;
  float adam_eps = 1e-8f;
  int steps_per_restart = 20;     // Jump emitter to a fresh archive elite every K steps
  bool antithetic = true;
};

struct MeesEmitterSlot {
  MeesEmitterType type = MeesEmitterType::Fitness;
  mx::array mean;     // (N,)
  mx::array adam_m;   // (N,)
  mx::array adam_v;   // (N,)
  mx::array last_eps; // (B, N)
  int adam_t = 0;
  int steps_since_restart = 0;
  int restarts = 0;
};

struct MeesState {
  MapElitesState archive;
  NoveltyState novelty;
  std::vector<MeesEmitterSlot> emitters;
  int total_restarts = 0;
  int generation = 0;
  uint64_t rng_state = 0;
};

MeesState mees_init(const MeesConfig& config, uint64_t seed = 0);

std::pair<mx::array, MeesState> mees_ask(const MeesState& state, const MeesConfig& config);

std::pair<mx::array, mx::array> mees_tell_inplace(
    MeesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MeesConfig& config);

// ----------------------------------------------------------------------------
// 2 & 3. CMA-ME (2020) & CMA-MAE (2023) Multi-Emitter Engine
// ----------------------------------------------------------------------------

enum class CmaEmitterType : int32_t {
  Improvement = 0,      // 2-tier CMA-ME or annealed CMA-MAE improvement ranking
  Optimizing = 1,       // Pure objective fitness ranking among accepted candidates
  RandomDirection = 2,  // Random unit BD direction projection ranking
};

struct CmaQdConfig {
  MapElitesConfig archive;  // archive_lr == 1.0 -> CMA-ME; archive_lr < 1.0 -> CMA-MAE!
  std::vector<CmaEmitterType> emitter_types = {
      CmaEmitterType::Improvement,
      CmaEmitterType::Improvement,
      CmaEmitterType::Improvement};
  int batch_size = 32;        // Offspring lambda per emitter
  float sigma0 = 0.2f;        // Initial / restart CMA-ES step size
  float sigma_min = 1e-6f;
  float sigma_max = 10.0f;
  float eig_eps = 1e-12f;
  int eig_interval = 1;       // Refresh eigendecomposition every K steps
  bool restart_on_empty = true;
  float tol_fun = 1e-3f;      // Restart when annealed delta collapses below tol_fun
  int stagnation_steps = 15;  // Restart CMA-MAE emitter if no true elite improves for K steps
};

struct CmaEmitterSlot {
  CmaEmitterType type = CmaEmitterType::Improvement;
  mx::array mean;      // (N,)
  float sigma = 0.2f;
  mx::array p_sigma;   // (N,)
  mx::array p_c;       // (N,)
  mx::array C;         // (N, N)
  mx::array B;         // (N, N)
  mx::array D;         // (N,)
  mx::array invsqrtC;  // (N, N)
  mx::array rand_dir;  // (D,) unit vector for RandomDirection emitter
  int step_count = 0;
  int eig_steps = 0;
  int no_elite_steps = 0;
  int restarts = 0;
};

struct CmaQdState {
  MapElitesState archive;
  std::vector<CmaEmitterSlot> emitters;
  int total_restarts = 0;
  int generation = 0;
  uint64_t rng_state = 0;
};

CmaQdState cma_qd_init(const CmaQdConfig& config, uint64_t seed = 0);

std::pair<mx::array, CmaQdState> cma_qd_ask(const CmaQdState& state, const CmaQdConfig& config);

std::pair<mx::array, mx::array> cma_qd_tell_inplace(
    CmaQdState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const CmaQdConfig& config);

// ----------------------------------------------------------------------------
// 4. CMA-MEGA (Fontaine & Nikolaidis, 2021 NeurIPS) & CMA-MAEGA (2023)
//    Differentiable Quality Diversity via Gradient Arborescence
// ----------------------------------------------------------------------------

struct CmaMegaConfig {
  MapElitesConfig archive;    // archive_lr == 1.0 -> CMA-MEGA; < 1.0 -> CMA-MAEGA!
  int num_emitters = 3;
  int batch_size = 32;        // Gradient arborescence branches per emitter
  float sigma_g = 0.5f;       // Initial/restart (D+1)-D coefficient CMA-ES step size
  float lr = 0.1f;            // Adam step size for moving emitter solution point theta
  float adam_beta1 = 0.9f;
  float adam_beta2 = 0.999f;
  float adam_eps = 1e-8f;
  float grad_eps = 1e-8f;     // Normalization epsilon for unit gradients
  bool normalize_grads = true;
  float sigma_min = 1e-6f;
  float sigma_max = 10.0f;
};

struct CmaMegaEmitterSlot {
  mx::array theta;          // (N,) current solution point
  mx::array adam_m;         // (N,)
  mx::array adam_v;         // (N,)
  int adam_t = 0;

  // Tiny (D+1)-dimensional CMA-ES over gradient coefficients c = (c_0, c_1, ..., c_D)
  mx::array coeff_mean;     // (D+1,)
  float sigma = 0.5f;
  mx::array p_sigma;        // (D+1,)
  mx::array p_c;            // (D+1,)
  mx::array C;              // (D+1, D+1)
  mx::array B;              // (D+1, D+1)
  mx::array D;              // (D+1,)
  mx::array invsqrtC;       // (D+1, D+1)

  mx::array last_coeffs;    // (lambda, D+1)
  mx::array last_norm_grads;// (D+1, N)
  int step_count = 0;
  int restarts = 0;
};

struct CmaMegaState {
  MapElitesState archive;
  std::vector<CmaMegaEmitterSlot> emitters;
  int total_restarts = 0;
  int generation = 0;
  uint64_t rng_state = 0;
};

CmaMegaState cma_mega_init(const CmaMegaConfig& config, uint64_t seed = 0);

/// Return current emitter solution points `(num_emitters, num_dims)` for gradient evaluation.
mx::array cma_mega_solution_points(const CmaMegaState& state);

/// Given objective gradients `grad_f (E, N)` and behavioral Jacobians `jac_bd (E, D, N)`
/// evaluated at `cma_mega_solution_points(state)`, sample the Gradient Arborescence
/// branches `(E * batch_size, N)`.
std::pair<mx::array, CmaMegaState> cma_mega_ask(
    const CmaMegaState& state,
    const mx::array& grad_f,
    const mx::array& jac_bd,
    const CmaMegaConfig& config);

/// Insert Gradient Arborescence branches into the archive, update emitter solution points
/// with Adam along the recombination-weighted gradient step, and adapt the (D+1)-D CMA-ES!
std::pair<mx::array, mx::array> cma_mega_tell_inplace(
    CmaMegaState& state,
    const mx::array& branches,
    const mx::array& descriptors,
    const mx::array& fitness,
    const CmaMegaConfig& config);

} // namespace mane
