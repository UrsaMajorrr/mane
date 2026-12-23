#pragma once

#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Deep Innovation Protection (DIP)
//   Risi & Stanley (2021, AAAI / arXiv:1906.03846):
//   "Deep Innovation Protection: Confronting the Credit Assignment Problem in
//    Training Heterogeneous Neural Architectures"
//
// Solves evolutionary credit assignment in multi-component heterogeneous
// architectures (e.g. Vision/Encoder + Memory/RNN + Controller World Models)
// by tracking per-component innovation ages and running elitist (mu + lambda)
// M-objective NSGA-II over (task_fitness, -age_0, ..., -age_{K-1}).
// ============================================================================

/// Exact Deb et al. (2002) M-objective NSGA-II fast non-dominated sorting +
/// crowding distance over `objectives (N, M)` (all M objectives maximized).
/// Rows containing any non-finite value are mapped to -inf on all objectives.
/// Returns `(front_rank (N,) int32, crowding_dist (N,) float32, pareto_score (N,) float32)`.
std::tuple<mx::array, mx::array, mx::array> nsga2_rank_and_crowding_nd(
    const mx::array& objectives);

struct DipConfig {
  // Parameter counts of each heterogeneous sub-network / module (sum == num_dims)
  std::vector<int> module_dims = {16, 16};

  // Indices into module_dims whose mutations trigger innovation protection (age reset to 0).
  // E.g. {0} for Encoder -> Controller, or {0, 1} for Vision -> Memory -> Controller!
  std::vector<int> protected_modules = {0};

  // Per-module mutation probability (size == module_dims.size(), or empty for smart defaults:
  // 0.30 for protected upstream modules, 0.85 for downstream unprotected modules)
  std::vector<float> module_mutate_probs = {};

  // Per-module Gaussian perturbation std (size == module_dims.size(), or empty for default init_sigma*0.25)
  std::vector<float> module_mutate_sigmas = {};

  int popsize = 64;             // Parent population size mu
  int offspring_size = 64;      // Offspring batch size lambda
  float init_sigma = 0.5f;      // Initial weight sampling std
  float crossover_rate = 0.25f; // Module-level crossover probability
  int age_cap = 0;              // Optional age cap (> 0 caps max age)
  bool always_mutate_downstream = true;  // Prevent identical zero-mutation clones
  float min_bound = -std::numeric_limits<float>::infinity();
  float max_bound = std::numeric_limits<float>::infinity();
};

struct DipState {
  mx::array pop_params;       // (P, N) float32
  mx::array pop_fitness;      // (P,) float32
  mx::array pop_ages;         // (P, K) int32 (age per protected module)
  mx::array pop_rank;         // (P,) int32
  mx::array pop_crowding;     // (P,) float32

  mx::array offspring_ages;   // (L, K) int32 tracked from ask() -> tell()
  mx::array best_params;      // (N,) float32
  mx::array best_ages;        // (K,) int32
  float best_fitness = -std::numeric_limits<float>::infinity();

  int num_dims = 0;
  int pareto_front_size = 0;
  int total_upstream_innovations = 0;
  int generation = 0;
  bool initialized = false;
  uint64_t rng_state = 0;
};

/// Initialize a Deep Innovation Protection (DIP) optimizer.
DipState dip_init(const DipConfig& config, uint64_t seed = 0);

/// Sample the next offspring population `(offspring_size, num_dims)` using NSGA-II
/// binary tournament selection, module-aware mutation, and upstream age resets.
std::pair<mx::array, DipState> dip_ask(const DipState& state, const DipConfig& config);

/// Pure functional DIP tell: (mu + lambda) M-objective NSGA-II survival on
/// `[fitness, -age_0, ..., -age_{K-1}]`.
DipState dip_tell(
    const DipState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const DipConfig& config);

/// In-place DIP tell; returns `(pop_rank (P,) int32, pop_ages (P, K) int32)`.
std::pair<mx::array, mx::array> dip_tell_inplace(
    DipState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const DipConfig& config);

} // namespace mane
