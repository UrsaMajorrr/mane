#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Novelty Search & Novelty Search with Local Competition (NSLC)
//   Lehman & Stanley (2008 / 2011), "Abandoning Objectives: Evolution Through
//   the Search for Novelty Alone", Evolutionary Computation 19(2):189-223.
//   Conti et al. (2018), NS-ES.
//
// Pure C++20 + register-resident Metal GPU k-NN sparseness kernel (zero O(P*A)
// distance-matrix allocation!) with exact CPU fallback.
// ============================================================================

struct NoveltyConfig {
  int descriptor_dim = 2;
  int k = 15;                     // Number of nearest neighbors (Lehman & Stanley 2011: k=15)
  float threshold_init = 0.05f;   // Initial novelty threshold rho_min for archive insertion
  float threshold_min = 1e-4f;
  float threshold_max = 1e4f;
  float threshold_inc = 1.05f;    // Multiply threshold if > target_add_high added in one gen
  float threshold_dec = 0.95f;    // Multiply threshold if 0 added for adjust_gens consecutive gens
  int target_add_high = 4;        // Lehman & Stanley (2011): raise rho_min if > 4 added in 1 gen
  int adjust_gens = 5;            // Lower rho_min after this many gens with 0 additions
  float archive_add_prob = 0.0f;  // Optional probabilistic archive insertion (Gomes et al., 2015)
  int max_archive_size = 4096;    // Sliding FIFO cap to bound GPU archive memory
  int max_add_per_gen = 8;        // Cap archive additions per generation for uniform coverage
};

struct NoveltyState {
  mx::array archive_descriptors;  // (A, D) float32
  mx::array archive_fitness;      // (A,) float32
  int archive_size = 0;
  float threshold = 0.05f;
  int gens_since_add = 0;
  int total_added = 0;
  int generation = 0;
  uint64_t rng_state = 0;
};

/// Initialize an empty Novelty Search archive.
NoveltyState novelty_init(const NoveltyConfig& config, uint64_t seed = 0);

/// Compute k-NN behavioral novelty (and optional NSLC local competition score in [0, 1])
/// of `descriptors (P, D)` against `descriptors U archive_descriptors` using a single-dispatch
/// register-resident Metal k-NN kernel (no P x (P+A) matrix allocation!).
/// Returns `(novelty (P,), local_competition (P,))`.
std::pair<mx::array, mx::array> novelty_score(
    const NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness = std::nullopt);

/// Pure functional novelty evaluation + archive update + dynamic threshold adaptation.
/// Returns `(novelty (P,), local_competition (P,), next_state)`.
std::tuple<mx::array, mx::array, NoveltyState> novelty_update(
    const NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness = std::nullopt);

/// In-place archive update (avoids Python-side state churn in tight loops).
/// Returns `(novelty (P,), local_competition (P,))`.
std::pair<mx::array, mx::array> novelty_update_inplace(
    NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness = std::nullopt);

} // namespace mane
