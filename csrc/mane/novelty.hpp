#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Novelty Search & Novelty Search with Local Competition (NSLC)
//   - Lehman & Stanley (2008 / 2011), "Abandoning Objectives: Evolution Through
//     the Search for Novelty Alone", Evolutionary Computation 19(2):189-223.
//   - Lehman & Stanley (2011, GECCO), "Evolving a Diversity of Virtual
//     Creatures through Novelty Search and Local Competition" (Pareto NSGA-II
//     over (novelty, local_competition) + unstructured QD archive).
//   - Cully & Demiris (2018), Quality & Diversity local niche replacement.
//   - Vassiliades & Mouret (2018), Iso+LineDD directional variation.
//   - Conti et al. (2018), NS-ES.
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

/// Compute k-NN behavioral novelty of `query_descriptors (P, D)` strictly against an
/// external reference set `ref_descriptors (R, D)` (excluding the query cloud itself —
/// used by Colas et al. (2020) ME-ES Explore emitters so antithetic ES gradients don't cancel!).
mx::array novelty_score_against_ref(
    const mx::array& query_descriptors,
    const mx::array& ref_descriptors,
    int k);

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

/// Exact Deb et al. (2002) NSGA-II fast non-dominated sorting + crowding distance
/// for 2 maximized objectives `(obj1, obj2)` (used by Lehman & Stanley 2011 NSLC).
/// Returns `(front_rank (N,) int32, crowding_dist (N,) float32, pareto_score (N,) float32)`
/// where `pareto_score` strictly preserves `(front_rank asc, crowding_dist desc)`.
std::tuple<mx::array, mx::array, mx::array> nsga2_rank_and_crowding(
    const mx::array& obj1,
    const mx::array& obj2);

// ============================================================================
// First-Class Quality-Diversity NSLC (Lehman & Stanley, 2011 GECCO)
//   - (mu + lambda) elitist NSGA-II Pareto survival on (novelty, local_comp)
//   - Iso+LineDD directional variation (Vassiliades & Mouret, 2018)
//   - Unstructured QD archive storing (params, descriptors, fitness) with
//     novel niche addition + local elitist niche replacement
// ============================================================================

struct NslcConfig {
  int num_dims = 2;
  int descriptor_dim = 2;
  int popsize = 64;                 // Population size mu (and offspring batch size lambda)
  int k = 15;                       // k-NN neighborhood size for novelty & local competition
  float init_mean = 0.0f;
  float init_sigma = 0.5f;
  float iso_sigma = 0.08f;          // Isotropic Gaussian mutation std (Iso+LineDD)
  float line_sigma = 0.20f;         // Directional line-recombination std (Iso+LineDD)
  float archive_sample_rate = 0.25f;// Fraction of parents sampled from QD archive niches
  float min_bound = -std::numeric_limits<float>::infinity();
  float max_bound = std::numeric_limits<float>::infinity();
  float threshold_init = 0.05f;
  float threshold_min = 1e-4f;
  float threshold_max = 1e4f;
  float threshold_inc = 1.05f;
  float threshold_dec = 0.95f;
  int target_add_high = 4;
  int adjust_gens = 5;
  float local_radius = 0.0f;        // <= 0 -> auto (local_radius_ratio * threshold)
  float local_radius_ratio = 0.5f;  // Local elitist replacement radius as fraction of rho_min
  int max_archive_size = 2048;
  int max_add_per_gen = 8;
};

struct NslcState {
  mx::array pop_params;             // (P, N) float32
  mx::array pop_descriptors;        // (P, D) float32
  mx::array pop_fitness;            // (P,) float32
  mx::array pop_novelty;            // (P,) float32
  mx::array pop_local_comp;         // (P,) float32
  mx::array pop_rank;               // (P,) int32
  mx::array pop_crowding;           // (P,) float32

  mx::array archive_params;         // (A, N) float32
  mx::array archive_descriptors;    // (A, D) float32
  mx::array archive_fitness;        // (A,) float32

  mx::array best_params;            // (N,) float32
  mx::array best_descriptor;        // (D,) float32
  float best_fitness = -std::numeric_limits<float>::infinity();

  int archive_size = 0;
  float threshold = 0.05f;
  int gens_since_add = 0;
  int total_added = 0;
  int total_replaced = 0;
  int pareto_front_size = 0;
  int generation = 0;
  bool initialized = false;
  uint64_t rng_state = 0;
};

/// Initialize a standalone Quality-Diversity NSLC optimizer.
NslcState nslc_init(const NslcConfig& config, uint64_t seed = 0);

/// Sample the next offspring population `(popsize, num_dims)` using NSGA-II tournament
/// selection + Iso+LineDD directional variation.
std::pair<mx::array, NslcState> nslc_ask(const NslcState& state, const NslcConfig& config);

/// Pure functional NSLC tell: Metal k-NN novelty/LC, (mu+lambda) NSGA-II Pareto survival,
/// and unstructured QD archive niche insertion + local elitist replacement.
NslcState nslc_tell(
    const NslcState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const NslcConfig& config);

/// In-place NSLC tell (returns `(novelty, local_comp, pareto_rank)` of surviving population).
std::tuple<mx::array, mx::array, mx::array> nslc_tell_inplace(
    NslcState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const NslcConfig& config);

} // namespace mane
