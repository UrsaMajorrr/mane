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
// MAP-Elites & CVT-MAP-Elites (Quality-Diversity Illumination)
//   - Mouret & Clune (2015), "Illuminating search spaces by mapping elites",
//     arXiv:1504.04909.
//   - Vassiliades, Chatzilygeroudis & Mouret (2018), "Using Centroidal
//     Voronoi Tessellations to Scale Up the Multidimensional Archive of
//     Phenotypic Elites Algorithm", IEEE TEVC 22(4):623-630.
//   - Vassiliades & Mouret (2018), Iso+LineDD directional variation.
//   - Cully & Demiris (2018), Curiosity-driven elite selection.
//
// Pure C++20 + single-dispatch Metal CVT nearest-centroid kernel (zero B x C
// distance matrix allocation!) with exact CPU fallback.
// ============================================================================

enum class MapElitesMode : int32_t {
  Grid = 0,
  CVT = 1,
};

struct MapElitesConfig {
  int num_dims = 2;
  int descriptor_dim = 2;
  int batch_size = 64;
  MapElitesMode mode = MapElitesMode::Grid;

  // Grid mode: cells per behavioral dimension (size == descriptor_dim)
  std::vector<int> grid_shape = {25, 25};

  // CVT mode: number of Voronoi niches + Lloyd k-means parameters
  int num_centroids = 512;
  int cvt_samples = 16384;
  int cvt_iters = 25;

  // Behavioral descriptor bounds (size == descriptor_dim)
  std::vector<float> bd_min = {0.0f, 0.0f};
  std::vector<float> bd_max = {1.0f, 1.0f};

  // Genome initialization & Iso+LineDD variation
  int init_batches = 2;
  float init_mean = 0.0f;
  float init_sigma = 0.5f;
  float iso_sigma = 0.08f;
  float line_sigma = 0.20f;
  float min_bound = -std::numeric_limits<float>::infinity();
  float max_bound = std::numeric_limits<float>::infinity();

  // Optional Cully & Demiris (2018) curiosity-proportionate parent selection
  bool use_curiosity = false;

  // QD-Score baseline offset: qd_score = sum_{occupied c} (fitness[c] - qd_score_offset)
  float qd_score_offset = 0.0f;

  // MAP-Annealing soft threshold parameters (Fontaine & Nikolaidis, 2023 CMA-MAE):
  //   archive_lr = 1.0 -> standard MAP-Elites / CMA-ME (hard elite threshold)
  //   archive_lr in (0, 1) -> soft threshold t_c annealed from threshold_min toward f
  float archive_lr = 1.0f;
  float threshold_min = -std::numeric_limits<float>::infinity();
};

struct MapElitesState {
  mx::array elite_params;       // (C, N) float32
  mx::array elite_descriptors;  // (C, D) float32
  mx::array elite_fitness;      // (C,) float32 (-inf for empty cells)
  mx::array occupied;           // (C,) bool
  mx::array curiosity;          // (C,) float32
  mx::array centroids;          // (C, D) float32 (CVT mode) or (0, D) (Grid mode)
  mx::array thresholds;         // (C,) float32 soft acceptance thresholds (CMA-MAE)

  mx::array best_params;        // (N,) float32
  mx::array best_descriptor;    // (D,) float32
  float best_fitness = -std::numeric_limits<float>::infinity();

  int num_cells = 0;
  int num_filled = 0;
  float coverage = 0.0f;
  float qd_score = 0.0f;
  int total_added = 0;
  int total_improved = 0;
  int generation = 0;
  std::vector<int32_t> last_parent_cells;  // For curiosity credit assignment
  uint64_t rng_state = 0;
};

/// Detailed insertion diagnostics used by CMA-ME, CMA-MAE, ME-ES, and CMA-MEGA emitters.
struct MapElitesInsertResult {
  mx::array cells;       // (B,) int32 assigned niche cell
  mx::array status;      // (B,) int32: 2=new cell, 1=improved/accepted, 0=rejected
  mx::array delta;       // (B,) float32: improvement over threshold (or fitness for new CMA-ME cell)
  mx::array inserted;    // (B,) bool: whether true elite in cell was added/replaced
};

/// Detailed in-place archive insertion supporting both hard elitism (archive_lr == 1)
/// and Fontaine & Nikolaidis (2023) batch MAP-Annealing soft thresholds (archive_lr < 1).
MapElitesInsertResult map_elites_insert_detailed(
    MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config);

/// Initialize an empty Grid or CVT MAP-Elites archive (computes CVT centroids via Lloyd's k-means).
MapElitesState map_elites_init(const MapElitesConfig& config, uint64_t seed = 0);

/// Map behavioral descriptors `(B, D)` to integer niche cell indices `(B,) int32`
/// (O(1) arithmetic for Grid mode; single-dispatch Metal nearest-centroid kernel for CVT mode).
mx::array map_elites_assign_cells(
    const mx::array& descriptors,
    const MapElitesState& state,
    const MapElitesConfig& config);

/// Sample the next batch of candidate solutions `(batch_size, num_dims)` via random init
/// (for the first `init_batches` generations) or elite sampling + Iso+LineDD variation.
std::pair<mx::array, MapElitesState> map_elites_ask(
    const MapElitesState& state,
    const MapElitesConfig& config);

/// Pure functional MAP-Elites archive update.
MapElitesState map_elites_tell(
    const MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config);

/// In-place MAP-Elites archive update.
/// Returns `(cell_indices (B,) int32, inserted_mask (B,) bool)`.
std::pair<mx::array, mx::array> map_elites_tell_inplace(
    MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config);

} // namespace mane
