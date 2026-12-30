#pragma once

#include <utility>
#include <vector>

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

/// Configuration for Evolvable Substrate HyperNEAT (Risi & Stanley, 2010 / 2012).
///
/// The user specifies only 2D input and output neuron coordinates in `[-1, 1]^2`.
/// Adaptive quadtree subdivision + variance & band pruning automatically discover
/// hidden neuron locations and sparse connectivity directly from each CPPN.
struct ESHyperNeatConfig {
  int initial_depth = 2;          // Minimum quadtree depth (depth 2 => 4x4 grid)
  int max_depth = 4;              // Maximum adaptive refinement depth (depth 4 => 16x16)
  float division_threshold = 0.03f;   // Subdivide quadrants whose CPPN variance exceeds this
  float variance_threshold = 0.03f;   // Stop extracting deeper once quadrant variance <= this
  float band_threshold = 0.20f;       // Band pruning threshold (keeps boundaries/peaks, prunes flats)
  int iteration_level = 1;            // Hidden discovery hops (1 => in->H->out, 2 => in->H1->H2->out)
  int max_hidden_nodes = 48;          // Cap discovered hidden neurons (keeps total <= 128 for Metal)
  int max_conns = 256;                // Cap expressed connections per phenotype
  bool include_distance = true;       // Append Euclidean distance d to CPPN query (x1, y1, x2, y2, [d])
  bool query_bias = true;             // Query CPPN at (0, 0, nx, ny, [||n||]) for node biases
  bool allow_direct_connections = false;  // Optional direct input->output connections
  float weight_threshold = 0.10f;     // Minimum |CPPN output| to express a connection
  float weight_scale = 3.0f;          // Scale factor for expressed substrate weights
  float bias_scale = 1.0f;            // Scale factor for expressed substrate biases
  NeatActivation hidden_activation = NeatActivation::Tanh;
  NeatActivation output_activation = NeatActivation::Identity;
};

/// A single quadtree leaf cell recorded during ES-HyperNEAT development (for inspection/viz).
struct ESQuadRect {
  float cx = 0.0f;
  float cy = 0.0f;
  float half_width = 1.0f;
  float value = 0.0f;
  int depth = 0;
};

/// Developed variable-topology ES-HyperNEAT substrate phenotype for a single CPPN genome.
struct ESSubstratePhenotype {
  NeatGenome genome;                                    // Sparse DAG ready for Metal CSR evaluation
  std::vector<std::pair<float, float>> input_coords;    // (x, y) of input neurons
  std::vector<std::pair<float, float>> hidden_coords;   // (x, y) of discovered hidden neurons
  std::vector<std::pair<float, float>> output_coords;   // (x, y) of output neurons
  std::vector<ESQuadRect> quad_rects;                   // Optional recorded quadtree leaf cells

  int num_hidden() const { return static_cast<int>(hidden_coords.size()); }
  int num_connections() const { return genome.num_enabled_connections(); }
};

/// Develop a single CPPN genome into a sparse variable-topology ES-HyperNEAT substrate phenotype.
/// `input_coords` must have shape `(N_in, 2)` and `output_coords` must have shape `(N_out, 2)`.
ESSubstratePhenotype es_hyperneat_develop_genome(
    const NeatGenome& cppn,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const ESHyperNeatConfig& config,
    bool record_quadtree = false);

/// Host-coordinate overload of `es_hyperneat_develop_genome` (zero MLX syncs; thread-safe).
ESSubstratePhenotype es_hyperneat_develop_genome_pts(
    const NeatGenome& cppn,
    const std::vector<std::pair<float, float>>& input_pts,
    const std::vector<std::pair<float, float>>& output_pts,
    const ESHyperNeatConfig& config,
    bool record_quadtree = false);

/// Develop an entire population of CPPN genomes into a GPU-ready `NeatBatch` (variable-topology
/// CSR format) ready for single-dispatch Metal `neat_forward` or `neat_cartpole_rollout`.
NeatBatch es_hyperneat_develop_batch(
    const std::vector<NeatGenome>& cppns,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const ESHyperNeatConfig& config);

} // namespace mane
