#pragma once

#include <vector>

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

/// Precomputed geometric neural substrate for HyperNEAT (Stanley et al., 2009).
///
/// Maps layered neuron coordinates into a single contiguous query table aligned
/// with MANE's flat MLP parameter layout `[W_0, b_0, W_1, b_1, ...]`, enabling
/// single-dispatch Metal decoding from a CPPN `NeatBatch` directly into
/// `(popsize, num_params)` substrate weights.
struct HyperNeatSubstrate {
  std::vector<int> layer_sizes;
  int coord_dim = 2;
  int cppn_input_dim = 5;
  int num_params = 0;
  bool include_distance = true;
  bool query_bias = true;
  bool use_leo = false;
  float weight_threshold = 0.2f;
  float weight_scale = 3.0f;
  float bias_scale = 1.0f;

  mx::array queries;  // (num_params, cppn_input_dim) float32
  mx::array is_bias;  // (num_params,) int32: 0 for weight slot, 1 for bias slot
};

/// Construct a HyperNEAT substrate from per-layer coordinate arrays.
/// Each entry `layer_coords[k]` must have shape `(N_k, coord_dim)`.
HyperNeatSubstrate hyperneat_make_substrate(
    const std::vector<mx::array>& layer_coords,
    bool include_distance = true,
    bool query_bias = true,
    bool use_leo = false,
    float weight_threshold = 0.2f,
    float weight_scale = 3.0f,
    float bias_scale = 1.0f);

/// Decode an entire population of CPPN genomes (`NeatBatch`) over a geometric
/// `HyperNeatSubstrate` into flat MLP parameters `(popsize, substrate.num_params)`
/// in a single fused Metal GPU kernel dispatch (with exact CPU fallback).
mx::array hyperneat_decode(
    const NeatBatch& cppn_batch,
    const HyperNeatSubstrate& substrate);

/// Convenience forward pass for a decoded HyperNEAT substrate population:
///   params: (P, substrate.num_params) float32
///   x:      (B, in_dim) shared across all P genomes OR (P, B, in_dim)
///   output_activation: 0=identity, 1=tanh, 2=sigmoid, 3=relu
///   Returns (P, B, out_dim) float32.
mx::array hyperneat_substrate_forward(
    const mx::array& params,
    const mx::array& x,
    const std::vector<int>& layer_sizes,
    NeatActivation output_activation = NeatActivation::Identity);

} // namespace mane
