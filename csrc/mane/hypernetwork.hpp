#pragma once

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// 1. Chunked / Context-Conditioned HyperNetwork (Ha, Dai & Le, 2016)
//    A compact hypernetwork maps learned chunk embeddings z_k (plus optional
//    runtime context vector c) to blocks of a much larger target MLP's weights,
//    enabling 10x-30x parameter compression for CMA-ES / OpenAI-ES / SNES as
//    well as dynamic context-conditioned policy generation W(c) = H(z_k, c).
// ============================================================================

struct HyperNetConfig {
  std::vector<int> target_layer_sizes;  // Target MLP sizes, e.g. {4, 64, 2}
  int embed_dim = 8;                    // Latent embedding dim z_k per weight chunk
  int chunk_size = 64;                  // Number of target params generated per chunk
  int hidden_dim = 32;                  // Hypernetwork hidden layer width
  int context_dim = 0;                  // 0 => static HyperNetwork; > 0 => dynamic context-conditioned
  float output_scale = 1.0f;            // Scale factor applied to generated target weights
};

/// Compute the number of chunks required to cover `mlp_num_params(target_layer_sizes)`.
int hypernet_num_chunks(const HyperNetConfig& config);

/// Compute the total flat genome size of the HyperNetwork (chunk embeddings + hyper-MLP weights).
int hypernet_num_params(const HyperNetConfig& config);

/// Generate target MLP weights `(popsize, target_num_params)` from a population of
/// HyperNetwork genomes `(popsize, hypernet_num_params)`.
/// When `config.context_dim > 0`, `context` must have shape `(context_dim,)` or `(popsize, context_dim)`.
mx::array hypernet_generate_weights(
    const mx::array& hyper_params,
    const HyperNetConfig& config,
    const std::optional<mx::array>& context = std::nullopt);

// ============================================================================
// 2. Dynamic HyperRNN (Ha, Dai & Le, 2016 — Dynamic Indirect Encoding)
//    A small recurrent hyper-cell (h_hat) dynamically generates per-timestep
//    scaling vectors (d_h, d_x, d_b) that modulate a larger main RNN's weights
//    at every timestep:
//      h_hat_t = tanh(W_hh_hat h_hat_{t-1} + W_xh_hat [x_t, h_{t-1}] + b_hat)
//      d_h, d_x, d_b = linear projections of h_hat_t (with bias 1.0)
//      h_t = tanh(d_h * (W_h h_{t-1}) + d_x * (W_x x_t) + d_b * b)
//      y_t = W_out h_t + b_out
// ============================================================================

struct HyperRNNConfig {
  int input_dim = 4;
  int hidden_dim = 16;       // Main RNN hidden state size
  int output_dim = 2;
  int hyper_hidden_dim = 6;  // Small dynamic hyper-cell hidden state size
  int z_dim = 4;             // Bottleneck projection dim for dynamic weight scaling
};

/// Compute total flat genome size for a Dynamic HyperRNN.
int hyper_rnn_num_params(const HyperRNNConfig& config);

/// Execute a single batched timestep of a population of Dynamic HyperRNNs:
///   params:     (P, hyper_rnn_num_params) float32
///   x:          (P, B, input_dim) or (B, input_dim) float32
///   h_main:     (P, B, hidden_dim) float32
///   h_hyper:    (P, B, hyper_hidden_dim) float32
///   Returns:    (y_t (P, B, output_dim), next_h_main, next_h_hyper).
std::tuple<mx::array, mx::array, mx::array> hyper_rnn_step(
    const mx::array& params,
    const mx::array& x,
    const mx::array& h_main,
    const mx::array& h_hyper,
    const HyperRNNConfig& config);

/// Unroll a population of Dynamic HyperRNNs across an entire sequence:
///   params: (P, hyper_rnn_num_params) float32
///   x_seq:  (P, T, B, input_dim) or (T, B, input_dim) float32
///   Returns outputs of shape (P, T, B, output_dim) float32.
mx::array hyper_rnn_forward(
    const mx::array& params,
    const mx::array& x_seq,
    const HyperRNNConfig& config);

// ============================================================================
// 3. Compressed Network Search — 2D DCT Indirect Encoding (Koutnik et al., 2010)
//    Encodes each target layer's weight matrix W_l (M x N) as a compact block
//    of low-frequency 2D Discrete Cosine Transform coefficients C_l (k_m x k_n)
//    and reconstructs all (P, target_num_params) weights in a single Metal GPU
//    2D-IDCT kernel dispatch (with exact CPU fallback).
// ============================================================================

struct DCTConfig {
  std::vector<int> target_layer_sizes;  // Target MLP sizes, e.g. {4, 64, 2}
  int num_freqs = 4;                    // Max DCT frequencies per axis (capped at layer dim)
  bool compress_bias = true;            // Also compress 1D bias vectors with 1D DCT
  float weight_scale = 1.0f;            // Scale factor on reconstructed weights
};

/// Compute total compressed genome dimensionality in DCT frequency space.
int dct_num_params(const DCTConfig& config);

/// Reconstruct full target MLP weights `(popsize, mlp_num_params(target_layer_sizes))`
/// from compressed DCT genomes `(popsize, dct_num_params(config))` via 2D/1D IDCT.
mx::array dct_decode_weights(
    const mx::array& coeffs,
    const DCTConfig& config);

} // namespace mane
