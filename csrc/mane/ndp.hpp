#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace mane {

// ============================================================================
// 1. Graph Cellular Automata (Grattarola, Livi & Alippi, 2021)
// ============================================================================
struct GcaConfig {
  int node_dim = 8;        // Per-node state vector dimension C
  int hidden_dim = 32;     // Shared message-update MLP hidden width
  int agg_mode = 0;        // 0: degree-normalized mean (D^-1 A H); 1: sum (A H)
  float fire_rate = 1.0f;  // Stochastic node update rate in (0, 1]
  float step_size = 0.5f;  // Residual update multiplier
  float state_clamp = 6.0f;
};

int gca_num_params(const GcaConfig& config);

// Single GCA message-passing & local update step:
//   node_states: (B, N, C), adj: (N, N) or (B, N, N), params: (num_params,) or (B, num_params)
mx::array gca_step(
    const mx::array& node_states,
    const mx::array& adj,
    const mx::array& params,
    const GcaConfig& config,
    const mx::array& rng_key);

// Multi-step GCA rollout for `steps` steps.
mx::array gca_rollout(
    const mx::array& node_states,
    const mx::array& adj,
    const mx::array& params,
    int steps,
    const GcaConfig& config,
    const mx::array& rng_key);

// ============================================================================
// 2. Neural Developmental Programs (Najarro, Sudhakaran & Risi, 2023)
// ============================================================================
struct NdpConfig {
  int num_inputs = 4;            // Sensory cells (indices 0 .. num_inputs - 1)
  int num_outputs = 2;           // Motor cells (indices num_inputs .. num_inputs + num_outputs - 1)
  int init_nodes = 8;            // Initial seed graph size (>= num_inputs + num_outputs)
  int max_nodes = 24;            // Maximum grown network size N_max
  int node_dim = 8;              // Developmental node state dimension C
  int hidden_dim = 24;           // Hidden width of shared local developmental rules
  int dev_steps = 6;             // Developmental morphogenesis cycles (message + mitosis + synapse)
  float mitosis_threshold = 0.0f;// Mitosis gate threshold above which an active cell divides
  int max_divisions_per_step = 4;// Cap new child cells spawned per developmental cycle
  float edge_threshold = 0.05f;  // Prune synapses with |W_ij| < edge_threshold
  float weight_scale = 1.5f;     // Scale factor on decoded synaptic weights
  int recurrent_steps = 2;       // Signal propagation ticks per policy forward pass
  float step_size = 0.5f;        // GCA developmental state update step size
};

struct NdpGrownGraph {
  mx::array weights;      // (P, N_max, N_max) grown synaptic weights W_ij
  mx::array biases;       // (P, N_max) grown node biases
  mx::array node_states;  // (P, N_max, C) final developmental cell states
  mx::array active_mask;  // (P, N_max) float32 0/1 live-node mask
  mx::array node_counts;  // (P,) int32 number of grown live nodes
};

int ndp_num_params(const NdpConfig& config);

// Grow an entire population of neural networks from seed graphs via local message passing,
// mitosis (cell division), and synaptic weight decoding.
NdpGrownGraph ndp_grow(
    const mx::array& params,
    const NdpConfig& config,
    const mx::array& rng_key);

// Evaluate grown NDP networks on batched observations:
//   obs: (P, num_inputs) -> (P, num_outputs)  OR  (P, B, num_inputs) -> (P, B, num_outputs)
mx::array ndp_forward(
    const NdpGrownGraph& grown,
    const mx::array& obs,
    const NdpConfig& config);

// ============================================================================
// 3. Lifelong NDP — Hebbian-Plasticity-Augmented NDP (Najarro et al., 2023)
// ============================================================================
struct LifelongNdpConfig {
  NdpConfig ndp;
  int plasticity_hidden = 16;     // Hidden width of shared ABCD Hebbian rule MLP [2*C -> Hp -> 5]
  float eta_scale = 0.15f;        // Max Hebbian learning rate per lifetime tick
  float weight_clamp = 4.0f;      // Clamp plastic synaptic weights to [-weight_clamp, +weight_clamp]
  bool modulate_by_reward = true; // 3-factor neuromodulated Hebbian when reward is supplied
};

struct LifelongNdpGrown {
  NdpGrownGraph graph;
  mx::array hebb_coeffs;  // (P, N_max, N_max, 5): [A, B, C, D, eta] per synapse
};

int lifelong_ndp_num_params(const LifelongNdpConfig& config);

// Grow both network topology/initial weights AND per-synapse developmental Hebbian plasticity rules!
LifelongNdpGrown lifelong_ndp_grow(
    const mx::array& params,
    const LifelongNdpConfig& config,
    const mx::array& rng_key);

// Single online lifetime step:
//   Runs grown network forward on `obs (P, num_inputs)` and applies local ABCD Hebbian weight update
//   modulated by optional `reward (P,)`. Returns `(motor_out (P, num_outputs), next_weights (P, N, N))`.
std::pair<mx::array, mx::array> lifelong_ndp_step(
    const mx::array& weights,
    const mx::array& biases,
    const mx::array& active_mask,
    const mx::array& hebb_coeffs,
    const mx::array& obs,
    const LifelongNdpConfig& config,
    const std::optional<mx::array>& reward = std::nullopt);

} // namespace mane
