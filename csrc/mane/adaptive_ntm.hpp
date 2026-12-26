#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "mane/es_hyperneat.hpp"
#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// 1. Adaptive ES-HyperNEAT (Risi & Stanley, 2010 / 2012)
//    "A Unified Approach to Evolving Plasticity and Neural Geometry"
//
// A single multi-output CPPN queried at (x1, y1, x2, y2, [d]) simultaneously
// discovers:
//   - Output 0: initial weight w0 (also drives ES-HyperNEAT quadtree discovery!)
//   - Outputs 1..5: per-synapse local ABCD Hebbian plasticity (A, B, C, D, eta)
//   - Output 6: spatial neuromodulation flag m_flag(x, y) marking modulatory
//     neurons whose activity gates plasticity on target neurons!
//
// Evaluated on a fused single-dispatch Metal GPU Dynamic T-Maze (Soltoggio
// et al. 2008; Risi & Stanley 2012) where high/low rewards silently switch
// arms mid-lifetime!
// ============================================================================

struct AdaptiveESConfig {
  ESHyperNeatConfig es;
  float mod_threshold = 0.25f;     // CPPN output 6 > mod_threshold => modulatory neuron
  float lr_scale = 0.35f;          // Scale for CPPN-encoded synaptic learning rate eta
  float abcd_scale = 1.5f;         // Scale for CPPN-encoded A, B, C, D coefficients
  float weight_clamp = 4.0f;       // Clamp live plastic weights in [-w_clamp, +w_clamp]
  int max_nodes = 48;              // Upper bound on total substrate neurons for Metal
  int max_conns = 256;             // Upper bound on expressed plastic synapses for Metal
};

struct AdaptiveESEdge {
  int src = 0;
  int dst = 0;
  float w0 = 0.0f;
  float A = 0.0f;
  float B = 0.0f;
  float C = 0.0f;
  float D = 0.0f;
  float eta = 0.0f;
};

struct AdaptiveESSubstrate {
  int num_inputs = 0;
  int num_hidden = 0;
  int num_outputs = 0;
  std::vector<std::pair<float, float>> node_coords;  // (N,) (x, y) coordinates in [-1, 1]^2
  std::vector<int32_t> node_types;                   // 0=Input, 1=Hidden, 2=Output
  std::vector<float> node_bias;                      // (N,) initial biases
  std::vector<int32_t> node_is_mod;                  // (N,) 1 if neuromodulatory neuron!
  std::vector<AdaptiveESEdge> edges;                 // Sparse plastic synapses
  std::vector<ESQuadRect> quad_rects;                // Optional recorded quadtree cells
};

/// Padded CSR batch of developed Adaptive ES-HyperNEAT plastic substrates for Metal GPU.
struct AdaptiveESBatch {
  mx::array node_bias;     // (P, max_nodes) float32
  mx::array node_is_mod;   // (P, max_nodes) int32
  mx::array node_count;    // (P,) int32
  mx::array edge_start;    // (P, max_nodes) int32
  mx::array edge_end;      // (P, max_nodes) int32
  mx::array edge_src;      // (P, max_conns) int32
  mx::array edge_w0;       // (P, max_conns) float32
  mx::array edge_abcd_eta; // (P, max_conns, 5) float32 [A, B, C, D, eta]
  int num_inputs = 0;
  int num_outputs = 0;
  int max_nodes = 48;
  int max_conns = 256;
};

/// Develop a single 7-output CPPN genome into an Adaptive ES-HyperNEAT plastic substrate.
AdaptiveESSubstrate adaptive_es_develop_genome(
    const NeatGenome& cppn,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const AdaptiveESConfig& config,
    bool record_quadtree = false);

/// Develop a population of 7-output CPPN genomes into a GPU-ready `AdaptiveESBatch`.
AdaptiveESBatch adaptive_es_develop_batch(
    const std::vector<NeatGenome>& cppns,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const AdaptiveESConfig& config);

/// Fused single-dispatch Metal GPU Dynamic Reward-Switching T-Maze rollout!
///
/// Exact Risi & Stanley (2012) T-Maze protocol:
///   - Inputs (4): `[left_wall_or_junction, right_wall_or_junction, corridor_progress, reward_pulse]`
///   - Outputs (2): `[turn_left_logit, turn_right_logit]`
///   - Each lifetime runs `num_trials` consecutive deployments (weights persist across trials!).
///   - High reward (+1.0) starts on one arm and switches to the opposite arm at `switch_trial`!
///   - Evaluates BOTH initial-arm Left and initial-arm Right lifetimes so static biases can't cheat!
///
/// Returns `(mean_fitness (P,), switch_accuracy (P,))`.
std::pair<mx::array, mx::array> adaptive_es_tmaze_rollout(
    const AdaptiveESBatch& batch,
    const mx::array& rng_key,
    int num_lifetimes = 4,
    int num_trials = 8,
    int switch_trial = 4,
    float weight_clamp = 4.0f);

struct AdaptiveTMazeTrace {
  mx::array trial_choices;    // (K,) int32 (-1=Left, +1=Right)
  mx::array trial_high_arm;   // (K,) int32 (-1=Left, +1=Right)
  mx::array trial_rewards;    // (K,) float32 (+1.0 high, +0.2 low)
  mx::array trial_weights;    // (K + 1, E) float32 plastic edge weights at birth & end of each trial!
  mx::array trial_mod_level;  // (K,) float32 mean neuromodulatory activity per trial
  float total_reward = 0.0f;
  float post_switch_acc = 0.0f;
};

/// Record a full K-trial Dynamic T-Maze lifetime trace for an AdaptiveESSubstrate (for viz!).
AdaptiveTMazeTrace adaptive_es_tmaze_record(
    const AdaptiveESSubstrate& sub,
    int initial_high_arm = -1,
    int num_trials = 8,
    int switch_trial = 4,
    float weight_clamp = 4.0f,
    bool enable_plasticity = true);

// ============================================================================
// 2. Evolvable Neural Turing Machines (ENTM)
//    Graves, Wayne & Danihelka (2014) + Greve, Jacobsen & Risi (2016 GECCO)
//
// Full external memory tape M_t (N_slots x M_width) with exact Graves et al.
// content-similarity addressing, interpolation gating, 3-way circular shift
// convolution, sharpening, erase/add writing, and reading — fused into a
// single-dispatch Metal GPU kernel for ultra-fast neuroevolution!
// ============================================================================

struct NtmConfig {
  int input_dim = 4;        // Input vector width (e.g. data bits + delimiter/cue flags)
  int output_dim = 3;       // Output vector width
  int hidden_dim = 16;      // Controller MLP/RNN hidden size
  int mem_slots = 12;       // Number of external memory tape slots N
  int mem_width = 4;        // Width of each memory vector W
};

/// Exact parameter count for the flat-parameter NTM controller evaluated by the Metal kernel.
int ntm_num_params(const NtmConfig& config);

/// Fused single-dispatch Metal GPU NTM Copy / Recall Task evaluation!
///
/// For each candidate `p in [0, P)` and each sequence in `inputs (B, T, input_dim)`:
///   - Runs the NTM controller + external memory tape step-by-step across all `T` timesteps.
///   - Computes negative masked MSE (or negative BCE-like error) over `targets (B, T, output_dim)`
///     weighted by `mask (B, T)` (1.0 during recall phase, 0.0 during write phase).
///
/// Returns `(fitness (P,), bit_accuracy (P,))`.
std::pair<mx::array, mx::array> ntm_copy_rollout(
    const mx::array& params,
    const NtmConfig& config,
    const mx::array& inputs,
    const mx::array& targets,
    const mx::array& mask);

struct NtmEpisodeTrace {
  mx::array outputs;       // (T, output_dim) float32 NTM predicted outputs
  mx::array read_weights;  // (T, mem_slots) float32 read head attention w_t^r
  mx::array write_weights; // (T, mem_slots) float32 write head attention w_t^w
  mx::array memory_hist;   // (T + 1, mem_slots, mem_width) float32 full memory tape snapshots!
  float mse = 0.0f;
  float bit_accuracy = 0.0f;
};

/// Record full NTM read/write head attention and memory tape evolution on a single sequence!
NtmEpisodeTrace ntm_copy_record(
    const mx::array& params_1d,
    const NtmConfig& config,
    const mx::array& input_seq,
    const mx::array& target_seq,
    const mx::array& mask_seq);

} // namespace mane
