#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/mlx.h"
#include "mane/neat.hpp"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Chapter 10: Evolutionary Neural Architecture Search (ENAS) C++20 Core
//
// 1. Backprop NEAT bridge:
//    Write MLX-trained continuous weights & biases back into NeatGenome
//    (Lamarckian inheritance) while preserving NEAT structural speciation.
// 2. Evolved Recurrent / LSTM Cells (Rawal & Miikkulainen, 2018; Jozefowicz
//    et al., 2015):
//    Evolving gated recurrent computation DAGs over (x_t, h_{t-1}, c_{t-1}).
// 3. AmoebaNet Regularized / Aging Evolution (Real et al., 2019 AAAI):
//    FIFO aging queue (evicts oldest individual, not worst) searching
//    NASNet-style Normal + Reduction convolutional cells.
// 4. Multi-Objective NAS (NSGA-Net style, Lu et al., 2019 GECCO):
//    Exact M-objective NSGA-II over AmoebaNet cells (accuracy, -params, -flops)
//    + exact 2D Hypervolume computation.
// 5. Multitask Soft-Ordering NAS (Meyerson & Miikkulainen, 2018 ICLR):
//    Shared module pool + evolved per-task depth-wise soft layer ordering.
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Backprop NEAT Weight Bridge
// ----------------------------------------------------------------------------

/// Extract enabled connection weights and non-input node biases from a NeatGenome
/// in deterministic order matching `neat_set_weights`.
std::pair<std::vector<float>, std::vector<float>> neat_get_trainable_params(
    const NeatGenome& genome);

/// Write back MLX-trained enabled connection weights and non-input node biases
/// into a NeatGenome (Lamarckian Backprop NEAT inheritance).
NeatGenome neat_set_trainable_params(
    const NeatGenome& genome,
    const std::vector<float>& conn_weights,
    const std::vector<float>& node_biases,
    float clamp_val = 8.0f);

/// Return a copy of `NeatState` with its population replaced (used by Lamarckian Backprop NEAT).
NeatState neat_with_population(
    const NeatState& state,
    const std::vector<NeatGenome>& population);

// ----------------------------------------------------------------------------
// 2. Evolved Recurrent / LSTM Cell Search (RecurrentNAS)
// ----------------------------------------------------------------------------

enum class RnnNodeOp : int32_t {
  InputX = 0,       // Projected current input x_t
  InputH = 1,       // Previous hidden state h_{t-1}
  InputC = 2,       // Previous cell memory c_{t-1}
  Add = 3,          // Affine sum of inputs (with learnable projections)
  Mul = 4,          // Elementwise gated product (Hadamard gate!)
  Sub = 5,          // Difference (a - b), enables (1 - g) complement gating
  Tanh = 6,         // tanh(sum(inputs))
  Sigmoid = 7,      // sigmoid(sum(inputs))
  ReLU = 8,         // relu(sum(inputs))
  SiLU = 9,         // silu(sum(inputs))
  Blend = 10,       // Learnable convex blend / residual highway
};

struct RnnCellNode {
  int id = 0;
  RnnNodeOp op = RnnNodeOp::Tanh;
  bool is_input = false;
  bool is_output_h = false;
  bool is_output_c = false;
};

struct RnnCellEdge {
  int in_node = 0;
  int out_node = 0;
  bool enabled = true;
};

struct RnnCellGenome {
  int id = 0;
  int parent_id = -1;
  std::vector<RnnCellNode> nodes;
  std::vector<RnnCellEdge> edges;
  int hidden_size = 32;
  float learning_rate = 5e-3f;
  float fitness = -std::numeric_limits<float>::infinity();
  int num_gates = 0;
  int depth = 0;
};

struct RnnNasConfig {
  int popsize = 20;
  int tournament_size = 4;
  int max_nodes = 14;
  int hidden_size = 32;
  bool use_cell_state = true;
  float add_node_rate = 0.30f;
  float add_edge_rate = 0.30f;
  float mutate_op_rate = 0.45f;
  float mutate_lr_rate = 0.35f;
  float crossover_rate = 0.25f;
  float lr_min = 1e-3f;
  float lr_max = 2e-2f;
  int elitism = 2;
};

struct RnnNasState {
  std::vector<RnnCellGenome> population;
  RnnCellGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

/// Canonical textbook LSTM cell encoded as an RnnCellGenome DAG.
RnnCellGenome rnn_cell_lstm_seed(int hidden_size = 32, float lr = 5e-3f);

/// Canonical GRU-like gated cell encoded as an RnnCellGenome DAG.
RnnCellGenome rnn_cell_gru_seed(int hidden_size = 32, float lr = 5e-3f);

/// Canonical simple Elman RNN cell encoded as an RnnCellGenome DAG.
RnnCellGenome rnn_cell_simple_seed(int hidden_size = 32, float lr = 5e-3f);

/// Return topologically sorted node indices for a cell genome.
std::vector<int> rnn_cell_topo_order(const RnnCellGenome& genome);

RnnNasState rnn_nas_init(const RnnNasConfig& config, uint64_t seed = 0);
std::vector<RnnCellGenome> rnn_nas_ask(const RnnNasState& state);
RnnNasState rnn_nas_tell(
    const RnnNasState& state,
    const std::vector<float>& fitness,
    const RnnNasConfig& config);

// ----------------------------------------------------------------------------
// 3. AmoebaNet — Regularized / Aging Evolution (Real et al., 2019 AAAI)
// ----------------------------------------------------------------------------

enum class AmoebaOp : int32_t {
  Identity = 0,
  Zero = 1,
  SepConv3x3 = 2,
  SepConv5x5 = 3,
  DilConv3x3 = 4,
  Conv1x1 = 5,
  AvgPool3x3 = 6,
  MaxPool3x3 = 7,
};

struct AmoebaBlock {
  int in1 = 0;  // Source node index (0 = h_{k-2}, 1 = h_{k-1}, 2.. = prior blocks)
  AmoebaOp op1 = AmoebaOp::SepConv3x3;
  int in2 = 1;
  AmoebaOp op2 = AmoebaOp::Identity;
};

struct AmoebaCellGenome {
  int id = 0;
  int parent_id = -1;
  int birth_step = 0;
  std::vector<AmoebaBlock> normal_blocks;
  std::vector<AmoebaBlock> reduce_blocks;
  int base_channels = 16;
  float learning_rate = 4e-3f;

  // Evaluated metrics
  float fitness = -std::numeric_limits<float>::infinity();
  float accuracy = 0.0f;
  int param_count = 0;
  float flops_k = 0.0f;  // Approximate KFLOPs for a canonical 2D spatial input
};

struct AmoebaConfig {
  int popsize = 24;          // Active aging queue capacity P
  int sample_size = 6;       // Tournament sample size S
  int num_blocks = 4;        // Pairwise combination blocks per cell (B)
  int base_channels = 16;
  int num_cells = 3;         // Normal -> Reduction -> Normal stack depth for FLOPs est.
  int input_hw = 16;         // Canonical input spatial size for FLOPs est.
  float op_mutate_prob = 0.55f;
  float lr_mutate_prob = 0.25f;
  float lr_min = 1e-3f;
  float lr_max = 1.5e-2f;
};

struct AmoebaState {
  std::vector<AmoebaCellGenome> queue;    // Active FIFO aging population (oldest at index 0!)
  std::vector<AmoebaCellGenome> history;  // Full chronological archive of every evaluated genome
  AmoebaCellGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int step = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

/// Analytical estimate of (param_count, flops_k) for an AmoebaCellGenome.
std::pair<int, float> amoeba_estimate_cost(
    const AmoebaCellGenome& genome,
    int input_channels = 3,
    int input_hw = 16,
    int num_classes = 4);

AmoebaState amoeba_init(const AmoebaConfig& config, uint64_t seed = 0);

/// Sample a single mutated offspring via Regularized Evolution tournament over `queue`.
std::pair<AmoebaCellGenome, AmoebaState> amoeba_propose(
    const AmoebaState& state,
    const AmoebaConfig& config);

/// Record evaluated child into the FIFO aging queue and evict the OLDEST genome once full.
AmoebaState amoeba_tell_one(
    const AmoebaState& state,
    const AmoebaCellGenome& evaluated_child,
    const AmoebaConfig& config);

/// Batch helper: propose `batch_size` children from the current queue (for parallel eval).
std::pair<std::vector<AmoebaCellGenome>, AmoebaState> amoeba_ask_batch(
    const AmoebaState& state,
    int batch_size,
    const AmoebaConfig& config);

/// Batch helper: push evaluated children into the aging queue in order, evicting oldest.
AmoebaState amoeba_tell_batch(
    const AmoebaState& state,
    const std::vector<AmoebaCellGenome>& evaluated_children,
    const AmoebaConfig& config);

// ----------------------------------------------------------------------------
// 4. Multi-Objective NAS (NSGA-Net over AmoebaNet Cells + 2D Hypervolume)
// ----------------------------------------------------------------------------

/// Exact 2D Hypervolume dominated by `points (N, 2)` (both maximized) relative to
/// reference point `(ref_x, ref_y)`. Points not dominating `(ref_x, ref_y)` are ignored.
float mo_hypervolume_2d(const mx::array& points, float ref_x = 0.0f, float ref_y = 0.0f);

struct MoNasConfig {
  int popsize = 20;
  int offspring_size = 12;
  int num_blocks = 4;
  int base_channels = 16;
  std::vector<int> channel_choices = {8, 12, 16, 24};
  float crossover_rate = 0.50f;
  float op_mutate_prob = 0.50f;
  float channel_mutate_prob = 0.25f;
  float ref_accuracy = 0.0f;
  float ref_neg_log_params = -6.0f;  // -log10(1e6)
};

struct MoNasState {
  std::vector<AmoebaCellGenome> population;
  std::vector<int> ranks;
  std::vector<float> crowding;
  std::vector<AmoebaCellGenome> last_offspring;
  std::vector<AmoebaCellGenome> pareto_front;
  float hypervolume = 0.0f;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

MoNasState monas_init(const MoNasConfig& config, uint64_t seed = 0);
std::pair<std::vector<AmoebaCellGenome>, MoNasState> monas_ask(
    const MoNasState& state,
    const MoNasConfig& config);
MoNasState monas_tell(
    const MoNasState& state,
    const std::vector<AmoebaCellGenome>& evaluated_offspring,
    const MoNasConfig& config);

// ----------------------------------------------------------------------------
// 5. Multitask Soft-Ordering NAS (Meyerson & Miikkulainen, 2018 ICLR)
// ----------------------------------------------------------------------------

enum class SoftModuleType : int32_t {
  Linear = 0,
  Residual = 1,
  Bottleneck = 2,
  Gated = 3,
};

struct SoftModuleSpec {
  SoftModuleType type = SoftModuleType::Residual;
  int activation = 1;  // 0=ReLU, 1=GELU, 2=SiLU, 3=Tanh
  float dropout = 0.0f;
};

struct SoftOrderGenome {
  int id = 0;
  int parent_id = -1;
  int num_tasks = 4;
  int num_modules = 4;
  int depth = 4;
  int hidden_dim = 32;
  std::vector<SoftModuleSpec> modules;
  // Flattened (num_tasks * depth * num_modules) initial routing logits S[t, d, m]
  std::vector<float> routing_logits;
  float learning_rate = 8e-3f;
  float routing_temperature = 1.0f;

  // Evaluated metrics
  float mean_accuracy = 0.0f;
  std::vector<float> task_accuracies;
  float fitness = -std::numeric_limits<float>::infinity();
};

struct MultitaskNasConfig {
  int popsize = 16;
  int num_tasks = 4;
  int num_modules = 4;
  int depth = 4;
  int hidden_dim = 32;
  int tournament_size = 4;
  int elitism = 2;
  float module_mutate_rate = 0.35f;
  float routing_mutate_rate = 0.70f;
  float routing_mutate_std = 0.65f;
  float crossover_rate = 0.40f;
  float lr_min = 2e-3f;
  float lr_max = 2e-2f;
};

struct MultitaskNasState {
  std::vector<SoftOrderGenome> population;
  SoftOrderGenome best_genome;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;
  int generation = 0;
  int next_id = 1;
  uint64_t rng_state = 0;
};

MultitaskNasState mtnas_init(const MultitaskNasConfig& config, uint64_t seed = 0);
std::vector<SoftOrderGenome> mtnas_ask(const MultitaskNasState& state);
MultitaskNasState mtnas_tell(
    const MultitaskNasState& state,
    const std::vector<SoftOrderGenome>& evaluated_pop,
    const MultitaskNasConfig& config);

} // namespace mane
