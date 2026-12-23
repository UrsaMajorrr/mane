#pragma once

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace mane {

// ============================================================================
// CoDeepNEAT — Coevolutionary Deep NEAT
//   Miikkulainen, Liang, Meyerson, Rawal, Fink, Francon, Raju, Shahrzad,
//   Navruzyan, Duffy & Hodjat (2019, arXiv:1703.00548):
//   "Evolving Deep Neural Networks"
//
// Two-population cooperative coevolution in pure C++20:
//   1. Module Population (speciated NEAT DAGs of deep neural layers)
//   2. Blueprint Population (speciated NEAT macro-DAGs of Module Species pointers
//      + global optimizer hyperparameters)
// Assembles topologically sorted macro-layer DAG plans (`CdnAssembledNetwork`)
// instantiated and trained natively as MLX `nn.Module` networks on Metal GPU.
// ============================================================================

enum class CdnLayerType : int32_t {
  Linear = 0,
  Conv2d = 1,
  DepthwiseSep = 2,
  Residual = 3,
};

enum class CdnActivation : int32_t {
  ReLU = 0,
  GELU = 1,
  SiLU = 2,
  Tanh = 3,
};

struct CdnLayerNode {
  int id = 0;
  bool is_input = false;
  bool is_output = false;
  CdnLayerType layer_type = CdnLayerType::Linear;
  int width = 32;
  int kernel_size = 3;
  CdnActivation activation = CdnActivation::GELU;
  bool use_norm = true;
  float dropout = 0.0f;
};

struct CdnEdge {
  int in_node = 0;
  int out_node = 0;
  int innovation = 0;
  bool enabled = true;
};

struct CdnModuleGenome {
  int id = 0;
  int species_id = 0;
  std::vector<CdnLayerNode> nodes;
  std::vector<CdnEdge> edges;
  float fitness = 0.0f;
  int eval_count = 0;
};

struct CdnBlueprintNode {
  int id = 0;
  bool is_input = false;
  bool is_output = false;
  int module_species_id = 0;  // Points to a Module Species (CoDeepNEAT hallmark!)
};

struct CdnBlueprintGenome {
  int id = 0;
  int species_id = 0;
  std::vector<CdnBlueprintNode> nodes;
  std::vector<CdnEdge> edges;
  float learning_rate = 3e-3f;
  float weight_decay = 1e-4f;
  float fitness = 0.0f;
};

/// Topologically sorted macro-layer DAG ready for direct MLX nn.Module construction.
struct CdnAssembledLayer {
  int id = 0;
  bool is_input = false;
  bool is_output = false;
  CdnLayerType layer_type = CdnLayerType::Linear;
  int width = 32;
  int kernel_size = 3;
  CdnActivation activation = CdnActivation::GELU;
  bool use_norm = true;
  float dropout = 0.0f;
  int source_blueprint_node = -1;
  int source_module_id = -1;
  int source_module_species = -1;
};

struct CdnAssembledNetwork {
  int blueprint_idx = 0;
  int blueprint_id = 0;
  int blueprint_species = 0;
  std::vector<int> module_indices;               // Indices into state.modules that participated
  std::vector<CdnAssembledLayer> layers;         // Topologically sorted (index 0=input, back=output)
  std::vector<std::pair<int, int>> edges;        // Directed (src_layer_idx, dst_layer_idx)
  float learning_rate = 3e-3f;
  float weight_decay = 1e-4f;
  int num_modules = 0;
  int depth = 0;
};

struct CdnConfig {
  int module_popsize = 24;
  int blueprint_popsize = 16;
  int assemblies_per_gen = 16;   // Total assembled networks evaluated per generation
  int target_module_species = 4;
  int target_blueprint_species = 3;

  bool spatial_mode = false;     // false -> Linear/Residual MLP; true -> Conv2d/DepthwiseSep/Residual CNN
  std::vector<int> width_choices = {16, 32, 48, 64};
  std::vector<int> kernel_choices = {1, 3, 5};
  float max_dropout = 0.25f;

  // Module structural & hyperparameter mutation rates
  float mod_add_node_rate = 0.20f;
  float mod_add_edge_rate = 0.25f;
  float mod_mutate_param_rate = 0.60f;
  int mod_max_hidden_layers = 4;

  // Blueprint structural & species-pointer mutation rates
  float bp_add_node_rate = 0.22f;
  float bp_add_edge_rate = 0.25f;
  float bp_mutate_ptr_rate = 0.35f;
  float bp_mutate_lr_rate = 0.50f;
  int bp_max_modules = 5;

  float lr_min = 3e-4f;
  float lr_max = 3e-2f;
  float wd_min = 1e-6f;
  float wd_max = 1e-2f;
  float crossover_rate = 0.50f;
  float survival_rate = 0.50f;
  int elitism = 1;
};

struct CdnState {
  std::vector<CdnModuleGenome> modules;
  std::vector<CdnBlueprintGenome> blueprints;
  std::vector<CdnAssembledNetwork> last_assemblies;

  CdnAssembledNetwork best_network;
  float best_fitness = -std::numeric_limits<float>::infinity();
  bool has_best = false;

  int num_module_species = 0;
  int num_blueprint_species = 0;
  float mod_compat_thresh = 1.5f;
  float bp_compat_thresh = 1.5f;
  int next_mod_id = 1;
  int next_bp_id = 1;
  int next_mod_innov = 1;
  int next_bp_innov = 1;
  int generation = 0;
  uint64_t rng_state = 0;
};

/// Initialize both Module and Blueprint populations and assign initial species.
CdnState codeepneat_init(const CdnConfig& config, uint64_t seed = 0);

/// Assemble `assemblies_per_gen` deep neural network plans by combining Blueprints
/// with sampled representatives from their referenced Module Species.
std::pair<std::vector<CdnAssembledNetwork>, CdnState> codeepneat_ask(
    const CdnState& state,
    const CdnConfig& config);

/// Attribute assembled-network fitnesses back to Blueprints AND participating Modules
/// (averaging per module across all assemblies), then evolve & re-speciate BOTH populations.
void codeepneat_tell_inplace(
    CdnState& state,
    const std::vector<float>& fitnesses,
    const CdnConfig& config);

} // namespace mane
