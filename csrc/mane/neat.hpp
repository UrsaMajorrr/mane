#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

enum class NeatNodeType : int32_t {
  Input = 0,
  Hidden = 1,
  Output = 2,
};

enum class NeatActivation : int32_t {
  Identity = 0,
  Tanh = 1,
  Sigmoid = 2,   // Classic NEAT steepened sigmoid: 1 / (1 + exp(-4.9 * x))
  ReLU = 3,
  Sin = 4,       // CPPN periodic basis: sin(pi * x)
  Gaussian = 5,  // CPPN radial/symmetric basis: exp(-x^2)
  Abs = 6,       // CPPN bilateral symmetry basis: |x|
  Cos = 7,       // CPPN shifted periodic basis: cos(pi * x)
  Square = 8,    // CPPN parabolic basis: clamp(x^2, 0, 16)
  Step = 9,      // CPPN crisp edge basis: x > 0 ? 1 : -1
  Hat = 10,      // CPPN localized triangle band: max(0, 1 - |x|)
};

struct NeatNodeGene {
  int32_t id = 0;
  NeatNodeType type = NeatNodeType::Hidden;
  float bias = 0.0f;
  NeatActivation activation = NeatActivation::Tanh;
};

struct NeatConnGene {
  int32_t in_node = 0;
  int32_t out_node = 0;
  float weight = 0.0f;
  bool enabled = true;
  int32_t innovation = 0;
};

struct NeatGenome {
  std::vector<NeatNodeGene> nodes;
  std::vector<NeatConnGene> connections;  // Kept sorted by innovation number
  float fitness = 0.0f;
  int32_t species_id = -1;

  int num_hidden() const;
  int num_enabled_connections() const;
};

struct NeatSpecies {
  int32_t id = 0;
  NeatGenome representative;
  std::vector<int> member_indices;
  float best_fitness = -1e30f;
  int stagnation = 0;
};

struct NeatConfig {
  int num_inputs = 2;
  int num_outputs = 1;
  int popsize = 150;
  int max_nodes = 64;   // Upper bound for GPU register-resident CSR evaluation
  int max_conns = 256;

  NeatActivation hidden_activation = NeatActivation::Tanh;
  NeatActivation output_activation = NeatActivation::Identity;
  // Optional set of activations for CPPN-NEAT / HyperNEAT hidden nodes (empty => use hidden_activation)
  std::vector<NeatActivation> allowed_hidden_activations;
  float activation_mutate_rate = 0.0f;
  bool initial_full_connect = true;
  float initial_connect_prob = 1.0f;

  // Weight & bias mutation
  float weight_init_std = 1.0f;
  float weight_mutate_rate = 0.8f;
  float weight_perturb_rate = 0.9f;
  float weight_mutate_power = 0.4f;
  float weight_clamp = 8.0f;
  float bias_mutate_rate = 0.7f;
  float bias_mutate_power = 0.4f;
  float bias_clamp = 8.0f;

  // Structural mutation
  float add_node_rate = 0.03f;
  float add_conn_rate = 0.05f;
  float toggle_conn_rate = 0.01f;

  // Crossover & reproduction
  float crossover_rate = 0.75f;
  float disable_inherited_rate = 0.75f;
  float survival_threshold = 0.25f;
  int species_elitism = 2;

  // Speciation (Stanley & Miikkulainen, 2002)
  float c1_excess = 1.0f;
  float c2_disjoint = 1.0f;
  float c3_weight = 0.4f;
  float compat_threshold = 3.0f;
  int target_species = 0;  // > 0 dynamically adjusts compat_threshold toward target_species
  float compat_step = 0.2f;
  int max_stagnation = 20;
};

/// Padded, topologically sorted CSR tensor batch of variable-topology NEAT genomes
/// ready for single-dispatch Metal GPU evaluation.
struct NeatBatch {
  mx::array node_bias;    // (P, max_nodes) float32
  mx::array node_act;     // (P, max_nodes) int32
  mx::array node_count;   // (P,) int32
  mx::array edge_start;   // (P, max_nodes) int32
  mx::array edge_end;     // (P, max_nodes) int32
  mx::array edge_src;     // (P, max_conns) int32
  mx::array edge_weight;  // (P, max_conns) float32
  int popsize = 0;
  int num_inputs = 0;
  int num_outputs = 0;
  int max_nodes = 0;
  int max_conns = 0;
};

struct NeatState {
  std::vector<NeatGenome> population;
  std::vector<NeatSpecies> species;
  NeatGenome best_genome;
  float best_fitness = -1e30f;
  int generation = 0;
  int next_node_id = 0;
  int next_innovation = 0;
  int next_species_id = 0;
  float compat_threshold = 3.0f;
  uint64_t rng_state = 0;
  // Historical markings: (in_node << 32 | out_node) -> innovation id
  std::unordered_map<uint64_t, int32_t> conn_innovations;
  // Split markings: split_conn_innovation -> new hidden node id
  std::unordered_map<int32_t, int32_t> split_innovations;
};

/// Pure functional NEAT lifecycle
NeatState neat_init(const NeatConfig& config, uint64_t seed = 0);

/// Compile the current population of variable-topology DAGs into a GPU-ready CSR NeatBatch.
NeatBatch neat_compile_batch(const std::vector<NeatGenome>& genomes, const NeatConfig& config);

/// Ask: returns the GPU-ready CSR NeatBatch for the current population.
std::pair<NeatBatch, NeatState> neat_ask(const NeatState& state, const NeatConfig& config);

/// Tell (pure functional): returns updated NeatState.
NeatState neat_tell(
    const NeatState& state,
    const mx::array& fitness,
    const NeatConfig& config);

/// Tell (in-place): avoids copying innovation hash maps & species across generations.
void neat_tell_inplace(
    NeatState& state,
    const mx::array& fitness,
    const NeatConfig& config);

/// Compatibility distance between two genomes (Stanley & Miikkulainen, 2002).
float neat_compatibility_distance(
    const NeatGenome& a,
    const NeatGenome& b,
    const NeatConfig& config);

/// Breed a single offspring genome from `(parent1, parent2)` via NEAT crossover +
/// weight/bias/structural/activation mutation, updating historical markings inside `state`.
NeatGenome neat_breed_one(
    const NeatGenome& parent1,
    float fit1,
    const NeatGenome& parent2,
    float fit2,
    NeatState& state,
    const NeatConfig& config,
    bool allow_crossover = true);

/// Vectorized forward pass over a NeatBatch using the fused CSR Metal kernel (with CPU fallback).
///   x: (B, num_inputs) -> outputs (P, B, num_outputs)
///   or (P, B, num_inputs) -> outputs (P, B, num_outputs)
mx::array neat_forward(const NeatBatch& batch, const mx::array& x);

/// Single-dispatch fused Metal CartPole rollout over an entire evolving NEAT population!
///   Requires batch.num_inputs == 4 and batch.num_outputs == 2.
///   Returns mean episode return of shape (P,) float32.
mx::array neat_cartpole_rollout(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_episodes = 4,
    int max_steps = 500);

} // namespace mane
