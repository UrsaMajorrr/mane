#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// rtNEAT — Real-Time NeuroEvolution of Augmenting Topologies
//   Stanley, Bryant & Miikkulainen (2005), "Real-Time Neuroevolution in the
//   NERO Video Game", IEEE Transactions on Evolutionary Computation 9(6):653-668.
//
// Continuous steady-state real-time evolution:
//   - Every tick: all P live agents act simultaneously via single-dispatch Metal CSR
//     evaluation (`rtneat_act`) and accumulate smoothed live fitness.
//   - Every `replacement_interval` ticks: the single worst eligible agent
//     (age >= `min_lifetime`) is replaced in-place by one newly bred NEAT offspring
//     from a fitness-proportionate species, while all other P-1 agents continue
//     operating uninterrupted!
// ============================================================================

struct RtNeatConfig {
  NeatConfig neat;
  int min_lifetime = 180;         // Minimum ticks before an agent can be replaced (Stanley 2005: m)
  int replacement_interval = 12;  // Ticks between single-agent replacements (Stanley 2005: n)
  float fitness_ema_alpha = 0.04f;// EMA decay for live responsiveness to mid-run reward changes
  int max_ineligible_age = 0;     // Optional cap; 0 = unlimited
};

struct RtNeatState {
  NeatState neat;
  NeatBatch compiled_batch;             // Cached GPU CSR batch (rebuilt only on replacement ticks!)
  std::vector<int32_t> ages;            // Ticks lived by each slot [0..P-1]
  std::vector<float> live_fitness;      // Current smoothed live fitness per slot
  std::vector<float> cumulative_reward; // Total accumulated reward in current lifetime per slot
  int total_ticks = 0;
  int total_replacements = 0;
  int ticks_since_replace = 0;
  int last_replaced_slot = -1;
  uint64_t rng_state = 0;
};

/// Initialize a live rtNEAT population and compile its initial GPU CSR NeatBatch.
RtNeatState rtneat_init(const RtNeatConfig& config, uint64_t seed = 0);

/// Compute actions for all P live agents simultaneously via Metal CSR forward pass.
///   obs: (P, num_inputs) -> actions (P, num_outputs)
mx::array rtneat_act(const RtNeatState& state, const mx::array& obs);

/// Advance rtNEAT by one simulation tick given per-agent instantaneous rewards `(P,)`.
/// Returns `replaced_slot` in `[0, P-1]` if an agent was replaced on this tick, or `-1`.
int rtneat_step_inplace(
    RtNeatState& state,
    const mx::array& step_rewards,
    const RtNeatConfig& config);

} // namespace mane
