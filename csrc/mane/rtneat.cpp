#include "mane/rtneat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mane {

namespace {

struct FastRng {
  uint64_t s;
  explicit FastRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform() {
    return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
  }
  int randint(int bound) {
    return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
  }
};

void validate_rtneat_config(const RtNeatConfig& cfg) {
  if (cfg.neat.popsize < 2) {
    throw std::invalid_argument("RtNeatConfig: popsize must be >= 2");
  }
  if (cfg.min_lifetime < 1 || cfg.replacement_interval < 1) {
    throw std::invalid_argument("RtNeatConfig: min_lifetime and replacement_interval must be >= 1");
  }
  if (cfg.fitness_ema_alpha <= 0.0f || cfg.fitness_ema_alpha > 1.0f) {
    throw std::invalid_argument("RtNeatConfig: fitness_ema_alpha must be in (0, 1]");
  }
}

void assign_to_species(
    NeatState& st,
    int slot,
    const NeatConfig& cfg) {
  auto& g = st.population[static_cast<size_t>(slot)];
  for (auto& sp : st.species) {
    if (neat_compatibility_distance(g, sp.representative, cfg) < st.compat_threshold) {
      g.species_id = sp.id;
      sp.member_indices.push_back(slot);
      return;
    }
  }
  NeatSpecies ns;
  ns.id = st.next_species_id++;
  ns.representative = g;
  ns.member_indices.push_back(slot);
  g.species_id = ns.id;
  st.species.push_back(std::move(ns));
}

void remove_slot_from_species(NeatState& st, int slot) {
  for (auto it = st.species.begin(); it != st.species.end();) {
    auto& m = it->member_indices;
    m.erase(std::remove(m.begin(), m.end(), slot), m.end());
    if (m.empty()) {
      it = st.species.erase(it);
    } else {
      ++it;
    }
  }
}

void respeciate_all(NeatState& st, const NeatConfig& cfg) {
  st.species.clear();
  for (int i = 0; i < static_cast<int>(st.population.size()); ++i) {
    assign_to_species(st, i, cfg);
  }
}

} // namespace

RtNeatState rtneat_init(const RtNeatConfig& config, uint64_t seed) {
  validate_rtneat_config(config);
  NeatState neat = neat_init(config.neat, seed);
  respeciate_all(neat, config.neat);
  NeatBatch batch = neat_compile_batch(neat.population, config.neat);
  int P = config.neat.popsize;
  return RtNeatState{
      std::move(neat),
      std::move(batch),
      std::vector<int32_t>(static_cast<size_t>(P), 0),
      std::vector<float>(static_cast<size_t>(P), 0.0f),
      std::vector<float>(static_cast<size_t>(P), 0.0f),
      0,
      0,
      0,
      -1,
      (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL};
}

mx::array rtneat_act(const RtNeatState& state, const mx::array& obs) {
  int P = state.compiled_batch.popsize;
  int D_in = state.compiled_batch.num_inputs;
  if (obs.ndim() != 2 || obs.shape(0) != P || obs.shape(1) != D_in) {
    throw std::invalid_argument(
        "rtneat_act: obs must have shape (" + std::to_string(P) + ", " + std::to_string(D_in) + ")");
  }
  // Reshape (P, D_in) -> (P, 1, D_in) for neat_forward -> squeeze back to (P, D_out)
  auto y = neat_forward(state.compiled_batch, mx::expand_dims(obs, 1));
  return mx::squeeze(y, 1);
}

int rtneat_step_inplace(
    RtNeatState& state,
    const mx::array& step_rewards,
    const RtNeatConfig& config) {
  validate_rtneat_config(config);
  int P = config.neat.popsize;
  if (static_cast<int>(step_rewards.size()) != P) {
    throw std::invalid_argument("rtneat_step_inplace: step_rewards size must match popsize");
  }

  auto rew_c = mx::contiguous(mx::reshape(mx::astype(step_rewards, mx::float32), {P}));
  mx::eval(rew_c);
  const float* rp = rew_c.data<float>();

  // 1. Update live ages & smoothed live fitness for all P agents
  float alpha = config.fitness_ema_alpha;
  for (int i = 0; i < P; ++i) {
    float r = std::isfinite(rp[i]) ? rp[i] : 0.0f;
    state.ages[static_cast<size_t>(i)] += 1;
    int age = state.ages[static_cast<size_t>(i)];
    state.cumulative_reward[static_cast<size_t>(i)] += r;
    // Unbiased exact running mean during early ticks, smooth EMA once mature (responds to live slider flips!)
    float eff_alpha = std::max(alpha, 1.0f / static_cast<float>(age));
    float f_next = (age == 1) ? r : ((1.0f - eff_alpha) * state.live_fitness[static_cast<size_t>(i)] + eff_alpha * r);
    state.live_fitness[static_cast<size_t>(i)] = f_next;
    state.neat.population[static_cast<size_t>(i)].fitness = f_next;

    if (age >= config.min_lifetime && f_next > state.neat.best_fitness) {
      state.neat.best_fitness = f_next;
      state.neat.best_genome = state.neat.population[static_cast<size_t>(i)];
    }
  }

  state.total_ticks += 1;
  state.ticks_since_replace += 1;
  state.last_replaced_slot = -1;

  if (state.ticks_since_replace < config.replacement_interval) {
    return -1;
  }

  // 2. Identify eligible agents (age >= min_lifetime, Stanley et al. 2005 §III-A)
  std::vector<int> eligible;
  eligible.reserve(static_cast<size_t>(P));
  float min_f = std::numeric_limits<float>::infinity();
  for (int i = 0; i < P; ++i) {
    min_f = std::min(min_f, state.live_fitness[static_cast<size_t>(i)]);
    if (state.ages[static_cast<size_t>(i)] >= config.min_lifetime) {
      eligible.push_back(i);
    }
  }
  if (eligible.empty()) {
    return -1;
  }

  // 3. Compute species-adjusted fitness (explicit fitness sharing)
  std::vector<float> adj_fit(static_cast<size_t>(P), 0.0f);
  for (const auto& sp : state.neat.species) {
    float denom = static_cast<float>(std::max<size_t>(1, sp.member_indices.size()));
    for (int idx : sp.member_indices) {
      adj_fit[static_cast<size_t>(idx)] = (state.live_fitness[static_cast<size_t>(idx)] - min_f + 1e-4f) / denom;
    }
  }

  // 4. Remove the single worst eligible agent (lowest adjusted fitness)
  int worst_slot = eligible[0];
  float worst_adj = adj_fit[static_cast<size_t>(worst_slot)];
  for (int idx : eligible) {
    if (adj_fit[static_cast<size_t>(idx)] < worst_adj) {
      worst_adj = adj_fit[static_cast<size_t>(idx)];
      worst_slot = idx;
    }
  }

  // 5. Re-estimate species average fitnesses and pick parent species probabilistically (Stanley 2005 Eq. 1)
  FastRng rng(state.rng_state);
  std::vector<int> valid_sp;
  std::vector<double> sp_weights;
  double total_w = 0.0;
  for (int s = 0; s < static_cast<int>(state.neat.species.size()); ++s) {
    const auto& sp = state.neat.species[static_cast<size_t>(s)];
    double sum = 0.0;
    int cnt = 0;
    for (int idx : sp.member_indices) {
      if (idx == worst_slot) continue;
      if (state.ages[static_cast<size_t>(idx)] >= config.min_lifetime) {
        sum += static_cast<double>(state.live_fitness[static_cast<size_t>(idx)] - min_f) + 1e-4;
        ++cnt;
      }
    }
    if (cnt > 0) {
      double mean_f = sum / static_cast<double>(cnt);
      valid_sp.push_back(s);
      sp_weights.push_back(mean_f);
      total_w += mean_f;
    }
  }

  int p1_idx = eligible[0];
  int p2_idx = eligible[0];
  if (!valid_sp.empty() && total_w > 0.0) {
    double r = static_cast<double>(rng.uniform()) * total_w;
    double acc = 0.0;
    int chosen_s = valid_sp.back();
    for (size_t k = 0; k < valid_sp.size(); ++k) {
      acc += sp_weights[k];
      if (acc >= r) {
        chosen_s = valid_sp[k];
        break;
      }
    }
    // Collect mature members of chosen species sorted by live fitness descending
    std::vector<int> cand;
    for (int idx : state.neat.species[static_cast<size_t>(chosen_s)].member_indices) {
      if (idx != worst_slot && state.ages[static_cast<size_t>(idx)] >= config.min_lifetime) {
        cand.push_back(idx);
      }
    }
    std::sort(cand.begin(), cand.end(), [&](int a, int b) {
      return state.live_fitness[static_cast<size_t>(a)] > state.live_fitness[static_cast<size_t>(b)];
    });
    int n_top = std::max(1, static_cast<int>(std::ceil(config.neat.survival_threshold * cand.size())));
    p1_idx = cand[static_cast<size_t>(rng.randint(n_top))];
    p2_idx = cand[static_cast<size_t>(rng.randint(n_top))];
  } else {
    // Fallback: pick top eligible agents globally
    std::vector<int> cand;
    for (int idx : eligible) if (idx != worst_slot) cand.push_back(idx);
    if (!cand.empty()) {
      std::sort(cand.begin(), cand.end(), [&](int a, int b) {
        return state.live_fitness[static_cast<size_t>(a)] > state.live_fitness[static_cast<size_t>(b)];
      });
      int n_top = std::max(1, static_cast<int>(std::ceil(config.neat.survival_threshold * cand.size())));
      p1_idx = cand[static_cast<size_t>(rng.randint(n_top))];
      p2_idx = cand[static_cast<size_t>(rng.randint(n_top))];
    }
  }

  // 6. Breed 1 offspring via shared NEAT crossover + mutation & hot-swap into `worst_slot`
  NeatGenome child = neat_breed_one(
      state.neat.population[static_cast<size_t>(p1_idx)],
      state.live_fitness[static_cast<size_t>(p1_idx)],
      state.neat.population[static_cast<size_t>(p2_idx)],
      state.live_fitness[static_cast<size_t>(p2_idx)],
      state.neat,
      config.neat,
      /*allow_crossover=*/(p1_idx != p2_idx));

  remove_slot_from_species(state.neat, worst_slot);
  state.neat.population[static_cast<size_t>(worst_slot)] = std::move(child);
  state.ages[static_cast<size_t>(worst_slot)] = 0;
  state.live_fitness[static_cast<size_t>(worst_slot)] = 0.0f;
  state.cumulative_reward[static_cast<size_t>(worst_slot)] = 0.0f;
  assign_to_species(state.neat, worst_slot, config.neat);

  // 7. Dynamic compatibility threshold adjustment (Stanley et al. 2005 §III-A)
  if (config.neat.target_species > 0) {
    int n_sp = static_cast<int>(state.neat.species.size());
    if (n_sp < config.neat.target_species) {
      state.neat.compat_threshold = std::max(0.3f, state.neat.compat_threshold - config.neat.compat_step);
    } else if (n_sp > config.neat.target_species) {
      state.neat.compat_threshold = std::min(15.0f, state.neat.compat_threshold + config.neat.compat_step);
    }
  }

  // Recompile CSR GPU batch cleanly after hot-swap
  state.compiled_batch = neat_compile_batch(state.neat.population, config.neat);
  state.ticks_since_replace = 0;
  state.total_replacements += 1;
  state.last_replaced_slot = worst_slot;
  state.rng_state = rng.s;
  return worst_slot;
}

} // namespace mane
