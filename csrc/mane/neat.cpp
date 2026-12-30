#include "mane/neat.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace mane {

int NeatGenome::num_hidden() const {
  int c = 0;
  for (const auto& n : nodes) {
    if (n.type == NeatNodeType::Hidden) ++c;
  }
  return c;
}

int NeatGenome::num_enabled_connections() const {
  int c = 0;
  for (const auto& conn : connections) {
    if (conn.enabled) ++c;
  }
  return c;
}

namespace {

inline uint64_t edge_key(int32_t in_node, int32_t out_node) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(in_node)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(out_node));
}

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

// Fast deterministic SplitMix64 + xoshiro-style PRNG seeded from NeatState::rng_state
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

  float normal(float std_dev = 1.0f) {
    float u1 = std::max(1e-7f, uniform());
    float u2 = uniform();
    float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530717958647692f * u2);
    return z * std_dev;
  }

  int randint(int bound) {
    return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
  }
};

int32_t get_or_create_innovation(NeatState& st, int32_t in_node, int32_t out_node) {
  uint64_t k = edge_key(in_node, out_node);
  auto it = st.conn_innovations.find(k);
  if (it != st.conn_innovations.end()) {
    return it->second;
  }
  int32_t innov = st.next_innovation++;
  st.conn_innovations.emplace(k, innov);
  return innov;
}

bool has_node(const NeatGenome& g, int32_t id) {
  for (const auto& n : g.nodes) {
    if (n.id == id) return true;
  }
  return false;
}

bool has_connection(const NeatGenome& g, int32_t in_node, int32_t out_node) {
  for (const auto& c : g.connections) {
    if (c.in_node == in_node && c.out_node == out_node) return true;
  }
  return false;
}

// Allocation-free DAG reachability check using stack arrays (max_nodes <= 128)
bool is_reachable(const NeatGenome& g, int32_t start, int32_t target) {
  if (start == target) return true;
  int32_t visited[128];
  int32_t q[128];
  int v_cnt = 0;
  int q_head = 0, q_tail = 0;

  visited[v_cnt++] = start;
  q[q_tail++] = start;

  while (q_head < q_tail) {
    int32_t u = q[q_head++];
    for (const auto& c : g.connections) {
      if (c.in_node == u) {
        int32_t v = c.out_node;
        if (v == target) return true;
        bool seen = false;
        for (int k = 0; k < v_cnt; ++k) {
          if (visited[k] == v) {
            seen = true;
            break;
          }
        }
        if (!seen && v_cnt < 128 && q_tail < 128) {
          visited[v_cnt++] = v;
          q[q_tail++] = v;
        }
      }
    }
  }
  return false;
}

void sort_connections(NeatGenome& g) {
  std::sort(
      g.connections.begin(),
      g.connections.end(),
      [](const NeatConnGene& a, const NeatConnGene& b) { return a.innovation < b.innovation; });
}

NeatActivation sample_hidden_activation(const NeatConfig& cfg, FastRng& rng) {
  if (cfg.allowed_hidden_activations.empty()) {
    return cfg.hidden_activation;
  }
  size_t idx = static_cast<size_t>(
      rng.randint(static_cast<int>(cfg.allowed_hidden_activations.size())));
  return cfg.allowed_hidden_activations[idx];
}

void mutate_weights_and_biases(NeatGenome& g, const NeatConfig& cfg, FastRng& rng) {
  // Sparse multi-scale fine-tuning mode for multi-basis CPPNs / HyperNEAT (>= 10 connections):
  // tweaks 1-4 randomly chosen weights/biases at log-spaced scales so multi-feature CPPNs can
  // dial weights in tightly without scrambling solved features, while classic NEAT
  // (allowed_hidden_activations empty) uses canonical Stanley & Miikkulainen (2002) mutation.
  bool is_cppn_mode = !cfg.allowed_hidden_activations.empty();
  auto sample_multiscale = [&](float base_power) -> float {
    float u = rng.uniform();
    if (u < 0.35f) return base_power * 0.05f;
    if (u < 0.70f) return base_power * 0.25f;
    return base_power;
  };

  if (is_cppn_mode && g.connections.size() >= 10 && rng.uniform() < 0.55f) {
    int num_tweaks = (rng.uniform() < 0.6f) ? (1 + rng.randint(2)) : (2 + rng.randint(3));
    for (int k = 0; k < num_tweaks; ++k) {
      if (rng.uniform() < 0.75f && !g.connections.empty()) {
        auto& c = g.connections[static_cast<size_t>(rng.randint(static_cast<int>(g.connections.size())))];
        float scale = sample_multiscale(cfg.weight_mutate_power);
        c.weight = clampf(c.weight + rng.normal(scale), -cfg.weight_clamp, cfg.weight_clamp);
      } else {
        // Pick a non-input node bias
        int non_in = 0;
        for (const auto& n : g.nodes) {
          if (n.type != NeatNodeType::Input) ++non_in;
        }
        if (non_in > 0) {
          int target = rng.randint(non_in);
          for (auto& n : g.nodes) {
            if (n.type == NeatNodeType::Input) continue;
            if (target-- == 0) {
              float scale = sample_multiscale(cfg.bias_mutate_power);
              n.bias = clampf(n.bias + rng.normal(scale), -cfg.bias_clamp, cfg.bias_clamp);
              break;
            }
          }
        }
      }
    }
    if (cfg.activation_mutate_rate > 0.0f && !cfg.allowed_hidden_activations.empty()) {
      for (auto& n : g.nodes) {
        if (n.type == NeatNodeType::Hidden && rng.uniform() < cfg.activation_mutate_rate * 0.25f) {
          n.activation = sample_hidden_activation(cfg, rng);
        }
      }
    }
    return;
  }

  bool multi_scale = (is_cppn_mode && g.connections.size() >= 10);
  for (auto& c : g.connections) {
    if (rng.uniform() < cfg.weight_mutate_rate) {
      if (rng.uniform() < cfg.weight_perturb_rate) {
        // Multi-scale perturbation for larger networks/CPPNs; full power for minimal topologies
        float scale = (multi_scale && rng.uniform() < 0.5f)
            ? (cfg.weight_mutate_power * 0.25f)
            : cfg.weight_mutate_power;
        c.weight += rng.normal(scale);
      } else {
        c.weight = rng.normal(cfg.weight_init_std);
      }
      c.weight = clampf(c.weight, -cfg.weight_clamp, cfg.weight_clamp);
    }
  }
  for (auto& n : g.nodes) {
    if (n.type == NeatNodeType::Input) continue;
    if (rng.uniform() < cfg.bias_mutate_rate) {
      if (rng.uniform() < cfg.weight_perturb_rate) {
        float scale = (multi_scale && rng.uniform() < 0.5f)
            ? (cfg.bias_mutate_power * 0.25f)
            : cfg.bias_mutate_power;
        n.bias += rng.normal(scale);
      } else {
        n.bias = rng.normal(cfg.weight_init_std * 0.5f);
      }
      n.bias = clampf(n.bias, -cfg.bias_clamp, cfg.bias_clamp);
    }
    if (n.type == NeatNodeType::Hidden && cfg.activation_mutate_rate > 0.0f &&
        !cfg.allowed_hidden_activations.empty() && rng.uniform() < cfg.activation_mutate_rate) {
      n.activation = sample_hidden_activation(cfg, rng);
    }
  }
}

void mutate_add_connection(NeatGenome& g, NeatState& st, const NeatConfig& cfg, FastRng& rng) {
  if (static_cast<int>(g.connections.size()) >= cfg.max_conns) return;

  // Candidate sources: Input or Hidden; candidate targets: Hidden or Output
  std::vector<int32_t> srcs;
  std::vector<int32_t> dsts;
  srcs.reserve(g.nodes.size());
  dsts.reserve(g.nodes.size());
  for (const auto& n : g.nodes) {
    if (n.type != NeatNodeType::Output) srcs.push_back(n.id);
    if (n.type != NeatNodeType::Input) dsts.push_back(n.id);
  }
  if (srcs.empty() || dsts.empty()) return;

  for (int attempt = 0; attempt < 20; ++attempt) {
    int32_t u = srcs[static_cast<size_t>(rng.randint(static_cast<int>(srcs.size())))];
    int32_t v = dsts[static_cast<size_t>(rng.randint(static_cast<int>(dsts.size())))];
    if (u == v) continue;
    if (has_connection(g, u, v)) continue;
    // Prevent cycle: adding u -> v creates a cycle iff u is reachable from v
    if (is_reachable(g, v, u)) continue;

    int32_t innov = get_or_create_innovation(st, u, v);
    float conn_std = cfg.allowed_hidden_activations.empty()
        ? cfg.weight_init_std
        : (cfg.weight_init_std * 0.35f);
    g.connections.push_back(NeatConnGene{
        u,
        v,
        clampf(rng.normal(conn_std), -cfg.weight_clamp, cfg.weight_clamp),
        true,
        innov});
    sort_connections(g);
    return;
  }
}

void mutate_add_node(NeatGenome& g, NeatState& st, const NeatConfig& cfg, FastRng& rng) {
  if (static_cast<int>(g.nodes.size()) >= cfg.max_nodes) return;
  if (static_cast<int>(g.connections.size()) + 2 > cfg.max_conns) return;

  std::vector<size_t> enabled_indices;
  for (size_t i = 0; i < g.connections.size(); ++i) {
    if (g.connections[i].enabled) enabled_indices.push_back(i);
  }
  if (enabled_indices.empty()) return;

  size_t pick = enabled_indices[static_cast<size_t>(rng.randint(static_cast<int>(enabled_indices.size())))];
  int32_t in_node = g.connections[pick].in_node;
  int32_t out_node = g.connections[pick].out_node;
  float old_weight = g.connections[pick].weight;
  int32_t split_innov = g.connections[pick].innovation;

  NeatActivation new_act = sample_hidden_activation(cfg, rng);
  bool non_monotonic =
      (new_act == NeatActivation::Sin || new_act == NeatActivation::Gaussian ||
       new_act == NeatActivation::Abs || new_act == NeatActivation::Cos ||
       new_act == NeatActivation::Square || new_act == NeatActivation::Step ||
       new_act == NeatActivation::Hat);

  // For monotonic activations, classic NEAT edge split preserves behavior.
  // For non-monotonic CPPN basis functions, keep the bypassed edge enabled (residual path)
  // and initialize the new branch softly so structural additions don't destroy prior progress.
  if (!non_monotonic) {
    g.connections[pick].enabled = false;
  }

  // Reuse node id if the exact same connection innovation was already split (and not yet in g)
  int32_t new_id = -1;
  auto sit = st.split_innovations.find(split_innov);
  if (sit != st.split_innovations.end() && !has_node(g, sit->second)) {
    new_id = sit->second;
  } else {
    new_id = st.next_node_id++;
    if (sit == st.split_innovations.end()) {
      st.split_innovations.emplace(split_innov, new_id);
    }
  }

  float init_bias = non_monotonic ? clampf(rng.normal(0.5f), -cfg.bias_clamp, cfg.bias_clamp) : 0.0f;
  g.nodes.push_back(NeatNodeGene{new_id, NeatNodeType::Hidden, init_bias, new_act});

  int32_t innov1 = get_or_create_innovation(st, in_node, new_id);
  int32_t innov2 = get_or_create_innovation(st, new_id, out_node);

  float w1 = non_monotonic ? clampf(rng.normal(1.0f), -cfg.weight_clamp, cfg.weight_clamp) : 1.0f;
  float w2 = non_monotonic ? clampf(rng.normal(0.25f), -cfg.weight_clamp, cfg.weight_clamp) : old_weight;
  g.connections.push_back(NeatConnGene{in_node, new_id, w1, true, innov1});
  g.connections.push_back(NeatConnGene{new_id, out_node, w2, true, innov2});
  sort_connections(g);
}

void mutate_toggle_connection(NeatGenome& g, FastRng& rng) {
  if (g.connections.empty()) return;
  size_t idx = static_cast<size_t>(rng.randint(static_cast<int>(g.connections.size())));
  g.connections[idx].enabled = !g.connections[idx].enabled;
}

NeatGenome crossover(
    const NeatGenome& parent1,
    float fit1,
    const NeatGenome& parent2,
    float fit2,
    const NeatConfig& cfg,
    FastRng& rng) {
  // Ensure p1 is the fitter parent (or random tie-break on equal fitness)
  const NeatGenome* p1 = &parent1;
  const NeatGenome* p2 = &parent2;
  bool equal_fit = std::abs(fit1 - fit2) < 1e-7f;
  if (fit2 > fit1 || (equal_fit && rng.uniform() < 0.5f)) {
    std::swap(p1, p2);
  }

  NeatGenome child;
  // Inherit all nodes from fitter parent (allocation-free linear lookup for small node lists)
  child.nodes.reserve(p1->nodes.size());
  for (const auto& n : p1->nodes) {
    NeatNodeGene gene = n;
    for (const auto& n2 : p2->nodes) {
      if (n2.id == n.id) {
        if (rng.uniform() < 0.5f) gene.bias = n2.bias;
        if (n2.activation != n.activation && rng.uniform() < 0.5f) gene.activation = n2.activation;
        break;
      }
    }
    child.nodes.push_back(gene);
  }

  // Merge connections aligned by sorted innovation number
  size_t i = 0, j = 0;
  while (i < p1->connections.size() && j < p2->connections.size()) {
    const auto& c1 = p1->connections[i];
    const auto& c2 = p2->connections[j];
    if (c1.innovation == c2.innovation) {
      NeatConnGene gene = (rng.uniform() < 0.5f) ? c1 : c2;
      if (!c1.enabled || !c2.enabled) {
        gene.enabled = !(rng.uniform() < cfg.disable_inherited_rate);
      } else {
        gene.enabled = true;
      }
      child.connections.push_back(gene);
      ++i;
      ++j;
    } else if (c1.innovation < c2.innovation) {
      child.connections.push_back(c1);
      ++i;
    } else {
      // Disjoint/excess gene in less-fit parent: skip unless equal fitness (Stanley 2002 §3.2)
      if (equal_fit && rng.uniform() < 0.5f &&
          static_cast<int>(child.connections.size()) < cfg.max_conns &&
          !has_connection(child, c2.in_node, c2.out_node) &&
          !is_reachable(child, c2.out_node, c2.in_node)) {
        // Ensure endpoint hidden nodes from p2 exist in child within max_nodes limit
        auto ensure_node = [&](int32_t nid) -> bool {
          if (has_node(child, nid)) return true;
          if (static_cast<int>(child.nodes.size()) >= cfg.max_nodes) return false;
          for (const auto& n2 : p2->nodes) {
            if (n2.id == nid) {
              child.nodes.push_back(n2);
              return true;
            }
          }
          return false;
        };
        if (ensure_node(c2.in_node) && ensure_node(c2.out_node)) {
          child.connections.push_back(c2);
        }
      }
      ++j;
    }
  }
  while (i < p1->connections.size()) {
    child.connections.push_back(p1->connections[i++]);
  }
  while (equal_fit && j < p2->connections.size()) {
    const auto& c2 = p2->connections[j++];
    if (rng.uniform() < 0.5f &&
        static_cast<int>(child.connections.size()) < cfg.max_conns &&
        !has_connection(child, c2.in_node, c2.out_node) &&
        !is_reachable(child, c2.out_node, c2.in_node)) {
      auto ensure_node = [&](int32_t nid) -> bool {
        if (has_node(child, nid)) return true;
        if (static_cast<int>(child.nodes.size()) >= cfg.max_nodes) return false;
        for (const auto& n2 : p2->nodes) {
          if (n2.id == nid) {
            child.nodes.push_back(n2);
            return true;
          }
        }
        return false;
      };
      if (ensure_node(c2.in_node) && ensure_node(c2.out_node)) {
        child.connections.push_back(c2);
      }
    }
  }
  return child;
}

} // namespace

NeatGenome neat_breed_one(
    const NeatGenome& parent1,
    float fit1,
    const NeatGenome& parent2,
    float fit2,
    NeatState& state,
    const NeatConfig& config,
    bool allow_crossover) {
  FastRng rng(state.rng_state);
  NeatGenome child = (allow_crossover && rng.uniform() < config.crossover_rate)
                         ? crossover(parent1, fit1, parent2, fit2, config, rng)
                         : ((fit2 > fit1) ? parent2 : parent1);
  child.fitness = 0.0f;
  child.species_id = -1;
  mutate_weights_and_biases(child, config, rng);
  if (rng.uniform() < config.add_node_rate) {
    mutate_add_node(child, state, config, rng);
  }
  if (rng.uniform() < config.add_conn_rate) {
    mutate_add_connection(child, state, config, rng);
  }
  if (rng.uniform() < config.toggle_conn_rate) {
    mutate_toggle_connection(child, rng);
  }
  state.rng_state = rng.s;
  return child;
}

namespace {

float apply_activation_cpu(float x, NeatActivation act) {
  constexpr float kPi = 3.14159265358979323846f;
  switch (act) {
    case NeatActivation::Identity:
      return x;
    case NeatActivation::Tanh:
      return std::tanh(x);
    case NeatActivation::Sigmoid:
      return 1.0f / (1.0f + std::exp(-4.9f * x));
    case NeatActivation::ReLU:
      return x > 0.0f ? x : 0.0f;
    case NeatActivation::Sin:
      return std::sin(kPi * x);
    case NeatActivation::Gaussian:
      return std::exp(-x * x);
    case NeatActivation::Abs:
      return std::abs(x);
    case NeatActivation::Cos:
      return std::cos(kPi * x);
    case NeatActivation::Square: {
      float sq = x * x;
      return sq > 16.0f ? 16.0f : sq;
    }
    case NeatActivation::Step:
      return x > 0.0f ? 1.0f : -1.0f;
    case NeatActivation::Hat:
      return std::max(0.0f, 1.0f - std::abs(x));
  }
  return x;
}

} // namespace

// ============================================================================
// Compatibility Distance (Stanley & Miikkulainen, 2002)
// ============================================================================

float neat_compatibility_distance(
    const NeatGenome& a,
    const NeatGenome& b,
    const NeatConfig& config) {
  size_t i = 0, j = 0;
  int matching = 0;
  int disjoint = 0;
  int excess = 0;
  float weight_diff_sum = 0.0f;

  while (i < a.connections.size() && j < b.connections.size()) {
    int32_t ia = a.connections[i].innovation;
    int32_t ib = b.connections[j].innovation;
    if (ia == ib) {
      ++matching;
      weight_diff_sum += std::abs(a.connections[i].weight - b.connections[j].weight);
      ++i;
      ++j;
    } else if (ia < ib) {
      ++disjoint;
      ++i;
    } else {
      ++disjoint;
      ++j;
    }
  }
  excess += static_cast<int>(a.connections.size() - i);
  excess += static_cast<int>(b.connections.size() - j);

  int n_max = static_cast<int>(std::max(a.connections.size(), b.connections.size()));
  float norm = (n_max < 20) ? 1.0f : static_cast<float>(n_max);
  float avg_w = (matching > 0) ? (weight_diff_sum / static_cast<float>(matching)) : 0.0f;

  return (config.c1_excess * static_cast<float>(excess)) / norm +
         (config.c2_disjoint * static_cast<float>(disjoint)) / norm +
         config.c3_weight * avg_w;
}

// ============================================================================
// Pure Functional NEAT Lifecycle: init / compile_batch / ask / tell
// ============================================================================

NeatState neat_init(const NeatConfig& config, uint64_t seed) {
  if (config.num_inputs <= 0 || config.num_outputs <= 0 || config.popsize <= 0) {
    throw std::invalid_argument("NEAT: num_inputs, num_outputs, and popsize must be > 0");
  }
  if (config.max_conns <= 0) {
    throw std::invalid_argument("NEAT: max_conns must be > 0");
  }
  if (config.num_inputs + config.num_outputs > config.max_nodes) {
    throw std::invalid_argument("NEAT: num_inputs + num_outputs exceeds max_nodes");
  }
  if (config.max_nodes > 128) {
    throw std::invalid_argument("NEAT: max_nodes must be <= 128 for register-resident GPU kernel");
  }
  if (config.survival_threshold <= 0.0f || config.survival_threshold > 1.0f) {
    throw std::invalid_argument("NEAT: survival_threshold must be in (0, 1]");
  }
  if (config.species_elitism < 0) {
    throw std::invalid_argument("NEAT: species_elitism must be >= 0");
  }

  NeatState st;
  st.next_node_id = config.num_inputs + config.num_outputs;
  st.next_innovation = 0;
  st.next_species_id = 0;
  st.compat_threshold = config.compat_threshold;
  st.best_fitness = -std::numeric_limits<float>::infinity();

  FastRng rng(seed);
  st.population.reserve(static_cast<size_t>(config.popsize));

  for (int p = 0; p < config.popsize; ++p) {
    NeatGenome g;
    for (int i = 0; i < config.num_inputs; ++i) {
      g.nodes.push_back(NeatNodeGene{i, NeatNodeType::Input, 0.0f, NeatActivation::Identity});
    }
    for (int o = 0; o < config.num_outputs; ++o) {
      int32_t out_id = config.num_inputs + o;
      float b = clampf(rng.normal(config.weight_init_std * 0.5f), -config.bias_clamp, config.bias_clamp);
      g.nodes.push_back(NeatNodeGene{out_id, NeatNodeType::Output, b, config.output_activation});
    }
    if (config.initial_full_connect) {
      float p_conn = clampf(config.initial_connect_prob, 0.0f, 1.0f);
      if (p_conn >= 0.9999f) {
        for (int i = 0; i < config.num_inputs; ++i) {
          for (int o = 0; o < config.num_outputs; ++o) {
            int32_t out_id = config.num_inputs + o;
            int32_t innov = get_or_create_innovation(st, i, out_id);
            float w = clampf(rng.normal(config.weight_init_std), -config.weight_clamp, config.weight_clamp);
            g.connections.push_back(NeatConnGene{i, out_id, w, true, innov});
          }
        }
      } else {
        for (int o = 0; o < config.num_outputs; ++o) {
          int32_t out_id = config.num_inputs + o;
          int added_for_o = 0;
          for (int i = 0; i < config.num_inputs; ++i) {
            if (rng.uniform() < p_conn) {
              int32_t innov = get_or_create_innovation(st, i, out_id);
              float w = clampf(rng.normal(config.weight_init_std), -config.weight_clamp, config.weight_clamp);
              g.connections.push_back(NeatConnGene{i, out_id, w, true, innov});
              ++added_for_o;
            }
          }
          if (added_for_o == 0 && p_conn > 0.0f) {
            int i = rng.randint(config.num_inputs);
            int32_t innov = get_or_create_innovation(st, i, out_id);
            float w = clampf(rng.normal(config.weight_init_std), -config.weight_clamp, config.weight_clamp);
            g.connections.push_back(NeatConnGene{i, out_id, w, true, innov});
          }
        }
      }
      sort_connections(g);
    }
    st.population.push_back(std::move(g));
  }

  st.best_genome = st.population.front();
  st.rng_state = rng.s;
  return st;
}

NeatBatch neat_compile_batch(const std::vector<NeatGenome>& genomes, const NeatConfig& config) {
  int P = static_cast<int>(genomes.size());
  int n_in = config.num_inputs;
  int n_out = config.num_outputs;
  if (P <= 0) {
    throw std::invalid_argument("neat_compile_batch: genomes must not be empty");
  }
  if (n_in <= 0 || n_out <= 0 || config.max_conns <= 0) {
    throw std::invalid_argument("neat_compile_batch: num_inputs, num_outputs, and max_conns must be > 0");
  }
  if (config.max_nodes > 128 || n_in + n_out > config.max_nodes) {
    throw std::invalid_argument("neat_compile_batch: require num_inputs + num_outputs <= max_nodes <= 128");
  }

  // Tight dynamic padding: shrink GPU buffers to the actual max topology in this generation!
  int max_n = n_in + n_out;
  int max_c = 1;
  for (int p = 0; p < P; ++p) {
    const auto& g = genomes[static_cast<size_t>(p)];
    if (static_cast<int>(g.nodes.size()) > 128) {
      throw std::invalid_argument("neat_compile_batch: genome node count exceeds GPU limit (128)");
    }
    int gn = std::min(config.max_nodes, static_cast<int>(g.nodes.size()));
    if (gn > max_n) max_n = gn;
    int gc = 0;
    for (const auto& c : g.connections) {
      if (c.enabled) ++gc;
    }
    gc = std::min(config.max_conns, gc);
    if (gc > max_c) max_c = gc;
  }

  std::vector<float> h_bias(static_cast<size_t>(P * max_n), 0.0f);
  std::vector<int32_t> h_act(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_ncount(static_cast<size_t>(P), 0);
  std::vector<int32_t> h_estart(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_eend(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_esrc(static_cast<size_t>(P * max_c), 0);
  std::vector<float> h_ew(static_cast<size_t>(P * max_c), 0.0f);

  // Zero-allocation per-genome CSR topological compiler using stack scratch buffers
  struct NodeRef {
    int32_t id;
    const NeatNodeGene* ptr;
  };
  NodeRef sorted_nodes[128];
  int hid_slot[128];     // indices into sorted_nodes for hidden nodes
  int indeg[128];        // Kahn in-degrees per hidden slot
  int topo_order[128];   // hidden slots in topological order
  uint8_t placed[128];
  int local_of_slot[128];
  int deg_count[128];
  int write_cursor[128];

  auto find_slot = [](const NodeRef* arr, int count, int32_t id) -> int {
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
      int mid = (lo + hi) >> 1;
      if (arr[mid].id == id) return mid;
      if (arr[mid].id < id) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  };

  for (int p = 0; p < P; ++p) {
    const auto& g = genomes[static_cast<size_t>(p)];
    int num_nodes = std::min(128, static_cast<int>(g.nodes.size()));
    for (int i = 0; i < num_nodes; ++i) {
      sorted_nodes[i] = NodeRef{g.nodes[static_cast<size_t>(i)].id, &g.nodes[static_cast<size_t>(i)]};
    }
    std::sort(sorted_nodes, sorted_nodes + num_nodes, [](const NodeRef& a, const NodeRef& b) {
      return a.id < b.id;
    });

    int h_cnt = 0;
    for (int i = 0; i < num_nodes; ++i) {
      local_of_slot[i] = -1;
      if (sorted_nodes[i].ptr->type == NeatNodeType::Hidden) {
        hid_slot[h_cnt] = i;
        indeg[h_cnt] = 0;
        placed[h_cnt] = 0;
        ++h_cnt;
      }
    }

    // Map sorted_nodes slot -> hidden index [0..h_cnt-1] (or -1)
    int hid_idx_of_slot[128];
    for (int i = 0; i < num_nodes; ++i) hid_idx_of_slot[i] = -1;
    for (int h = 0; h < h_cnt; ++h) hid_idx_of_slot[hid_slot[h]] = h;

    // Count hidden->hidden in-degrees (skip if no hidden nodes!)
    if (h_cnt > 1) {
      for (const auto& c : g.connections) {
        if (!c.enabled) continue;
        int su = find_slot(sorted_nodes, num_nodes, c.in_node);
        int sv = find_slot(sorted_nodes, num_nodes, c.out_node);
        if (su >= 0 && sv >= 0 && hid_idx_of_slot[su] >= 0 && hid_idx_of_slot[sv] >= 0) {
          indeg[hid_idx_of_slot[sv]]++;
        }
      }
    }

    // Kahn's topological sort over hidden nodes (picking lowest ID first for determinism)
    int topo_len = 0;
    while (topo_len < h_cnt) {
      int pick = -1;
      for (int h = 0; h < h_cnt; ++h) {
        if (!placed[h] && indeg[h] == 0) {
          pick = h;
          break;
        }
      }
      if (pick < 0) {
        // Fallback if any cycle existed
        for (int h = 0; h < h_cnt; ++h) {
          if (!placed[h]) {
            pick = h;
            break;
          }
        }
      }
      placed[pick] = 1;
      topo_order[topo_len++] = pick;
      int32_t u_id = sorted_nodes[hid_slot[pick]].id;
      if (h_cnt > 1) {
        for (const auto& c : g.connections) {
          if (!c.enabled || c.in_node != u_id) continue;
          int sv = find_slot(sorted_nodes, num_nodes, c.out_node);
          if (sv >= 0) {
            int hv = hid_idx_of_slot[sv];
            if (hv >= 0 && !placed[hv]) indeg[hv]--;
          }
        }
      }
    }

    int n_hid = std::min(topo_len, max_n - n_in - n_out);
    int n_total = n_in + n_hid + n_out;
    h_ncount[static_cast<size_t>(p)] = n_total;

    // Assign local topological indices: [Inputs (0..n_in-1), TopoHidden, Outputs]
    for (int i = 0; i < n_in; ++i) {
      int s = find_slot(sorted_nodes, num_nodes, i);
      if (s >= 0) local_of_slot[s] = i;
    }
    int n_base = p * max_n;
    for (int h = 0; h < n_hid; ++h) {
      int slot = hid_slot[topo_order[h]];
      int loc = n_in + h;
      local_of_slot[slot] = loc;
      const NeatNodeGene* ng = sorted_nodes[slot].ptr;
      h_bias[static_cast<size_t>(n_base + loc)] = ng->bias;
      h_act[static_cast<size_t>(n_base + loc)] = static_cast<int32_t>(ng->activation);
    }
    for (int o = 0; o < n_out; ++o) {
      int s = find_slot(sorted_nodes, num_nodes, n_in + o);
      int loc = n_in + n_hid + o;
      if (s >= 0) {
        local_of_slot[s] = loc;
        const NeatNodeGene* ng = sorted_nodes[s].ptr;
        h_bias[static_cast<size_t>(n_base + loc)] = ng->bias;
        h_act[static_cast<size_t>(n_base + loc)] = static_cast<int32_t>(ng->activation);
      }
    }

    // Two-pass allocation-free CSR edge packing
    for (int n = 0; n < n_total; ++n) deg_count[n] = 0;
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      int su = find_slot(sorted_nodes, num_nodes, c.in_node);
      int sv = find_slot(sorted_nodes, num_nodes, c.out_node);
      if (su < 0 || sv < 0) continue;
      int ls = local_of_slot[su];
      int ld = local_of_slot[sv];
      if (ls >= 0 && ld >= n_in && ls < ld) {
        deg_count[ld]++;
      }
    }

    int cursor = 0;
    for (int n = 0; n < n_total; ++n) {
      h_estart[static_cast<size_t>(n_base + n)] = cursor;
      write_cursor[n] = cursor;
      int take = std::min(deg_count[n], max_c - cursor);
      cursor += take;
      h_eend[static_cast<size_t>(n_base + n)] = cursor;
    }

    int e_base = p * max_c;
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      int su = find_slot(sorted_nodes, num_nodes, c.in_node);
      int sv = find_slot(sorted_nodes, num_nodes, c.out_node);
      if (su < 0 || sv < 0) continue;
      int ls = local_of_slot[su];
      int ld = local_of_slot[sv];
      if (ls >= 0 && ld >= n_in && ls < ld) {
        int pos = write_cursor[ld];
        if (pos < h_eend[static_cast<size_t>(n_base + ld)]) {
          h_esrc[static_cast<size_t>(e_base + pos)] = ls;
          h_ew[static_cast<size_t>(e_base + pos)] = c.weight;
          write_cursor[ld] = pos + 1;
        }
      }
    }
  }

  return NeatBatch{
      mx::array(h_bias.data(), {P, max_n}, mx::float32),
      mx::array(h_act.data(), {P, max_n}, mx::int32),
      mx::array(h_ncount.data(), {P}, mx::int32),
      mx::array(h_estart.data(), {P, max_n}, mx::int32),
      mx::array(h_eend.data(), {P, max_n}, mx::int32),
      mx::array(h_esrc.data(), {P, max_c}, mx::int32),
      mx::array(h_ew.data(), {P, max_c}, mx::float32),
      P,
      n_in,
      n_out,
      max_n,
      max_c};
}

std::pair<NeatBatch, NeatState> neat_ask(const NeatState& state, const NeatConfig& config) {
  return {neat_compile_batch(state.population, config), state};
}

void neat_tell_inplace(
    NeatState& next,
    const mx::array& fitness,
    const NeatConfig& config) {
  FastRng rng(next.rng_state);

  const auto& pop = next.population;
  int P = static_cast<int>(pop.size());
  if (P <= 0) {
    throw std::invalid_argument("neat_tell: population must not be empty");
  }
  auto f_arr = mx::contiguous(mx::reshape(mx::astype(fitness, mx::float32), {P}));
  mx::eval(f_arr);
  const float* raw_f = f_arr.data<float>();

  // Sanitize NaN/Inf fitnesses without corrupting the fitness-sharing shift
  std::vector<float> fit_vals(static_cast<size_t>(P), 0.0f);
  float min_finite = std::numeric_limits<float>::infinity();
  bool any_finite = false;
  for (int i = 0; i < P; ++i) {
    if (std::isfinite(raw_f[i])) {
      if (raw_f[i] < min_finite) min_finite = raw_f[i];
      any_finite = true;
    }
  }
  float fallback_fit = any_finite ? min_finite : 0.0f;
  float min_fit = fallback_fit;
  const float* f_ptr = fit_vals.data();

  // 1. Track fitnesses and global best genome
  for (int i = 0; i < P; ++i) {
    float fi = std::isfinite(raw_f[i]) ? raw_f[i] : fallback_fit;
    fit_vals[static_cast<size_t>(i)] = fi;
    if (fi < min_fit) min_fit = fi;
    if (fi > next.best_fitness) {
      next.best_fitness = fi;
      next.best_genome = pop[static_cast<size_t>(i)];
      next.best_genome.fitness = fi;
    }
  }

  // 2. Speciation: clear previous members, assign each genome to first compatible species
  for (auto& sp : next.species) {
    sp.member_indices.clear();
  }
  for (int i = 0; i < P; ++i) {
    const auto& g = pop[static_cast<size_t>(i)];
    bool placed = false;
    for (auto& sp : next.species) {
      if (neat_compatibility_distance(g, sp.representative, config) <= next.compat_threshold) {
        sp.member_indices.push_back(i);
        placed = true;
        break;
      }
    }
    if (!placed) {
      NeatSpecies sp;
      sp.id = next.next_species_id++;
      sp.representative = g;
      sp.member_indices.push_back(i);
      sp.best_fitness = f_ptr[i];
      sp.stagnation = 0;
      next.species.push_back(std::move(sp));
    }
  }

  // Drop empty species
  next.species.erase(
      std::remove_if(
          next.species.begin(),
          next.species.end(),
          [](const NeatSpecies& sp) { return sp.member_indices.empty(); }),
      next.species.end());

  // Dynamic compatibility threshold adjustment if target_species > 0
  if (config.target_species > 0) {
    int num_sp = static_cast<int>(next.species.size());
    if (num_sp < config.target_species) {
      next.compat_threshold = std::max(0.3f, next.compat_threshold - config.compat_step);
    } else if (num_sp > config.target_species) {
      next.compat_threshold += config.compat_step;
    }
  }

  // 3. Sort members inside each species descending by fitness & update stagnation
  int global_best_species_idx = 0;
  float global_species_best = -std::numeric_limits<float>::infinity();

  for (size_t s = 0; s < next.species.size(); ++s) {
    auto& sp = next.species[s];
    std::sort(
        sp.member_indices.begin(),
        sp.member_indices.end(),
        [&](int a, int b) { return f_ptr[a] > f_ptr[b]; });
    float sp_max = f_ptr[sp.member_indices.front()];
    if (sp_max > sp.best_fitness + 1e-6f) {
      sp.best_fitness = sp_max;
      sp.stagnation = 0;
    } else {
      sp.stagnation++;
    }
    if (sp_max > global_species_best) {
      global_species_best = sp_max;
      global_best_species_idx = static_cast<int>(s);
    }
    // Keep species champion as representative for stable speciation boundaries
    sp.representative = pop[static_cast<size_t>(sp.member_indices.front())];
  }

  // 4. Explicit fitness sharing (shifted positive to support negative fitnesses cleanly!)
  float shift = (min_fit < 0.0f) ? (-min_fit + 1e-3f) : 1e-3f;
  std::vector<double> species_adj_mean(next.species.size(), 0.0);
  double total_adj = 0.0;

  for (size_t s = 0; s < next.species.size(); ++s) {
    const auto& sp = next.species[s];
    if (sp.stagnation >= config.max_stagnation && static_cast<int>(s) != global_best_species_idx &&
        next.species.size() > 1) {
      species_adj_mean[s] = 0.0;
      continue;
    }
    double sum_f = 0.0;
    for (int idx : sp.member_indices) {
      sum_f += static_cast<double>(f_ptr[idx] + shift);
    }
    double mean_f = sum_f / static_cast<double>(sp.member_indices.size());
    species_adj_mean[s] = mean_f;
    total_adj += mean_f;
  }

  // 5. Allocate offspring counts proportionally across non-stagnant species
  std::vector<int> offspring(next.species.size(), 0);
  int allocated = 0;
  if (total_adj > 0.0) {
    for (size_t s = 0; s < next.species.size(); ++s) {
      int k = static_cast<int>(std::floor(species_adj_mean[s] / total_adj * static_cast<double>(P)));
      offspring[s] = k;
      allocated += k;
    }
  }
  int remainder = P - allocated;
  if (remainder > 0 && !next.species.empty()) {
    offspring[static_cast<size_t>(global_best_species_idx)] += remainder;
  }

  // 6. Reproduce next population (elitism + crossover + mutation)
  std::vector<NeatGenome> next_pop;
  next_pop.reserve(static_cast<size_t>(P));

  for (size_t s = 0; s < next.species.size(); ++s) {
    int count = offspring[s];
    if (count <= 0) continue;
    const auto& sp = next.species[s];

    // Never let species_elitism freeze a small species with 0 mutated offspring!
    // Keep at least 1 elite for the global-best species, and reserve >= 1 mutated slot whenever count >= 2
    // (or whenever count == 1 for non-champion fledgling species so new topologies can explore).
    bool is_best_sp = (static_cast<int>(s) == global_best_species_idx);
    int max_elites = 0;
    if (config.species_elitism > 0) {
      if (count == 1) {
        max_elites = is_best_sp ? 1 : 0;
      } else {
        max_elites = std::min(config.species_elitism, count - 1);
      }
    }
    int elites = std::min(max_elites, static_cast<int>(sp.member_indices.size()));
    for (int e = 0; e < elites; ++e) {
      int idx = sp.member_indices[static_cast<size_t>(e)];
      NeatGenome elite = pop[static_cast<size_t>(idx)];
      elite.fitness = f_ptr[idx];
      elite.species_id = sp.id;
      next_pop.push_back(std::move(elite));
    }

    int pool_size = std::max(
        1,
        static_cast<int>(std::ceil(config.survival_threshold * static_cast<float>(sp.member_indices.size()))));
    pool_size = std::min(pool_size, static_cast<int>(sp.member_indices.size()));

    // Binary tournament within the top survival_threshold pool (favors fitter parents while keeping diversity)
    auto pick_parent = [&]() -> int {
      int a = rng.randint(pool_size);
      if (pool_size > 1) {
        int b = rng.randint(pool_size);
        if (b < a) a = b;
      }
      return sp.member_indices[static_cast<size_t>(a)];
    };

    for (int c = elites; c < count; ++c) {
      int idx1 = pick_parent();
      const auto& p1 = pop[static_cast<size_t>(idx1)];
      NeatGenome child;
      if (pool_size > 1 && rng.uniform() < config.crossover_rate) {
        int idx2 = pick_parent();
        child = crossover(p1, f_ptr[idx1], pop[static_cast<size_t>(idx2)], f_ptr[idx2], config, rng);
      } else {
        child = p1;
      }

      mutate_weights_and_biases(child, config, rng);
      if (rng.uniform() < config.add_conn_rate) {
        mutate_add_connection(child, next, config, rng);
      }
      if (rng.uniform() < config.add_node_rate) {
        mutate_add_node(child, next, config, rng);
      }
      if (rng.uniform() < config.toggle_conn_rate) {
        mutate_toggle_connection(child, rng);
      }
      child.species_id = sp.id;
      next_pop.push_back(std::move(child));
    }
  }

  while (static_cast<int>(next_pop.size()) < P) {
    next_pop.push_back(next.best_genome);
  }

  next.population = std::move(next_pop);
  next.generation += 1;
  next.rng_state = rng.s;
}

NeatState neat_tell(
    const NeatState& state,
    const mx::array& fitness,
    const NeatConfig& config) {
  NeatState next = state;
  neat_tell_inplace(next, fitness, config);
  return next;
}

// ============================================================================
// Vectorized Forward Pass & Fused CartPole Rollout (Metal GPU + CPU fallback)
// ============================================================================

mx::array neat_forward(const NeatBatch& batch, const mx::array& x) {
  auto xf = mx::astype(x, mx::float32);
  bool shared_x = (xf.ndim() == 2);
  int B = 0;
  if (shared_x) {
    if (xf.shape(1) != batch.num_inputs) {
      throw std::invalid_argument("neat_forward: x shape[1] must equal num_inputs");
    }
    B = xf.shape(0);
  } else if (xf.ndim() == 3) {
    if (xf.shape(0) != batch.popsize || xf.shape(2) != batch.num_inputs) {
      throw std::invalid_argument("neat_forward: x shape must be (popsize, batch, num_inputs)");
    }
    B = xf.shape(1);
  } else {
    throw std::invalid_argument("neat_forward: x must be 2D (B, in) or 3D (P, B, in)");
  }

  if (batch.popsize <= 0) {
    throw std::invalid_argument("neat_forward: batch.popsize must be > 0");
  }
  if (B == 0) {
    return mx::zeros({batch.popsize, 0, batch.num_outputs}, mx::float32);
  }
  if (kernels::is_gpu_active()) {
    return kernels::fused_neat_forward(
        batch.node_bias,
        batch.node_act,
        batch.node_count,
        batch.edge_start,
        batch.edge_end,
        batch.edge_src,
        batch.edge_weight,
        xf,
        batch.popsize,
        B,
        batch.num_inputs,
        batch.num_outputs,
        batch.max_nodes,
        batch.max_conns,
        shared_x);
  }

  // Exact CPU fallback using identical CSR topological traversal (contiguous row-major buffers)
  auto xf_c = mx::contiguous(xf);
  mx::eval(
      {batch.node_bias,
       batch.node_act,
       batch.node_count,
       batch.edge_start,
       batch.edge_end,
       batch.edge_src,
       batch.edge_weight,
       xf_c});

  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();
  const float* x_p = xf_c.data<float>();

  int P = batch.popsize;
  int n_in = batch.num_inputs;
  int n_out = batch.num_outputs;
  int max_n = batch.max_nodes;
  int max_c = batch.max_conns;

  std::vector<float> out(static_cast<size_t>(P * B * n_out), 0.0f);
  std::vector<float> act(static_cast<size_t>(max_n), 0.0f);

  for (int p = 0; p < P; ++p) {
    int n_total = ncnt_p[p];
    int n_base = p * max_n;
    int e_base = p * max_c;
    int out_start = n_total - n_out;

    for (int b = 0; b < B; ++b) {
      const float* xb = shared_x ? (x_p + b * n_in) : (x_p + (p * B + b) * n_in);
      for (int i = 0; i < n_in; ++i) act[static_cast<size_t>(i)] = xb[i];

      for (int n = n_in; n < n_total; ++n) {
        float sum = bias_p[n_base + n];
        int e0 = estart_p[n_base + n];
        int e1 = eend_p[n_base + n];
        for (int e = e0; e < e1; ++e) {
          sum += ew_p[e_base + e] * act[static_cast<size_t>(esrc_p[e_base + e])];
        }
        act[static_cast<size_t>(n)] =
            apply_activation_cpu(sum, static_cast<NeatActivation>(act_p[n_base + n]));
      }

      float* ob = out.data() + (p * B + b) * n_out;
      for (int o = 0; o < n_out; ++o) {
        ob[o] = act[static_cast<size_t>(out_start + o)];
      }
    }
  }
  return mx::array(out.data(), {P, B, n_out}, mx::float32);
}

mx::array neat_cartpole_rollout(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (batch.num_inputs != 4 || batch.num_outputs != 2) {
    throw std::invalid_argument("neat_cartpole_rollout requires num_inputs=4 and num_outputs=2");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("num_episodes and max_steps must be > 0");
  }

  if (batch.popsize <= 0) {
    throw std::invalid_argument("neat_cartpole_rollout: batch.popsize must be > 0");
  }
  int total_envs = kernels::checked_total_threads(batch.popsize, num_episodes, 1, "neat_cartpole_rollout");
  auto init_obs = mx::random::uniform(-0.05f, 0.05f, {total_envs, 4}, mx::float32, rng_key);

  if (kernels::is_gpu_active()) {
    auto ep_returns = kernels::fused_neat_cartpole_rollout(
        batch.node_bias,
        batch.node_act,
        batch.node_count,
        batch.edge_start,
        batch.edge_end,
        batch.edge_src,
        batch.edge_weight,
        init_obs,
        batch.popsize,
        num_episodes,
        batch.max_nodes,
        batch.max_conns,
        max_steps);
    return mx::mean(ep_returns, std::vector<int>{1}, false);
  }

  // Exact CPU fallback using identical CSR + CartPole physics
  mx::eval(
      {batch.node_bias,
       batch.node_act,
       batch.node_count,
       batch.edge_start,
       batch.edge_end,
       batch.edge_src,
       batch.edge_weight,
       init_obs});

  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();
  const float* obs_p = init_obs.data<float>();

  int P = batch.popsize;
  int max_n = batch.max_nodes;
  int max_c = batch.max_conns;
  std::vector<float> mean_returns(static_cast<size_t>(P), 0.0f);
  std::vector<float> act(static_cast<size_t>(max_n), 0.0f);

  for (int p = 0; p < P; ++p) {
    int n_total = ncnt_p[p];
    int n_base = p * max_n;
    int e_base = p * max_c;
    int out_start = n_total - 2;
    float sum_ret = 0.0f;

    for (int ep = 0; ep < num_episodes; ++ep) {
      int tid = p * num_episodes + ep;
      float x = obs_p[tid * 4 + 0];
      float x_dot = obs_p[tid * 4 + 1];
      float theta = obs_p[tid * 4 + 2];
      float theta_dot = obs_p[tid * 4 + 3];
      float ret = 0.0f;

      for (int t = 0; t < max_steps; ++t) {
        act[0] = x;
        act[1] = x_dot;
        act[2] = theta;
        act[3] = theta_dot;

        for (int n = 4; n < n_total; ++n) {
          float sum = bias_p[n_base + n];
          int e0 = estart_p[n_base + n];
          int e1 = eend_p[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += ew_p[e_base + e] * act[static_cast<size_t>(esrc_p[e_base + e])];
          }
          act[static_cast<size_t>(n)] =
              apply_activation_cpu(sum, static_cast<NeatActivation>(act_p[n_base + n]));
        }

        float force = (act[static_cast<size_t>(out_start + 1)] > act[static_cast<size_t>(out_start)])
                          ? 10.0f
                          : -10.0f;
        float cos_t = std::cos(theta);
        float sin_t = std::sin(theta);
        float temp = (force + 0.05f * theta_dot * theta_dot * sin_t) / 1.1f;
        float theta_acc = (9.8f * sin_t - cos_t * temp) /
                          (0.5f * (1.3333333333333333f - 0.1f * cos_t * cos_t / 1.1f));
        float x_acc = temp - 0.05f * theta_acc * cos_t / 1.1f;

        x += 0.02f * x_dot;
        x_dot += 0.02f * x_acc;
        theta += 0.02f * theta_dot;
        theta_dot += 0.02f * theta_acc;
        ret += 1.0f;
        if (std::abs(x) > 2.4f || std::abs(theta) > 0.20943951023931953f) break;
      }
      sum_ret += ret;
    }
    mean_returns[static_cast<size_t>(p)] = sum_ret / static_cast<float>(num_episodes);
  }
  return mx::array(mean_returns.data(), {P}, mx::float32);
}

} // namespace mane
