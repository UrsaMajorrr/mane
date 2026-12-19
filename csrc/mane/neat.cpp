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

// Check if `target` is reachable from `start` along existing connections (for DAG cycle prevention)
bool is_reachable(const NeatGenome& g, int32_t start, int32_t target) {
  if (start == target) return true;
  std::unordered_set<int32_t> visited;
  std::queue<int32_t> q;
  q.push(start);
  visited.insert(start);
  while (!q.empty()) {
    int32_t u = q.front();
    q.pop();
    for (const auto& c : g.connections) {
      if (c.in_node == u) {
        if (c.out_node == target) return true;
        if (visited.insert(c.out_node).second) {
          q.push(c.out_node);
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

void mutate_weights_and_biases(NeatGenome& g, const NeatConfig& cfg, FastRng& rng) {
  for (auto& c : g.connections) {
    if (rng.uniform() < cfg.weight_mutate_rate) {
      if (rng.uniform() < cfg.weight_perturb_rate) {
        c.weight += rng.normal(cfg.weight_mutate_power);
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
        n.bias += rng.normal(cfg.bias_mutate_power);
      } else {
        n.bias = rng.normal(cfg.weight_init_std * 0.5f);
      }
      n.bias = clampf(n.bias, -cfg.bias_clamp, cfg.bias_clamp);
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
    g.connections.push_back(NeatConnGene{
        u,
        v,
        clampf(rng.normal(cfg.weight_init_std), -cfg.weight_clamp, cfg.weight_clamp),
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
  g.connections[pick].enabled = false;
  int32_t in_node = g.connections[pick].in_node;
  int32_t out_node = g.connections[pick].out_node;
  float old_weight = g.connections[pick].weight;
  int32_t split_innov = g.connections[pick].innovation;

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

  g.nodes.push_back(NeatNodeGene{new_id, NeatNodeType::Hidden, 0.0f, cfg.hidden_activation});

  int32_t innov1 = get_or_create_innovation(st, in_node, new_id);
  int32_t innov2 = get_or_create_innovation(st, new_id, out_node);

  g.connections.push_back(NeatConnGene{in_node, new_id, 1.0f, true, innov1});
  g.connections.push_back(NeatConnGene{new_id, out_node, old_weight, true, innov2});
  sort_connections(g);
}

void mutate_toggle_connection(NeatGenome& g, FastRng& rng) {
  if (g.connections.empty()) return;
  size_t idx = static_cast<size_t>(rng.randint(static_cast<int>(g.connections.size())));
  g.connections[idx].enabled = !g.connections[idx].enabled;
}

NeatGenome crossover(
    const NeatGenome& parent1,
    const NeatGenome& parent2,
    const NeatConfig& cfg,
    FastRng& rng) {
  // Ensure p1 is the fitter parent (or random tie-break on equal fitness)
  const NeatGenome* p1 = &parent1;
  const NeatGenome* p2 = &parent2;
  bool equal_fit = std::abs(parent1.fitness - parent2.fitness) < 1e-7f;
  if (parent2.fitness > parent1.fitness || (equal_fit && rng.uniform() < 0.5f)) {
    std::swap(p1, p2);
  }

  NeatGenome child;
  // Inherit all nodes from fitter parent (and bias randomly if shared with p2)
  std::unordered_map<int32_t, const NeatNodeGene*> p2_nodes;
  p2_nodes.reserve(p2->nodes.size());
  for (const auto& n : p2->nodes) p2_nodes.emplace(n.id, &n);

  child.nodes.reserve(p1->nodes.size());
  for (const auto& n : p1->nodes) {
    NeatNodeGene gene = n;
    auto it = p2_nodes.find(n.id);
    if (it != p2_nodes.end() && rng.uniform() < 0.5f) {
      gene.bias = it->second->bias;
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
      // Disjoint/excess gene in less-fit parent: skip (unless equal fitness & safe DAG)
      ++j;
    }
  }
  while (i < p1->connections.size()) {
    child.connections.push_back(p1->connections[i++]);
  }
  return child;
}

float apply_activation_cpu(float x, NeatActivation act) {
  switch (act) {
    case NeatActivation::Identity:
      return x;
    case NeatActivation::Tanh:
      return std::tanh(x);
    case NeatActivation::Sigmoid:
      return 1.0f / (1.0f + std::exp(-4.9f * x));
    case NeatActivation::ReLU:
      return x > 0.0f ? x : 0.0f;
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
  if (config.num_inputs + config.num_outputs > config.max_nodes) {
    throw std::invalid_argument("NEAT: num_inputs + num_outputs exceeds max_nodes");
  }
  if (config.max_nodes > 128) {
    throw std::invalid_argument("NEAT: max_nodes must be <= 128 for register-resident GPU kernel");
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
      for (int i = 0; i < config.num_inputs; ++i) {
        for (int o = 0; o < config.num_outputs; ++o) {
          int32_t out_id = config.num_inputs + o;
          int32_t innov = get_or_create_innovation(st, i, out_id);
          float w = clampf(rng.normal(config.weight_init_std), -config.weight_clamp, config.weight_clamp);
          g.connections.push_back(NeatConnGene{i, out_id, w, true, innov});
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
  int max_n = config.max_nodes;
  int max_c = config.max_conns;

  std::vector<float> h_bias(static_cast<size_t>(P * max_n), 0.0f);
  std::vector<int32_t> h_act(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_ncount(static_cast<size_t>(P), 0);
  std::vector<int32_t> h_estart(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_eend(static_cast<size_t>(P * max_n), 0);
  std::vector<int32_t> h_esrc(static_cast<size_t>(P * max_c), 0);
  std::vector<float> h_ew(static_cast<size_t>(P * max_c), 0.0f);

  for (int p = 0; p < P; ++p) {
    const auto& g = genomes[static_cast<size_t>(p)];

    // Collect hidden node ids and map node_id -> pointer
    std::unordered_map<int32_t, const NeatNodeGene*> node_map;
    std::vector<int32_t> hidden_ids;
    node_map.reserve(g.nodes.size());
    for (const auto& n : g.nodes) {
      node_map.emplace(n.id, &n);
      if (n.type == NeatNodeType::Hidden) {
        hidden_ids.push_back(n.id);
      }
    }
    std::sort(hidden_ids.begin(), hidden_ids.end());

    // Kahn's topological sort over hidden nodes (using enabled hidden->hidden edges)
    std::unordered_map<int32_t, int> indegree;
    std::unordered_map<int32_t, std::vector<int32_t>> adj;
    for (int32_t hid : hidden_ids) indegree[hid] = 0;
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      if (indegree.count(c.in_node) && indegree.count(c.out_node)) {
        adj[c.in_node].push_back(c.out_node);
        indegree[c.out_node]++;
      }
    }

    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready;
    for (int32_t hid : hidden_ids) {
      if (indegree[hid] == 0) ready.push(hid);
    }
    std::vector<int32_t> topo_hidden;
    topo_hidden.reserve(hidden_ids.size());
    while (!ready.empty()) {
      int32_t u = ready.top();
      ready.pop();
      topo_hidden.push_back(u);
      for (int32_t v : adj[u]) {
        if (--indegree[v] == 0) ready.push(v);
      }
    }
    // Safety fallback if any cycle ever crept in: append remaining hidden nodes
    if (topo_hidden.size() < hidden_ids.size()) {
      std::unordered_set<int32_t> placed(topo_hidden.begin(), topo_hidden.end());
      for (int32_t hid : hidden_ids) {
        if (!placed.count(hid)) topo_hidden.push_back(hid);
      }
    }

    // Build final local index ordering: [Inputs (0..n_in-1), TopoHidden, Outputs]
    int n_hid = std::min(static_cast<int>(topo_hidden.size()), max_n - n_in - n_out);
    int n_total = n_in + n_hid + n_out;
    h_ncount[static_cast<size_t>(p)] = n_total;

    std::unordered_map<int32_t, int> local_idx;
    local_idx.reserve(static_cast<size_t>(n_total));
    for (int i = 0; i < n_in; ++i) {
      local_idx[i] = i;
    }
    for (int h = 0; h < n_hid; ++h) {
      int32_t id = topo_hidden[static_cast<size_t>(h)];
      int loc = n_in + h;
      local_idx[id] = loc;
      const auto* ng = node_map[id];
      h_bias[static_cast<size_t>(p * max_n + loc)] = ng->bias;
      h_act[static_cast<size_t>(p * max_n + loc)] = static_cast<int32_t>(ng->activation);
    }
    for (int o = 0; o < n_out; ++o) {
      int32_t id = n_in + o;
      int loc = n_in + n_hid + o;
      local_idx[id] = loc;
      auto it = node_map.find(id);
      if (it != node_map.end()) {
        h_bias[static_cast<size_t>(p * max_n + loc)] = it->second->bias;
        h_act[static_cast<size_t>(p * max_n + loc)] = static_cast<int32_t>(it->second->activation);
      }
    }

    // Bucket enabled forward edges (local_src < local_dst) by local_dst for CSR packing
    std::vector<std::vector<std::pair<int, float>>> incoming(static_cast<size_t>(n_total));
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      auto it_s = local_idx.find(c.in_node);
      auto it_d = local_idx.find(c.out_node);
      if (it_s == local_idx.end() || it_d == local_idx.end()) continue;
      int ls = it_s->second;
      int ld = it_d->second;
      if (ls < ld && ld >= n_in) {
        incoming[static_cast<size_t>(ld)].emplace_back(ls, c.weight);
      }
    }

    int cursor = 0;
    for (int n = 0; n < n_total; ++n) {
      h_estart[static_cast<size_t>(p * max_n + n)] = cursor;
      for (const auto& [src, w] : incoming[static_cast<size_t>(n)]) {
        if (cursor >= max_c) break;
        h_esrc[static_cast<size_t>(p * max_c + cursor)] = src;
        h_ew[static_cast<size_t>(p * max_c + cursor)] = w;
        ++cursor;
      }
      h_eend[static_cast<size_t>(p * max_n + n)] = cursor;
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

NeatState neat_tell(
    const NeatState& state,
    const mx::array& fitness,
    const NeatConfig& config) {
  NeatState next = state;
  FastRng rng(next.rng_state);

  int P = static_cast<int>(next.population.size());
  auto f_arr = mx::reshape(mx::astype(fitness, mx::float32), {P});
  mx::eval(f_arr);
  const float* f_ptr = f_arr.data<float>();

  // 1. Assign fitnesses and track global best genome
  float min_fit = std::numeric_limits<float>::infinity();
  for (int i = 0; i < P; ++i) {
    float fi = f_ptr[i];
    next.population[static_cast<size_t>(i)].fitness = fi;
    if (fi < min_fit) min_fit = fi;
    if (fi > next.best_fitness) {
      next.best_fitness = fi;
      next.best_genome = next.population[static_cast<size_t>(i)];
    }
  }

  // 2. Speciation: clear previous members, assign each genome to first compatible species
  for (auto& sp : next.species) {
    sp.member_indices.clear();
  }
  for (int i = 0; i < P; ++i) {
    auto& g = next.population[static_cast<size_t>(i)];
    bool placed = false;
    for (auto& sp : next.species) {
      if (neat_compatibility_distance(g, sp.representative, config) <= next.compat_threshold) {
        sp.member_indices.push_back(i);
        g.species_id = sp.id;
        placed = true;
        break;
      }
    }
    if (!placed) {
      NeatSpecies sp;
      sp.id = next.next_species_id++;
      sp.representative = g;
      sp.member_indices.push_back(i);
      sp.best_fitness = g.fitness;
      sp.stagnation = 0;
      g.species_id = sp.id;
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
        [&](int a, int b) {
          return next.population[static_cast<size_t>(a)].fitness >
                 next.population[static_cast<size_t>(b)].fitness;
        });
    float sp_max = next.population[static_cast<size_t>(sp.member_indices.front())].fitness;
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
    // Pick a random member as next generation's representative
    int rep_idx = sp.member_indices[static_cast<size_t>(rng.randint(static_cast<int>(sp.member_indices.size())))];
    sp.representative = next.population[static_cast<size_t>(rep_idx)];
  }

  // 4. Explicit fitness sharing (shifted positive to support negative fitnesses cleanly!)
  float shift = (min_fit < 0.0f) ? (-min_fit + 1e-3f) : 1e-3f;
  std::vector<double> species_adj_mean(next.species.size(), 0.0);
  double total_adj = 0.0;

  for (size_t s = 0; s < next.species.size(); ++s) {
    const auto& sp = next.species[s];
    // Protect top-performing species from stagnation cull
    if (sp.stagnation >= config.max_stagnation && static_cast<int>(s) != global_best_species_idx &&
        next.species.size() > 1) {
      species_adj_mean[s] = 0.0;
      continue;
    }
    double sum_f = 0.0;
    for (int idx : sp.member_indices) {
      sum_f += static_cast<double>(next.population[static_cast<size_t>(idx)].fitness + shift);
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
  // Distribute rounding remainder to best species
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

    int elites = std::min(count, std::min(config.species_elitism, static_cast<int>(sp.member_indices.size())));
    for (int e = 0; e < elites; ++e) {
      next_pop.push_back(next.population[static_cast<size_t>(sp.member_indices[static_cast<size_t>(e)])]);
    }

    int pool_size = std::max(
        1,
        static_cast<int>(std::ceil(config.survival_threshold * static_cast<float>(sp.member_indices.size()))));
    pool_size = std::min(pool_size, static_cast<int>(sp.member_indices.size()));

    for (int c = elites; c < count; ++c) {
      int idx1 = sp.member_indices[static_cast<size_t>(rng.randint(pool_size))];
      const auto& p1 = next.population[static_cast<size_t>(idx1)];
      NeatGenome child;
      if (pool_size > 1 && rng.uniform() < config.crossover_rate) {
        int idx2 = sp.member_indices[static_cast<size_t>(rng.randint(pool_size))];
        child = crossover(p1, next.population[static_cast<size_t>(idx2)], config, rng);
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
      next_pop.push_back(std::move(child));
    }
  }

  // Guard against any edge-case underfill
  while (static_cast<int>(next_pop.size()) < P) {
    next_pop.push_back(next.best_genome);
  }

  next.population = std::move(next_pop);
  next.generation += 1;
  next.rng_state = rng.s;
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

  // Exact CPU fallback using identical CSR topological traversal
  mx::eval(
      {batch.node_bias,
       batch.node_act,
       batch.node_count,
       batch.edge_start,
       batch.edge_end,
       batch.edge_src,
       batch.edge_weight,
       xf});

  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();
  const float* x_p = xf.data<float>();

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

  int total_envs = batch.popsize * num_episodes;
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
