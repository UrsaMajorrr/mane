#include "mane/enas.hpp"
#include "mane/dip.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace mane {

namespace {

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline float rand_uniform(uint64_t& rng) {
  return static_cast<float>((splitmix64(rng) >> 40) & 0xFFFFFF) / 16777216.0f;
}

inline int rand_int(uint64_t& rng, int lo, int hi_exclusive) {
  if (hi_exclusive <= lo) return lo;
  return lo + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(hi_exclusive - lo));
}

inline float rand_normal(uint64_t& rng) {
  float u1 = std::max(1e-7f, rand_uniform(rng));
  float u2 = rand_uniform(rng);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

inline float clampf(float x, float lo, float hi) {
  return std::max(lo, std::min(hi, x));
}

inline float log_uniform(uint64_t& rng, float lo, float hi) {
  float log_lo = std::log(std::max(1e-7f, lo));
  float log_hi = std::log(std::max(lo + 1e-7f, hi));
  return std::exp(log_lo + rand_uniform(rng) * (log_hi - log_lo));
}

} // namespace

// ============================================================================
// 1. Backprop NEAT Weight Bridge
// ============================================================================

std::pair<std::vector<float>, std::vector<float>> neat_get_trainable_params(
    const NeatGenome& genome) {
  std::vector<float> weights;
  weights.reserve(genome.connections.size());
  for (const auto& c : genome.connections) {
    if (c.enabled) weights.push_back(c.weight);
  }
  std::vector<float> biases;
  biases.reserve(genome.nodes.size());
  for (const auto& n : genome.nodes) {
    if (n.type != NeatNodeType::Input) biases.push_back(n.bias);
  }
  return {std::move(weights), std::move(biases)};
}

NeatGenome neat_set_trainable_params(
    const NeatGenome& genome,
    const std::vector<float>& conn_weights,
    const std::vector<float>& node_biases,
    float clamp_val) {
  NeatGenome out = genome;
  size_t wi = 0;
  for (auto& c : out.connections) {
    if (c.enabled && wi < conn_weights.size()) {
      float w = conn_weights[wi++];
      if (std::isfinite(w)) {
        c.weight = clampf(w, -clamp_val, clamp_val);
      }
    }
  }
  size_t bi = 0;
  for (auto& n : out.nodes) {
    if (n.type != NeatNodeType::Input && bi < node_biases.size()) {
      float b = node_biases[bi++];
      if (std::isfinite(b)) {
        n.bias = clampf(b, -clamp_val, clamp_val);
      }
    }
  }
  return out;
}

NeatState neat_with_population(
    const NeatState& state,
    const std::vector<NeatGenome>& population) {
  if (population.size() != state.population.size()) {
    throw std::invalid_argument("neat_with_population: population size mismatch");
  }
  NeatState next = state;
  next.population = population;
  return next;
}

// ============================================================================
// 2. Evolved Recurrent / LSTM Cell Search (RecurrentNAS)
// ============================================================================

namespace {

bool rnn_has_path(const RnnCellGenome& g, int start_id, int target_id) {
  if (start_id == target_id) return true;
  std::unordered_set<int> visited;
  std::queue<int> q;
  q.push(start_id);
  visited.insert(start_id);
  while (!q.empty()) {
    int cur = q.front();
    q.pop();
    for (const auto& e : g.edges) {
      if (!e.enabled || e.in_node != cur) continue;
      if (e.out_node == target_id) return true;
      if (visited.insert(e.out_node).second) q.push(e.out_node);
    }
  }
  return false;
}

bool rnn_has_edge(const RnnCellGenome& g, int u, int v) {
  for (const auto& e : g.edges) {
    if (e.enabled && e.in_node == u && e.out_node == v) return true;
  }
  return false;
}

void rnn_refresh_stats(RnnCellGenome& g) {
  int gates = 0;
  for (const auto& n : g.nodes) {
    if (n.op == RnnNodeOp::Mul || n.op == RnnNodeOp::Sigmoid || n.op == RnnNodeOp::Blend) {
      ++gates;
    }
  }
  g.num_gates = gates;

  auto order = rnn_cell_topo_order(g);
  std::unordered_map<int, int> depth;
  for (int idx : order) {
    int nid = g.nodes[idx].id;
    int d = 0;
    for (const auto& e : g.edges) {
      if (e.enabled && e.out_node == nid) {
        auto it = depth.find(e.in_node);
        if (it != depth.end()) d = std::max(d, it->second + 1);
      }
    }
    depth[nid] = d;
  }
  int max_d = 0;
  for (const auto& kv : depth) max_d = std::max(max_d, kv.second);
  g.depth = max_d;
}

RnnNodeOp rand_rnn_internal_op(uint64_t& rng) {
  static constexpr RnnNodeOp kOps[] = {
      RnnNodeOp::Add,
      RnnNodeOp::Mul,
      RnnNodeOp::Sub,
      RnnNodeOp::Tanh,
      RnnNodeOp::Sigmoid,
      RnnNodeOp::ReLU,
      RnnNodeOp::SiLU,
      RnnNodeOp::Blend,
  };
  return kOps[rand_int(rng, 0, 8)];
}

int rnn_max_node_id(const RnnCellGenome& g) {
  int m = 0;
  for (const auto& n : g.nodes) m = std::max(m, n.id);
  return m;
}

void rnn_mutate(RnnCellGenome& g, const RnnNasConfig& cfg, uint64_t& rng) {
  // 1. Mutate internal node op
  if (rand_uniform(rng) < cfg.mutate_op_rate) {
    std::vector<int> candidates;
    for (int i = 0; i < static_cast<int>(g.nodes.size()); ++i) {
      if (!g.nodes[i].is_input) candidates.push_back(i);
    }
    if (!candidates.empty()) {
      int pick = candidates[rand_int(rng, 0, static_cast<int>(candidates.size()))];
      g.nodes[pick].op = rand_rnn_internal_op(rng);
    }
  }

  // 2. Add node by splitting an enabled edge
  if (static_cast<int>(g.nodes.size()) < cfg.max_nodes && rand_uniform(rng) < cfg.add_node_rate) {
    std::vector<int> enabled_edges;
    for (int i = 0; i < static_cast<int>(g.edges.size()); ++i) {
      if (g.edges[i].enabled) enabled_edges.push_back(i);
    }
    if (!enabled_edges.empty()) {
      int ei = enabled_edges[rand_int(rng, 0, static_cast<int>(enabled_edges.size()))];
      int u = g.edges[ei].in_node;
      int v = g.edges[ei].out_node;
      g.edges[ei].enabled = false;
      int new_id = rnn_max_node_id(g) + 1;
      RnnCellNode node;
      node.id = new_id;
      node.op = rand_rnn_internal_op(rng);
      g.nodes.push_back(node);
      g.edges.push_back({u, new_id, true});
      g.edges.push_back({new_id, v, true});
      // For binary gating ops (Mul/Sub/Blend), try adding a second input source so the gate is active!
      if (node.op == RnnNodeOp::Mul || node.op == RnnNodeOp::Sub || node.op == RnnNodeOp::Blend) {
        std::vector<int> srcs;
        for (const auto& n : g.nodes) {
          if (n.id != new_id && n.id != u && !rnn_has_path(g, new_id, n.id)) {
            srcs.push_back(n.id);
          }
        }
        if (!srcs.empty()) {
          int s2 = srcs[rand_int(rng, 0, static_cast<int>(srcs.size()))];
          g.edges.push_back({s2, new_id, true});
        }
      }
    }
  }

  // 3. Add a new acyclic edge
  if (rand_uniform(rng) < cfg.add_edge_rate) {
    for (int tries = 0; tries < 16; ++tries) {
      int i = rand_int(rng, 0, static_cast<int>(g.nodes.size()));
      int j = rand_int(rng, 0, static_cast<int>(g.nodes.size()));
      if (i == j || g.nodes[j].is_input) continue;
      int u = g.nodes[i].id;
      int v = g.nodes[j].id;
      if (rnn_has_edge(g, u, v)) continue;
      if (rnn_has_path(g, v, u)) continue;  // Keep DAG strictly acyclic within single timestep
      g.edges.push_back({u, v, true});
      break;
    }
  }

  // 4. Mutate learning rate
  if (rand_uniform(rng) < cfg.mutate_lr_rate) {
    float mult = std::exp(0.28f * rand_normal(rng));
    g.learning_rate = clampf(g.learning_rate * mult, cfg.lr_min, cfg.lr_max);
  }

  rnn_refresh_stats(g);
}

} // namespace

RnnCellGenome rnn_cell_simple_seed(int hidden_size, float lr) {
  RnnCellGenome g;
  g.hidden_size = hidden_size;
  g.learning_rate = lr;
  // 0: x_t, 1: h_{t-1}, 2: c_{t-1}, 3: h_t = tanh(x_t + h_{t-1}), 4: c_t = Blend(h_t, c_{t-1})
  g.nodes = {
      {0, RnnNodeOp::InputX, true, false, false},
      {1, RnnNodeOp::InputH, true, false, false},
      {2, RnnNodeOp::InputC, true, false, false},
      {3, RnnNodeOp::Tanh, false, true, false},
      {4, RnnNodeOp::Blend, false, false, true},
  };
  g.edges = {
      {0, 3, true},
      {1, 3, true},
      {3, 4, true},
      {2, 4, true},
  };
  rnn_refresh_stats(g);
  return g;
}

RnnCellGenome rnn_cell_gru_seed(int hidden_size, float lr) {
  RnnCellGenome g;
  g.hidden_size = hidden_size;
  g.learning_rate = lr;
  // 0: x, 1: h_prev, 2: c_prev
  // 3: z = sigmoid(x, h_prev), 4: r = sigmoid(x, h_prev)
  // 5: rh = mul(r, h_prev), 6: h_cand = tanh(x, rh)
  // 7: h_out = Blend(h_prev, h_cand) with gate z via Add/Mul -> use Blend(h_prev, h_cand, z)
  // 8: c_out = Blend(c_prev, h_out)
  g.nodes = {
      {0, RnnNodeOp::InputX, true, false, false},
      {1, RnnNodeOp::InputH, true, false, false},
      {2, RnnNodeOp::InputC, true, false, false},
      {3, RnnNodeOp::Sigmoid, false, false, false},
      {4, RnnNodeOp::Sigmoid, false, false, false},
      {5, RnnNodeOp::Mul, false, false, false},
      {6, RnnNodeOp::Tanh, false, false, false},
      {7, RnnNodeOp::Blend, false, true, false},
      {8, RnnNodeOp::Blend, false, false, true},
  };
  g.edges = {
      {0, 3, true}, {1, 3, true},
      {0, 4, true}, {1, 4, true},
      {4, 5, true}, {1, 5, true},
      {0, 6, true}, {5, 6, true},
      {3, 7, true}, {1, 7, true}, {6, 7, true},
      {2, 8, true}, {7, 8, true},
  };
  rnn_refresh_stats(g);
  return g;
}

RnnCellGenome rnn_cell_lstm_seed(int hidden_size, float lr) {
  RnnCellGenome g;
  g.hidden_size = hidden_size;
  g.learning_rate = lr;
  // Canonical LSTM DAG:
  // 0: x, 1: h_prev, 2: c_prev
  // 3: f = sigmoid(x, h_prev)
  // 4: i = sigmoid(x, h_prev)
  // 5: g = tanh(x, h_prev)
  // 6: o = sigmoid(x, h_prev)
  // 7: fc = mul(f, c_prev)
  // 8: ig = mul(i, g)
  // 9: c_new = add(fc, ig)   [is_output_c]
  // 10: tc = tanh(c_new)
  // 11: h_new = mul(o, tc)   [is_output_h]
  g.nodes = {
      {0, RnnNodeOp::InputX, true, false, false},
      {1, RnnNodeOp::InputH, true, false, false},
      {2, RnnNodeOp::InputC, true, false, false},
      {3, RnnNodeOp::Sigmoid, false, false, false},
      {4, RnnNodeOp::Sigmoid, false, false, false},
      {5, RnnNodeOp::Tanh, false, false, false},
      {6, RnnNodeOp::Sigmoid, false, false, false},
      {7, RnnNodeOp::Mul, false, false, false},
      {8, RnnNodeOp::Mul, false, false, false},
      {9, RnnNodeOp::Add, false, false, true},
      {10, RnnNodeOp::Tanh, false, false, false},
      {11, RnnNodeOp::Mul, false, true, false},
  };
  g.edges = {
      {0, 3, true}, {1, 3, true},
      {0, 4, true}, {1, 4, true},
      {0, 5, true}, {1, 5, true},
      {0, 6, true}, {1, 6, true},
      {3, 7, true}, {2, 7, true},
      {4, 8, true}, {5, 8, true},
      {7, 9, true}, {8, 9, true},
      {9, 10, true},
      {6, 11, true}, {10, 11, true},
  };
  rnn_refresh_stats(g);
  return g;
}

std::vector<int> rnn_cell_topo_order(const RnnCellGenome& genome) {
  const int n = static_cast<int>(genome.nodes.size());
  std::unordered_map<int, int> id_to_idx;
  for (int i = 0; i < n; ++i) id_to_idx[genome.nodes[i].id] = i;

  std::vector<int> indeg(n, 0);
  std::vector<std::vector<int>> adj(n);
  for (const auto& e : genome.edges) {
    if (!e.enabled) continue;
    auto iu = id_to_idx.find(e.in_node);
    auto iv = id_to_idx.find(e.out_node);
    if (iu == id_to_idx.end() || iv == id_to_idx.end()) continue;
    adj[iu->second].push_back(iv->second);
    ++indeg[iv->second];
  }

  std::queue<int> q;
  for (int i = 0; i < n; ++i) {
    if (indeg[i] == 0) q.push(i);
  }
  std::vector<int> order;
  order.reserve(n);
  while (!q.empty()) {
    int u = q.front();
    q.pop();
    order.push_back(u);
    for (int v : adj[u]) {
      if (--indeg[v] == 0) q.push(v);
    }
  }
  // Fallback if any malformed node wasn't reached
  if (static_cast<int>(order.size()) < n) {
    std::vector<bool> seen(n, false);
    for (int idx : order) seen[idx] = true;
    for (int i = 0; i < n; ++i) {
      if (!seen[i]) order.push_back(i);
    }
  }
  return order;
}

RnnNasState rnn_nas_init(const RnnNasConfig& config, uint64_t seed) {
  RnnNasState st;
  st.rng_state = seed ^ 0xA1B2C3D4E5F60718ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.population.reserve(config.popsize);

  for (int i = 0; i < config.popsize; ++i) {
    RnnCellGenome g;
    float lr = log_uniform(st.rng_state, config.lr_min, config.lr_max);
    if (i % 3 == 0) {
      g = rnn_cell_simple_seed(config.hidden_size, lr);
    } else if (i % 3 == 1) {
      g = rnn_cell_gru_seed(config.hidden_size, lr);
    } else {
      g = rnn_cell_lstm_seed(config.hidden_size, lr);
    }
    g.id = st.next_id++;
    g.parent_id = -1;
    // Apply 1–2 structural mutations to diversify initial population (keep 3 canonical seeds clean)
    if (i >= 3) {
      int n_mut = 1 + rand_int(st.rng_state, 0, 2);
      for (int m = 0; m < n_mut; ++m) rnn_mutate(g, config, st.rng_state);
    }
    st.population.push_back(std::move(g));
  }
  return st;
}

std::vector<RnnCellGenome> rnn_nas_ask(const RnnNasState& state) {
  return state.population;
}

RnnNasState rnn_nas_tell(
    const RnnNasState& state,
    const std::vector<float>& fitness,
    const RnnNasConfig& config) {
  if (fitness.size() != state.population.size()) {
    throw std::invalid_argument("rnn_nas_tell: fitness size must match population size");
  }
  RnnNasState next = state;
  const int P = static_cast<int>(next.population.size());
  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(fitness[i]) ? fitness[i] : -1e9f;
    next.population[i].fitness = f;
    if (!next.has_best || f > next.best_fitness) {
      next.best_fitness = f;
      next.best_genome = next.population[i];
      next.has_best = true;
    }
  }

  std::vector<int> idx(P);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    return next.population[a].fitness > next.population[b].fitness;
  });

  std::vector<RnnCellGenome> children;
  children.reserve(P);

  // Elitism
  int n_elite = std::min(config.elitism, P);
  for (int e = 0; e < n_elite; ++e) {
    children.push_back(next.population[idx[e]]);
  }

  auto tournament = [&]() -> const RnnCellGenome& {
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.tournament_size; ++k) {
      int cand = rand_int(next.rng_state, 0, P);
      if (next.population[cand].fitness > next.population[best_i].fitness) {
        best_i = cand;
      }
    }
    return next.population[best_i];
  };

  while (static_cast<int>(children.size()) < P) {
    const auto& p1 = tournament();
    RnnCellGenome child = p1;
    child.parent_id = p1.id;
    child.id = next.next_id++;
    child.fitness = -std::numeric_limits<float>::infinity();

    // Optional op/hyperparameter crossover with second tournament parent
    if (rand_uniform(next.rng_state) < config.crossover_rate) {
      const auto& p2 = tournament();
      child.learning_rate = std::sqrt(p1.learning_rate * p2.learning_rate);
      size_t shared = std::min(child.nodes.size(), p2.nodes.size());
      for (size_t k = 0; k < shared; ++k) {
        if (!child.nodes[k].is_input && !p2.nodes[k].is_input && rand_uniform(next.rng_state) < 0.35f) {
          child.nodes[k].op = p2.nodes[k].op;
        }
      }
    }
    rnn_mutate(child, config, next.rng_state);
    children.push_back(std::move(child));
  }

  next.population = std::move(children);
  next.generation += 1;
  return next;
}

// ============================================================================
// 3. AmoebaNet — Regularized / Aging Evolution (Real et al., 2019 AAAI)
// ============================================================================

namespace {

AmoebaOp rand_amoeba_op(uint64_t& rng) {
  return static_cast<AmoebaOp>(rand_int(rng, 0, 8));
}

void op_cost(AmoebaOp op, int c, int hw, int& params, float& flops_k) {
  const float spatial = static_cast<float>(hw * hw);
  switch (op) {
    case AmoebaOp::Identity:
    case AmoebaOp::Zero:
      return;
    case AmoebaOp::AvgPool3x3:
    case AmoebaOp::MaxPool3x3:
      flops_k += (9.0f * c * spatial) / 1000.0f;
      return;
    case AmoebaOp::Conv1x1:
      params += c * c + c;
      flops_k += (2.0f * c * c * spatial) / 1000.0f;
      return;
    case AmoebaOp::SepConv3x3:
      params += 9 * c + c * c + 2 * c;
      flops_k += (2.0f * (9 * c + c * c) * spatial) / 1000.0f;
      return;
    case AmoebaOp::SepConv5x5:
      params += 25 * c + c * c + 2 * c;
      flops_k += (2.0f * (25 * c + c * c) * spatial) / 1000.0f;
      return;
    case AmoebaOp::DilConv3x3:
      params += 9 * c + c * c + 2 * c;
      flops_k += (2.0f * (9 * c + c * c) * spatial) / 1000.0f;
      return;
  }
}

AmoebaCellGenome amoeba_random_genome(const AmoebaConfig& cfg, int id, int birth_step, uint64_t& rng) {
  AmoebaCellGenome g;
  g.id = id;
  g.parent_id = -1;
  g.birth_step = birth_step;
  g.base_channels = cfg.base_channels;
  g.learning_rate = log_uniform(rng, cfg.lr_min, cfg.lr_max);

  auto fill_blocks = [&](std::vector<AmoebaBlock>& blocks) {
    blocks.resize(cfg.num_blocks);
    for (int b = 0; b < cfg.num_blocks; ++b) {
      int n_avail = 2 + b;
      blocks[b].in1 = rand_int(rng, 0, n_avail);
      blocks[b].op1 = rand_amoeba_op(rng);
      blocks[b].in2 = rand_int(rng, 0, n_avail);
      blocks[b].op2 = rand_amoeba_op(rng);
      // Avoid degenerate all-Zero block
      if (blocks[b].op1 == AmoebaOp::Zero && blocks[b].op2 == AmoebaOp::Zero) {
        blocks[b].op1 = AmoebaOp::SepConv3x3;
      }
    }
  };
  fill_blocks(g.normal_blocks);
  fill_blocks(g.reduce_blocks);
  auto [p, fl] = amoeba_estimate_cost(g, 3, cfg.input_hw, 4);
  g.param_count = p;
  g.flops_k = fl;
  return g;
}

void amoeba_mutate_genome(
    AmoebaCellGenome& g,
    float op_mutate_prob,
    float lr_mutate_prob,
    float lr_min,
    float lr_max,
    uint64_t& rng) {
  // Exact AmoebaNet mutation: pick Normal or Reduction cell, pick 1 block & 1 branch,
  // apply either an op mutation or a hidden-state wire mutation!
  auto& blocks = (rand_uniform(rng) < 0.5f) ? g.normal_blocks : g.reduce_blocks;
  if (!blocks.empty()) {
    int bi = rand_int(rng, 0, static_cast<int>(blocks.size()));
    bool first = rand_uniform(rng) < 0.5f;
    if (rand_uniform(rng) < op_mutate_prob) {
      AmoebaOp new_op = rand_amoeba_op(rng);
      if (first) blocks[bi].op1 = new_op;
      else blocks[bi].op2 = new_op;
      if (blocks[bi].op1 == AmoebaOp::Zero && blocks[bi].op2 == AmoebaOp::Zero) {
        blocks[bi].op1 = AmoebaOp::Identity;
      }
    } else {
      int n_avail = 2 + bi;
      int new_in = rand_int(rng, 0, n_avail);
      if (first) blocks[bi].in1 = new_in;
      else blocks[bi].in2 = new_in;
    }
  }
  if (rand_uniform(rng) < lr_mutate_prob) {
    g.learning_rate = clampf(g.learning_rate * std::exp(0.25f * rand_normal(rng)), lr_min, lr_max);
  }
}

} // namespace

std::pair<int, float> amoeba_estimate_cost(
    const AmoebaCellGenome& genome,
    int input_channels,
    int input_hw,
    int num_classes) {
  int c = std::max(4, genome.base_channels);
  int hw = std::max(4, input_hw);
  // Stem 3x3 conv
  int params = 9 * input_channels * c + c;
  float flops_k = (2.0f * 9.0f * input_channels * c * hw * hw) / 1000.0f;

  // Cell 0 (Normal @ hw, c)
  for (const auto& blk : genome.normal_blocks) {
    op_cost(blk.op1, c, hw, params, flops_k);
    op_cost(blk.op2, c, hw, params, flops_k);
  }
  // Cell 1 (Reduction @ hw/2, 2c)
  int hw2 = std::max(2, hw / 2);
  int c2 = c * 2;
  params += 2 * (c * c2 + c2);  // Input projections for reduction cell
  for (const auto& blk : genome.reduce_blocks) {
    op_cost(blk.op1, c2, hw2, params, flops_k);
    op_cost(blk.op2, c2, hw2, params, flops_k);
  }
  // Cell 2 (Normal @ hw/2, 2c)
  for (const auto& blk : genome.normal_blocks) {
    op_cost(blk.op1, c2, hw2, params, flops_k);
    op_cost(blk.op2, c2, hw2, params, flops_k);
  }
  // Global average pool + linear classifier head
  params += c2 * num_classes + num_classes;
  flops_k += (2.0f * c2 * num_classes) / 1000.0f;
  return {params, flops_k};
}

AmoebaState amoeba_init(const AmoebaConfig& config, uint64_t seed) {
  AmoebaState st;
  st.rng_state = seed ^ 0x55AA33CC11EE7799ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.queue.reserve(config.popsize);
  return st;
}

std::pair<AmoebaCellGenome, AmoebaState> amoeba_propose(
    const AmoebaState& state,
    const AmoebaConfig& config) {
  AmoebaState next = state;
  AmoebaCellGenome child;

  if (static_cast<int>(next.queue.size()) < config.popsize) {
    // Warm-up phase: populate the initial random aging queue of size P
    child = amoeba_random_genome(config, next.next_id++, next.step, next.rng_state);
  } else {
    // Exact Regularized Evolution (Real et al., 2019):
    // Sample S models uniformly at random from the active queue; mutate the highest-fitness one!
    const int P = static_cast<int>(next.queue.size());
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.sample_size; ++k) {
      int cand = rand_int(next.rng_state, 0, P);
      if (next.queue[cand].fitness > next.queue[best_i].fitness) {
        best_i = cand;
      }
    }
    child = next.queue[best_i];
    child.parent_id = next.queue[best_i].id;
    child.id = next.next_id++;
    child.birth_step = next.step;
    child.fitness = -std::numeric_limits<float>::infinity();
    amoeba_mutate_genome(
        child, config.op_mutate_prob, config.lr_mutate_prob, config.lr_min, config.lr_max, next.rng_state);
    auto [p, fl] = amoeba_estimate_cost(child, 3, config.input_hw, 4);
    child.param_count = p;
    child.flops_k = fl;
  }
  return {std::move(child), std::move(next)};
}

AmoebaState amoeba_tell_one(
    const AmoebaState& state,
    const AmoebaCellGenome& evaluated_child,
    const AmoebaConfig& config) {
  AmoebaState next = state;
  AmoebaCellGenome rec = evaluated_child;
  if (!std::isfinite(rec.fitness)) rec.fitness = -1e9f;
  rec.birth_step = next.step;
  next.step += 1;

  next.history.push_back(rec);
  next.queue.push_back(rec);
  // Hallmark of AmoebaNet Regularized Evolution: ALWAYS evict the OLDEST individual (index 0)!
  while (static_cast<int>(next.queue.size()) > config.popsize) {
    next.queue.erase(next.queue.begin());
  }

  if (!next.has_best || rec.fitness > next.best_fitness) {
    next.best_fitness = rec.fitness;
    next.best_genome = rec;
    next.has_best = true;
  }
  return next;
}

std::pair<std::vector<AmoebaCellGenome>, AmoebaState> amoeba_ask_batch(
    const AmoebaState& state,
    int batch_size,
    const AmoebaConfig& config) {
  AmoebaState cur = state;
  std::vector<AmoebaCellGenome> batch;
  batch.reserve(batch_size);
  for (int i = 0; i < batch_size; ++i) {
    auto [child, st] = amoeba_propose(cur, config);
    cur = std::move(st);
    batch.push_back(std::move(child));
  }
  return {std::move(batch), std::move(cur)};
}

AmoebaState amoeba_tell_batch(
    const AmoebaState& state,
    const std::vector<AmoebaCellGenome>& evaluated_children,
    const AmoebaConfig& config) {
  AmoebaState cur = state;
  for (const auto& c : evaluated_children) {
    cur = amoeba_tell_one(cur, c, config);
  }
  return cur;
}

// ============================================================================
// 4. Multi-Objective NAS (NSGA-Net + Exact 2D Hypervolume)
// ============================================================================

float mo_hypervolume_2d(const mx::array& points, float ref_x, float ref_y) {
  mx::array pts = mx::astype(points, mx::float32);
  mx::eval(pts);
  if (pts.ndim() != 2 || pts.shape(1) != 2) {
    throw std::invalid_argument("mo_hypervolume_2d: expected shape (N, 2)");
  }
  const int N = pts.shape(0);
  const float* data = pts.data<float>();

  std::vector<std::pair<float, float>> valid;
  valid.reserve(N);
  for (int i = 0; i < N; ++i) {
    float x = data[2 * i];
    float y = data[2 * i + 1];
    if (std::isfinite(x) && std::isfinite(y) && x > ref_x && y > ref_y) {
      valid.emplace_back(x, y);
    }
  }
  if (valid.empty()) return 0.0f;

  // Sort by x descending (ties: y descending)
  std::sort(valid.begin(), valid.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second > b.second;
  });

  // Sweep staircase to integrate exact 2D dominated area above (ref_x, ref_y)
  double hv = 0.0;
  float max_y = ref_y;
  for (const auto& [x, y] : valid) {
    if (y > max_y) {
      hv += static_cast<double>(x - ref_x) * static_cast<double>(y - max_y);
      max_y = y;
    }
  }
  return static_cast<float>(hv);
}

MoNasState monas_init(const MoNasConfig& config, uint64_t seed) {
  MoNasState st;
  st.rng_state = seed ^ 0x13579BDF2468ACE0ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  return st;
}

std::pair<std::vector<AmoebaCellGenome>, MoNasState> monas_ask(
    const MoNasState& state,
    const MoNasConfig& config) {
  MoNasState next = state;
  std::vector<AmoebaCellGenome> offspring;

  AmoebaConfig acfg;
  acfg.num_blocks = config.num_blocks;
  acfg.base_channels = config.base_channels;

  if (next.population.empty()) {
    offspring.reserve(config.popsize);
    for (int i = 0; i < config.popsize; ++i) {
      if (!config.channel_choices.empty()) {
        acfg.base_channels = config.channel_choices[i % config.channel_choices.size()];
      }
      offspring.push_back(amoeba_random_genome(acfg, next.next_id++, next.generation, next.rng_state));
    }
    next.last_offspring = offspring;
    return {std::move(offspring), std::move(next)};
  }

  const int P = static_cast<int>(next.population.size());
  auto pareto_tournament = [&]() -> const AmoebaCellGenome& {
    int a = rand_int(next.rng_state, 0, P);
    int b = rand_int(next.rng_state, 0, P);
    int ra = (a < static_cast<int>(next.ranks.size())) ? next.ranks[a] : 9999;
    int rb = (b < static_cast<int>(next.ranks.size())) ? next.ranks[b] : 9999;
    if (ra < rb) return next.population[a];
    if (rb < ra) return next.population[b];
    float ca = (a < static_cast<int>(next.crowding.size())) ? next.crowding[a] : 0.0f;
    float cb = (b < static_cast<int>(next.crowding.size())) ? next.crowding[b] : 0.0f;
    return (ca >= cb) ? next.population[a] : next.population[b];
  };

  offspring.reserve(config.offspring_size);
  for (int i = 0; i < config.offspring_size; ++i) {
    const auto& p1 = pareto_tournament();
    AmoebaCellGenome child = p1;
    child.parent_id = p1.id;
    child.id = next.next_id++;
    child.birth_step = next.generation;
    child.fitness = -std::numeric_limits<float>::infinity();

    if (rand_uniform(next.rng_state) < config.crossover_rate) {
      const auto& p2 = pareto_tournament();
      // Uniform block crossover on Normal & Reduction cells
      for (size_t b = 0; b < std::min(child.normal_blocks.size(), p2.normal_blocks.size()); ++b) {
        if (rand_uniform(next.rng_state) < 0.5f) child.normal_blocks[b] = p2.normal_blocks[b];
      }
      for (size_t b = 0; b < std::min(child.reduce_blocks.size(), p2.reduce_blocks.size()); ++b) {
        if (rand_uniform(next.rng_state) < 0.5f) child.reduce_blocks[b] = p2.reduce_blocks[b];
      }
      if (rand_uniform(next.rng_state) < 0.5f) child.base_channels = p2.base_channels;
    }

    amoeba_mutate_genome(child, config.op_mutate_prob, 0.25f, 1e-3f, 1.5e-2f, next.rng_state);
    if (!config.channel_choices.empty() && rand_uniform(next.rng_state) < config.channel_mutate_prob) {
      child.base_channels = config.channel_choices[rand_int(
          next.rng_state, 0, static_cast<int>(config.channel_choices.size()))];
    }
    auto [p, fl] = amoeba_estimate_cost(child, 3, 16, 4);
    child.param_count = p;
    child.flops_k = fl;
    offspring.push_back(std::move(child));
  }

  next.last_offspring = offspring;
  return {std::move(offspring), std::move(next)};
}

MoNasState monas_tell(
    const MoNasState& state,
    const std::vector<AmoebaCellGenome>& evaluated_offspring,
    const MoNasConfig& config) {
  MoNasState next = state;
  std::vector<AmoebaCellGenome> combined = next.population;
  combined.insert(combined.end(), evaluated_offspring.begin(), evaluated_offspring.end());

  const int N = static_cast<int>(combined.size());
  if (N == 0) return next;

  // Build 2D objectives: [accuracy, -log10(max(1, param_count))] (both maximized!)
  std::vector<float> obj_flat(2 * N);
  for (int i = 0; i < N; ++i) {
    float acc = std::isfinite(combined[i].accuracy) ? combined[i].accuracy : 0.0f;
    int pc = std::max(1, combined[i].param_count);
    float neg_log_p = -std::log10(static_cast<float>(pc));
    obj_flat[2 * i] = acc;
    obj_flat[2 * i + 1] = neg_log_p;
  }
  mx::array obj_arr(obj_flat.data(), {N, 2}, mx::float32);
  auto [rank_arr, crowd_arr, score_arr] = nsga2_rank_and_crowding_nd(obj_arr);
  mx::eval(rank_arr, crowd_arr, score_arr);

  const int32_t* rptr = rank_arr.data<int32_t>();
  const float* cptr = crowd_arr.data<float>();

  std::vector<int> order(N);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    if (rptr[a] != rptr[b]) return rptr[a] < rptr[b];
    return cptr[a] > cptr[b];
  });

  const int keep = std::min(config.popsize, N);
  next.population.clear();
  next.ranks.clear();
  next.crowding.clear();
  next.pareto_front.clear();

  std::vector<float> pf_pts;
  for (int k = 0; k < keep; ++k) {
    int i = order[k];
    next.population.push_back(combined[i]);
    next.ranks.push_back(rptr[i]);
    next.crowding.push_back(cptr[i]);
    if (rptr[i] == 0) {
      next.pareto_front.push_back(combined[i]);
      pf_pts.push_back(obj_flat[2 * i]);
      pf_pts.push_back(obj_flat[2 * i + 1]);
    }
  }

  // Sort Pareto front by param_count ascending for clean plotting
  std::sort(next.pareto_front.begin(), next.pareto_front.end(), [](const auto& a, const auto& b) {
    return a.param_count < b.param_count;
  });

  if (!pf_pts.empty()) {
    mx::array pf_arr(pf_pts.data(), {static_cast<int>(pf_pts.size() / 2), 2}, mx::float32);
    next.hypervolume = mo_hypervolume_2d(pf_arr, config.ref_accuracy, config.ref_neg_log_params);
  } else {
    next.hypervolume = 0.0f;
  }
  next.generation += 1;
  return next;
}

// ============================================================================
// 5. Multitask Soft-Ordering NAS (Meyerson & Miikkulainen, 2018 ICLR)
// ============================================================================

namespace {

SoftOrderGenome mtnas_random_genome(const MultitaskNasConfig& cfg, int id, uint64_t& rng) {
  SoftOrderGenome g;
  g.id = id;
  g.parent_id = -1;
  g.num_tasks = cfg.num_tasks;
  g.num_modules = cfg.num_modules;
  g.depth = cfg.depth;
  g.hidden_dim = cfg.hidden_dim;
  g.learning_rate = log_uniform(rng, cfg.lr_min, cfg.lr_max);
  g.routing_temperature = clampf(0.5f + 1.2f * rand_uniform(rng), 0.35f, 2.0f);

  g.modules.resize(cfg.num_modules);
  for (int m = 0; m < cfg.num_modules; ++m) {
    g.modules[m].type = static_cast<SoftModuleType>(rand_int(rng, 0, 4));
    g.modules[m].activation = rand_int(rng, 0, 4);
    g.modules[m].dropout = 0.0f;
  }

  const int total = cfg.num_tasks * cfg.depth * cfg.num_modules;
  g.routing_logits.resize(total);
  for (int t = 0; t < cfg.num_tasks; ++t) {
    for (int d = 0; d < cfg.depth; ++d) {
      for (int m = 0; m < cfg.num_modules; ++m) {
        // Soft bias toward distinct module permutations per task + Gaussian diversity
        float base = ((m == (d + t) % cfg.num_modules) ? 0.8f : 0.0f);
        g.routing_logits[(t * cfg.depth + d) * cfg.num_modules + m] = base + 0.6f * rand_normal(rng);
      }
    }
  }
  return g;
}

void mtnas_mutate(SoftOrderGenome& g, const MultitaskNasConfig& cfg, uint64_t& rng) {
  // 1. Mutate shared module specs
  for (auto& mod : g.modules) {
    if (rand_uniform(rng) < cfg.module_mutate_rate) {
      if (rand_uniform(rng) < 0.5f) {
        mod.type = static_cast<SoftModuleType>(rand_int(rng, 0, 4));
      } else {
        mod.activation = rand_int(rng, 0, 4);
      }
    }
  }
  // 2. Mutate per-task soft-ordering routing logits
  if (rand_uniform(rng) < cfg.routing_mutate_rate) {
    // Either perturb a subset of logits or swap two depth slots for a task (soft-order permutation!)
    if (rand_uniform(rng) < 0.35f && g.depth >= 2) {
      int t = rand_int(rng, 0, g.num_tasks);
      int d1 = rand_int(rng, 0, g.depth);
      int d2 = rand_int(rng, 0, g.depth);
      if (d1 != d2) {
        for (int m = 0; m < g.num_modules; ++m) {
          std::swap(
              g.routing_logits[(t * g.depth + d1) * g.num_modules + m],
              g.routing_logits[(t * g.depth + d2) * g.num_modules + m]);
        }
      }
    } else {
      for (float& v : g.routing_logits) {
        if (rand_uniform(rng) < 0.30f) {
          v = clampf(v + cfg.routing_mutate_std * rand_normal(rng), -5.0f, 5.0f);
        }
      }
    }
  }
  // 3. Mutate learning rate & routing temperature
  if (rand_uniform(rng) < 0.35f) {
    g.learning_rate = clampf(g.learning_rate * std::exp(0.25f * rand_normal(rng)), cfg.lr_min, cfg.lr_max);
  }
  if (rand_uniform(rng) < 0.30f) {
    g.routing_temperature = clampf(g.routing_temperature * std::exp(0.20f * rand_normal(rng)), 0.30f, 2.5f);
  }
}

} // namespace

MultitaskNasState mtnas_init(const MultitaskNasConfig& config, uint64_t seed) {
  MultitaskNasState st;
  st.rng_state = seed ^ 0xCAFEBABE12345678ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.population.reserve(config.popsize);
  for (int i = 0; i < config.popsize; ++i) {
    st.population.push_back(mtnas_random_genome(config, st.next_id++, st.rng_state));
  }
  return st;
}

std::vector<SoftOrderGenome> mtnas_ask(const MultitaskNasState& state) {
  return state.population;
}

MultitaskNasState mtnas_tell(
    const MultitaskNasState& state,
    const std::vector<SoftOrderGenome>& evaluated_pop,
    const MultitaskNasConfig& config) {
  if (evaluated_pop.size() != state.population.size()) {
    throw std::invalid_argument("mtnas_tell: evaluated_pop size must match population size");
  }
  MultitaskNasState next = state;
  next.population = evaluated_pop;
  const int P = static_cast<int>(next.population.size());

  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(next.population[i].fitness) ? next.population[i].fitness : -1e9f;
    next.population[i].fitness = f;
    if (!next.has_best || f > next.best_fitness) {
      next.best_fitness = f;
      next.best_genome = next.population[i];
      next.has_best = true;
    }
  }

  std::vector<int> idx(P);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    return next.population[a].fitness > next.population[b].fitness;
  });

  std::vector<SoftOrderGenome> children;
  children.reserve(P);
  int n_elite = std::min(config.elitism, P);
  for (int e = 0; e < n_elite; ++e) {
    children.push_back(next.population[idx[e]]);
  }

  auto tournament = [&]() -> const SoftOrderGenome& {
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.tournament_size; ++k) {
      int cand = rand_int(next.rng_state, 0, P);
      if (next.population[cand].fitness > next.population[best_i].fitness) {
        best_i = cand;
      }
    }
    return next.population[best_i];
  };

  while (static_cast<int>(children.size()) < P) {
    const auto& p1 = tournament();
    SoftOrderGenome child = p1;
    child.parent_id = p1.id;
    child.id = next.next_id++;
    child.fitness = -std::numeric_limits<float>::infinity();

    if (rand_uniform(next.rng_state) < config.crossover_rate) {
      const auto& p2 = tournament();
      // Task-level crossover: inherit each task's soft-ordering slice from either parent
      for (int t = 0; t < child.num_tasks; ++t) {
        if (rand_uniform(next.rng_state) < 0.5f) {
          int stride = child.depth * child.num_modules;
          for (int k = 0; k < stride; ++k) {
            child.routing_logits[t * stride + k] = p2.routing_logits[t * stride + k];
          }
        }
      }
      for (int m = 0; m < child.num_modules; ++m) {
        if (rand_uniform(next.rng_state) < 0.5f) {
          child.modules[m] = p2.modules[m];
        }
      }
    }
    mtnas_mutate(child, config, next.rng_state);
    children.push_back(std::move(child));
  }

  next.population = std::move(children);
  next.generation += 1;
  return next;
}

} // namespace mane
