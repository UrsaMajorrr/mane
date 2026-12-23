#include "mane/codeepneat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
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
  float log_uniform(float lo, float hi) {
    float l0 = std::log(std::max(1e-9f, lo));
    float l1 = std::log(std::max(1e-9f, hi));
    return std::exp(l0 + uniform() * (l1 - l0));
  }
};

void validate_cdn_config(const CdnConfig& cfg) {
  if (cfg.module_popsize < 2 || cfg.blueprint_popsize < 2 || cfg.assemblies_per_gen < 1) {
    throw std::invalid_argument("CdnConfig: require module_popsize >= 2, blueprint_popsize >= 2, assemblies_per_gen >= 1");
  }
  if (cfg.width_choices.empty() || cfg.kernel_choices.empty()) {
    throw std::invalid_argument("CdnConfig: width_choices and kernel_choices must be non-empty");
  }
}

CdnLayerType random_layer_type(const CdnConfig& cfg, FastRng& rng) {
  if (!cfg.spatial_mode) {
    return (rng.uniform() < 0.35f) ? CdnLayerType::Residual : CdnLayerType::Linear;
  }
  int r = rng.randint(3);
  if (r == 0) return CdnLayerType::Conv2d;
  if (r == 1) return CdnLayerType::DepthwiseSep;
  return CdnLayerType::Residual;
}

CdnActivation random_activation(FastRng& rng) {
  return static_cast<CdnActivation>(rng.randint(4));
}

// Generic DAG reachability check to guarantee cycle-free structural mutations
bool has_path(int src, int dst, const std::vector<CdnEdge>& edges) {
  if (src == dst) return true;
  std::set<int> visited;
  std::queue<int> q;
  q.push(src);
  visited.insert(src);
  while (!q.empty()) {
    int u = q.front();
    q.pop();
    for (const auto& e : edges) {
      if (!e.enabled || e.in_node != u) continue;
      if (e.out_node == dst) return true;
      if (visited.insert(e.out_node).second) q.push(e.out_node);
    }
  }
  return false;
}

bool edge_exists(int u, int v, const std::vector<CdnEdge>& edges) {
  for (const auto& e : edges) {
    if (e.in_node == u && e.out_node == v) return true;
  }
  return false;
}

template <typename NodeT>
std::vector<int> topo_sort_nodes(const std::vector<NodeT>& nodes, const std::vector<CdnEdge>& edges) {
  std::unordered_map<int, int> indeg;
  std::unordered_map<int, std::vector<int>> adj;
  for (const auto& n : nodes) indeg[n.id] = 0;
  for (const auto& e : edges) {
    if (!e.enabled) continue;
    if (indeg.count(e.in_node) && indeg.count(e.out_node)) {
      adj[e.in_node].push_back(e.out_node);
      indeg[e.out_node] += 1;
    }
  }
  std::queue<int> q;
  for (const auto& n : nodes) {
    if (indeg[n.id] == 0) q.push(n.id);
  }
  std::vector<int> order;
  order.reserve(nodes.size());
  while (!q.empty()) {
    int u = q.front();
    q.pop();
    order.push_back(u);
    for (int v : adj[u]) {
      if (--indeg[v] == 0) q.push(v);
    }
  }
  return order;
}

CdnLayerNode make_random_hidden_layer(int id, const CdnConfig& cfg, FastRng& rng) {
  CdnLayerNode n;
  n.id = id;
  n.is_input = false;
  n.is_output = false;
  n.layer_type = random_layer_type(cfg, rng);
  n.width = cfg.width_choices[static_cast<size_t>(rng.randint(static_cast<int>(cfg.width_choices.size())))];
  n.kernel_size = cfg.kernel_choices[static_cast<size_t>(rng.randint(static_cast<int>(cfg.kernel_choices.size())))];
  n.activation = random_activation(rng);
  n.use_norm = (rng.uniform() < 0.75f);
  n.dropout = (rng.uniform() < 0.4f) ? (rng.uniform() * cfg.max_dropout) : 0.0f;
  return n;
}

CdnModuleGenome make_initial_module(int id, const CdnConfig& cfg, FastRng& rng) {
  // Minimal module DAG: Input(0) -> Hidden(2) -> Output(1)
  CdnModuleGenome g;
  g.id = id;
  CdnLayerNode in_n;
  in_n.id = 0;
  in_n.is_input = true;
  CdnLayerNode out_n;
  out_n.id = 1;
  out_n.is_output = true;
  CdnLayerNode hid = make_random_hidden_layer(2, cfg, rng);
  g.nodes = {in_n, hid, out_n};
  g.edges = {
      CdnEdge{0, 2, 1, true},
      CdnEdge{2, 1, 2, true}};
  return g;
}

CdnBlueprintGenome make_initial_blueprint(
    int id,
    const std::vector<int>& live_mod_species,
    const CdnConfig& cfg,
    FastRng& rng) {
  // Minimal blueprint DAG: Input(0) -> ModPtr(2) -> Output(1)
  CdnBlueprintGenome g;
  g.id = id;
  CdnBlueprintNode in_n{0, true, false, -1};
  CdnBlueprintNode out_n{1, false, true, -1};
  int sp = live_mod_species[static_cast<size_t>(rng.randint(static_cast<int>(live_mod_species.size())))];
  CdnBlueprintNode m1{2, false, false, sp};
  g.nodes = {in_n, m1, out_n};
  g.edges = {
      CdnEdge{0, 2, 1, true},
      CdnEdge{2, 1, 2, true}};
  g.learning_rate = rng.log_uniform(cfg.lr_min, cfg.lr_max);
  g.weight_decay = rng.log_uniform(cfg.wd_min, cfg.wd_max);
  return g;
}

// Compatibility distance for Module Genomes (topology + layer hyperparameter distance)
float module_distance(const CdnModuleGenome& a, const CdnModuleGenome& b) {
  std::set<int> ia, ib;
  for (const auto& e : a.edges) ia.insert(e.innovation);
  for (const auto& e : b.edges) ib.insert(e.innovation);
  int disjoint = 0;
  for (int x : ia) if (!ib.count(x)) ++disjoint;
  for (int x : ib) if (!ia.count(x)) ++disjoint;
  float denom = static_cast<float>(std::max<size_t>(1, std::max(ia.size(), ib.size())));
  float topo_d = static_cast<float>(disjoint) / denom;

  // Compare average hidden width & layer type
  auto mean_stats = [](const CdnModuleGenome& g) -> std::pair<float, float> {
    float sw = 0.0f, st = 0.0f;
    int cnt = 0;
    for (const auto& n : g.nodes) {
      if (!n.is_input && !n.is_output) {
        sw += static_cast<float>(n.width);
        st += static_cast<float>(static_cast<int>(n.layer_type));
        ++cnt;
      }
    }
    return cnt > 0 ? std::pair<float, float>{sw / cnt, st / cnt} : std::pair<float, float>{0.0f, 0.0f};
  };
  auto [wa, ta] = mean_stats(a);
  auto [wb, tb] = mean_stats(b);
  float hp_d = std::abs(wa - wb) / 32.0f + 0.6f * std::abs(ta - tb) +
               0.4f * std::abs(static_cast<float>(a.nodes.size()) - static_cast<float>(b.nodes.size()));
  return 1.5f * topo_d + hp_d;
}

// Compatibility distance for Blueprint Genomes (topology + referenced module species + lr)
float blueprint_distance(const CdnBlueprintGenome& a, const CdnBlueprintGenome& b) {
  std::set<int> ia, ib;
  for (const auto& e : a.edges) ia.insert(e.innovation);
  for (const auto& e : b.edges) ib.insert(e.innovation);
  int disjoint = 0;
  for (int x : ia) if (!ib.count(x)) ++disjoint;
  for (int x : ib) if (!ia.count(x)) ++disjoint;
  float denom = static_cast<float>(std::max<size_t>(1, std::max(ia.size(), ib.size())));

  std::set<int> sa, sb;
  for (const auto& n : a.nodes) if (!n.is_input && !n.is_output) sa.insert(n.module_species_id);
  for (const auto& n : b.nodes) if (!n.is_input && !n.is_output) sb.insert(n.module_species_id);
  int sp_diff = 0;
  for (int x : sa) if (!sb.count(x)) ++sp_diff;
  for (int x : sb) if (!sa.count(x)) ++sp_diff;

  float lr_d = std::abs(std::log(a.learning_rate) - std::log(b.learning_rate)) * 0.25f;
  return 1.5f * (static_cast<float>(disjoint) / denom) + 0.6f * static_cast<float>(sp_diff) + lr_d;
}

template <typename GenomeT, typename DistFn>
int speciate_population(
    std::vector<GenomeT>& pop,
    float& compat_thresh,
    int target_species,
    DistFn dist_fn) {
  std::vector<int> reps;  // indices into pop of species representatives
  for (int i = 0; i < static_cast<int>(pop.size()); ++i) {
    int assigned = -1;
    for (int s = 0; s < static_cast<int>(reps.size()); ++s) {
      if (dist_fn(pop[static_cast<size_t>(i)], pop[static_cast<size_t>(reps[static_cast<size_t>(s)])]) <
          compat_thresh) {
        assigned = s;
        break;
      }
    }
    if (assigned < 0) {
      assigned = static_cast<int>(reps.size());
      reps.push_back(i);
    }
    pop[static_cast<size_t>(i)].species_id = assigned;
  }
  int n_sp = static_cast<int>(reps.size());
  if (n_sp < target_species) {
    compat_thresh = std::max(0.25f, compat_thresh * 0.85f);
  } else if (n_sp > target_species) {
    compat_thresh = std::min(10.0f, compat_thresh * 1.15f);
  }
  return n_sp;
}

int max_node_id(const CdnModuleGenome& g) {
  int mx_id = 1;
  for (const auto& n : g.nodes) mx_id = std::max(mx_id, n.id);
  return mx_id;
}

int max_node_id(const CdnBlueprintGenome& g) {
  int mx_id = 1;
  for (const auto& n : g.nodes) mx_id = std::max(mx_id, n.id);
  return mx_id;
}

void mutate_module(CdnModuleGenome& g, const CdnConfig& cfg, int& next_innov, FastRng& rng) {
  int n_hidden = static_cast<int>(g.nodes.size()) - 2;
  // 1. Add-node mutation (split an existing enabled edge)
  if (n_hidden < cfg.mod_max_hidden_layers && rng.uniform() < cfg.mod_add_node_rate) {
    std::vector<int> enabled_idx;
    for (int i = 0; i < static_cast<int>(g.edges.size()); ++i) {
      if (g.edges[static_cast<size_t>(i)].enabled) enabled_idx.push_back(i);
    }
    if (!enabled_idx.empty()) {
      int pick = enabled_idx[static_cast<size_t>(rng.randint(static_cast<int>(enabled_idx.size())))];
      int u = g.edges[static_cast<size_t>(pick)].in_node;
      int v = g.edges[static_cast<size_t>(pick)].out_node;
      g.edges[static_cast<size_t>(pick)].enabled = false;
      int new_id = max_node_id(g) + 1;
      g.nodes.push_back(make_random_hidden_layer(new_id, cfg, rng));
      g.edges.push_back(CdnEdge{u, new_id, next_innov++, true});
      g.edges.push_back(CdnEdge{new_id, v, next_innov++, true});
    }
  }

  // 2. Add-edge skip connection (preserving DAG acyclicity)
  if (rng.uniform() < cfg.mod_add_edge_rate && g.nodes.size() >= 3) {
    for (int tries = 0; tries < 8; ++tries) {
      const auto& a = g.nodes[static_cast<size_t>(rng.randint(static_cast<int>(g.nodes.size())))];
      const auto& b = g.nodes[static_cast<size_t>(rng.randint(static_cast<int>(g.nodes.size())))];
      if (a.id == b.id || a.is_output || b.is_input) continue;
      if (edge_exists(a.id, b.id, g.edges)) continue;
      if (has_path(b.id, a.id, g.edges)) continue;
      g.edges.push_back(CdnEdge{a.id, b.id, next_innov++, true});
      break;
    }
  }

  // 3. Layer hyperparameter mutations
  if (rng.uniform() < cfg.mod_mutate_param_rate) {
    for (auto& n : g.nodes) {
      if (n.is_input || n.is_output) continue;
      if (rng.uniform() < 0.35f) {
        n.width = cfg.width_choices[static_cast<size_t>(rng.randint(static_cast<int>(cfg.width_choices.size())))];
      }
      if (rng.uniform() < 0.25f) {
        n.layer_type = random_layer_type(cfg, rng);
      }
      if (cfg.spatial_mode && rng.uniform() < 0.25f) {
        n.kernel_size =
            cfg.kernel_choices[static_cast<size_t>(rng.randint(static_cast<int>(cfg.kernel_choices.size())))];
      }
      if (rng.uniform() < 0.25f) {
        n.activation = random_activation(rng);
      }
      if (rng.uniform() < 0.20f) {
        n.use_norm = !n.use_norm;
      }
      if (rng.uniform() < 0.25f) {
        n.dropout = (rng.uniform() < 0.5f) ? 0.0f : (rng.uniform() * cfg.max_dropout);
      }
    }
  }
}

void mutate_blueprint(
    CdnBlueprintGenome& g,
    const std::vector<int>& live_mod_species,
    const CdnConfig& cfg,
    int& next_innov,
    FastRng& rng) {
  int n_mod = static_cast<int>(g.nodes.size()) - 2;
  // 1. Add module-pointer node (split an enabled edge)
  if (n_mod < cfg.bp_max_modules && rng.uniform() < cfg.bp_add_node_rate) {
    std::vector<int> enabled_idx;
    for (int i = 0; i < static_cast<int>(g.edges.size()); ++i) {
      if (g.edges[static_cast<size_t>(i)].enabled) enabled_idx.push_back(i);
    }
    if (!enabled_idx.empty()) {
      int pick = enabled_idx[static_cast<size_t>(rng.randint(static_cast<int>(enabled_idx.size())))];
      int u = g.edges[static_cast<size_t>(pick)].in_node;
      int v = g.edges[static_cast<size_t>(pick)].out_node;
      g.edges[static_cast<size_t>(pick)].enabled = false;
      int new_id = max_node_id(g) + 1;
      int sp = live_mod_species[static_cast<size_t>(rng.randint(static_cast<int>(live_mod_species.size())))];
      g.nodes.push_back(CdnBlueprintNode{new_id, false, false, sp});
      g.edges.push_back(CdnEdge{u, new_id, next_innov++, true});
      g.edges.push_back(CdnEdge{new_id, v, next_innov++, true});
    }
  }

  // 2. Add macro skip connection (preserving DAG acyclicity)
  if (rng.uniform() < cfg.bp_add_edge_rate && g.nodes.size() >= 3) {
    for (int tries = 0; tries < 8; ++tries) {
      const auto& a = g.nodes[static_cast<size_t>(rng.randint(static_cast<int>(g.nodes.size())))];
      const auto& b = g.nodes[static_cast<size_t>(rng.randint(static_cast<int>(g.nodes.size())))];
      if (a.id == b.id || a.is_output || b.is_input) continue;
      if (edge_exists(a.id, b.id, g.edges)) continue;
      if (has_path(b.id, a.id, g.edges)) continue;
      g.edges.push_back(CdnEdge{a.id, b.id, next_innov++, true});
      break;
    }
  }

  // 3. Re-point module species IDs
  for (auto& n : g.nodes) {
    if (n.is_input || n.is_output) continue;
    bool valid_sp = std::find(live_mod_species.begin(), live_mod_species.end(), n.module_species_id) !=
                    live_mod_species.end();
    if (!valid_sp || rng.uniform() < cfg.bp_mutate_ptr_rate) {
      n.module_species_id =
          live_mod_species[static_cast<size_t>(rng.randint(static_cast<int>(live_mod_species.size())))];
    }
  }

  // 4. Global optimizer hyperparameter mutations (log-scale jitter)
  if (rng.uniform() < cfg.bp_mutate_lr_rate) {
    float mult = std::exp((rng.uniform() * 2.0f - 1.0f) * 0.45f);
    g.learning_rate = std::max(cfg.lr_min, std::min(cfg.lr_max, g.learning_rate * mult));
    float wmult = std::exp((rng.uniform() * 2.0f - 1.0f) * 0.60f);
    g.weight_decay = std::max(cfg.wd_min, std::min(cfg.wd_max, g.weight_decay * wmult));
  }
}

CdnModuleGenome crossover_modules(const CdnModuleGenome& p1, const CdnModuleGenome& p2, int new_id, FastRng& rng) {
  // Fitter parent (p1) supplies topology; matching node IDs inherit layer hyperparams from p1 or p2
  CdnModuleGenome child = p1;
  child.id = new_id;
  child.fitness = 0.0f;
  child.eval_count = 0;
  std::unordered_map<int, CdnLayerNode> p2_map;
  for (const auto& n : p2.nodes) p2_map[n.id] = n;
  for (auto& n : child.nodes) {
    if (!n.is_input && !n.is_output && p2_map.count(n.id) && rng.uniform() < 0.5f) {
      n = p2_map[n.id];
    }
  }
  return child;
}

CdnBlueprintGenome crossover_blueprints(
    const CdnBlueprintGenome& p1,
    const CdnBlueprintGenome& p2,
    int new_id,
    FastRng& rng) {
  CdnBlueprintGenome child = p1;
  child.id = new_id;
  child.fitness = 0.0f;
  std::unordered_map<int, int> p2_ptr;
  for (const auto& n : p2.nodes) p2_ptr[n.id] = n.module_species_id;
  for (auto& n : child.nodes) {
    if (!n.is_input && !n.is_output && p2_ptr.count(n.id) && rng.uniform() < 0.5f) {
      n.module_species_id = p2_ptr[n.id];
    }
  }
  if (rng.uniform() < 0.5f) child.learning_rate = p2.learning_rate;
  if (rng.uniform() < 0.5f) child.weight_decay = p2.weight_decay;
  return child;
}

// Expand a Blueprint DAG + chosen Module Genomes into a single topologically sorted macro-layer DAG
CdnAssembledNetwork assemble_one(
    int bp_idx,
    const CdnBlueprintGenome& bp,
    const std::vector<CdnModuleGenome>& modules,
    const std::map<int, std::vector<int>>& sp_to_mods,
    std::map<int, int>& sp_rr_cursor,
    FastRng& rng) {
  CdnAssembledNetwork net;
  net.blueprint_idx = bp_idx;
  net.blueprint_id = bp.id;
  net.blueprint_species = bp.species_id;
  net.learning_rate = bp.learning_rate;
  net.weight_decay = bp.weight_decay;

  // Build macro nodes & edges first with integer node IDs, then topologically sort into dense 0..L-1 indices
  std::vector<CdnAssembledLayer> raw_nodes;
  std::vector<CdnEdge> raw_edges;
  int next_gid = 0;

  int macro_in_id = next_gid++;
  CdnAssembledLayer in_l;
  in_l.id = macro_in_id;
  in_l.is_input = true;
  raw_nodes.push_back(in_l);

  int macro_out_id = next_gid++;
  CdnAssembledLayer out_l;
  out_l.id = macro_out_id;
  out_l.is_output = true;
  raw_nodes.push_back(out_l);

  // Map each blueprint node id -> (entry_macro_ids, exit_macro_ids)
  std::unordered_map<int, std::vector<int>> bp_entry_ids;
  std::unordered_map<int, std::vector<int>> bp_exit_ids;

  std::vector<int> live_species;
  for (const auto& kv : sp_to_mods) live_species.push_back(kv.first);

  auto bp_order = topo_sort_nodes(bp.nodes, bp.edges);
  std::unordered_map<int, CdnBlueprintNode> bp_node_map;
  for (const auto& bn : bp.nodes) bp_node_map[bn.id] = bn;

  for (int bn_id : bp_order) {
    const auto& bn = bp_node_map[bn_id];
    if (bn.is_input) {
      bp_entry_ids[bn_id] = {macro_in_id};
      bp_exit_ids[bn_id] = {macro_in_id};
      continue;
    }
    if (bn.is_output) {
      bp_entry_ids[bn_id] = {macro_out_id};
      bp_exit_ids[bn_id] = {macro_out_id};
      continue;
    }

    // Resolve referenced Module Species -> concrete Module Genome (round-robin for fair credit!)
    int sp = bn.module_species_id;
    if (!sp_to_mods.count(sp) || sp_to_mods.at(sp).empty()) {
      sp = live_species[static_cast<size_t>(rng.randint(static_cast<int>(live_species.size())))];
    }
    const auto& candidates = sp_to_mods.at(sp);
    int& cursor = sp_rr_cursor[sp];
    int mod_idx = candidates[static_cast<size_t>(cursor % static_cast<int>(candidates.size()))];
    cursor += 1;
    const auto& mod = modules[static_cast<size_t>(mod_idx)];
    net.module_indices.push_back(mod_idx);
    net.num_modules += 1;

    // Expand internal hidden layers of `mod`
    std::unordered_map<int, int> local_to_macro;
    std::vector<int> entry_targets;
    std::vector<int> exit_sources;
    for (const auto& ln : mod.nodes) {
      if (ln.is_input || ln.is_output) continue;
      int gid = next_gid++;
      local_to_macro[ln.id] = gid;
      CdnAssembledLayer al;
      al.id = gid;
      al.layer_type = ln.layer_type;
      al.width = ln.width;
      al.kernel_size = ln.kernel_size;
      al.activation = ln.activation;
      al.use_norm = ln.use_norm;
      al.dropout = ln.dropout;
      al.source_blueprint_node = bn.id;
      al.source_module_id = mod.id;
      al.source_module_species = mod.species_id;
      raw_nodes.push_back(al);
    }

    int mod_in_local = -1, mod_out_local = -1;
    for (const auto& ln : mod.nodes) {
      if (ln.is_input) mod_in_local = ln.id;
      if (ln.is_output) mod_out_local = ln.id;
    }
    for (const auto& e : mod.edges) {
      if (!e.enabled) continue;
      if (e.in_node == mod_in_local && local_to_macro.count(e.out_node)) {
        entry_targets.push_back(local_to_macro[e.out_node]);
      } else if (e.out_node == mod_out_local && local_to_macro.count(e.in_node)) {
        exit_sources.push_back(local_to_macro[e.in_node]);
      } else if (local_to_macro.count(e.in_node) && local_to_macro.count(e.out_node)) {
        raw_edges.push_back(CdnEdge{local_to_macro[e.in_node], local_to_macro[e.out_node], 0, true});
      }
    }
    // Fallback if a module had no connected hidden layers
    if (entry_targets.empty() || exit_sources.empty()) {
      for (const auto& kv : local_to_macro) {
        if (entry_targets.empty()) entry_targets.push_back(kv.second);
        if (exit_sources.empty()) exit_sources.push_back(kv.second);
      }
    }
    bp_entry_ids[bn_id] = std::move(entry_targets);
    bp_exit_ids[bn_id] = std::move(exit_sources);
  }

  // Wire blueprint macro edges between module exits and entries
  for (const auto& e : bp.edges) {
    if (!e.enabled) continue;
    if (!bp_exit_ids.count(e.in_node) || !bp_entry_ids.count(e.out_node)) continue;
    for (int src_id : bp_exit_ids[e.in_node]) {
      for (int dst_id : bp_entry_ids[e.out_node]) {
        if (src_id != dst_id) {
          raw_edges.push_back(CdnEdge{src_id, dst_id, 0, true});
        }
      }
    }
  }

  // Topologically sort all macro layers so index 0 is Input and last index is Output
  auto sorted_ids = topo_sort_nodes(raw_nodes, raw_edges);
  // Ensure macro_in is first and macro_out is last
  std::vector<int> ordered_ids;
  ordered_ids.push_back(macro_in_id);
  for (int id : sorted_ids) {
    if (id != macro_in_id && id != macro_out_id) ordered_ids.push_back(id);
  }
  ordered_ids.push_back(macro_out_id);

  std::unordered_map<int, CdnAssembledLayer> raw_map;
  for (const auto& n : raw_nodes) raw_map[n.id] = n;
  std::unordered_map<int, int> id_to_dense;
  for (int i = 0; i < static_cast<int>(ordered_ids.size()); ++i) {
    id_to_dense[ordered_ids[static_cast<size_t>(i)]] = i;
    auto layer = raw_map[ordered_ids[static_cast<size_t>(i)]];
    layer.id = i;
    net.layers.push_back(layer);
  }

  std::set<std::pair<int, int>> dedup_edges;
  for (const auto& e : raw_edges) {
    if (!e.enabled) continue;
    if (id_to_dense.count(e.in_node) && id_to_dense.count(e.out_node)) {
      int u = id_to_dense[e.in_node];
      int v = id_to_dense[e.out_node];
      if (u < v) dedup_edges.insert({u, v});
    }
  }
  for (const auto& p : dedup_edges) net.edges.push_back(p);

  // Compute longest path depth (number of hidden compute layers along longest path)
  int L = static_cast<int>(net.layers.size());
  std::vector<int> dist(static_cast<size_t>(L), 0);
  for (const auto& [u, v] : net.edges) {
    dist[static_cast<size_t>(v)] = std::max(dist[static_cast<size_t>(v)], dist[static_cast<size_t>(u)] + 1);
  }
  net.depth = std::max(0, dist.back() - 1);
  return net;
}

} // namespace

CdnState codeepneat_init(const CdnConfig& config, uint64_t seed) {
  validate_cdn_config(config);
  FastRng rng(seed ? seed : 0x9e3779b97f4a7c15ULL);
  CdnState st;
  st.next_mod_innov = 3;
  st.next_bp_innov = 3;

  st.modules.reserve(static_cast<size_t>(config.module_popsize));
  for (int i = 0; i < config.module_popsize; ++i) {
    st.modules.push_back(make_initial_module(st.next_mod_id++, config, rng));
  }
  st.num_module_species = speciate_population(
      st.modules, st.mod_compat_thresh, config.target_module_species, module_distance);

  std::vector<int> live_mod_sp;
  for (const auto& m : st.modules) {
    if (std::find(live_mod_sp.begin(), live_mod_sp.end(), m.species_id) == live_mod_sp.end()) {
      live_mod_sp.push_back(m.species_id);
    }
  }

  st.blueprints.reserve(static_cast<size_t>(config.blueprint_popsize));
  for (int i = 0; i < config.blueprint_popsize; ++i) {
    st.blueprints.push_back(make_initial_blueprint(st.next_bp_id++, live_mod_sp, config, rng));
  }
  st.num_blueprint_species = speciate_population(
      st.blueprints, st.bp_compat_thresh, config.target_blueprint_species, blueprint_distance);
  st.rng_state = rng.s;
  return st;
}

std::pair<std::vector<CdnAssembledNetwork>, CdnState> codeepneat_ask(
    const CdnState& state,
    const CdnConfig& config) {
  validate_cdn_config(config);
  CdnState next = state;
  FastRng rng(next.rng_state);

  std::map<int, std::vector<int>> sp_to_mods;
  for (int i = 0; i < static_cast<int>(next.modules.size()); ++i) {
    sp_to_mods[next.modules[static_cast<size_t>(i)].species_id].push_back(i);
  }
  // Shuffle each species' module list so round-robin covers all modules fairly
  for (auto& kv : sp_to_mods) {
    auto& v = kv.second;
    for (int i = static_cast<int>(v.size()) - 1; i > 0; --i) {
      std::swap(v[static_cast<size_t>(i)], v[static_cast<size_t>(rng.randint(i + 1))]);
    }
  }
  std::map<int, int> sp_cursor;

  int n_bp = static_cast<int>(next.blueprints.size());
  int n_asm = config.assemblies_per_gen;
  std::vector<CdnAssembledNetwork> assemblies;
  assemblies.reserve(static_cast<size_t>(n_asm));

  for (int a = 0; a < n_asm; ++a) {
    int bp_idx = a % n_bp;
    assemblies.push_back(
        assemble_one(bp_idx, next.blueprints[static_cast<size_t>(bp_idx)], next.modules, sp_to_mods, sp_cursor, rng));
  }

  next.last_assemblies = assemblies;
  next.rng_state = rng.s;
  return {std::move(assemblies), std::move(next)};
}

void codeepneat_tell_inplace(
    CdnState& state,
    const std::vector<float>& fitnesses,
    const CdnConfig& config) {
  validate_cdn_config(config);
  if (fitnesses.size() != state.last_assemblies.size() || fitnesses.empty()) {
    throw std::invalid_argument("codeepneat_tell: fitnesses size must match last assembled batch");
  }

  // 1. Cooperative fitness attribution (Miikkulainen et al. 2019 §3.2):
  //    Average fitness across all assemblies a Blueprint or Module participated in!
  std::vector<double> bp_sum(state.blueprints.size(), 0.0);
  std::vector<int> bp_cnt(state.blueprints.size(), 0);
  std::vector<double> mod_sum(state.modules.size(), 0.0);
  std::vector<int> mod_cnt(state.modules.size(), 0);

  for (size_t a = 0; a < state.last_assemblies.size(); ++a) {
    float f = std::isfinite(fitnesses[a]) ? fitnesses[a] : -1e9f;
    const auto& net = state.last_assemblies[a];
    if (f > state.best_fitness) {
      state.best_fitness = f;
      state.best_network = net;
      state.has_best = true;
    }
    bp_sum[static_cast<size_t>(net.blueprint_idx)] += static_cast<double>(f);
    bp_cnt[static_cast<size_t>(net.blueprint_idx)] += 1;
    for (int m_idx : net.module_indices) {
      mod_sum[static_cast<size_t>(m_idx)] += static_cast<double>(f);
      mod_cnt[static_cast<size_t>(m_idx)] += 1;
    }
  }

  float fallback_f = std::isfinite(state.best_fitness) ? (state.best_fitness - 10.0f) : -1e6f;
  for (size_t i = 0; i < state.blueprints.size(); ++i) {
    state.blueprints[i].fitness =
        (bp_cnt[i] > 0) ? static_cast<float>(bp_sum[i] / static_cast<double>(bp_cnt[i])) : fallback_f;
  }
  for (size_t i = 0; i < state.modules.size(); ++i) {
    state.modules[i].eval_count = mod_cnt[i];
    state.modules[i].fitness =
        (mod_cnt[i] > 0) ? static_cast<float>(mod_sum[i] / static_cast<double>(mod_cnt[i])) : fallback_f;
  }

  FastRng rng(state.rng_state);

  // Generic speciated NEAT reproduction helper
  auto evolve_pop = [&](auto& pop, int popsize, auto make_child_fn) {
    using G = typename std::decay_t<decltype(pop)>::value_type;
    std::map<int, std::vector<int>> sp_members;
    for (int i = 0; i < static_cast<int>(pop.size()); ++i) {
      sp_members[pop[static_cast<size_t>(i)].species_id].push_back(i);
    }

    // Shift fitnesses to strictly positive for proportional species offspring allocation
    float min_f = std::numeric_limits<float>::infinity();
    for (const auto& g : pop) min_f = std::min(min_f, g.fitness);
    std::vector<int> sp_ids;
    std::vector<double> sp_mean_adj;
    double total_adj = 0.0;
    for (auto& kv : sp_members) {
      auto& members = kv.second;
      std::sort(members.begin(), members.end(), [&](int a, int b) {
        return pop[static_cast<size_t>(a)].fitness > pop[static_cast<size_t>(b)].fitness;
      });
      double s = 0.0;
      for (int idx : members) s += static_cast<double>(pop[static_cast<size_t>(idx)].fitness - min_f) + 1e-3;
      double m = s / static_cast<double>(members.size());
      sp_ids.push_back(kv.first);
      sp_mean_adj.push_back(m);
      total_adj += m;
    }

    std::vector<G> next_pop;
    next_pop.reserve(static_cast<size_t>(popsize));

    // Allocate offspring per species
    std::vector<int> quotas(sp_ids.size(), 1);
    int assigned = static_cast<int>(sp_ids.size());
    int rem = std::max(0, popsize - assigned);
    for (size_t s = 0; s < sp_ids.size(); ++s) {
      int extra = static_cast<int>(std::floor(rem * (sp_mean_adj[s] / std::max(1e-9, total_adj))));
      quotas[s] += extra;
      assigned += extra;
    }
    while (assigned < popsize && !quotas.empty()) {
      int best_s = static_cast<int>(
          std::max_element(sp_mean_adj.begin(), sp_mean_adj.end()) - sp_mean_adj.begin());
      quotas[static_cast<size_t>(best_s)] += 1;
      ++assigned;
    }

    for (size_t s = 0; s < sp_ids.size() && static_cast<int>(next_pop.size()) < popsize; ++s) {
      const auto& members = sp_members[sp_ids[s]];
      int q = std::min(quotas[s], popsize - static_cast<int>(next_pop.size()));
      int n_elite = std::min(config.elitism, std::min(q, static_cast<int>(members.size())));
      for (int e = 0; e < n_elite; ++e) {
        next_pop.push_back(pop[static_cast<size_t>(members[static_cast<size_t>(e)])]);
      }
      int n_surv = std::max(1, static_cast<int>(std::ceil(config.survival_rate * members.size())));
      for (int c = n_elite; c < q; ++c) {
        int i1 = members[static_cast<size_t>(rng.randint(n_surv))];
        int i2 = members[static_cast<size_t>(rng.randint(n_surv))];
        if (pop[static_cast<size_t>(i2)].fitness > pop[static_cast<size_t>(i1)].fitness) {
          std::swap(i1, i2);
        }
        next_pop.push_back(make_child_fn(pop[static_cast<size_t>(i1)], pop[static_cast<size_t>(i2)]));
      }
    }
    pop = std::move(next_pop);
  };

  // 2. Evolve & re-speciate Module Population first
  evolve_pop(state.modules, config.module_popsize, [&](const CdnModuleGenome& p1, const CdnModuleGenome& p2) {
    CdnModuleGenome child = (rng.uniform() < config.crossover_rate)
                                ? crossover_modules(p1, p2, state.next_mod_id++, rng)
                                : p1;
    child.id = state.next_mod_id++;
    mutate_module(child, config, state.next_mod_innov, rng);
    return child;
  });
  state.num_module_species = speciate_population(
      state.modules, state.mod_compat_thresh, config.target_module_species, module_distance);

  std::vector<int> live_mod_sp;
  for (const auto& m : state.modules) {
    if (std::find(live_mod_sp.begin(), live_mod_sp.end(), m.species_id) == live_mod_sp.end()) {
      live_mod_sp.push_back(m.species_id);
    }
  }

  // 3. Evolve & re-speciate Blueprint Population (remapping any extinct module species pointers!)
  evolve_pop(
      state.blueprints,
      config.blueprint_popsize,
      [&](const CdnBlueprintGenome& p1, const CdnBlueprintGenome& p2) {
        CdnBlueprintGenome child = (rng.uniform() < config.crossover_rate)
                                       ? crossover_blueprints(p1, p2, state.next_bp_id++, rng)
                                       : p1;
        child.id = state.next_bp_id++;
        mutate_blueprint(child, live_mod_sp, config, state.next_bp_innov, rng);
        return child;
      });
  // Repair any elite blueprint pointers pointing to an extinct module species
  for (auto& bp : state.blueprints) {
    for (auto& n : bp.nodes) {
      if (!n.is_input && !n.is_output &&
          std::find(live_mod_sp.begin(), live_mod_sp.end(), n.module_species_id) == live_mod_sp.end()) {
        n.module_species_id = live_mod_sp[static_cast<size_t>(rng.randint(static_cast<int>(live_mod_sp.size())))];
      }
    }
  }
  state.num_blueprint_species = speciate_population(
      state.blueprints, state.bp_compat_thresh, config.target_blueprint_species, blueprint_distance);

  state.generation += 1;
  state.rng_state = rng.s;
}

} // namespace mane
