#include "mane/adaptive_ntm.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mane {

// ============================================================================
// 1. Adaptive ES-HyperNEAT (Risi & Stanley, 2010 / 2012)
// ============================================================================

namespace {

inline float apply_adaptive_cppn_act(float x, NeatActivation act) {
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

// Pure-CPU multi-output CSR evaluator for Adaptive ES-HyperNEAT CPPNs.
// Eliminates 2x per-genome tiny Metal kernel dispatches + GPU syncs!
struct FastMultiCppn {
  int num_inputs = 0;
  int num_outputs = 0;
  int n_total = 0;
  float node_bias[128];
  NeatActivation node_act[128];
  int edge_start[128];
  int edge_end[128];
  std::vector<int> edge_src;
  std::vector<float> edge_weight;

  void compile(const NeatGenome& g) {
    struct NodeRef {
      int32_t id;
      const NeatNodeGene* ptr;
    };
    int num_nodes = std::min(128, static_cast<int>(g.nodes.size()));
    NodeRef sorted[128];
    for (int i = 0; i < num_nodes; ++i) {
      sorted[i] = NodeRef{g.nodes[static_cast<size_t>(i)].id, &g.nodes[static_cast<size_t>(i)]};
    }
    std::sort(sorted, sorted + num_nodes, [](const NodeRef& a, const NodeRef& b) {
      return a.id < b.id;
    });
    auto find_slot = [&](int32_t id) -> int {
      int lo = 0, hi = num_nodes - 1;
      while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (sorted[mid].id == id) return mid;
        if (sorted[mid].id < id) lo = mid + 1;
        else hi = mid - 1;
      }
      return -1;
    };

    int in_slots[128], hid_slots[128], out_slots[128];
    int n_in = 0, n_hid = 0, n_out = 0;
    int hid_idx_of_slot[128];
    int indeg[128];
    uint8_t placed[128];
    int local_of_slot[128];
    for (int i = 0; i < num_nodes; ++i) {
      hid_idx_of_slot[i] = -1;
      local_of_slot[i] = -1;
      auto t = sorted[i].ptr->type;
      if (t == NeatNodeType::Input) {
        in_slots[n_in++] = i;
      } else if (t == NeatNodeType::Hidden) {
        hid_idx_of_slot[i] = n_hid;
        indeg[n_hid] = 0;
        placed[n_hid] = 0;
        hid_slots[n_hid++] = i;
      } else {
        out_slots[n_out++] = i;
      }
    }

    if (n_hid > 1) {
      for (const auto& c : g.connections) {
        if (!c.enabled) continue;
        int su = find_slot(c.in_node);
        int sv = find_slot(c.out_node);
        if (su >= 0 && sv >= 0 && hid_idx_of_slot[su] >= 0 && hid_idx_of_slot[sv] >= 0) {
          indeg[hid_idx_of_slot[sv]]++;
        }
      }
    }

    int topo[128];
    int topo_len = 0;
    while (topo_len < n_hid) {
      int pick = -1;
      for (int h = 0; h < n_hid; ++h) {
        if (!placed[h] && indeg[h] == 0) { pick = h; break; }
      }
      if (pick < 0) {
        for (int h = 0; h < n_hid; ++h) {
          if (!placed[h]) { pick = h; break; }
        }
      }
      placed[pick] = 1;
      topo[topo_len++] = pick;
      int32_t u_id = sorted[hid_slots[pick]].id;
      if (n_hid > 1) {
        for (const auto& c : g.connections) {
          if (!c.enabled || c.in_node != u_id) continue;
          int sv = find_slot(c.out_node);
          if (sv >= 0) {
            int hv = hid_idx_of_slot[sv];
            if (hv >= 0 && !placed[hv]) indeg[hv]--;
          }
        }
      }
    }

    num_inputs = n_in;
    num_outputs = n_out;
    n_total = n_in + n_hid + n_out;
    for (int i = 0; i < n_in; ++i) {
      local_of_slot[in_slots[i]] = i;
      node_bias[i] = 0.0f;
      node_act[i] = NeatActivation::Identity;
    }
    for (int h = 0; h < n_hid; ++h) {
      int slot = hid_slots[topo[h]];
      int loc = n_in + h;
      local_of_slot[slot] = loc;
      node_bias[loc] = sorted[slot].ptr->bias;
      node_act[loc] = sorted[slot].ptr->activation;
    }
    for (int o = 0; o < n_out; ++o) {
      int slot = out_slots[o];
      int loc = n_in + n_hid + o;
      local_of_slot[slot] = loc;
      node_bias[loc] = sorted[slot].ptr->bias;
      node_act[loc] = sorted[slot].ptr->activation;
    }

    int deg[128] = {};
    int write_pos[128] = {};
    int total_e = 0;
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      int su = find_slot(c.in_node);
      int sv = find_slot(c.out_node);
      if (su < 0 || sv < 0) continue;
      int ls = local_of_slot[su];
      int ld = local_of_slot[sv];
      if (ls >= 0 && ld >= n_in && ls < ld) {
        deg[ld]++;
        total_e++;
      }
    }
    edge_src.resize(static_cast<size_t>(total_e));
    edge_weight.resize(static_cast<size_t>(total_e));
    int cursor = 0;
    for (int n = 0; n < n_total; ++n) {
      edge_start[n] = cursor;
      write_pos[n] = cursor;
      cursor += deg[n];
      edge_end[n] = cursor;
    }
    for (const auto& c : g.connections) {
      if (!c.enabled) continue;
      int su = find_slot(c.in_node);
      int sv = find_slot(c.out_node);
      if (su < 0 || sv < 0) continue;
      int ls = local_of_slot[su];
      int ld = local_of_slot[sv];
      if (ls >= 0 && ld >= n_in && ls < ld) {
        int pos = write_pos[ld]++;
        edge_src[static_cast<size_t>(pos)] = ls;
        edge_weight[static_cast<size_t>(pos)] = c.weight;
      }
    }
  }

  inline void query_all(float x1, float y1, float x2, float y2, float* out_buf) const {
    float act[128];
    if (num_inputs >= 1) act[0] = x1;
    if (num_inputs >= 2) act[1] = y1;
    if (num_inputs >= 3) act[2] = x2;
    if (num_inputs >= 4) act[3] = y2;
    if (num_inputs >= 5) {
      float dx = x2 - x1, dy = y2 - y1;
      act[4] = std::sqrt(dx * dx + dy * dy);
    }
    for (int i = 5; i < num_inputs; ++i) act[i] = 0.0f;
    for (int n = num_inputs; n < n_total; ++n) {
      float sum = node_bias[n];
      int e0 = edge_start[n];
      int e1 = edge_end[n];
      for (int e = e0; e < e1; ++e) {
        sum += edge_weight[static_cast<size_t>(e)] * act[edge_src[static_cast<size_t>(e)]];
      }
      act[n] = apply_adaptive_cppn_act(sum, node_act[n]);
    }
    int out_start = n_total - num_outputs;
    for (int o = 0; o < num_outputs; ++o) {
      out_buf[o] = act[out_start + o];
    }
  }
};

std::vector<std::pair<float, float>> extract_adaptive_2d_coords(const mx::array& arr) {
  auto c = mx::contiguous(mx::astype(arr, mx::float32));
  mx::eval(c);
  int n = c.shape(0);
  const float* p = c.data<float>();
  std::vector<std::pair<float, float>> pts;
  pts.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    pts.emplace_back(p[i * 2 + 0], p[i * 2 + 1]);
  }
  return pts;
}

AdaptiveESSubstrate adaptive_es_develop_genome_pts(
    const NeatGenome& cppn,
    const std::vector<std::pair<float, float>>& in_pts,
    const std::vector<std::pair<float, float>>& out_pts,
    const AdaptiveESConfig& config,
    bool record_quadtree) {
  // Step 1: Run standard ES-HyperNEAT quadtree discovery using CPPN output 0 (weight pattern)!
  ESSubstratePhenotype base = es_hyperneat_develop_genome_pts(
      cppn, in_pts, out_pts, config.es, record_quadtree);

  AdaptiveESSubstrate sub;
  sub.num_inputs = static_cast<int>(base.input_coords.size());
  sub.num_hidden = static_cast<int>(base.hidden_coords.size());
  sub.num_outputs = static_cast<int>(base.output_coords.size());
  sub.quad_rects = std::move(base.quad_rects);

  // Build coordinate table indexed by base.genome.nodes order (topologically ordered!)
  const auto& nodes = base.genome.nodes;
  const int N = std::min(static_cast<int>(nodes.size()), config.max_nodes);
  std::unordered_map<int32_t, int> id_to_idx;
  sub.node_coords.reserve(static_cast<size_t>(N));
  sub.node_types.reserve(static_cast<size_t>(N));

  int in_c = 0, hid_c = 0, out_c = 0;
  for (int i = 0; i < N; ++i) {
    id_to_idx[nodes[static_cast<size_t>(i)].id] = i;
    if (nodes[static_cast<size_t>(i)].type == NeatNodeType::Input) {
      sub.node_types.push_back(0);
      sub.node_coords.push_back(
          (in_c < static_cast<int>(base.input_coords.size())) ? base.input_coords[static_cast<size_t>(in_c++)]
                                                              : std::make_pair(0.0f, -1.0f));
    } else if (nodes[static_cast<size_t>(i)].type == NeatNodeType::Hidden) {
      sub.node_types.push_back(1);
      sub.node_coords.push_back(
          (hid_c < static_cast<int>(base.hidden_coords.size())) ? base.hidden_coords[static_cast<size_t>(hid_c++)]
                                                                : std::make_pair(0.0f, 0.0f));
    } else {
      sub.node_types.push_back(2);
      sub.node_coords.push_back(
          (out_c < static_cast<int>(base.output_coords.size())) ? base.output_coords[static_cast<size_t>(out_c++)]
                                                                : std::make_pair(0.0f, 1.0f));
    }
  }

  FastMultiCppn fast_cppn;
  fast_cppn.compile(cppn);
  const int cppn_out = fast_cppn.num_outputs;
  float out_buf[32];

  // Step 2: Query CPPN in registers for node biases & neuromodulatory type (output 6)
  sub.node_bias.resize(static_cast<size_t>(N), 0.0f);
  sub.node_is_mod.resize(static_cast<size_t>(N), 0);
  for (int i = 0; i < N; ++i) {
    if (sub.node_types[static_cast<size_t>(i)] == 0) continue;
    float nx = sub.node_coords[static_cast<size_t>(i)].first;
    float ny = sub.node_coords[static_cast<size_t>(i)].second;
    fast_cppn.query_all(0.0f, 0.0f, nx, ny, out_buf);
    if (cppn_out >= 1) {
      sub.node_bias[static_cast<size_t>(i)] = std::tanh(out_buf[0]) * config.es.bias_scale;
    }
    if (sub.node_types[static_cast<size_t>(i)] == 1 && cppn_out >= 7) {
      if (out_buf[6] > config.mod_threshold) {
        sub.node_is_mod[static_cast<size_t>(i)] = 1;
      }
    }
  }

  // Step 3: Collect enabled edges and query CPPN in registers for (w0, A, B, C, D, eta)
  sub.edges.reserve(std::min(base.genome.connections.size(), static_cast<size_t>(config.max_conns)));
  for (const auto& c : base.genome.connections) {
    if (!c.enabled) continue;
    auto iu = id_to_idx.find(c.in_node);
    auto iv = id_to_idx.find(c.out_node);
    if (iu == id_to_idx.end() || iv == id_to_idx.end()) continue;
    if (static_cast<int>(sub.edges.size()) >= config.max_conns) break;

    auto [x1, y1] = sub.node_coords[static_cast<size_t>(iu->second)];
    auto [x2, y2] = sub.node_coords[static_cast<size_t>(iv->second)];
    fast_cppn.query_all(x1, y1, x2, y2, out_buf);

    AdaptiveESEdge ed;
    ed.src = iu->second;
    ed.dst = iv->second;
    ed.w0 = std::max(-config.weight_clamp, std::min(config.weight_clamp, c.weight));
    ed.A = (cppn_out >= 2) ? (std::tanh(out_buf[1]) * config.abcd_scale) : 0.0f;
    ed.B = (cppn_out >= 3) ? (std::tanh(out_buf[2]) * config.abcd_scale) : 0.0f;
    ed.C = (cppn_out >= 4) ? (std::tanh(out_buf[3]) * config.abcd_scale) : 0.0f;
    ed.D = (cppn_out >= 5) ? (std::tanh(out_buf[4]) * config.abcd_scale) : 0.0f;
    ed.eta = (cppn_out >= 6) ? (std::tanh(out_buf[5]) * config.lr_scale) : 0.0f;
    sub.edges.push_back(ed);
  }
  return sub;
}

} // namespace

AdaptiveESSubstrate adaptive_es_develop_genome(
    const NeatGenome& cppn,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const AdaptiveESConfig& config,
    bool record_quadtree) {
  auto in_pts = extract_adaptive_2d_coords(input_coords);
  auto out_pts = extract_adaptive_2d_coords(output_coords);
  return adaptive_es_develop_genome_pts(cppn, in_pts, out_pts, config, record_quadtree);
}

AdaptiveESBatch adaptive_es_develop_batch(
    const std::vector<NeatGenome>& cppns,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const AdaptiveESConfig& config) {
  const int P = static_cast<int>(cppns.size());
  const int MN = config.max_nodes;
  const int MC = config.max_conns;

  // Extract coordinates ONCE for the entire batch (zero GPU syncs inside the loop!)
  auto in_pts = extract_adaptive_2d_coords(input_coords);
  auto out_pts = extract_adaptive_2d_coords(output_coords);
  int n_in = static_cast<int>(in_pts.size());
  int n_out = static_cast<int>(out_pts.size());

  std::vector<float> b_bias(static_cast<size_t>(P) * MN, 0.0f);
  std::vector<int32_t> b_mod(static_cast<size_t>(P) * MN, 0);
  std::vector<int32_t> b_nc(static_cast<size_t>(P), 0);
  std::vector<int32_t> b_es(static_cast<size_t>(P) * MN, 0);
  std::vector<int32_t> b_ee(static_cast<size_t>(P) * MN, 0);
  std::vector<int32_t> b_src(static_cast<size_t>(P) * MC, 0);
  std::vector<float> b_w0(static_cast<size_t>(P) * MC, 0.0f);
  std::vector<float> b_abcd(static_cast<size_t>(P) * MC * 5, 0.0f);

  auto develop_one = [&](int p) {
    AdaptiveESSubstrate sub = adaptive_es_develop_genome_pts(
        cppns[static_cast<size_t>(p)], in_pts, out_pts, config, false);
    const int N = std::min(static_cast<int>(sub.node_bias.size()), MN);
    b_nc[static_cast<size_t>(p)] = N;
    for (int i = 0; i < N; ++i) {
      b_bias[static_cast<size_t>(p * MN + i)] = sub.node_bias[static_cast<size_t>(i)];
      b_mod[static_cast<size_t>(p * MN + i)] = sub.node_is_mod[static_cast<size_t>(i)];
    }

    // Group edges by destination node in topological order (Inputs -> Hidden -> Outputs)
    std::vector<std::vector<int>> incoming(static_cast<size_t>(N));
    for (int e = 0; e < static_cast<int>(sub.edges.size()); ++e) {
      int u = sub.edges[static_cast<size_t>(e)].src;
      int v = sub.edges[static_cast<size_t>(e)].dst;
      if (u >= 0 && u < N && v >= 0 && v < N) incoming[static_cast<size_t>(v)].push_back(e);
    }

    int cursor = 0;
    for (int v = 0; v < N; ++v) {
      b_es[static_cast<size_t>(p * MN + v)] = cursor;
      for (int e : incoming[static_cast<size_t>(v)]) {
        if (cursor >= MC) break;
        const auto& ed = sub.edges[static_cast<size_t>(e)];
        b_src[static_cast<size_t>(p * MC + cursor)] = ed.src;
        b_w0[static_cast<size_t>(p * MC + cursor)] = ed.w0;
        size_t ab_off = (static_cast<size_t>(p) * static_cast<size_t>(MC) + static_cast<size_t>(cursor)) * 5;
        b_abcd[ab_off + 0] = ed.A;
        b_abcd[ab_off + 1] = ed.B;
        b_abcd[ab_off + 2] = ed.C;
        b_abcd[ab_off + 3] = ed.D;
        b_abcd[ab_off + 4] = ed.eta;
        ++cursor;
      }
      b_ee[static_cast<size_t>(p * MN + v)] = cursor;
    }
  };

  int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
  int num_threads = (P >= 8 && hw_threads > 1) ? std::min(P, hw_threads) : 1;
  if (num_threads <= 1) {
    for (int p = 0; p < P; ++p) develop_one(p);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_threads));
    int chunk = (P + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
      int p0 = t * chunk;
      int p1 = std::min(P, p0 + chunk);
      if (p0 >= p1) break;
      workers.emplace_back([&, p0, p1]() {
        for (int p = p0; p < p1; ++p) develop_one(p);
      });
    }
    for (auto& w : workers) w.join();
  }

  return AdaptiveESBatch{
      mx::array(b_bias.data(), {P, MN}, mx::float32),
      mx::array(b_mod.data(), {P, MN}, mx::int32),
      mx::array(b_nc.data(), {P}, mx::int32),
      mx::array(b_es.data(), {P, MN}, mx::int32),
      mx::array(b_ee.data(), {P, MN}, mx::int32),
      mx::array(b_src.data(), {P, MC}, mx::int32),
      mx::array(b_w0.data(), {P, MC}, mx::float32),
      mx::array(b_abcd.data(), {P, MC, 5}, mx::float32),
      n_in,
      n_out,
      MN,
      MC,
  };
}

namespace {

static constexpr const char* kAdaptiveEsTMazeMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint L = uint(meta[1]);
  uint K = uint(meta[2]);
  uint switch_trial = uint(meta[3]);
  uint MN = uint(meta[4]);
  uint MC = uint(meta[5]);
  uint n_in = uint(meta[6]);
  uint n_out = uint(meta[7]);
  float w_clamp = fmeta[0];

  if (tid >= P * L) return;
  uint p_idx = tid / L;
  uint l_idx = tid % L;

  uint N = uint(node_count[p_idx]);
  if (N > 48u) N = 48u;
  uint n_base = p_idx * MN;
  uint e_base = p_idx * MC;

  // Thread-private live plastic synaptic weights initialized from CPPN w0!
  float w_live[256];
  uint total_e = (N > 0u) ? uint(edge_end[n_base + N - 1u]) : 0u;
  if (total_e > 256u) total_e = 256u;
  for (uint e = 0; e < total_e; ++e) {
    w_live[e] = edge_w0[e_base + e];
  }

  float act[48];
  float mod_in[48];
  bool has_mod_in[48];

  // Alternate initial high-reward arm across lifetimes: even -> Left (-1), odd -> Right (+1)
  int init_arm = ((l_idx & 1u) == 0u) ? -1 : 1;

  // Inline macro: single forward + neuromodulated ABCD Hebbian plasticity step!
  #define STEP_PLASTIC(i0, i1, i2, i3) do { \
    for (uint j = 0; j < N; ++j) { act[j] = 0.0f; mod_in[j] = 0.0f; has_mod_in[j] = false; } \
    if (n_in >= 1u) act[0] = (i0); \
    if (n_in >= 2u) act[1] = (i1); \
    if (n_in >= 3u) act[2] = (i2); \
    if (n_in >= 4u) act[3] = (i3); \
    for (uint j = n_in; j < N; ++j) { \
      float s_std = node_bias[n_base + j]; \
      float s_mod = 0.0f; \
      bool hm = false; \
      uint es = uint(edge_start[n_base + j]); \
      uint ee = uint(edge_end[n_base + j]); \
      if (ee > 256u) ee = 256u; \
      for (uint e = es; e < ee; ++e) { \
        uint src = uint(edge_src[e_base + e]); \
        float contrib = act[src] * w_live[e]; \
        if (node_is_mod[n_base + src] != 0) { \
          s_mod += contrib; \
          hm = true; \
        } else { \
          s_std += contrib; \
        } \
      } \
      act[j] = tanh(s_std); \
      mod_in[j] = tanh(s_mod); \
      has_mod_in[j] = hm; \
    } \
    for (uint j = n_in; j < N; ++j) { \
      float m_eff = has_mod_in[j] ? mod_in[j] : 1.0f; \
      float post = act[j]; \
      uint es = uint(edge_start[n_base + j]); \
      uint ee = uint(edge_end[n_base + j]); \
      if (ee > 256u) ee = 256u; \
      for (uint e = es; e < ee; ++e) { \
        uint src = uint(edge_src[e_base + e]); \
        float pre = act[src]; \
        uint ab = (e_base + e) * 5u; \
        float dw = edge_abcd_eta[ab + 4u] * m_eff * ( \
            edge_abcd_eta[ab + 0u] * pre * post + \
            edge_abcd_eta[ab + 1u] * pre + \
            edge_abcd_eta[ab + 2u] * post + \
            edge_abcd_eta[ab + 3u]); \
        w_live[e] = clamp(w_live[e] + dw, -w_clamp, w_clamp); \
      } \
    } \
  } while (0)

  uint out_off = (N >= n_out) ? (N - n_out) : n_in;
  float pre_hits = 0.0f, pre_cnt = 0.0f;
  float post_hits = 0.0f, post_cnt = 0.0f;
  float total_rew = 0.0f;

  for (uint tr = 0; tr < K; ++tr) {
    int high_arm = (tr < switch_trial) ? init_arm : -init_arm;

    // 1. Stem navigation (2 steps)
    STEP_PLASTIC(0.0f, 0.0f, 0.25f, 0.0f);
    STEP_PLASTIC(0.0f, 0.0f, 0.75f, 0.0f);

    // 2. Junction decision step
    STEP_PLASTIC(1.0f, 1.0f, 1.0f, 0.0f);
    float o_left = act[out_off];
    float o_right = (n_out >= 2u) ? act[out_off + 1u] : -o_left;
    int choice = (o_right > o_left) ? 1 : -1;

    bool hit = (choice == high_arm);
    float rew = hit ? 1.0f : 0.2f;
    float rew_sig = hit ? 1.0f : -1.0f;
    total_rew += rew;

    // Count adaptation trials (skip first trial of each phase where agent cannot know yet!)
    if (tr >= 1u && tr < switch_trial) {
      pre_hits += hit ? 1.0f : 0.0f;
      pre_cnt += 1.0f;
    } else if (tr > switch_trial) {
      post_hits += hit ? 1.0f : 0.0f;
      post_cnt += 1.0f;
    }

    // 3. Arm entry & reward feedback step (drives neuromodulated Hebbian rewiring!)
    STEP_PLASTIC((choice < 0) ? 1.0f : 0.0f, (choice > 0) ? 1.0f : 0.0f, 1.0f, rew_sig);
    // 4. Consolidation return step
    STEP_PLASTIC(0.0f, 0.0f, 0.0f, rew_sig * 0.5f);
  }
  #undef STEP_PLASTIC

  float pre_acc = (pre_cnt > 0.0f) ? (pre_hits / pre_cnt) : 0.0f;
  float post_acc = (post_cnt > 0.0f) ? (post_hits / post_cnt) : 0.0f;
  // Balanced fitness: requires BOTH pre-switch AND post-switch adaptation!
  float fit = (total_rew / float(K)) + 0.5f * min(pre_acc, post_acc) + 0.25f * post_acc;
  lt_fit[tid] = fit;
  lt_sw[tid] = post_acc;
)";

mx::fast::CustomKernelFunction& get_adaptive_tmaze_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_adaptive_es_tmaze",
      {"node_bias", "node_is_mod", "node_count", "edge_start", "edge_end", "edge_src", "edge_w0", "edge_abcd_eta", "meta", "fmeta"},
      {"lt_fit", "lt_sw"},
      kAdaptiveEsTMazeMetalSource);
  return kernel;
}

} // namespace

std::pair<mx::array, mx::array> adaptive_es_tmaze_rollout(
    const AdaptiveESBatch& batch,
    const mx::array& rng_key,
    int num_lifetimes,
    int num_trials,
    int switch_trial,
    float weight_clamp) {
  (void)rng_key;
  const int P = batch.node_count.shape(0);
  const int L = std::max(2, num_lifetimes);

  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {
        P, L, num_trials, switch_trial, batch.max_nodes, batch.max_conns, batch.num_inputs, batch.num_outputs};
    std::vector<float> fmeta_v = {weight_clamp};
    mx::array meta(meta_v.data(), {8}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {1}, mx::float32);
    const int total = P * L;
    auto& kernel = get_adaptive_tmaze_kernel();
    auto outs = kernel(
        {batch.node_bias, batch.node_is_mod, batch.node_count, batch.edge_start,
         batch.edge_end, batch.edge_src, batch.edge_w0, batch.edge_abcd_eta, meta, fmeta},
        {{total}, {total}},
        {mx::float32, mx::float32},
        {total, 1, 1},
        {std::min(256, total), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array mf = mx::mean(mx::reshape(outs[0], {P, L}), 1);
    mx::array ms = mx::mean(mx::reshape(outs[1], {P, L}), 1);
    return {mf, ms};
  }

  // Exact CPU fallback matching Metal kernel step-for-step
  mx::eval(
      batch.node_bias, batch.node_is_mod, batch.node_count, batch.edge_start,
      batch.edge_end, batch.edge_src, batch.edge_w0, batch.edge_abcd_eta);
  const float* p_bias = batch.node_bias.data<float>();
  const int32_t* p_mod = batch.node_is_mod.data<int32_t>();
  const int32_t* p_nc = batch.node_count.data<int32_t>();
  const int32_t* p_es = batch.edge_start.data<int32_t>();
  const int32_t* p_ee = batch.edge_end.data<int32_t>();
  const int32_t* p_src = batch.edge_src.data<int32_t>();
  const float* p_w0 = batch.edge_w0.data<float>();
  const float* p_ab = batch.edge_abcd_eta.data<float>();

  std::vector<float> out_fit(P, 0.0f), out_sw(P, 0.0f);
  const int MN = batch.max_nodes, MC = batch.max_conns;
  const int n_in = batch.num_inputs, n_out = batch.num_outputs;

  for (int p = 0; p < P; ++p) {
    const int N = std::min(48, p_nc[p]);
    const int n_base = p * MN, e_base = p * MC;
    const int total_e = (N > 0) ? std::min(256, p_ee[n_base + N - 1]) : 0;
    const int out_off = (N >= n_out) ? (N - n_out) : n_in;

    float sum_f = 0.0f, sum_s = 0.0f;
    for (int l = 0; l < L; ++l) {
      std::vector<float> w_live(p_w0 + e_base, p_w0 + e_base + total_e);
      std::vector<float> act(N, 0.0f), mod_in(N, 0.0f);
      std::vector<bool> has_mod(N, false);

      auto step_plastic = [&](float i0, float i1, float i2, float i3) {
        std::fill(act.begin(), act.end(), 0.0f);
        std::fill(mod_in.begin(), mod_in.end(), 0.0f);
        std::fill(has_mod.begin(), has_mod.end(), false);
        if (n_in >= 1) act[0] = i0;
        if (n_in >= 2) act[1] = i1;
        if (n_in >= 3) act[2] = i2;
        if (n_in >= 4) act[3] = i3;
        for (int j = n_in; j < N; ++j) {
          float s_std = p_bias[n_base + j], s_mod = 0.0f;
          bool hm = false;
          int es = p_es[n_base + j], ee = std::min(256, p_ee[n_base + j]);
          for (int e = es; e < ee; ++e) {
            int src = p_src[e_base + e];
            float contrib = act[src] * w_live[e];
            if (p_mod[n_base + src] != 0) { s_mod += contrib; hm = true; }
            else { s_std += contrib; }
          }
          act[j] = std::tanh(s_std);
          mod_in[j] = std::tanh(s_mod);
          has_mod[j] = hm;
        }
        for (int j = n_in; j < N; ++j) {
          float m_eff = has_mod[j] ? mod_in[j] : 1.0f;
          float post = act[j];
          int es = p_es[n_base + j], ee = std::min(256, p_ee[n_base + j]);
          for (int e = es; e < ee; ++e) {
            int src = p_src[e_base + e];
            float pre = act[src];
            size_t ab = static_cast<size_t>(e_base + e) * 5;
            float dw = p_ab[ab + 4] * m_eff *
                       (p_ab[ab + 0] * pre * post + p_ab[ab + 1] * pre + p_ab[ab + 2] * post + p_ab[ab + 3]);
            w_live[e] = std::max(-weight_clamp, std::min(weight_clamp, w_live[e] + dw));
          }
        }
      };

      int init_arm = ((l & 1) == 0) ? -1 : 1;
      float pre_hits = 0.0f, pre_cnt = 0.0f, post_hits = 0.0f, post_cnt = 0.0f, total_rew = 0.0f;
      for (int tr = 0; tr < num_trials; ++tr) {
        int high_arm = (tr < switch_trial) ? init_arm : -init_arm;
        step_plastic(0.0f, 0.0f, 0.25f, 0.0f);
        step_plastic(0.0f, 0.0f, 0.75f, 0.0f);
        step_plastic(1.0f, 1.0f, 1.0f, 0.0f);
        float o_l = act[out_off], o_r = (n_out >= 2) ? act[out_off + 1] : -o_l;
        int choice = (o_r > o_l) ? 1 : -1;
        bool hit = (choice == high_arm);
        total_rew += hit ? 1.0f : 0.2f;
        float rew_sig = hit ? 1.0f : -1.0f;
        if (tr >= 1 && tr < switch_trial) { pre_hits += hit ? 1.0f : 0.0f; pre_cnt += 1.0f; }
        else if (tr > switch_trial) { post_hits += hit ? 1.0f : 0.0f; post_cnt += 1.0f; }
        step_plastic(choice < 0 ? 1.0f : 0.0f, choice > 0 ? 1.0f : 0.0f, 1.0f, rew_sig);
        step_plastic(0.0f, 0.0f, 0.0f, rew_sig * 0.5f);
      }
      float pre_acc = (pre_cnt > 0.0f) ? (pre_hits / pre_cnt) : 0.0f;
      float post_acc = (post_cnt > 0.0f) ? (post_hits / post_cnt) : 0.0f;
      sum_f += (total_rew / static_cast<float>(num_trials)) + 0.5f * std::min(pre_acc, post_acc) + 0.25f * post_acc;
      sum_s += post_acc;
    }
    out_fit[p] = sum_f / static_cast<float>(L);
    out_sw[p] = sum_s / static_cast<float>(L);
  }
  return {mx::array(out_fit.data(), {P}, mx::float32), mx::array(out_sw.data(), {P}, mx::float32)};
}

AdaptiveTMazeTrace adaptive_es_tmaze_record(
    const AdaptiveESSubstrate& sub,
    int initial_high_arm,
    int num_trials,
    int switch_trial,
    float weight_clamp,
    bool enable_plasticity) {
  const int N = static_cast<int>(sub.node_bias.size());
  const int E = static_cast<int>(sub.edges.size());
  const int n_in = sub.num_inputs, n_out = sub.num_outputs;
  const int out_off = (N >= n_out) ? (N - n_out) : n_in;

  std::vector<std::vector<int>> incoming(N);
  for (int e = 0; e < E; ++e) incoming[sub.edges[e].dst].push_back(e);

  std::vector<float> w_live(E);
  for (int e = 0; e < E; ++e) w_live[e] = sub.edges[e].w0;

  std::vector<int32_t> choices(num_trials), highs(num_trials);
  std::vector<float> rewards(num_trials), mod_lvl(num_trials, 0.0f);
  std::vector<float> w_hist;
  w_hist.insert(w_hist.end(), w_live.begin(), w_live.end());

  std::vector<float> act(N, 0.0f), mod_in(N, 0.0f);
  std::vector<bool> has_mod(N, false);

  auto step_fn = [&](float i0, float i1, float i2, float i3) -> float {
    std::fill(act.begin(), act.end(), 0.0f);
    std::fill(mod_in.begin(), mod_in.end(), 0.0f);
    std::fill(has_mod.begin(), has_mod.end(), false);
    if (n_in >= 1) act[0] = i0;
    if (n_in >= 2) act[1] = i1;
    if (n_in >= 3) act[2] = i2;
    if (n_in >= 4) act[3] = i3;
    float m_abs = 0.0f;
    int m_cnt = 0;
    for (int j = n_in; j < N; ++j) {
      float s_std = sub.node_bias[j], s_mod = 0.0f;
      bool hm = false;
      for (int e : incoming[j]) {
        int src = sub.edges[e].src;
        float contrib = act[src] * w_live[e];
        if (sub.node_is_mod[src] != 0) { s_mod += contrib; hm = true; }
        else { s_std += contrib; }
      }
      act[j] = std::tanh(s_std);
      mod_in[j] = std::tanh(s_mod);
      has_mod[j] = hm;
      if (hm) { m_abs += std::fabs(mod_in[j]); ++m_cnt; }
    }
    if (enable_plasticity) {
      for (int j = n_in; j < N; ++j) {
        float m_eff = has_mod[j] ? mod_in[j] : 1.0f;
        float post = act[j];
        for (int e : incoming[j]) {
          const auto& ed = sub.edges[e];
          float pre = act[ed.src];
          float dw = ed.eta * m_eff * (ed.A * pre * post + ed.B * pre + ed.C * post + ed.D);
          w_live[e] = std::max(-weight_clamp, std::min(weight_clamp, w_live[e] + dw));
        }
      }
    }
    return (m_cnt > 0) ? (m_abs / static_cast<float>(m_cnt)) : 0.0f;
  };

  float total_rew = 0.0f, post_hits = 0.0f, post_cnt = 0.0f;
  for (int tr = 0; tr < num_trials; ++tr) {
    int high_arm = (tr < switch_trial) ? initial_high_arm : -initial_high_arm;
    float m = 0.0f;
    m += step_fn(0.0f, 0.0f, 0.25f, 0.0f);
    m += step_fn(0.0f, 0.0f, 0.75f, 0.0f);
    m += step_fn(1.0f, 1.0f, 1.0f, 0.0f);
    float o_l = act[out_off], o_r = (n_out >= 2) ? act[out_off + 1] : -o_l;
    int choice = (o_r > o_l) ? 1 : -1;
    bool hit = (choice == high_arm);
    float rew = hit ? 1.0f : 0.2f;
    float rew_sig = hit ? 1.0f : -1.0f;
    m += step_fn(choice < 0 ? 1.0f : 0.0f, choice > 0 ? 1.0f : 0.0f, 1.0f, rew_sig);
    m += step_fn(0.0f, 0.0f, 0.0f, rew_sig * 0.5f);

    choices[tr] = choice;
    highs[tr] = high_arm;
    rewards[tr] = rew;
    mod_lvl[tr] = m / 5.0f;
    total_rew += rew;
    if (tr > switch_trial) { post_hits += hit ? 1.0f : 0.0f; post_cnt += 1.0f; }
    w_hist.insert(w_hist.end(), w_live.begin(), w_live.end());
  }

  return AdaptiveTMazeTrace{
      mx::array(choices.data(), {num_trials}, mx::int32),
      mx::array(highs.data(), {num_trials}, mx::int32),
      mx::array(rewards.data(), {num_trials}, mx::float32),
      mx::array(w_hist.data(), {num_trials + 1, std::max(1, E)}, mx::float32),
      mx::array(mod_lvl.data(), {num_trials}, mx::float32),
      total_rew,
      (post_cnt > 0.0f) ? (post_hits / post_cnt) : 0.0f,
  };
}

// ============================================================================
// 2. Evolvable Neural Turing Machines (ENTM — Graves et al. 2014 / Greve 2016)
// ============================================================================

int ntm_num_params(const NtmConfig& config) {
  const int I = config.input_dim;
  const int O = config.output_dim;
  const int H = config.hidden_dim;
  const int W = config.mem_width;
  // Controller: (I + W + H) -> H + bias H
  // Read+Write heads: H -> (4*W + 12) + bias (4*W + 12)
  // Output head: (H + W) -> O + bias O
  int head_dim = 4 * W + 12;
  return (I + W + H) * H + H + H * head_dim + head_dim + (H + W) * O + O;
}

namespace {

static constexpr const char* kNtmCopyMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint B = uint(meta[1]);
  uint T = uint(meta[2]);
  uint I = uint(meta[3]);
  uint O = uint(meta[4]);
  uint H = uint(meta[5]);
  uint N = uint(meta[6]);
  uint W = uint(meta[7]);
  uint D = uint(meta[8]);

  if (tid >= P * B) return;
  uint p_idx = tid / B;
  uint b_idx = tid % B;

  // Max supported: H <= 24, N <= 16, W <= 8
  float M[128];   // N * W
  float h[24];
  float r[8];
  float wr[16];
  float ww[16];
  float wg[16];
  float wtmp[16];
  float head_out[44]; // 4*8 + 12 = 44

  for (uint i = 0; i < N * W; ++i) M[i] = 0.0f;
  for (uint j = 0; j < H; ++j) h[j] = 0.0f;
  for (uint j = 0; j < W; ++j) r[j] = 0.0f;
  for (uint i = 0; i < N; ++i) { wr[i] = (i == 0u) ? 1.0f : 0.0f; ww[i] = (i == 0u) ? 1.0f : 0.0f; }

  uint base = p_idx * D;
  uint c_in = I + W + H;
  uint head_dim = 4u * W + 12u;
  uint off_bh = base + c_in * H;
  uint off_wh = off_bh + H;
  uint off_bhd = off_wh + H * head_dim;
  uint off_wo = off_bhd + head_dim;
  uint off_bo = off_wo + (H + W) * O;

  #define NTM_SOFTPLUS(z) (log(1.0f + exp(clamp((z), -10.0f, 10.0f))))
  #define NTM_SIGMOID(z) (1.0f / (1.0f + exp(-clamp((z), -12.0f, 12.0f))))

  // Macro for exact Graves et al. (2014) NTM content + location head addressing!
  #define NTM_ADDRESS(h_off, w_prev) do { \
    float beta = NTM_SOFTPLUS(head_out[(h_off) + W]); \
    float gate = NTM_SIGMOID(head_out[(h_off) + W + 1u]); \
    float s0 = head_out[(h_off) + W + 2u]; \
    float s1 = head_out[(h_off) + W + 3u]; \
    float s2 = head_out[(h_off) + W + 4u]; \
    float smax = max(s0, max(s1, s2)); \
    float e0 = exp(s0 - smax), e1 = exp(s1 - smax), e2 = exp(s2 - smax); \
    float es = e0 + e1 + e2; \
    float sh0 = e0 / es, sh1 = e1 / es, sh2 = e2 / es; \
    float gamma = 1.0f + NTM_SOFTPLUS(head_out[(h_off) + W + 5u]); \
    float kn = 1e-6f; \
    for (uint j = 0; j < W; ++j) { float kv = head_out[(h_off) + j]; kn += kv * kv; } \
    float inv_kn = 1.0f / sqrt(kn); \
    float max_sim = -1e30f; \
    for (uint i = 0; i < N; ++i) { \
      float dot = 0.0f, mn = 1e-6f; \
      for (uint j = 0; j < W; ++j) { \
        float mv = M[i * W + j]; \
        dot += head_out[(h_off) + j] * mv; \
        mn += mv * mv; \
      } \
      float sim = beta * dot * inv_kn / sqrt(mn); \
      wtmp[i] = sim; \
      if (sim > max_sim) max_sim = sim; \
    } \
    float sum_c = 0.0f; \
    for (uint i = 0; i < N; ++i) { wtmp[i] = exp(clamp(wtmp[i] - max_sim, -20.0f, 0.0f)); sum_c += wtmp[i]; } \
    for (uint i = 0; i < N; ++i) { \
      float wc = wtmp[i] / max(1e-8f, sum_c); \
      wg[i] = gate * wc + (1.0f - gate) * w_prev[i]; \
    } \
    float sum_sh = 0.0f; \
    for (uint i = 0; i < N; ++i) { \
      uint ip = (i + 1u) % N; \
      uint im = (i + N - 1u) % N; \
      float ws = sh0 * wg[ip] + sh1 * wg[i] + sh2 * wg[im]; \
      float wp = pow(max(1e-7f, ws), min(gamma, 6.0f)); \
      wtmp[i] = wp; \
      sum_sh += wp; \
    } \
    for (uint i = 0; i < N; ++i) w_prev[i] = wtmp[i] / max(1e-8f, sum_sh); \
  } while (0)

  float mse_sum = 0.0f;
  float bit_ok = 0.0f;
  float mask_sum = 0.0f;

  for (uint t = 0; t < T; ++t) {
    uint in_off = (b_idx * T + t) * I;
    // 1. Recurrent controller forward
    float h_new[24];
    for (uint j = 0; j < H; ++j) {
      float acc = params[off_bh + j];
      for (uint i = 0; i < I; ++i) acc += inputs[in_off + i] * params[base + i * H + j];
      for (uint i = 0; i < W; ++i) acc += r[i] * params[base + (I + i) * H + j];
      for (uint i = 0; i < H; ++i) acc += h[i] * params[base + (I + W + i) * H + j];
      h_new[j] = tanh(acc);
    }
    for (uint j = 0; j < H; ++j) h[j] = h_new[j];

    // 2. Compute Read + Write head parameters
    for (uint k = 0; k < head_dim; ++k) {
      float acc = params[off_bhd + k];
      for (uint j = 0; j < H; ++j) acc += h[j] * params[off_wh + j * head_dim + k];
      head_out[k] = acc;
    }

    // 3. Write head addressing & erase/add memory update
    uint w_off = W + 6u;
    NTM_ADDRESS(w_off, ww);
    uint erase_off = w_off + W + 6u;
    uint add_off = erase_off + W;
    for (uint i = 0; i < N; ++i) {
      float wi = ww[i];
      for (uint j = 0; j < W; ++j) {
        float er = NTM_SIGMOID(head_out[erase_off + j]);
        float ad = tanh(head_out[add_off + j]);
        M[i * W + j] = clamp(M[i * W + j] * (1.0f - wi * er) + wi * ad, -4.0f, 4.0f);
      }
    }

    // 4. Read head addressing & memory read
    NTM_ADDRESS(0u, wr);
    for (uint j = 0; j < W; ++j) {
      float acc = 0.0f;
      for (uint i = 0; i < N; ++i) acc += wr[i] * M[i * W + j];
      r[j] = acc;
    }

    // 5. Output prediction & masked recall error
    float m_val = mask[b_idx * T + t];
    if (m_val > 0.0f) {
      uint tg_off = (b_idx * T + t) * O;
      for (uint o = 0; o < O; ++o) {
        float acc = params[off_bo + o];
        for (uint j = 0; j < H; ++j) acc += h[j] * params[off_wo + j * O + o];
        for (uint j = 0; j < W; ++j) acc += r[j] * params[off_wo + (H + j) * O + o];
        float pred = NTM_SIGMOID(acc);
        float tgt = targets[tg_off + o];
        float diff = pred - tgt;
        mse_sum += m_val * diff * diff;
        bool ok = ((pred > 0.5f) == (tgt > 0.5f));
        bit_ok += m_val * (ok ? 1.0f : 0.0f);
        mask_sum += m_val;
      }
    }
  }
  #undef NTM_ADDRESS
  #undef NTM_SOFTPLUS
  #undef NTM_SIGMOID

  float denom = max(1.0f, mask_sum);
  out_fit[tid] = -(mse_sum / denom);
  out_acc[tid] = bit_ok / denom;
)";

mx::fast::CustomKernelFunction& get_ntm_copy_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_ntm_copy",
      {"params", "inputs", "targets", "mask", "meta"},
      {"out_fit", "out_acc"},
      kNtmCopyMetalSource);
  return kernel;
}

inline float cpu_softplus(float z) { return std::log(1.0f + std::exp(std::max(-10.0f, std::min(10.0f, z)))); }
inline float cpu_sigmoid(float z) { return 1.0f / (1.0f + std::exp(-std::max(-12.0f, std::min(12.0f, z)))); }

void cpu_ntm_address(
    const float* head_out,
    int h_off,
    const std::vector<float>& M,
    int N,
    int W,
    std::vector<float>& w_prev) {
  float beta = cpu_softplus(head_out[h_off + W]);
  float gate = cpu_sigmoid(head_out[h_off + W + 1]);
  float s0 = head_out[h_off + W + 2], s1 = head_out[h_off + W + 3], s2 = head_out[h_off + W + 4];
  float smax = std::max(s0, std::max(s1, s2));
  float e0 = std::exp(s0 - smax), e1 = std::exp(s1 - smax), e2 = std::exp(s2 - smax);
  float es = e0 + e1 + e2;
  float sh0 = e0 / es, sh1 = e1 / es, sh2 = e2 / es;
  float gamma = 1.0f + cpu_softplus(head_out[h_off + W + 5]);

  float kn = 1e-6f;
  for (int j = 0; j < W; ++j) kn += head_out[h_off + j] * head_out[h_off + j];
  float inv_kn = 1.0f / std::sqrt(kn);

  std::vector<float> wtmp(N), wg(N);
  float max_sim = -1e30f;
  for (int i = 0; i < N; ++i) {
    float dot = 0.0f, mn = 1e-6f;
    for (int j = 0; j < W; ++j) {
      float mv = M[i * W + j];
      dot += head_out[h_off + j] * mv;
      mn += mv * mv;
    }
    float sim = beta * dot * inv_kn / std::sqrt(mn);
    wtmp[i] = sim;
    max_sim = std::max(max_sim, sim);
  }
  float sum_c = 0.0f;
  for (int i = 0; i < N; ++i) {
    wtmp[i] = std::exp(std::max(-20.0f, std::min(0.0f, wtmp[i] - max_sim)));
    sum_c += wtmp[i];
  }
  for (int i = 0; i < N; ++i) {
    float wc = wtmp[i] / std::max(1e-8f, sum_c);
    wg[i] = gate * wc + (1.0f - gate) * w_prev[i];
  }
  float sum_sh = 0.0f;
  for (int i = 0; i < N; ++i) {
    int ip = (i + 1) % N;
    int im = (i + N - 1) % N;
    float ws = sh0 * wg[ip] + sh1 * wg[i] + sh2 * wg[im];
    float wp = std::pow(std::max(1e-7f, ws), std::min(gamma, 6.0f));
    wtmp[i] = wp;
    sum_sh += wp;
  }
  for (int i = 0; i < N; ++i) w_prev[i] = wtmp[i] / std::max(1e-8f, sum_sh);
}

} // namespace

std::pair<mx::array, mx::array> ntm_copy_rollout(
    const mx::array& params,
    const NtmConfig& config,
    const mx::array& inputs,
    const mx::array& targets,
    const mx::array& mask) {
  if (config.hidden_dim > 24 || config.mem_slots > 16 || config.mem_width > 8) {
    throw std::invalid_argument("ntm_copy_rollout: Metal kernel supports hidden<=24, slots<=16, width<=8");
  }
  mx::array prm = mx::astype(params, mx::float32);
  bool was_1d = (prm.ndim() == 1);
  if (was_1d) prm = mx::expand_dims(prm, 0);
  mx::array inp = mx::astype(inputs, mx::float32);
  mx::array tgt = mx::astype(targets, mx::float32);
  mx::array msk = mx::astype(mask, mx::float32);

  const int P = prm.shape(0);
  const int D = prm.shape(1);
  const int expected_D = ntm_num_params(config);
  if (D != expected_D) {
    throw std::invalid_argument(
        "ntm_copy_rollout: expected D=" + std::to_string(expected_D) + ", got " + std::to_string(D));
  }
  const int B = inp.shape(0), T = inp.shape(1);

  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {
        P, B, T, config.input_dim, config.output_dim, config.hidden_dim, config.mem_slots, config.mem_width, D};
    mx::array meta(meta_v.data(), {9}, mx::int32);
    const int total = P * B;
    auto& kernel = get_ntm_copy_kernel();
    auto outs = kernel(
        {prm, inp, tgt, msk, meta},
        {{total}, {total}},
        {mx::float32, mx::float32},
        {total, 1, 1},
        {std::min(256, total), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array mf = mx::mean(mx::reshape(outs[0], {P, B}), 1);
    mx::array ma = mx::mean(mx::reshape(outs[1], {P, B}), 1);
    if (was_1d) return {mx::squeeze(mf, 0), mx::squeeze(ma, 0)};
    return {mf, ma};
  }

  // Exact CPU fallback
  mx::eval(prm, inp, tgt, msk);
  const float* p_ptr = prm.data<float>();
  const float* i_ptr = inp.data<float>();
  const float* t_ptr = tgt.data<float>();
  const float* m_ptr = msk.data<float>();

  const int I = config.input_dim, O = config.output_dim, H = config.hidden_dim;
  const int N = config.mem_slots, W = config.mem_width;
  const int c_in = I + W + H, head_dim = 4 * W + 12;

  std::vector<float> fits(P, 0.0f), accs(P, 0.0f);
  for (int p = 0; p < P; ++p) {
    const float* w = p_ptr + static_cast<size_t>(p) * D;
    const int off_bh = c_in * H, off_wh = off_bh + H, off_bhd = off_wh + H * head_dim;
    const int off_wo = off_bhd + head_dim, off_bo = off_wo + (H + W) * O;

    float sum_f = 0.0f, sum_a = 0.0f;
    for (int b = 0; b < B; ++b) {
      std::vector<float> M(N * W, 0.0f), h(H, 0.0f), r(W, 0.0f), wr(N, 0.0f), ww(N, 0.0f);
      std::vector<float> h_new(H), head_out(head_dim);
      wr[0] = 1.0f; ww[0] = 1.0f;
      float mse_sum = 0.0f, bit_ok = 0.0f, mask_sum = 0.0f;

      for (int t = 0; t < T; ++t) {
        const float* xt = i_ptr + (b * T + t) * I;
        for (int j = 0; j < H; ++j) {
          float acc = w[off_bh + j];
          for (int i = 0; i < I; ++i) acc += xt[i] * w[i * H + j];
          for (int i = 0; i < W; ++i) acc += r[i] * w[(I + i) * H + j];
          for (int i = 0; i < H; ++i) acc += h[i] * w[(I + W + i) * H + j];
          h_new[j] = std::tanh(acc);
        }
        h = h_new;
        for (int k = 0; k < head_dim; ++k) {
          float acc = w[off_bhd + k];
          for (int j = 0; j < H; ++j) acc += h[j] * w[off_wh + j * head_dim + k];
          head_out[k] = acc;
        }
        int w_off = W + 6;
        cpu_ntm_address(head_out.data(), w_off, M, N, W, ww);
        int er_off = w_off + W + 6, ad_off = er_off + W;
        for (int i = 0; i < N; ++i) {
          for (int j = 0; j < W; ++j) {
            float er = cpu_sigmoid(head_out[er_off + j]);
            float ad = std::tanh(head_out[ad_off + j]);
            M[i * W + j] = std::max(-4.0f, std::min(4.0f, M[i * W + j] * (1.0f - ww[i] * er) + ww[i] * ad));
          }
        }
        cpu_ntm_address(head_out.data(), 0, M, N, W, wr);
        for (int j = 0; j < W; ++j) {
          float acc = 0.0f;
          for (int i = 0; i < N; ++i) acc += wr[i] * M[i * W + j];
          r[j] = acc;
        }
        float mv = m_ptr[b * T + t];
        if (mv > 0.0f) {
          const float* tg = t_ptr + (b * T + t) * O;
          for (int o = 0; o < O; ++o) {
            float acc = w[off_bo + o];
            for (int j = 0; j < H; ++j) acc += h[j] * w[off_wo + j * O + o];
            for (int j = 0; j < W; ++j) acc += r[j] * w[off_wo + (H + j) * O + o];
            float pred = cpu_sigmoid(acc);
            float diff = pred - tg[o];
            mse_sum += mv * diff * diff;
            bit_ok += mv * (((pred > 0.5f) == (tg[o] > 0.5f)) ? 1.0f : 0.0f);
            mask_sum += mv;
          }
        }
      }
      float denom = std::max(1.0f, mask_sum);
      sum_f += -(mse_sum / denom);
      sum_a += bit_ok / denom;
    }
    fits[p] = sum_f / static_cast<float>(B);
    accs[p] = sum_a / static_cast<float>(B);
  }
  mx::array mf(fits.data(), {P}, mx::float32);
  mx::array ma(accs.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(mf, 0), mx::squeeze(ma, 0)};
  return {mf, ma};
}

NtmEpisodeTrace ntm_copy_record(
    const mx::array& params_1d,
    const NtmConfig& config,
    const mx::array& input_seq,
    const mx::array& target_seq,
    const mx::array& mask_seq) {
  mx::array prm = mx::reshape(mx::astype(params_1d, mx::float32), {-1});
  mx::array inp = mx::astype(input_seq, mx::float32);
  mx::array tgt = mx::astype(target_seq, mx::float32);
  mx::array msk = mx::astype(mask_seq, mx::float32);
  mx::eval(prm, inp, tgt, msk);

  const int D = ntm_num_params(config);
  if (prm.shape(0) != D) throw std::invalid_argument("ntm_copy_record: param dim mismatch");
  const int T = inp.shape(0);
  const int I = config.input_dim, O = config.output_dim, H = config.hidden_dim;
  const int N = config.mem_slots, W = config.mem_width;
  const int c_in = I + W + H, head_dim = 4 * W + 12;

  const float* w = prm.data<float>();
  const float* i_ptr = inp.data<float>();
  const float* t_ptr = tgt.data<float>();
  const float* m_ptr = msk.data<float>();

  const int off_bh = c_in * H, off_wh = off_bh + H, off_bhd = off_wh + H * head_dim;
  const int off_wo = off_bhd + head_dim, off_bo = off_wo + (H + W) * O;

  std::vector<float> M(N * W, 0.0f), h(H, 0.0f), r(W, 0.0f), wr(N, 0.0f), ww(N, 0.0f);
  std::vector<float> h_new(H), head_out(head_dim);
  wr[0] = 1.0f; ww[0] = 1.0f;

  std::vector<float> outs_buf(T * O, 0.0f), wr_buf(T * N, 0.0f), ww_buf(T * N, 0.0f);
  std::vector<float> mem_buf;
  mem_buf.reserve((T + 1) * N * W);
  mem_buf.insert(mem_buf.end(), M.begin(), M.end());

  float mse_sum = 0.0f, bit_ok = 0.0f, mask_sum = 0.0f;
  for (int t = 0; t < T; ++t) {
    const float* xt = i_ptr + t * I;
    for (int j = 0; j < H; ++j) {
      float acc = w[off_bh + j];
      for (int i = 0; i < I; ++i) acc += xt[i] * w[i * H + j];
      for (int i = 0; i < W; ++i) acc += r[i] * w[(I + i) * H + j];
      for (int i = 0; i < H; ++i) acc += h[i] * w[(I + W + i) * H + j];
      h_new[j] = std::tanh(acc);
    }
    h = h_new;
    for (int k = 0; k < head_dim; ++k) {
      float acc = w[off_bhd + k];
      for (int j = 0; j < H; ++j) acc += h[j] * w[off_wh + j * head_dim + k];
      head_out[k] = acc;
    }
    int w_off = W + 6;
    cpu_ntm_address(head_out.data(), w_off, M, N, W, ww);
    int er_off = w_off + W + 6, ad_off = er_off + W;
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < W; ++j) {
        float er = cpu_sigmoid(head_out[er_off + j]);
        float ad = std::tanh(head_out[ad_off + j]);
        M[i * W + j] = std::max(-4.0f, std::min(4.0f, M[i * W + j] * (1.0f - ww[i] * er) + ww[i] * ad));
      }
    }
    cpu_ntm_address(head_out.data(), 0, M, N, W, wr);
    for (int j = 0; j < W; ++j) {
      float acc = 0.0f;
      for (int i = 0; i < N; ++i) acc += wr[i] * M[i * W + j];
      r[j] = acc;
    }

    std::copy(wr.begin(), wr.end(), wr_buf.begin() + t * N);
    std::copy(ww.begin(), ww.end(), ww_buf.begin() + t * N);
    mem_buf.insert(mem_buf.end(), M.begin(), M.end());

    float mv = m_ptr[t];
    for (int o = 0; o < O; ++o) {
      float acc = w[off_bo + o];
      for (int j = 0; j < H; ++j) acc += h[j] * w[off_wo + j * O + o];
      for (int j = 0; j < W; ++j) acc += r[j] * w[off_wo + (H + j) * O + o];
      float pred = cpu_sigmoid(acc);
      outs_buf[t * O + o] = pred;
      if (mv > 0.0f) {
        float diff = pred - t_ptr[t * O + o];
        mse_sum += mv * diff * diff;
        bit_ok += mv * (((pred > 0.5f) == (t_ptr[t * O + o] > 0.5f)) ? 1.0f : 0.0f);
        mask_sum += mv;
      }
    }
  }
  float denom = std::max(1.0f, mask_sum);
  return NtmEpisodeTrace{
      mx::array(outs_buf.data(), {T, O}, mx::float32),
      mx::array(wr_buf.data(), {T, N}, mx::float32),
      mx::array(ww_buf.data(), {T, N}, mx::float32),
      mx::array(mem_buf.data(), {T + 1, N, W}, mx::float32),
      mse_sum / denom,
      bit_ok / denom,
  };
}

} // namespace mane
