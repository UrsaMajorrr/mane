#include "mane/es_hyperneat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mane {

namespace {

inline float apply_cppn_act(float x, NeatActivation act) {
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

// Fast, zero-allocation compiled CSR representation of a single CPPN genome for
// evaluating thousands of quadtree queries in microseconds purely in C++.
struct FastCppn {
  int num_inputs = 0;
  int num_outputs = 0;
  int n_total = 0;
  float node_bias[128];
  NeatActivation node_act[128];
  int edge_start[128];
  int edge_end[128];
  std::vector<int> edge_src;
  std::vector<float> edge_weight;

  void compile(const NeatGenome& g, int expected_in) {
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

    if (n_in != expected_in) {
      throw std::invalid_argument(
          "ES-HyperNEAT CPPN num_inputs (" + std::to_string(n_in) +
          ") does not match expected query dim (" + std::to_string(expected_in) + ")");
    }
    if (n_out < 1) {
      throw std::invalid_argument("ES-HyperNEAT CPPN must have at least 1 output");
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
        if (!placed[h] && indeg[h] == 0) {
          pick = h;
          break;
        }
      }
      if (pick < 0) {
        for (int h = 0; h < n_hid; ++h) {
          if (!placed[h]) {
            pick = h;
            break;
          }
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

  inline float query(float x1, float y1, float x2, float y2, bool include_dist) const {
    float act[128];
    act[0] = x1;
    act[1] = y1;
    act[2] = x2;
    act[3] = y2;
    if (include_dist) {
      float dx = x1 - x2;
      float dy = y1 - y2;
      act[4] = std::sqrt(dx * dx + dy * dy);
    }
    for (int n = num_inputs; n < n_total; ++n) {
      float sum = node_bias[n];
      int e0 = edge_start[n];
      int e1 = edge_end[n];
      for (int e = e0; e < e1; ++e) {
        sum += edge_weight[static_cast<size_t>(e)] * act[edge_src[static_cast<size_t>(e)]];
      }
      act[n] = apply_cppn_act(sum, node_act[n]);
    }
    return act[n_total - num_outputs];
  }
};

// Arena-allocated adaptive quadtree node (zero per-node heap churn + O(1) cached variance!)
struct QuadNode {
  float cx = 0.0f;
  float cy = 0.0f;
  float half_w = 1.0f;
  float w = 0.0f;
  int depth = 0;
  int child[4] = {-1, -1, -1, -1};  // indices into QuadTree::nodes
  int leaf_cnt = 1;
  float leaf_mean = 0.0f;
  float leaf_m2 = 0.0f;

  bool is_leaf() const { return child[0] < 0; }
};

struct QuadTree {
  std::vector<QuadNode> nodes;
  std::vector<int> bfs_q;

  void reset() {
    nodes.clear();
    if (nodes.capacity() < 256) nodes.reserve(256);
    nodes.push_back(QuadNode{0.0f, 0.0f, 1.0f, 0.0f, 0, {-1, -1, -1, -1}, 1, 0.0f, 0.0f});
  }

  inline float cached_variance(int idx) const {
    const auto& nd = nodes[static_cast<size_t>(idx)];
    return (nd.leaf_cnt > 1) ? (nd.leaf_m2 / static_cast<float>(nd.leaf_cnt)) : 0.0f;
  }

  // Exact bottom-up Chan/Welford variance aggregation across all subtrees in O(nodes)
  void compute_subtree_variances() {
    for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i) {
      auto& nd = nodes[static_cast<size_t>(i)];
      if (nd.is_leaf()) {
        nd.leaf_cnt = 1;
        nd.leaf_mean = nd.w;
        nd.leaf_m2 = 0.0f;
        continue;
      }
      int cnt = 0;
      float mean = 0.0f;
      float m2 = 0.0f;
      for (int c = 0; c < 4; ++c) {
        const auto& ch = nodes[static_cast<size_t>(nd.child[c])];
        if (cnt == 0) {
          cnt = ch.leaf_cnt;
          mean = ch.leaf_mean;
          m2 = ch.leaf_m2;
        } else {
          int next_cnt = cnt + ch.leaf_cnt;
          float delta = ch.leaf_mean - mean;
          float frac = static_cast<float>(ch.leaf_cnt) / static_cast<float>(next_cnt);
          mean += delta * frac;
          m2 += ch.leaf_m2 + delta * delta * (static_cast<float>(cnt) * frac);
          cnt = next_cnt;
        }
      }
      nd.leaf_cnt = cnt;
      nd.leaf_mean = mean;
      nd.leaf_m2 = m2;
    }
  }

  void subdivide_and_init(
      const FastCppn& cppn,
      float ax,
      float ay,
      bool outgoing,
      const ESHyperNeatConfig& cfg) {
    reset();
    bfs_q.clear();
    bfs_q.push_back(0);
    size_t q_head = 0;

    static constexpr float kOx[4] = {-0.5f, 0.5f, -0.5f, 0.5f};
    static constexpr float kOy[4] = {-0.5f, -0.5f, 0.5f, 0.5f};

    while (q_head < bfs_q.size()) {
      int cur = bfs_q[q_head++];

      float cx = nodes[static_cast<size_t>(cur)].cx;
      float cy = nodes[static_cast<size_t>(cur)].cy;
      float hw = nodes[static_cast<size_t>(cur)].half_w;
      int depth = nodes[static_cast<size_t>(cur)].depth;

      float child_hw = hw * 0.5f;
      int first_child = static_cast<int>(nodes.size());
      float vals[4];
      for (int c = 0; c < 4; ++c) {
        float ncx = cx + kOx[c] * hw;
        float ncy = cy + kOy[c] * hw;
        float val = outgoing
                        ? cppn.query(ax, ay, ncx, ncy, cfg.include_distance)
                        : cppn.query(ncx, ncy, ax, ay, cfg.include_distance);
        vals[c] = val;
        nodes.push_back(QuadNode{ncx, ncy, child_hw, val, depth + 1, {-1, -1, -1, -1}, 1, val, 0.0f});
      }
      for (int c = 0; c < 4; ++c) {
        nodes[static_cast<size_t>(cur)].child[c] = first_child + c;
      }

      bool need_sub = (depth + 1 < cfg.initial_depth);
      if (!need_sub && depth + 1 < cfg.max_depth) {
        // Variance of the 4 newly-created leaf children directly in registers (zero recursion!)
        float mean4 = 0.25f * (vals[0] + vals[1] + vals[2] + vals[3]);
        float var4 = 0.25f * ((vals[0] - mean4) * (vals[0] - mean4) +
                              (vals[1] - mean4) * (vals[1] - mean4) +
                              (vals[2] - mean4) * (vals[2] - mean4) +
                              (vals[3] - mean4) * (vals[3] - mean4));
        need_sub = (var4 > cfg.division_threshold);
      }
      if (need_sub) {
        for (int c = 0; c < 4; ++c) {
          bfs_q.push_back(first_child + c);
        }
      }
    }
    compute_subtree_variances();
  }

  struct ExtractedLink {
    float x = 0.0f;
    float y = 0.0f;
    float raw_w = 0.0f;
  };

  void prune_and_extract(
      int cur,
      const FastCppn& cppn,
      float ax,
      float ay,
      bool outgoing,
      const ESHyperNeatConfig& cfg,
      std::vector<ExtractedLink>& links,
      std::vector<ESQuadRect>* rects) const {
    const auto& nd = nodes[static_cast<size_t>(cur)];
    if (nd.is_leaf()) return;

    for (int c = 0; c < 4; ++c) {
      int ch_idx = nd.child[c];
      const auto& ch = nodes[static_cast<size_t>(ch_idx)];
      if (ch.is_leaf() ||
          (ch.depth >= cfg.initial_depth && cached_variance(ch_idx) <= cfg.variance_threshold)) {
        if (rects) {
          rects->push_back(ESQuadRect{ch.cx, ch.cy, ch.half_w, ch.w, ch.depth});
        }
        // Fast reject below weight_threshold BEFORE running 4 extra neighbor CPPN queries!
        if (std::abs(ch.w) < cfg.weight_threshold) {
          continue;
        }
        bool pass_band = true;
        if (cfg.band_threshold > 0.0f) {
          // Risi & Stanley (2012) band pruning: compare cell value against its 4 spatial neighbors
          float step = ch.half_w * 2.0f;
          auto qfn = [&](float tx, float ty) -> float {
            return outgoing
                       ? cppn.query(ax, ay, tx, ty, cfg.include_distance)
                       : cppn.query(tx, ty, ax, ay, cfg.include_distance);
          };
          float d_left = std::abs(ch.w - qfn(ch.cx - step, ch.cy));
          float d_right = std::abs(ch.w - qfn(ch.cx + step, ch.cy));
          float d_down = std::abs(ch.w - qfn(ch.cx, ch.cy - step));
          float d_up = std::abs(ch.w - qfn(ch.cx, ch.cy + step));
          float band = std::max(std::min(d_left, d_right), std::min(d_down, d_up));
          pass_band = (band >= cfg.band_threshold);
        }
        if (pass_band) {
          links.push_back(ExtractedLink{ch.cx, ch.cy, ch.w});
        }
      } else {
        prune_and_extract(ch_idx, cppn, ax, ay, outgoing, cfg, links, rects);
      }
    }
  }
};

inline uint64_t coord_key(float x, float y) {
  int32_t ix = static_cast<int32_t>(std::lround(x * 10000.0f));
  int32_t iy = static_cast<int32_t>(std::lround(y * 10000.0f));
  return (static_cast<uint64_t>(static_cast<uint32_t>(ix)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(iy));
}

inline float express_weight(float raw, const ESHyperNeatConfig& cfg) {
  float mag = std::abs(raw);
  if (mag < cfg.weight_threshold) return 0.0f;
  float denom = (cfg.weight_threshold < 0.9999f) ? (1.0f - cfg.weight_threshold) : 1.0f;
  float rescaled = (mag - cfg.weight_threshold) / denom;
  return (raw >= 0.0f ? rescaled : -rescaled) * cfg.weight_scale;
}

void validate_es_config_and_coords(
    const mx::array& input_coords,
    const mx::array& output_coords,
    const ESHyperNeatConfig& cfg) {
  if (input_coords.ndim() != 2 || input_coords.shape(0) <= 0 || input_coords.shape(1) != 2) {
    throw std::invalid_argument("ES-HyperNEAT: input_coords must have shape (num_inputs > 0, 2)");
  }
  if (output_coords.ndim() != 2 || output_coords.shape(0) <= 0 || output_coords.shape(1) != 2) {
    throw std::invalid_argument("ES-HyperNEAT: output_coords must have shape (num_outputs > 0, 2)");
  }
  if (cfg.initial_depth < 1 || cfg.max_depth < cfg.initial_depth || cfg.max_depth > 6) {
    throw std::invalid_argument("ES-HyperNEAT: require 1 <= initial_depth <= max_depth <= 6");
  }
  if (cfg.iteration_level < 1 || cfg.iteration_level > 4) {
    throw std::invalid_argument("ES-HyperNEAT: iteration_level must be in [1, 4]");
  }
  if (cfg.max_hidden_nodes < 0 || cfg.max_conns <= 0) {
    throw std::invalid_argument("ES-HyperNEAT: max_hidden_nodes >= 0 and max_conns > 0 required");
  }
  int n_io = input_coords.shape(0) + output_coords.shape(0);
  if (n_io + cfg.max_hidden_nodes > 128) {
    throw std::invalid_argument(
        "ES-HyperNEAT: num_inputs + num_outputs + max_hidden_nodes must be <= 128 for Metal GPU kernel");
  }
  if (cfg.weight_threshold < 0.0f || cfg.weight_threshold >= 1.0f) {
    throw std::invalid_argument("ES-HyperNEAT: weight_threshold must be in [0, 1)");
  }
}

ESSubstratePhenotype develop_single_impl(
    const NeatGenome& cppn_genome,
    const std::vector<std::pair<float, float>>& in_pts,
    const std::vector<std::pair<float, float>>& out_pts,
    const ESHyperNeatConfig& cfg,
    bool record_quadtree,
    QuadTree& qt) {
  int expected_in = cfg.include_distance ? 5 : 4;
  FastCppn cppn;
  cppn.compile(cppn_genome, expected_in);

  int n_in = static_cast<int>(in_pts.size());
  int n_out = static_cast<int>(out_pts.size());

  // Discovered hidden neurons indexed [0 .. H-1], each tagged with discovery wave `level`
  // so connections strictly flow input (level 0) -> hidden (level 1..L) -> output (level L+1) (guaranteed DAG!).
  struct DiscoveredHidden {
    float x = 0.0f;
    float y = 0.0f;
    int level = 1;
    float max_in_w = 0.0f;
    uint64_t queried_in_mask = 0;
  };
  struct RawEdge {
    int src_kind;  // 0=input, 1=hidden
    int src_idx;
    int dst_kind;  // 1=hidden, 2=output
    int dst_idx;
    float weight;
  };

  std::vector<DiscoveredHidden> hidden;
  std::unordered_map<uint64_t, int> coord_to_hidden;
  // Also reserve input & output coordinates so we don't place hidden neurons directly on top of I/O
  std::unordered_map<uint64_t, int> io_coords;
  for (int i = 0; i < n_in; ++i) io_coords[coord_key(in_pts[static_cast<size_t>(i)].first, in_pts[static_cast<size_t>(i)].second)] = i;
  for (int o = 0; o < n_out; ++o) io_coords[coord_key(out_pts[static_cast<size_t>(o)].first, out_pts[static_cast<size_t>(o)].second)] = o;

  std::vector<RawEdge> raw_edges;
  std::vector<ESQuadRect> recorded_rects;
  std::vector<QuadTree::ExtractedLink> links;
  links.reserve(64);

  // Phase 1: Input -> Hidden (level 1)
  for (int i = 0; i < n_in; ++i) {
    float ix = in_pts[static_cast<size_t>(i)].first;
    float iy = in_pts[static_cast<size_t>(i)].second;
    qt.subdivide_and_init(cppn, ix, iy, true, cfg);
    links.clear();
    // Record quadtree rects for the first input neuron (clean visualization without overdraw)
    std::vector<ESQuadRect>* rec_ptr = (record_quadtree && i == 0) ? &recorded_rects : nullptr;
    qt.prune_and_extract(0, cppn, ix, iy, true, cfg, links, rec_ptr);

    for (const auto& lk : links) {
      float w = express_weight(lk.raw_w, cfg);
      if (w == 0.0f) continue;
      uint64_t ck = coord_key(lk.x, lk.y);
      if (io_coords.find(ck) != io_coords.end()) continue;
      auto it = coord_to_hidden.find(ck);
      int h_idx = -1;
      if (it == coord_to_hidden.end()) {
        h_idx = static_cast<int>(hidden.size());
        coord_to_hidden.emplace(ck, h_idx);
        hidden.push_back(DiscoveredHidden{lk.x, lk.y, 1, std::abs(w), 0});
      } else {
        h_idx = it->second;
        if (std::abs(w) > hidden[static_cast<size_t>(h_idx)].max_in_w) {
          hidden[static_cast<size_t>(h_idx)].max_in_w = std::abs(w);
        }
      }
      if (i < 64) {
        hidden[static_cast<size_t>(h_idx)].queried_in_mask |= (uint64_t{1} << i);
      }
      raw_edges.push_back(RawEdge{0, i, 1, h_idx, w});
    }
  }

  // Symmetrically evaluate CPPN receptive fields from all inputs to every quadtree-discovered
  // level-1 hidden neuron (skipping pairs already queried during Phase 1!).
  int num_h_lvl1 = static_cast<int>(hidden.size());
  for (int h = 0; h < num_h_lvl1; ++h) {
    float hx = hidden[static_cast<size_t>(h)].x;
    float hy = hidden[static_cast<size_t>(h)].y;
    uint64_t qmask = hidden[static_cast<size_t>(h)].queried_in_mask;
    for (int i = 0; i < n_in; ++i) {
      if (i < 64 && (qmask & (uint64_t{1} << i)) != 0) continue;
      float raw = cppn.query(
          in_pts[static_cast<size_t>(i)].first,
          in_pts[static_cast<size_t>(i)].second,
          hx,
          hy,
          cfg.include_distance);
      float w = express_weight(raw, cfg);
      if (w != 0.0f) {
        if (std::abs(w) > hidden[static_cast<size_t>(h)].max_in_w) {
          hidden[static_cast<size_t>(h)].max_in_w = std::abs(w);
        }
        raw_edges.push_back(RawEdge{0, i, 1, h, w});
      }
    }
  }

  // Phase 2: Iterative Hidden -> Hidden expansion (level 2 .. iteration_level)
  int wave_start = 0;
  int wave_end = static_cast<int>(hidden.size());
  for (int lvl = 2; lvl <= cfg.iteration_level && wave_start < wave_end; ++lvl) {
    int next_start = static_cast<int>(hidden.size());
    for (int h = wave_start; h < wave_end; ++h) {
      float hx = hidden[static_cast<size_t>(h)].x;
      float hy = hidden[static_cast<size_t>(h)].y;
      qt.subdivide_and_init(cppn, hx, hy, true, cfg);
      links.clear();
      qt.prune_and_extract(0, cppn, hx, hy, true, cfg, links, nullptr);

      for (const auto& lk : links) {
        float w = express_weight(lk.raw_w, cfg);
        if (w == 0.0f) continue;
        uint64_t ck = coord_key(lk.x, lk.y);
        if (io_coords.find(ck) != io_coords.end()) continue;
        auto it = coord_to_hidden.find(ck);
        int dst_h = -1;
        if (it == coord_to_hidden.end()) {
          dst_h = static_cast<int>(hidden.size());
          coord_to_hidden.emplace(ck, dst_h);
          hidden.push_back(DiscoveredHidden{lk.x, lk.y, lvl, std::abs(w)});
        } else {
          dst_h = it->second;
          // Enforce strict level ordering so phenotype is always a valid DAG
          if (hidden[static_cast<size_t>(dst_h)].level <= hidden[static_cast<size_t>(h)].level) {
            continue;
          }
          if (std::abs(w) > hidden[static_cast<size_t>(dst_h)].max_in_w) {
            hidden[static_cast<size_t>(dst_h)].max_in_w = std::abs(w);
          }
        }
        raw_edges.push_back(RawEdge{1, h, 1, dst_h, w});
      }
    }
    wave_start = next_start;
    wave_end = static_cast<int>(hidden.size());
  }

  // Phase 3: Hidden -> Output (query CPPN from each discovered hidden neuron to each output;
  // also optionally connect via reverse quadtree pruning or direct input->output)
  int num_h_raw = static_cast<int>(hidden.size());
  for (int o = 0; o < n_out; ++o) {
    float ox = out_pts[static_cast<size_t>(o)].first;
    float oy = out_pts[static_cast<size_t>(o)].second;
    for (int h = 0; h < num_h_raw; ++h) {
      float raw = cppn.query(
          hidden[static_cast<size_t>(h)].x,
          hidden[static_cast<size_t>(h)].y,
          ox,
          oy,
          cfg.include_distance);
      float w = express_weight(raw, cfg);
      if (w != 0.0f) {
        raw_edges.push_back(RawEdge{1, h, 2, o, w});
      }
    }
    if (cfg.allow_direct_connections) {
      for (int i = 0; i < n_in; ++i) {
        float raw = cppn.query(
            in_pts[static_cast<size_t>(i)].first,
            in_pts[static_cast<size_t>(i)].second,
            ox,
            oy,
            cfg.include_distance);
        float w = express_weight(raw, cfg);
        if (w != 0.0f) {
          raw_edges.push_back(RawEdge{0, i, 2, o, w});
        }
      }
    }
  }

  // Phase 4: Prune dead-end hidden nodes (keep only hidden nodes that lie on a path
  // from at least one input to at least one output) and cap to `max_hidden_nodes`!
  std::vector<uint8_t> fwd_reach(static_cast<size_t>(num_h_raw), 0);
  std::vector<uint8_t> bwd_reach(static_cast<size_t>(num_h_raw), 0);
  std::vector<std::vector<int>> adj_fwd(static_cast<size_t>(num_h_raw));
  std::vector<std::vector<int>> adj_bwd(static_cast<size_t>(num_h_raw));

  std::queue<int> fq, bq;
  for (const auto& e : raw_edges) {
    if (e.src_kind == 0 && e.dst_kind == 1) {
      if (!fwd_reach[static_cast<size_t>(e.dst_idx)]) {
        fwd_reach[static_cast<size_t>(e.dst_idx)] = 1;
        fq.push(e.dst_idx);
      }
    } else if (e.src_kind == 1 && e.dst_kind == 1) {
      adj_fwd[static_cast<size_t>(e.src_idx)].push_back(e.dst_idx);
      adj_bwd[static_cast<size_t>(e.dst_idx)].push_back(e.src_idx);
    } else if (e.src_kind == 1 && e.dst_kind == 2) {
      if (!bwd_reach[static_cast<size_t>(e.src_idx)]) {
        bwd_reach[static_cast<size_t>(e.src_idx)] = 1;
        bq.push(e.src_idx);
      }
    }
  }
  while (!fq.empty()) {
    int u = fq.front();
    fq.pop();
    for (int v : adj_fwd[static_cast<size_t>(u)]) {
      if (!fwd_reach[static_cast<size_t>(v)]) {
        fwd_reach[static_cast<size_t>(v)] = 1;
        fq.push(v);
      }
    }
  }
  while (!bq.empty()) {
    int v = bq.front();
    bq.pop();
    for (int u : adj_bwd[static_cast<size_t>(v)]) {
      if (!bwd_reach[static_cast<size_t>(u)]) {
        bwd_reach[static_cast<size_t>(u)] = 1;
        bq.push(u);
      }
    }
  }

  std::vector<int> active_hidden;
  active_hidden.reserve(static_cast<size_t>(num_h_raw));
  for (int h = 0; h < num_h_raw; ++h) {
    if (fwd_reach[static_cast<size_t>(h)] && bwd_reach[static_cast<size_t>(h)]) {
      active_hidden.push_back(h);
    }
  }

  // If more than max_hidden_nodes are active, keep the strongest by incoming magnitude
  if (static_cast<int>(active_hidden.size()) > cfg.max_hidden_nodes) {
    std::sort(active_hidden.begin(), active_hidden.end(), [&](int a, int b) {
      return hidden[static_cast<size_t>(a)].max_in_w > hidden[static_cast<size_t>(b)].max_in_w;
    });
    active_hidden.resize(static_cast<size_t>(cfg.max_hidden_nodes));
    // Re-sort by (level, y, x) for clean deterministic ordering
    std::sort(active_hidden.begin(), active_hidden.end(), [&](int a, int b) {
      const auto& ha = hidden[static_cast<size_t>(a)];
      const auto& hb = hidden[static_cast<size_t>(b)];
      if (ha.level != hb.level) return ha.level < hb.level;
      if (ha.y != hb.y) return ha.y < hb.y;
      return ha.x < hb.x;
    });
  }

  std::vector<int> hidden_to_node_id(static_cast<size_t>(num_h_raw), -1);
  std::vector<std::pair<float, float>> kept_hidden_coords;
  kept_hidden_coords.reserve(active_hidden.size());

  // Build canonical NeatGenome:
  //   Input IDs:  0 .. n_in - 1
  //   Output IDs: n_in .. n_in + n_out - 1
  //   Hidden IDs: n_in + n_out .. n_in + n_out + H - 1
  NeatGenome pheno;
  pheno.nodes.reserve(static_cast<size_t>(n_in + n_out) + active_hidden.size());
  for (int i = 0; i < n_in; ++i) {
    pheno.nodes.push_back(NeatNodeGene{i, NeatNodeType::Input, 0.0f, NeatActivation::Identity});
  }
  for (int o = 0; o < n_out; ++o) {
    float bias = 0.0f;
    if (cfg.query_bias) {
      float ox = out_pts[static_cast<size_t>(o)].first;
      float oy = out_pts[static_cast<size_t>(o)].second;
      bias = cppn.query(0.0f, 0.0f, ox, oy, cfg.include_distance) * cfg.bias_scale;
    }
    pheno.nodes.push_back(NeatNodeGene{n_in + o, NeatNodeType::Output, bias, cfg.output_activation});
  }
  for (size_t k = 0; k < active_hidden.size(); ++k) {
    int h = active_hidden[k];
    int32_t nid = n_in + n_out + static_cast<int32_t>(k);
    hidden_to_node_id[static_cast<size_t>(h)] = nid;
    float hx = hidden[static_cast<size_t>(h)].x;
    float hy = hidden[static_cast<size_t>(h)].y;
    kept_hidden_coords.emplace_back(hx, hy);
    float bias = 0.0f;
    if (cfg.query_bias) {
      bias = cppn.query(0.0f, 0.0f, hx, hy, cfg.include_distance) * cfg.bias_scale;
    }
    pheno.nodes.push_back(NeatNodeGene{nid, NeatNodeType::Hidden, bias, cfg.hidden_activation});
  }

  // Deduplicate and cap edges to cfg.max_conns (keeping strongest if over cap)
  struct FinalEdge {
    int32_t u;
    int32_t v;
    float w;
  };
  std::vector<FinalEdge> final_edges;
  final_edges.reserve(raw_edges.size());
  std::unordered_map<uint64_t, size_t> seen_edges;

  for (const auto& e : raw_edges) {
    int32_t u = (e.src_kind == 0) ? e.src_idx : hidden_to_node_id[static_cast<size_t>(e.src_idx)];
    int32_t v = (e.dst_kind == 2) ? (n_in + e.dst_idx) : hidden_to_node_id[static_cast<size_t>(e.dst_idx)];
    if (u < 0 || v < 0) continue;
    uint64_t ek = (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
                  static_cast<uint64_t>(static_cast<uint32_t>(v));
    auto it = seen_edges.find(ek);
    if (it == seen_edges.end()) {
      seen_edges.emplace(ek, final_edges.size());
      final_edges.push_back(FinalEdge{u, v, e.weight});
    } else {
      final_edges[it->second].w = e.weight;
    }
  }

  if (static_cast<int>(final_edges.size()) > cfg.max_conns) {
    std::sort(final_edges.begin(), final_edges.end(), [](const FinalEdge& a, const FinalEdge& b) {
      return std::abs(a.w) > std::abs(b.w);
    });
    final_edges.resize(static_cast<size_t>(cfg.max_conns));
  }

  pheno.connections.reserve(final_edges.size());
  for (size_t idx = 0; idx < final_edges.size(); ++idx) {
    pheno.connections.push_back(NeatConnGene{
        final_edges[idx].u,
        final_edges[idx].v,
        final_edges[idx].w,
        true,
        static_cast<int32_t>(idx)});
  }

  return ESSubstratePhenotype{
      std::move(pheno),
      in_pts,
      std::move(kept_hidden_coords),
      out_pts,
      std::move(recorded_rects)};
}

std::vector<std::pair<float, float>> extract_2d_coords(const mx::array& arr) {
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

} // namespace

ESSubstratePhenotype es_hyperneat_develop_genome_pts(
    const NeatGenome& cppn,
    const std::vector<std::pair<float, float>>& in_pts,
    const std::vector<std::pair<float, float>>& out_pts,
    const ESHyperNeatConfig& config,
    bool record_quadtree) {
  QuadTree qt;
  return develop_single_impl(cppn, in_pts, out_pts, config, record_quadtree, qt);
}

ESSubstratePhenotype es_hyperneat_develop_genome(
    const NeatGenome& cppn,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const ESHyperNeatConfig& config,
    bool record_quadtree) {
  validate_es_config_and_coords(input_coords, output_coords, config);
  auto in_pts = extract_2d_coords(input_coords);
  auto out_pts = extract_2d_coords(output_coords);
  return es_hyperneat_develop_genome_pts(cppn, in_pts, out_pts, config, record_quadtree);
}

NeatBatch es_hyperneat_develop_batch(
    const std::vector<NeatGenome>& cppns,
    const mx::array& input_coords,
    const mx::array& output_coords,
    const ESHyperNeatConfig& config) {
  if (cppns.empty()) {
    throw std::invalid_argument("es_hyperneat_develop_batch: cppns must not be empty");
  }
  validate_es_config_and_coords(input_coords, output_coords, config);
  auto in_pts = extract_2d_coords(input_coords);
  auto out_pts = extract_2d_coords(output_coords);

  int n_in = static_cast<int>(in_pts.size());
  int n_out = static_cast<int>(out_pts.size());
  int P = static_cast<int>(cppns.size());

  std::vector<NeatGenome> phenos(static_cast<size_t>(P));
  int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
  int num_threads = (P >= 8 && hw_threads > 1) ? std::min(P, hw_threads) : 1;

  if (num_threads <= 1) {
    QuadTree qt;
    for (int p = 0; p < P; ++p) {
      auto dev = develop_single_impl(cppns[static_cast<size_t>(p)], in_pts, out_pts, config, false, qt);
      phenos[static_cast<size_t>(p)] = std::move(dev.genome);
    }
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_threads));
    int chunk = (P + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
      int p0 = t * chunk;
      int p1 = std::min(P, p0 + chunk);
      if (p0 >= p1) break;
      workers.emplace_back([&, p0, p1]() {
        QuadTree qt;
        for (int p = p0; p < p1; ++p) {
          auto dev = develop_single_impl(cppns[static_cast<size_t>(p)], in_pts, out_pts, config, false, qt);
          phenos[static_cast<size_t>(p)] = std::move(dev.genome);
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  NeatConfig compile_cfg;
  compile_cfg.num_inputs = n_in;
  compile_cfg.num_outputs = n_out;
  compile_cfg.popsize = P;
  compile_cfg.max_nodes = n_in + n_out + config.max_hidden_nodes;
  compile_cfg.max_conns = config.max_conns;
  return neat_compile_batch(phenos, compile_cfg);
}

} // namespace mane
