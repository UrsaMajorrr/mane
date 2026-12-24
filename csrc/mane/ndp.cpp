#include "mane/ndp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mane {

namespace {

void validate_gca_config(const GcaConfig& cfg) {
  if (cfg.node_dim <= 0 || cfg.hidden_dim <= 0) {
    throw std::invalid_argument("GcaConfig: node_dim and hidden_dim must be > 0");
  }
  if (cfg.fire_rate <= 0.0f || cfg.fire_rate > 1.0f) {
    throw std::invalid_argument("GcaConfig: fire_rate must be in (0, 1]");
  }
  if (cfg.state_clamp <= 0.0f) {
    throw std::invalid_argument("GcaConfig: state_clamp must be > 0");
  }
}

void validate_ndp_config(const NdpConfig& cfg) {
  if (cfg.num_inputs <= 0 || cfg.num_outputs <= 0) {
    throw std::invalid_argument("NdpConfig: num_inputs and num_outputs must be > 0");
  }
  if (cfg.init_nodes < cfg.num_inputs + cfg.num_outputs) {
    throw std::invalid_argument("NdpConfig: init_nodes must be >= num_inputs + num_outputs");
  }
  if (cfg.max_nodes < cfg.init_nodes) {
    throw std::invalid_argument("NdpConfig: max_nodes must be >= init_nodes");
  }
  if (cfg.node_dim <= 0 || cfg.hidden_dim <= 0 || cfg.dev_steps < 0 || cfg.recurrent_steps <= 0) {
    throw std::invalid_argument("NdpConfig: invalid node_dim, hidden_dim, dev_steps, or recurrent_steps");
  }
}

// Helper: batched 2-layer MLP on (P, M, d_in) with per-genome weights packed at `off` in `params (P, total_p)`.
// Returns `(out (P, M, d_out), next_off)`.
std::pair<mx::array, int> batched_mlp2(
    const mx::array& x,       // (P, M, d_in)
    const mx::array& params,  // (P, total_p)
    int off,
    int d_in,
    int hid,
    int d_out,
    bool use_relu = false) {
  int P = params.shape(0);
  auto W1 = mx::reshape(mx::slice(params, {0, off}, {P, off + d_in * hid}), {P, d_in, hid});
  off += d_in * hid;
  auto b1 = mx::reshape(mx::slice(params, {0, off}, {P, off + hid}), {P, 1, hid});
  off += hid;
  auto W2 = mx::reshape(mx::slice(params, {0, off}, {P, off + hid * d_out}), {P, hid, d_out});
  off += hid * d_out;
  auto b2 = mx::reshape(mx::slice(params, {0, off}, {P, off + d_out}), {P, 1, d_out});
  off += d_out;

  auto pre = mx::matmul(x, W1) + b1;
  auto h = use_relu ? mx::maximum(mx::array(0.0f, mx::float32), pre) : mx::tanh(pre);
  auto y = mx::matmul(h, W2) + b2;
  return {y, off};
}

int mlp2_count(int d_in, int hid, int d_out) {
  return d_in * hid + hid + hid * d_out + d_out;
}

mx::array normalize_adj(const mx::array& adj, int agg_mode) {
  auto a = mx::astype(adj, mx::float32);
  if (agg_mode == 1) return a;
  auto deg = mx::maximum(mx::array(1.0f, mx::float32), mx::sum(mx::abs(a), -1, true));
  return a / deg;
}

} // namespace

// ============================================================================
// 1. Graph Cellular Automata (GCA)
// ============================================================================

int gca_num_params(const GcaConfig& config) {
  validate_gca_config(config);
  return mlp2_count(2 * config.node_dim, config.hidden_dim, config.node_dim);
}

mx::array gca_step(
    const mx::array& node_states,
    const mx::array& adj,
    const mx::array& params,
    const GcaConfig& config,
    const mx::array& rng_key) {
  validate_gca_config(config);
  if (node_states.ndim() != 3 || node_states.shape(2) != config.node_dim) {
    throw std::invalid_argument("gca_step: node_states must have shape (B, N, node_dim)");
  }
  int B = node_states.shape(0), N = node_states.shape(1), C = config.node_dim;
  int expected_p = gca_num_params(config);

  mx::array a_batch = adj;
  if (adj.ndim() == 2) {
    if (adj.shape(0) != N || adj.shape(1) != N) {
      throw std::invalid_argument("gca_step: 2D adj must have shape (N, N)");
    }
    a_batch = mx::broadcast_to(mx::expand_dims(adj, 0), {B, N, N});
  } else if (adj.ndim() != 3 || adj.shape(0) != B || adj.shape(1) != N || adj.shape(2) != N) {
    throw std::invalid_argument("gca_step: 3D adj must have shape (B, N, N)");
  }

  auto h = mx::astype(node_states, mx::float32);
  auto a_norm = normalize_adj(a_batch, config.agg_mode);
  auto msg = mx::matmul(a_norm, h);                // (B, N, C)
  auto inp = mx::concatenate({h, msg}, 2);         // (B, N, 2*C)

  mx::array dx = mx::zeros({B, N, C}, mx::float32);
  if (params.ndim() == 1) {
    if (params.shape(0) != expected_p) {
      throw std::invalid_argument("gca_step: params length mismatch");
    }
    auto p = mx::astype(params, mx::float32);
    int hid = config.hidden_dim, d_in = 2 * C, off = 0;
    auto W1 = mx::reshape(mx::slice(p, {off}, {off + d_in * hid}), {d_in, hid});
    off += d_in * hid;
    auto b1 = mx::slice(p, {off}, {off + hid});
    off += hid;
    auto W2 = mx::reshape(mx::slice(p, {off}, {off + hid * C}), {hid, C});
    off += hid * C;
    auto b2 = mx::slice(p, {off}, {off + C});
    dx = mx::matmul(mx::tanh(mx::matmul(inp, W1) + b1), W2) + b2;
  } else if (params.ndim() == 2 && params.shape(0) == B && params.shape(1) == expected_p) {
    auto p = mx::astype(params, mx::float32);
    dx = batched_mlp2(inp, p, 0, 2 * C, config.hidden_dim, C, /*use_relu=*/false).first;
  } else {
    throw std::invalid_argument("gca_step: params must have shape (num_params,) or (B, num_params)");
  }

  if (config.fire_rate < 0.999999f) {
    auto u = mx::random::uniform(0.0f, 1.0f, {B, N, 1}, mx::float32, rng_key);
    auto fire = mx::astype(mx::less(u, mx::array(config.fire_rate, mx::float32)), mx::float32);
    dx = dx * fire;
  }

  return mx::clip(
      h + mx::array(config.step_size, mx::float32) * dx,
      mx::array(-config.state_clamp, mx::float32),
      mx::array(config.state_clamp, mx::float32));
}

mx::array gca_rollout(
    const mx::array& node_states,
    const mx::array& adj,
    const mx::array& params,
    int steps,
    const GcaConfig& config,
    const mx::array& rng_key) {
  if (steps < 0) throw std::invalid_argument("gca_rollout: steps must be >= 0");
  auto cur = mx::astype(node_states, mx::float32);
  auto k = rng_key;
  for (int t = 0; t < steps; ++t) {
    auto ks = mx::random::split(k);
    k = ks.first;
    cur = gca_step(cur, adj, params, config, ks.second);
  }
  return cur;
}

// ============================================================================
// 2. Neural Developmental Programs (Najarro, Sudhakaran & Risi, 2023)
// ============================================================================

int ndp_num_params(const NdpConfig& config) {
  validate_ndp_config(config);
  int C = config.node_dim;
  int H = config.hidden_dim;
  int p_msg = mlp2_count(2 * C, H, C);     // GCA local message-update network
  int p_mit = mlp2_count(C, H, 1);         // Mitosis / cell-division gate
  int p_chd = mlp2_count(C, H, C);         // Child cell state differentiation network
  int p_edg = mlp2_count(2 * C, H, 1);     // Synapse weight network f_edge(h_i, h_j)
  int p_bia = C + 1;                       // Linear node bias readout h_i -> b_i
  return p_msg + p_mit + p_chd + p_edg + p_bia;
}

namespace {

// Decode pairwise synaptic weights W_ij = scale * tanh(f_edge(h_i, h_j)) for all (i, j) pairs:
//   states: (P, N, C) -> W: (P, N, N)
mx::array decode_synapse_weights(
    const mx::array& states,
    const mx::array& params,
    int edge_off,
    const NdpConfig& cfg) {
  int P = states.shape(0), N = states.shape(1), C = cfg.node_dim;
  auto hi = mx::broadcast_to(mx::expand_dims(states, 2), {P, N, N, C});
  auto hj = mx::broadcast_to(mx::expand_dims(states, 1), {P, N, N, C});
  auto pairs = mx::reshape(mx::concatenate({hi, hj}, 3), {P, N * N, 2 * C});
  auto raw = batched_mlp2(pairs, params, edge_off, 2 * C, cfg.hidden_dim, 1, false).first;
  auto W = mx::array(cfg.weight_scale, mx::float32) * mx::tanh(mx::reshape(raw, {P, N, N}));
  // Zero self-loops on diagonal
  auto no_self = mx::astype(mx::logical_not(mx::eye(N, mx::bool_)), mx::float32);
  return W * no_self;
}

} // namespace

NdpGrownGraph ndp_grow(
    const mx::array& params,
    const NdpConfig& config,
    const mx::array& rng_key) {
  validate_ndp_config(config);
  int expected = ndp_num_params(config);
  if (params.ndim() != 2 || params.shape(0) <= 0 || params.shape(1) != expected) {
    throw std::invalid_argument(
        "ndp_grow: params must have shape (popsize > 0, " + std::to_string(expected) + ")");
  }
  int P = params.shape(0);
  int N = config.max_nodes;
  int N0 = config.init_nodes;
  int C = config.node_dim;
  int H = config.hidden_dim;
  auto p_arr = mx::contiguous(mx::astype(params, mx::float32));

  int off_msg = 0;
  int off_mit = off_msg + mlp2_count(2 * C, H, C);
  int off_chd = off_mit + mlp2_count(C, H, 1);
  int off_edg = off_chd + mlp2_count(C, H, C);
  int off_bia = off_edg + mlp2_count(2 * C, H, 1);

  // Seed initial morphogen states (P, N, C):
  //   - Sensory nodes [0..num_inputs-1]: unique phase-encoded morphogen + channel 0 = +1
  //   - Motor nodes [num_inputs..num_inputs+num_outputs-1]: channel 1 = +1
  //   - Initial interneurons [num_inputs+num_outputs..N0-1]: channel 2 = +1
  std::vector<float> init_h(static_cast<size_t>(N * C), 0.0f);
  std::vector<float> init_mask(static_cast<size_t>(N), 0.0f);
  std::vector<float> init_adj(static_cast<size_t>(N * N), 0.0f);
  for (int i = 0; i < N0; ++i) {
    init_mask[static_cast<size_t>(i)] = 1.0f;
    float phase = 6.2831853f * static_cast<float>(i) / static_cast<float>(std::max(1, N0));
    if (i < config.num_inputs) {
      init_h[static_cast<size_t>(i * C + 0)] = 1.0f;
    } else if (i < config.num_inputs + config.num_outputs) {
      if (C > 1) init_h[static_cast<size_t>(i * C + 1)] = 1.0f;
      else init_h[static_cast<size_t>(i * C + 0)] = -1.0f;
    } else {
      if (C > 2) init_h[static_cast<size_t>(i * C + 2)] = 1.0f;
    }
    for (int c = 3; c < C; ++c) {
      init_h[static_cast<size_t>(i * C + c)] =
          0.5f * ((c % 2 == 0) ? std::sin(phase * static_cast<float>(c - 2))
                               : std::cos(phase * static_cast<float>(c - 2)));
    }
    for (int j = 0; j < N0; ++j) {
      if (i != j) init_adj[static_cast<size_t>(i * N + j)] = 1.0f;
    }
  }

  auto states = mx::broadcast_to(mx::array(init_h.data(), {1, N, C}, mx::float32), {P, N, C});
  auto active = mx::broadcast_to(mx::array(init_mask.data(), {1, N}, mx::float32), {P, N});
  auto adj = mx::broadcast_to(mx::array(init_adj.data(), {1, N, N}, mx::float32), {P, N, N});

  std::vector<int32_t> counts(static_cast<size_t>(P), N0);

  // Run `dev_steps` cycles of developmental morphogenesis:
  //   1) GCA local message passing over active graph
  //   2) Mitosis: active cells whose growth logit > mitosis_threshold divide into new child slots
  //   3) Update connectivity & active states
  (void)rng_key;
  for (int step = 0; step < config.dev_steps; ++step) {
    // 1. Batched GCA message passing masked strictly to live cells
    auto m_pair = mx::expand_dims(active, 2) * mx::expand_dims(active, 1);  // (P, N, N)
    auto eff_adj = adj * m_pair;
    auto a_norm = normalize_adj(eff_adj, 0);
    auto msg = mx::matmul(a_norm, states);
    auto inp = mx::concatenate({states, msg}, 2);
    auto dh = batched_mlp2(inp, p_arr, off_msg, 2 * C, H, C, false).first;
    states = mx::clip(
        (states + mx::array(config.step_size, mx::float32) * dh) * mx::expand_dims(active, 2),
        mx::array(-6.0f, mx::float32),
        mx::array(6.0f, mx::float32));

    // 2. Mitosis (cell division): compute growth logits (P, N) & differentiated child states (P, N, C)
    bool any_room = false;
    for (int p = 0; p < P; ++p) {
      if (counts[static_cast<size_t>(p)] < N) {
        any_room = true;
        break;
      }
    }
    if (any_room && config.max_divisions_per_step > 0) {
      auto mit_logits = mx::squeeze(batched_mlp2(states, p_arr, off_mit, C, H, 1, false).first, 2);  // (P, N)
      auto child_delta = mx::tanh(batched_mlp2(states, p_arr, off_chd, C, H, C, false).first);       // (P, N, C)
      auto child_cand = mx::clip(states + mx::array(0.5f, mx::float32) * child_delta,
                                 mx::array(-6.0f, mx::float32), mx::array(6.0f, mx::float32));

      auto mit_c = mx::contiguous(mit_logits);
      auto st_c = mx::contiguous(states);
      auto ch_c = mx::contiguous(child_cand);
      auto act_c = mx::contiguous(active);
      auto adj_c = mx::contiguous(adj);
      mx::eval({mit_c, st_c, ch_c, act_c, adj_c});

      const float* mp = mit_c.data<float>();
      const float* chp = ch_c.data<float>();
      std::vector<float> st_buf(st_c.data<float>(), st_c.data<float>() + static_cast<size_t>(P * N * C));
      std::vector<float> act_buf(act_c.data<float>(), act_c.data<float>() + static_cast<size_t>(P * N));
      std::vector<float> adj_buf(adj_c.data<float>(), adj_c.data<float>() + static_cast<size_t>(P * N * N));

      bool any_divided = false;
      for (int p = 0; p < P; ++p) {
        int cur_n = counts[static_cast<size_t>(p)];
        if (cur_n >= N) continue;

        // Gather active cells exceeding mitosis_threshold, sorted descending by logit
        std::vector<std::pair<float, int>> candidates;
        for (int i = 0; i < cur_n; ++i) {
          float lv = mp[static_cast<size_t>(p * N + i)];
          if (lv > config.mitosis_threshold) candidates.push_back({lv, i});
        }
        if (candidates.empty()) continue;
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        int spawned = 0;
        for (const auto& [lv, parent] : candidates) {
          if (cur_n >= N || spawned >= config.max_divisions_per_step) break;
          int child = cur_n++;
          any_divided = true;
          ++spawned;

          // Copy differentiated child state & mark live
          std::copy_n(chp + static_cast<size_t>((p * N + parent) * C), C,
                      st_buf.data() + static_cast<size_t>((p * N + child) * C));
          act_buf[static_cast<size_t>(p * N + child)] = 1.0f;

          // Inherit parent's graph neighborhood + bidirectional parent <-> child synapse!
          size_t a_base = static_cast<size_t>(p * N * N);
          for (int k = 0; k < child; ++k) {
            float w_pk = adj_buf[a_base + static_cast<size_t>(parent * N + k)];
            float w_kp = adj_buf[a_base + static_cast<size_t>(k * N + parent)];
            adj_buf[a_base + static_cast<size_t>(child * N + k)] = w_pk;
            adj_buf[a_base + static_cast<size_t>(k * N + child)] = w_kp;
          }
          adj_buf[a_base + static_cast<size_t>(parent * N + child)] = 1.0f;
          adj_buf[a_base + static_cast<size_t>(child * N + parent)] = 1.0f;
        }
        counts[static_cast<size_t>(p)] = cur_n;
      }

      if (any_divided) {
        states = mx::array(st_buf.data(), {P, N, C}, mx::float32);
        active = mx::array(act_buf.data(), {P, N}, mx::float32);
        adj = mx::array(adj_buf.data(), {P, N, N}, mx::float32);
      }
    }
  }

  // 3. Final synaptic weight & node bias decoding from grown developmental cell states
  auto m_pair = mx::expand_dims(active, 2) * mx::expand_dims(active, 1);  // (P, N, N)
  auto raw_W = decode_synapse_weights(states, p_arr, off_edg, config) * adj * m_pair;
  auto keep_edge = mx::astype(mx::greater_equal(mx::abs(raw_W), mx::array(config.edge_threshold, mx::float32)), mx::float32);
  auto weights = raw_W * keep_edge;

  auto bw = mx::reshape(mx::slice(p_arr, {0, off_bia}, {P, off_bia + C}), {P, C, 1});
  auto bb = mx::reshape(mx::slice(p_arr, {0, off_bia + C}, {P, off_bia + C + 1}), {P, 1, 1});
  auto biases = mx::squeeze(mx::matmul(states, bw) + bb, 2) * active;  // (P, N)

  return NdpGrownGraph{
      weights,
      biases,
      states,
      active,
      mx::array(counts.data(), {P}, mx::int32)};
}

mx::array ndp_forward(
    const NdpGrownGraph& grown,
    const mx::array& obs,
    const NdpConfig& config) {
  validate_ndp_config(config);
  int P = grown.weights.shape(0);
  int N = config.max_nodes;
  int n_in = config.num_inputs;
  int n_out = config.num_outputs;

  bool squeeze_b = (obs.ndim() == 2);
  mx::array x = squeeze_b ? mx::expand_dims(mx::astype(obs, mx::float32), 1)
                          : mx::astype(obs, mx::float32);
  if (x.ndim() != 3 || x.shape(0) != P || x.shape(2) != n_in) {
    throw std::invalid_argument("ndp_forward: obs must have shape (P, num_inputs) or (P, B, num_inputs)");
  }
  int B = x.shape(1);

  auto pad_rest = mx::zeros({P, B, N - n_in}, mx::float32);
  auto act = mx::concatenate({x, pad_rest}, 2);  // (P, B, N)
  auto b_exp = mx::expand_dims(grown.biases, 1);         // (P, 1, N)
  auto m_exp = mx::expand_dims(grown.active_mask, 1);    // (P, 1, N)

  // Propagate activations synchronously for `recurrent_steps` ticks, keeping sensory cells clamped
  for (int t = 0; t < config.recurrent_steps; ++t) {
    auto next = mx::tanh(mx::matmul(act, grown.weights) + b_exp) * m_exp;
    auto non_in = mx::slice(next, {0, 0, n_in}, {P, B, N});
    act = mx::concatenate({x, non_in}, 2);
  }

  auto motor = mx::slice(act, {0, 0, n_in}, {P, B, n_in + n_out});
  return squeeze_b ? mx::squeeze(motor, 1) : motor;
}

// ============================================================================
// 3. Lifelong NDP — Hebbian-Plasticity-Augmented NDP
// ============================================================================

int lifelong_ndp_num_params(const LifelongNdpConfig& config) {
  validate_ndp_config(config.ndp);
  if (config.plasticity_hidden <= 0) {
    throw std::invalid_argument("LifelongNdpConfig: plasticity_hidden must be > 0");
  }
  int C = config.ndp.node_dim;
  return ndp_num_params(config.ndp) + mlp2_count(2 * C, config.plasticity_hidden, 5);
}

LifelongNdpGrown lifelong_ndp_grow(
    const mx::array& params,
    const LifelongNdpConfig& config,
    const mx::array& rng_key) {
  int expected = lifelong_ndp_num_params(config);
  if (params.ndim() != 2 || params.shape(0) <= 0 || params.shape(1) != expected) {
    throw std::invalid_argument(
        "lifelong_ndp_grow: params must have shape (popsize > 0, " + std::to_string(expected) + ")");
  }
  int P = params.shape(0);
  int ndp_p = ndp_num_params(config.ndp);
  int N = config.ndp.max_nodes;
  int C = config.ndp.node_dim;

  auto p_arr = mx::contiguous(mx::astype(params, mx::float32));
  auto ndp_w = mx::slice(p_arr, {0, 0}, {P, ndp_p});
  auto grown = ndp_grow(ndp_w, config.ndp, rng_key);

  // Decode per-synapse ABCD + eta Hebbian plasticity coefficients from grown developmental states (h_i, h_j)
  auto hi = mx::broadcast_to(mx::expand_dims(grown.node_states, 2), {P, N, N, C});
  auto hj = mx::broadcast_to(mx::expand_dims(grown.node_states, 1), {P, N, N, C});
  auto pairs = mx::reshape(mx::concatenate({hi, hj}, 3), {P, N * N, 2 * C});
  auto raw = batched_mlp2(pairs, p_arr, ndp_p, 2 * C, config.plasticity_hidden, 5, false).first;
  raw = mx::reshape(raw, {P, N, N, 5});

  auto abcd = mx::tanh(mx::slice(raw, {0, 0, 0, 0}, {P, N, N, 4}));  // in [-1, 1]
  auto eta = mx::array(config.eta_scale, mx::float32) *
             mx::sigmoid(mx::slice(raw, {0, 0, 0, 4}, {P, N, N, 5}));  // in [0, eta_scale]
  auto m_pair = mx::expand_dims(mx::expand_dims(grown.active_mask, 2) * mx::expand_dims(grown.active_mask, 1), 3);
  auto no_self = mx::reshape(mx::astype(mx::logical_not(mx::eye(N, mx::bool_)), mx::float32), {1, N, N, 1});
  auto hebb = mx::concatenate({abcd, eta}, 3) * m_pair * no_self;

  return LifelongNdpGrown{std::move(grown), hebb};
}

std::pair<mx::array, mx::array> lifelong_ndp_step(
    const mx::array& weights,
    const mx::array& biases,
    const mx::array& active_mask,
    const mx::array& hebb_coeffs,
    const mx::array& obs,
    const LifelongNdpConfig& config,
    const std::optional<mx::array>& reward) {
  validate_ndp_config(config.ndp);
  int P = weights.shape(0);
  int N = config.ndp.max_nodes;
  int n_in = config.ndp.num_inputs;
  int n_out = config.ndp.num_outputs;
  if (obs.ndim() != 2 || obs.shape(0) != P || obs.shape(1) != n_in) {
    throw std::invalid_argument("lifelong_ndp_step: obs must have shape (P, num_inputs)");
  }

  auto w = mx::astype(weights, mx::float32);
  auto b = mx::astype(biases, mx::float32);
  auto m = mx::astype(active_mask, mx::float32);
  auto x = mx::astype(obs, mx::float32);

  // 1. Forward propagation through plastic grown network
  auto act = mx::concatenate({x, mx::zeros({P, N - n_in}, mx::float32)}, 1);  // (P, N)
  mx::array pre = act;
  for (int t = 0; t < config.ndp.recurrent_steps; ++t) {
    pre = act;
    auto post = mx::tanh(mx::squeeze(mx::matmul(mx::expand_dims(act, 1), w), 1) + b) * m;
    act = mx::concatenate({x, mx::slice(post, {0, n_in}, {P, N})}, 1);
  }
  auto motor = mx::slice(act, {0, n_in}, {P, n_in + n_out});

  // 2. Local per-synapse ABCD Hebbian plasticity update (optionally 3-factor reward-modulated!):
  //    dW_ij = mod * eta_ij * (A_ij * pre_i * post_j + B_ij * pre_i + C_ij * post_j + D_ij)
  auto A = mx::slice(hebb_coeffs, {0, 0, 0, 0}, {P, N, N, 1});
  auto B = mx::slice(hebb_coeffs, {0, 0, 0, 1}, {P, N, N, 2});
  auto C = mx::slice(hebb_coeffs, {0, 0, 0, 2}, {P, N, N, 3});
  auto D = mx::slice(hebb_coeffs, {0, 0, 0, 3}, {P, N, N, 4});
  auto eta = mx::slice(hebb_coeffs, {0, 0, 0, 4}, {P, N, N, 5});

  auto pre_i = mx::reshape(pre, {P, N, 1, 1});
  auto post_j = mx::reshape(act, {P, 1, N, 1});
  auto dw = mx::squeeze(eta * (A * pre_i * post_j + B * pre_i + C * post_j + D), 3);  // (P, N, N)

  if (config.modulate_by_reward && reward.has_value()) {
    auto r = mx::reshape(mx::astype(reward.value(), mx::float32), {P, 1, 1});
    dw = dw * r;
  }

  auto m_pair = mx::expand_dims(m, 2) * mx::expand_dims(m, 1);
  auto no_self = mx::astype(mx::logical_not(mx::eye(N, mx::bool_)), mx::float32);
  auto next_w = mx::clip(
      w + dw * m_pair * no_self,
      mx::array(-config.weight_clamp, mx::float32),
      mx::array(config.weight_clamp, mx::float32));
  return {motor, next_w};
}

} // namespace mane
