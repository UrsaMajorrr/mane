#include "mane/es_maml.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mane {

int es_maml_nav_num_params(int hidden_dim) {
  // [2, H, 2] MLP with biases: W1(2*H) + b1(H) + W2(H*2) + b2(2) = 5*H + 2
  return 5 * hidden_dim + 2;
}

namespace {

inline uint32_t maml_pcg(uint32_t& s) {
  s = s * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

inline float maml_rand_u(uint32_t& s) {
  return static_cast<float>(maml_pcg(s) & 0x00FFFFFFu) / 16777216.0f;
}

inline float maml_rand_n(uint32_t& s) {
  float u1 = std::max(1e-6f, maml_rand_u(s));
  float u2 = maml_rand_u(s);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

// ============================================================================
// 1. Fused Metal GPU Zero-Order ES-MAML: 2D Goal Navigation (Song et al. 2020)
// ============================================================================

static constexpr const char* kEsMamlNavMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint B = uint(meta[1]);
  uint H = uint(meta[2]);
  uint D = uint(meta[3]);
  uint inner_steps = uint(meta[4]);
  uint inner_pop = uint(meta[5]);
  uint horizon = uint(meta[6]);
  uint hill_climb = uint(meta[7]);

  float inner_sigma = fmeta[0];
  float inner_lr = fmeta[1];

  if (tid >= P * B) return;
  uint p_idx = tid / B;
  uint b_idx = tid % B;

  float gx = goals[b_idx * 2u + 0u];
  float gy = goals[b_idx * 2u + 1u];

  // Max H = 24 -> D <= 122
  float theta[128];
  float cand[128];
  float grad[128];
  float best_cand[128];
  float h_act[24];

  uint base = p_idx * D;
  for (uint d = 0; d < D; ++d) theta[d] = meta_params[base + d];

  // Inline macro to evaluate a 2D navigation rollout of `w_arr` toward (gx, gy)
  // Agent observes ONLY its own position (x, y) — goal is hidden, must be discovered via rewards!
  #define EVAL_NAV(w_arr, out_ret) do { \
    float px = 0.0f, py = 0.0f; \
    float rsum = 0.0f; \
    uint off_b1 = 2u * H; \
    uint off_w2 = 3u * H; \
    uint off_b2 = 5u * H; \
    for (uint t = 0; t < horizon; ++t) { \
      for (uint j = 0; j < H; ++j) { \
        h_act[j] = tanh(px * w_arr[j] + py * w_arr[H + j] + w_arr[off_b1 + j]); \
      } \
      float ax = w_arr[off_b2 + 0u]; \
      float ay = w_arr[off_b2 + 1u]; \
      for (uint j = 0; j < H; ++j) { \
        ax += h_act[j] * w_arr[off_w2 + j * 2u + 0u]; \
        ay += h_act[j] * w_arr[off_w2 + j * 2u + 1u]; \
      } \
      float dx = 0.14f * tanh(ax); \
      float dy = 0.14f * tanh(ay); \
      px = clamp(px + dx, -1.8f, 1.8f); \
      py = clamp(py + dy, -1.8f, 1.8f); \
      float ex = px - gx; \
      float ey = py - gy; \
      float dist = sqrt(ex * ex + ey * ey + 1e-8f); \
      rsum -= dist; \
    } \
    out_ret = rsum / float(horizon); \
  } while (0)

  float pre_ret = 0.0f;
  EVAL_NAV(theta, pre_ret);

  // Antithetic zero-order ES inner adaptation loop!
  uint half_m = max(1u, inner_pop / 2u);
  uint base_seed = rng_key[0] ^ (rng_key[1] * 2654435761u) ^ (b_idx * 2246822519u) ^ 0x9e3779b9u;

  for (uint step = 0; step < inner_steps; ++step) {
    for (uint d = 0; d < D; ++d) grad[d] = 0.0f;

    float rets[64];  // supports inner_pop <= 64
    uint actual_m = min(half_m, 32u);
    float r_mean = 0.0f;
    float best_r = -1e30f;

    // Pass 1: evaluate antithetic pairs (+eps, -eps) and collect returns
    for (uint m = 0; m < actual_m; ++m) {
      uint s = base_seed ^ (step * 73856093u) ^ (m * 19349663u) ^ (p_idx * 83492791u);
      // Generate +eps
      for (uint d = 0; d < D; ++d) {
        s = s * 747796405u + 2891336453u;
        uint w1 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u1 = max(1e-6f, float(((w1 >> 22u) ^ w1) & 0x00FFFFFFu) / 16777216.0f);
        s = s * 747796405u + 2891336453u;
        uint w2 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u2 = float(((w2 >> 22u) ^ w2) & 0x00FFFFFFu) / 16777216.0f;
        float eps = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
        cand[d] = theta[d] + inner_sigma * eps;
      }
      float rp = 0.0f;
      EVAL_NAV(cand, rp);
      rets[2u * m + 0u] = rp;
      r_mean += rp;
      if (hill_climb != 0u && rp > best_r) {
        best_r = rp;
        for (uint d = 0; d < D; ++d) best_cand[d] = cand[d];
      }

      // Mirror -eps: cand_neg = 2*theta - cand_pos
      for (uint d = 0; d < D; ++d) cand[d] = 2.0f * theta[d] - cand[d];
      float rn = 0.0f;
      EVAL_NAV(cand, rn);
      rets[2u * m + 1u] = rn;
      r_mean += rn;
      if (hill_climb != 0u && rn > best_r) {
        best_r = rn;
        for (uint d = 0; d < D; ++d) best_cand[d] = cand[d];
      }
    }

    uint total_m = 2u * actual_m;
    r_mean /= float(total_m);
    float r_var = 0.0f;
    for (uint i = 0; i < total_m; ++i) {
      float diff = rets[i] - r_mean;
      r_var += diff * diff;
    }
    float inv_std = 1.0f / (sqrt(r_var / float(total_m)) + 1e-6f);

    // Pass 2: replay exact deterministic PRNG to accumulate normalized ES gradient
    for (uint m = 0; m < actual_m; ++m) {
      float wp = (rets[2u * m + 0u] - r_mean) * inv_std;
      float wn = (rets[2u * m + 1u] - r_mean) * inv_std;
      float w_diff = (wp - wn) / float(total_m);
      uint s = base_seed ^ (step * 73856093u) ^ (m * 19349663u) ^ (p_idx * 83492791u);
      for (uint d = 0; d < D; ++d) {
        s = s * 747796405u + 2891336453u;
        uint w1 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u1 = max(1e-6f, float(((w1 >> 22u) ^ w1) & 0x00FFFFFFu) / 16777216.0f);
        s = s * 747796405u + 2891336453u;
        uint w2 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u2 = float(((w2 >> 22u) ^ w2) & 0x00FFFFFFu) / 16777216.0f;
        float eps = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
        grad[d] += w_diff * eps;
      }
    }

    for (uint d = 0; d < D; ++d) {
      theta[d] = clamp(theta[d] + (inner_lr / max(1e-4f, inner_sigma)) * grad[d], -8.0f, 8.0f);
    }

    if (hill_climb != 0u) {
      float step_r = 0.0f;
      EVAL_NAV(theta, step_r);
      if (best_r > step_r) {
        for (uint d = 0; d < D; ++d) theta[d] = best_cand[d];
      }
    }
  }

  float post_ret = 0.0f;
  EVAL_NAV(theta, post_ret);
  #undef EVAL_NAV

  out_post[tid] = post_ret;
  out_pre[tid] = pre_ret;
)";

mx::fast::CustomKernelFunction& get_es_maml_nav_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_es_maml_nav",
      {"meta_params", "goals", "rng_key", "meta", "fmeta"},
      {"out_post", "out_pre"},
      kEsMamlNavMetalSource);
  return kernel;
}

float cpu_eval_nav(
    const float* w_arr,
    int H,
    float gx,
    float gy,
    int horizon,
    std::vector<float>* traj_out = nullptr) {
  float px = 0.0f, py = 0.0f;
  float rsum = 0.0f;
  int off_b1 = 2 * H, off_w2 = 3 * H, off_b2 = 5 * H;
  std::vector<float> h_act(H);
  if (traj_out) {
    traj_out->clear();
    traj_out->push_back(px);
    traj_out->push_back(py);
  }
  for (int t = 0; t < horizon; ++t) {
    for (int j = 0; j < H; ++j) {
      h_act[j] = std::tanh(px * w_arr[j] + py * w_arr[H + j] + w_arr[off_b1 + j]);
    }
    float ax = w_arr[off_b2 + 0], ay = w_arr[off_b2 + 1];
    for (int j = 0; j < H; ++j) {
      ax += h_act[j] * w_arr[off_w2 + j * 2 + 0];
      ay += h_act[j] * w_arr[off_w2 + j * 2 + 1];
    }
    px = std::max(-1.8f, std::min(1.8f, px + 0.14f * std::tanh(ax)));
    py = std::max(-1.8f, std::min(1.8f, py + 0.14f * std::tanh(ay)));
    if (traj_out) {
      traj_out->push_back(px);
      traj_out->push_back(py);
    }
    float ex = px - gx, ey = py - gy;
    rsum -= std::sqrt(ex * ex + ey * ey + 1e-8f);
  }
  return rsum / static_cast<float>(horizon);
}

// ============================================================================
// 2. Fused Metal GPU Zero-Order ES-MAML: Variable-Physics OOD CartPole
// ============================================================================

static constexpr const char* kEsMamlCartPoleMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint B = uint(meta[1]);
  uint H = uint(meta[2]);
  uint D = uint(meta[3]);
  uint inner_steps = uint(meta[4]);
  uint inner_pop = uint(meta[5]);
  uint max_steps = uint(meta[6]);

  float inner_sigma = fmeta[0];
  float inner_lr = fmeta[1];

  if (tid >= P * B) return;
  uint p_idx = tid / B;
  uint b_idx = tid % B;

  float gravity = tasks[b_idx * 4u + 0u];
  float length = tasks[b_idx * 4u + 1u];
  float wind = tasks[b_idx * 4u + 2u];
  float polarity = tasks[b_idx * 4u + 3u];

  // Max H = 20 -> D = 6*H <= 120
  float theta[128];
  float cand[128];
  float grad[128];
  float h_act[20];

  uint base = p_idx * D;
  for (uint d = 0; d < D; ++d) theta[d] = meta_params[base + d];

  const float masscart = 1.0f;
  const float masspole = 0.1f;
  const float total_mass = masspole + masscart;
  const float polemass_length = masspole * length;
  const float tau = 0.02f;
  const float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f;
  const float x_thresh = 2.4f;

  #define EVAL_CP(w_arr, ep_seed, out_ret) do { \
    uint cs = ep_seed; \
    float ru = 0.0f; \
    cs = cs * 747796405u + 2891336453u; uint _w = ((cs >> ((cs >> 28u) + 4u)) ^ cs) * 277803737u; \
    float x = (float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f - 0.5f) * 0.1f; \
    cs = cs * 747796405u + 2891336453u; _w = ((cs >> ((cs >> 28u) + 4u)) ^ cs) * 277803737u; \
    float x_dot = (float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f - 0.5f) * 0.1f; \
    cs = cs * 747796405u + 2891336453u; _w = ((cs >> ((cs >> 28u) + 4u)) ^ cs) * 277803737u; \
    float th = (float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f - 0.5f) * 0.1f; \
    cs = cs * 747796405u + 2891336453u; _w = ((cs >> ((cs >> 28u) + 4u)) ^ cs) * 277803737u; \
    float th_dot = (float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f - 0.5f) * 0.1f; \
    uint n_w1 = 4u * H; \
    float ret = 0.0f; \
    for (uint t = 0; t < max_steps; ++t) { \
      float inp[4] = { x * 0.5f, x_dot * 0.5f, th * 4.0f, th_dot * 0.5f }; \
      for (uint j = 0; j < H; ++j) { \
        float acc = 0.0f; \
        for (uint i = 0; i < 4u; ++i) acc += inp[i] * w_arr[i * H + j]; \
        h_act[j] = tanh(acc); \
      } \
      float o0 = 0.0f, o1 = 0.0f; \
      for (uint j = 0; j < H; ++j) { \
        o0 += h_act[j] * w_arr[n_w1 + j * 2u + 0u]; \
        o1 += h_act[j] * w_arr[n_w1 + j * 2u + 1u]; \
      } \
      float cmd = (o1 > o0) ? 1.0f : -1.0f; \
      float force = cmd * polarity * 10.0f + wind; \
      float cth = cos(th), sth = sin(th); \
      float tmp = (force + polemass_length * th_dot * th_dot * sth) / total_mass; \
      float thacc = (gravity * sth - cth * tmp) / (length * (4.0f / 3.0f - masspole * cth * cth / total_mass)); \
      float xacc = tmp - polemass_length * thacc * cth / total_mass; \
      x += tau * x_dot; x_dot += tau * xacc; \
      th += tau * th_dot; th_dot += tau * thacc; \
      ret += 1.0f; \
      if (fabs(x) > x_thresh || fabs(th) > theta_thresh) break; \
    } \
    out_ret = ret; \
  } while (0)

  uint base_seed = rng_key[0] ^ (rng_key[1] * 2654435761u) ^ (b_idx * 2246822519u) ^ 0x517cc1b7u;
  float pre_ret = 0.0f;
  EVAL_CP(theta, base_seed ^ 0x1111u, pre_ret);

  uint actual_m = min(max(1u, inner_pop / 2u), 32u);
  for (uint step = 0; step < inner_steps; ++step) {
    for (uint d = 0; d < D; ++d) grad[d] = 0.0f;
    float rets[64];
    float r_mean = 0.0f;
    for (uint m = 0; m < actual_m; ++m) {
      uint s = base_seed ^ (step * 73856093u) ^ (m * 19349663u) ^ (p_idx * 83492791u);
      for (uint d = 0; d < D; ++d) {
        s = s * 747796405u + 2891336453u;
        uint w1 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u1 = max(1e-6f, float(((w1 >> 22u) ^ w1) & 0x00FFFFFFu) / 16777216.0f);
        s = s * 747796405u + 2891336453u;
        uint w2 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u2 = float(((w2 >> 22u) ^ w2) & 0x00FFFFFFu) / 16777216.0f;
        float eps = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
        cand[d] = theta[d] + inner_sigma * eps;
      }
      uint ep_s = base_seed ^ (step * 99991u) ^ (m * 31337u);
      float rp = 0.0f, rn = 0.0f;
      EVAL_CP(cand, ep_s, rp);
      for (uint d = 0; d < D; ++d) cand[d] = 2.0f * theta[d] - cand[d];
      EVAL_CP(cand, ep_s, rn);
      rets[2u * m + 0u] = rp;
      rets[2u * m + 1u] = rn;
      r_mean += rp + rn;
    }
    uint total_m = 2u * actual_m;
    r_mean /= float(total_m);
    float r_var = 0.0f;
    for (uint i = 0; i < total_m; ++i) {
      float diff = rets[i] - r_mean;
      r_var += diff * diff;
    }
    float inv_std = 1.0f / (sqrt(r_var / float(total_m)) + 1e-6f);
    for (uint m = 0; m < actual_m; ++m) {
      float w_diff = ((rets[2u * m + 0u] - rets[2u * m + 1u]) * inv_std) / float(total_m);
      uint s = base_seed ^ (step * 73856093u) ^ (m * 19349663u) ^ (p_idx * 83492791u);
      for (uint d = 0; d < D; ++d) {
        s = s * 747796405u + 2891336453u;
        uint w1 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u1 = max(1e-6f, float(((w1 >> 22u) ^ w1) & 0x00FFFFFFu) / 16777216.0f);
        s = s * 747796405u + 2891336453u;
        uint w2 = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        float u2 = float(((w2 >> 22u) ^ w2) & 0x00FFFFFFu) / 16777216.0f;
        float eps = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
        grad[d] += w_diff * eps;
      }
    }
    for (uint d = 0; d < D; ++d) {
      theta[d] = clamp(theta[d] + (inner_lr / max(1e-4f, inner_sigma)) * grad[d], -8.0f, 8.0f);
    }
  }

  float post_ret = 0.0f;
  EVAL_CP(theta, base_seed ^ 0x2222u, post_ret);
  #undef EVAL_CP

  out_post[tid] = post_ret;
  out_pre[tid] = pre_ret;
)";

mx::fast::CustomKernelFunction& get_es_maml_cp_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_es_maml_cartpole",
      {"meta_params", "tasks", "rng_key", "meta", "fmeta"},
      {"out_post", "out_pre"},
      kEsMamlCartPoleMetalSource);
  return kernel;
}

float cpu_eval_cp(
    const float* w_arr,
    int H,
    float gravity,
    float length,
    float wind,
    float polarity,
    uint32_t ep_seed,
    int max_steps) {
  uint32_t cs = ep_seed;
  float x = (maml_rand_u(cs) - 0.5f) * 0.1f;
  float x_dot = (maml_rand_u(cs) - 0.5f) * 0.1f;
  float th = (maml_rand_u(cs) - 0.5f) * 0.1f;
  float th_dot = (maml_rand_u(cs) - 0.5f) * 0.1f;

  constexpr float masscart = 1.0f, masspole = 0.1f, tau = 0.02f;
  const float total_mass = masspole + masscart, polemass_length = masspole * length;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;
  int n_w1 = 4 * H;
  std::vector<float> h_act(H);
  float ret = 0.0f;

  for (int t = 0; t < max_steps; ++t) {
    float inp[4] = {x * 0.5f, x_dot * 0.5f, th * 4.0f, th_dot * 0.5f};
    for (int j = 0; j < H; ++j) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) acc += inp[i] * w_arr[i * H + j];
      h_act[j] = std::tanh(acc);
    }
    float o0 = 0.0f, o1 = 0.0f;
    for (int j = 0; j < H; ++j) {
      o0 += h_act[j] * w_arr[n_w1 + j * 2 + 0];
      o1 += h_act[j] * w_arr[n_w1 + j * 2 + 1];
    }
    float cmd = (o1 > o0) ? 1.0f : -1.0f;
    float force = cmd * polarity * 10.0f + wind;
    float cth = std::cos(th), sth = std::sin(th);
    float tmp = (force + polemass_length * th_dot * th_dot * sth) / total_mass;
    float thacc = (gravity * sth - cth * tmp) / (length * (4.0f / 3.0f - masspole * cth * cth / total_mass));
    float xacc = tmp - polemass_length * thacc * cth / total_mass;
    x += tau * x_dot; x_dot += tau * xacc;
    th += tau * th_dot; th_dot += tau * thacc;
    ret += 1.0f;
    if (std::fabs(x) > x_thresh || std::fabs(th) > theta_thresh) break;
  }
  return ret;
}

} // namespace

std::pair<mx::array, mx::array> es_maml_nav_eval(
    const mx::array& meta_params,
    int hidden_dim,
    const mx::array& goals,
    const mx::array& rng_key,
    int inner_steps,
    int inner_pop,
    float inner_sigma,
    float inner_lr,
    int horizon,
    bool hill_climb) {
  if (hidden_dim < 1 || hidden_dim > 24) {
    throw std::invalid_argument("es_maml_nav_eval: hidden_dim must be in [1, 24]");
  }
  mx::array mp = mx::astype(meta_params, mx::float32);
  bool was_1d = (mp.ndim() == 1);
  if (was_1d) mp = mx::expand_dims(mp, 0);
  mx::array g = mx::astype(goals, mx::float32);
  if (g.ndim() != 2 || g.shape(1) != 2) {
    throw std::invalid_argument("es_maml_nav_eval: goals must have shape (B, 2)");
  }
  const int P = mp.shape(0);
  const int D = mp.shape(1);
  const int B = g.shape(0);
  const int expected_D = es_maml_nav_num_params(hidden_dim);
  if (D != expected_D) {
    throw std::invalid_argument(
        "es_maml_nav_eval: expected D=" + std::to_string(expected_D) + ", got " + std::to_string(D));
  }

  mx::array key = mx::reshape(mx::astype(rng_key, mx::uint32), {2});
  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {P, B, hidden_dim, D, inner_steps, inner_pop, horizon, hill_climb ? 1 : 0};
    std::vector<float> fmeta_v = {inner_sigma, inner_lr};
    mx::array meta(meta_v.data(), {8}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {2}, mx::float32);
    const int total = P * B;
    auto& kernel = get_es_maml_nav_kernel();
    auto outs = kernel(
        {mp, g, key, meta, fmeta},
        {{total}, {total}},
        {mx::float32, mx::float32},
        {total, 1, 1},
        {std::min(256, total), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array post_m = mx::mean(mx::reshape(outs[0], {P, B}), 1);
    mx::array pre_m = mx::mean(mx::reshape(outs[1], {P, B}), 1);
    if (was_1d) return {mx::squeeze(post_m, 0), mx::squeeze(pre_m, 0)};
    return {post_m, pre_m};
  }

  // Exact CPU fallback
  mx::eval(mp, g, key);
  const float* mp_ptr = mp.data<float>();
  const float* g_ptr = g.data<float>();
  const uint32_t* k_ptr = key.data<uint32_t>();

  std::vector<float> post_out(P, 0.0f), pre_out(P, 0.0f);
  std::vector<float> theta(D), cand(D), grad(D), best_cand(D);
  const int actual_m = std::min(std::max(1, inner_pop / 2), 32);
  const int total_m = 2 * actual_m;
  std::vector<float> rets(total_m);

  for (int p = 0; p < P; ++p) {
    float sum_post = 0.0f, sum_pre = 0.0f;
    for (int b = 0; b < B; ++b) {
      float gx = g_ptr[2 * b + 0], gy = g_ptr[2 * b + 1];
      std::copy(mp_ptr + p * D, mp_ptr + (p + 1) * D, theta.begin());
      float pre_r = cpu_eval_nav(theta.data(), hidden_dim, gx, gy, horizon);
      sum_pre += pre_r;

      uint32_t base_seed = k_ptr[0] ^ (k_ptr[1] * 2654435761u) ^
                           (static_cast<uint32_t>(b) * 2246822519u) ^ 0x9e3779b9u;
      for (int step = 0; step < inner_steps; ++step) {
        std::fill(grad.begin(), grad.end(), 0.0f);
        float r_mean = 0.0f, best_r = -1e30f;
        for (int m = 0; m < actual_m; ++m) {
          uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^
                       (static_cast<uint32_t>(m) * 19349663u) ^ (static_cast<uint32_t>(p) * 83492791u);
          for (int d = 0; d < D; ++d) cand[d] = theta[d] + inner_sigma * maml_rand_n(s);
          float rp = cpu_eval_nav(cand.data(), hidden_dim, gx, gy, horizon);
          rets[2 * m + 0] = rp;
          r_mean += rp;
          if (hill_climb && rp > best_r) { best_r = rp; best_cand = cand; }

          for (int d = 0; d < D; ++d) cand[d] = 2.0f * theta[d] - cand[d];
          float rn = cpu_eval_nav(cand.data(), hidden_dim, gx, gy, horizon);
          rets[2 * m + 1] = rn;
          r_mean += rn;
          if (hill_climb && rn > best_r) { best_r = rn; best_cand = cand; }
        }
        r_mean /= static_cast<float>(total_m);
        float r_var = 0.0f;
        for (float v : rets) r_var += (v - r_mean) * (v - r_mean);
        float inv_std = 1.0f / (std::sqrt(r_var / static_cast<float>(total_m)) + 1e-6f);

        for (int m = 0; m < actual_m; ++m) {
          float w_diff = ((rets[2 * m + 0] - rets[2 * m + 1]) * inv_std) / static_cast<float>(total_m);
          uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^
                       (static_cast<uint32_t>(m) * 19349663u) ^ (static_cast<uint32_t>(p) * 83492791u);
          for (int d = 0; d < D; ++d) grad[d] += w_diff * maml_rand_n(s);
        }
        for (int d = 0; d < D; ++d) {
          theta[d] = std::max(-8.0f, std::min(8.0f, theta[d] + (inner_lr / std::max(1e-4f, inner_sigma)) * grad[d]));
        }
        if (hill_climb && best_r > cpu_eval_nav(theta.data(), hidden_dim, gx, gy, horizon)) {
          theta = best_cand;
        }
      }
      sum_post += cpu_eval_nav(theta.data(), hidden_dim, gx, gy, horizon);
    }
    post_out[p] = sum_post / static_cast<float>(B);
    pre_out[p] = sum_pre / static_cast<float>(B);
  }
  mx::array po(post_out.data(), {P}, mx::float32);
  mx::array pr(pre_out.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(po, 0), mx::squeeze(pr, 0)};
  return {po, pr};
}

EsMamlNavTrace es_maml_nav_adapt_and_record(
    const mx::array& meta_params_1d,
    int hidden_dim,
    float goal_x,
    float goal_y,
    uint64_t seed,
    int inner_steps,
    int inner_pop,
    float inner_sigma,
    float inner_lr,
    int horizon,
    bool hill_climb) {
  mx::array mp = mx::reshape(mx::astype(meta_params_1d, mx::float32), {-1});
  mx::eval(mp);
  const int D = es_maml_nav_num_params(hidden_dim);
  if (mp.shape(0) != D) {
    throw std::invalid_argument("es_maml_nav_adapt_and_record: parameter dimension mismatch");
  }
  const float* ptr = mp.data<float>();
  std::vector<float> theta(ptr, ptr + D), cand(D), grad(D), best_cand(D);

  std::vector<float> pre_traj, post_traj, step_rets;
  float pre_r = cpu_eval_nav(theta.data(), hidden_dim, goal_x, goal_y, horizon, &pre_traj);
  step_rets.push_back(pre_r);

  const int actual_m = std::min(std::max(1, inner_pop / 2), 32);
  const int total_m = 2 * actual_m;
  std::vector<float> rets(total_m);
  uint32_t base_seed = static_cast<uint32_t>(seed ^ 0x9e3779b97f4a7c15ULL);

  for (int step = 0; step < inner_steps; ++step) {
    std::fill(grad.begin(), grad.end(), 0.0f);
    float r_mean = 0.0f, best_r = -1e30f;
    for (int m = 0; m < actual_m; ++m) {
      uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^ (static_cast<uint32_t>(m) * 19349663u);
      for (int d = 0; d < D; ++d) cand[d] = theta[d] + inner_sigma * maml_rand_n(s);
      float rp = cpu_eval_nav(cand.data(), hidden_dim, goal_x, goal_y, horizon);
      rets[2 * m + 0] = rp; r_mean += rp;
      if (hill_climb && rp > best_r) { best_r = rp; best_cand = cand; }

      for (int d = 0; d < D; ++d) cand[d] = 2.0f * theta[d] - cand[d];
      float rn = cpu_eval_nav(cand.data(), hidden_dim, goal_x, goal_y, horizon);
      rets[2 * m + 1] = rn; r_mean += rn;
      if (hill_climb && rn > best_r) { best_r = rn; best_cand = cand; }
    }
    r_mean /= static_cast<float>(total_m);
    float r_var = 0.0f;
    for (float v : rets) r_var += (v - r_mean) * (v - r_mean);
    float inv_std = 1.0f / (std::sqrt(r_var / static_cast<float>(total_m)) + 1e-6f);

    for (int m = 0; m < actual_m; ++m) {
      float w_diff = ((rets[2 * m + 0] - rets[2 * m + 1]) * inv_std) / static_cast<float>(total_m);
      uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^ (static_cast<uint32_t>(m) * 19349663u);
      for (int d = 0; d < D; ++d) grad[d] += w_diff * maml_rand_n(s);
    }
    for (int d = 0; d < D; ++d) {
      theta[d] = std::max(-8.0f, std::min(8.0f, theta[d] + (inner_lr / std::max(1e-4f, inner_sigma)) * grad[d]));
    }
    float sr = cpu_eval_nav(theta.data(), hidden_dim, goal_x, goal_y, horizon);
    if (hill_climb && best_r > sr) {
      theta = best_cand;
      sr = best_r;
    }
    step_rets.push_back(sr);
  }

  float post_r = cpu_eval_nav(theta.data(), hidden_dim, goal_x, goal_y, horizon, &post_traj);
  return EsMamlNavTrace{
      mx::array(pre_traj.data(), {horizon + 1, 2}, mx::float32),
      mx::array(post_traj.data(), {horizon + 1, 2}, mx::float32),
      mx::array(theta.data(), {D}, mx::float32),
      mx::array(step_rets.data(), {static_cast<int>(step_rets.size())}, mx::float32),
      pre_r,
      post_r,
  };
}

std::pair<mx::array, mx::array> es_maml_cartpole_eval(
    const mx::array& meta_params,
    int hidden_dim,
    const mx::array& tasks,
    const mx::array& rng_key,
    int inner_steps,
    int inner_pop,
    float inner_sigma,
    float inner_lr,
    int max_steps) {
  if (hidden_dim < 1 || hidden_dim > 20) {
    throw std::invalid_argument("es_maml_cartpole_eval: hidden_dim must be in [1, 20]");
  }
  mx::array mp = mx::astype(meta_params, mx::float32);
  bool was_1d = (mp.ndim() == 1);
  if (was_1d) mp = mx::expand_dims(mp, 0);
  mx::array tk = mx::astype(tasks, mx::float32);
  if (tk.ndim() != 2 || tk.shape(1) != 4) {
    throw std::invalid_argument("es_maml_cartpole_eval: tasks must have shape (B, 4)");
  }
  const int P = mp.shape(0);
  const int D = mp.shape(1);
  const int B = tk.shape(0);
  const int expected_D = 6 * hidden_dim;
  if (D != expected_D) {
    throw std::invalid_argument(
        "es_maml_cartpole_eval: expected D=" + std::to_string(expected_D) + ", got " + std::to_string(D));
  }

  mx::array key = mx::reshape(mx::astype(rng_key, mx::uint32), {2});
  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {P, B, hidden_dim, D, inner_steps, inner_pop, max_steps};
    std::vector<float> fmeta_v = {inner_sigma, inner_lr};
    mx::array meta(meta_v.data(), {7}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {2}, mx::float32);
    const int total = P * B;
    auto& kernel = get_es_maml_cp_kernel();
    auto outs = kernel(
        {mp, tk, key, meta, fmeta},
        {{total}, {total}},
        {mx::float32, mx::float32},
        {total, 1, 1},
        {std::min(256, total), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array post_m = mx::mean(mx::reshape(outs[0], {P, B}), 1);
    mx::array pre_m = mx::mean(mx::reshape(outs[1], {P, B}), 1);
    if (was_1d) return {mx::squeeze(post_m, 0), mx::squeeze(pre_m, 0)};
    return {post_m, pre_m};
  }

  // Exact CPU fallback
  mx::eval(mp, tk, key);
  const float* mp_ptr = mp.data<float>();
  const float* t_ptr = tk.data<float>();
  const uint32_t* k_ptr = key.data<uint32_t>();

  std::vector<float> post_out(P, 0.0f), pre_out(P, 0.0f);
  std::vector<float> theta(D), cand(D), grad(D);
  const int actual_m = std::min(std::max(1, inner_pop / 2), 32);
  const int total_m = 2 * actual_m;
  std::vector<float> rets(total_m);

  for (int p = 0; p < P; ++p) {
    float sum_post = 0.0f, sum_pre = 0.0f;
    for (int b = 0; b < B; ++b) {
      float grav = t_ptr[4 * b + 0], len = t_ptr[4 * b + 1], wind = t_ptr[4 * b + 2], pol = t_ptr[4 * b + 3];
      std::copy(mp_ptr + p * D, mp_ptr + (p + 1) * D, theta.begin());
      uint32_t base_seed = k_ptr[0] ^ (k_ptr[1] * 2654435761u) ^
                           (static_cast<uint32_t>(b) * 2246822519u) ^ 0x517cc1b7u;
      sum_pre += cpu_eval_cp(theta.data(), hidden_dim, grav, len, wind, pol, base_seed ^ 0x1111u, max_steps);

      for (int step = 0; step < inner_steps; ++step) {
        std::fill(grad.begin(), grad.end(), 0.0f);
        float r_mean = 0.0f;
        for (int m = 0; m < actual_m; ++m) {
          uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^
                       (static_cast<uint32_t>(m) * 19349663u) ^ (static_cast<uint32_t>(p) * 83492791u);
          for (int d = 0; d < D; ++d) cand[d] = theta[d] + inner_sigma * maml_rand_n(s);
          uint32_t ep_s = base_seed ^ (static_cast<uint32_t>(step) * 99991u) ^ (static_cast<uint32_t>(m) * 31337u);
          float rp = cpu_eval_cp(cand.data(), hidden_dim, grav, len, wind, pol, ep_s, max_steps);
          for (int d = 0; d < D; ++d) cand[d] = 2.0f * theta[d] - cand[d];
          float rn = cpu_eval_cp(cand.data(), hidden_dim, grav, len, wind, pol, ep_s, max_steps);
          rets[2 * m + 0] = rp; rets[2 * m + 1] = rn;
          r_mean += rp + rn;
        }
        r_mean /= static_cast<float>(total_m);
        float r_var = 0.0f;
        for (float v : rets) r_var += (v - r_mean) * (v - r_mean);
        float inv_std = 1.0f / (std::sqrt(r_var / static_cast<float>(total_m)) + 1e-6f);
        for (int m = 0; m < actual_m; ++m) {
          float w_diff = ((rets[2 * m + 0] - rets[2 * m + 1]) * inv_std) / static_cast<float>(total_m);
          uint32_t s = base_seed ^ (static_cast<uint32_t>(step) * 73856093u) ^
                       (static_cast<uint32_t>(m) * 19349663u) ^ (static_cast<uint32_t>(p) * 83492791u);
          for (int d = 0; d < D; ++d) grad[d] += w_diff * maml_rand_n(s);
        }
        for (int d = 0; d < D; ++d) {
          theta[d] = std::max(-8.0f, std::min(8.0f, theta[d] + (inner_lr / std::max(1e-4f, inner_sigma)) * grad[d]));
        }
      }
      sum_post += cpu_eval_cp(theta.data(), hidden_dim, grav, len, wind, pol, base_seed ^ 0x2222u, max_steps);
    }
    post_out[p] = sum_post / static_cast<float>(B);
    pre_out[p] = sum_pre / static_cast<float>(B);
  }
  mx::array po(post_out.data(), {P}, mx::float32);
  mx::array pr(pre_out.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(po, 0), mx::squeeze(pr, 0)};
  return {po, pr};
}

} // namespace mane
