#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/mlx.h"

namespace mane::kernels {

namespace mx = mlx::core;

inline bool is_gpu_active() {
  return mx::default_device() == mx::Device::gpu;
}

inline int pick_threadgroup_x(int n) {
  int tg = 256;
  while (tg > 32 && tg > n) {
    tg >>= 1;
  }
  return std::max(1, std::min(tg, n));
}

inline int checked_total_threads(int64_t a, int64_t b, int64_t c = 1, const char* ctx = "metal_kernel") {
  if (a <= 0 || b <= 0 || c <= 0) {
    throw std::invalid_argument(std::string(ctx) + ": dispatch dimensions must be > 0");
  }
  constexpr int64_t kMax = std::numeric_limits<int>::max();
  if (a > kMax / b || (a * b) > kMax / c) {
    throw std::overflow_error(std::string(ctx) + ": total thread count exceeds int32 range");
  }
  return static_cast<int>(a * b * c);
}

// ============================================================================
// Fused Adam ascent update kernel for OpenAI-ES (zero eval syncs):
//   m_new = beta1 * m + (1 - beta1) * grad
//   v_new = beta2 * v + (1 - beta2) * grad * grad
//   m_hat = m_new / (1 - beta1^t)
//   v_hat = v_new / (1 - beta2^t)
//   mean_new = mean + lr * m_hat / (sqrt(v_hat) + eps)
// ============================================================================
inline std::tuple<mx::array, mx::array, mx::array> fused_adam_ascent(
    const mx::array& mean,
    const mx::array& m,
    const mx::array& v,
    const mx::array& grad,
    const mx::array& step,
    float lr,
    float beta1,
    float beta2,
    float eps) {
  auto step_f = mx::astype(mx::reshape(step, {1}), mx::float32);
  if (!is_gpu_active()) {
    auto b1 = mx::array(beta1, mx::float32);
    auto b2 = mx::array(beta2, mx::float32);
    auto bc1 = mx::array(1.0f, mx::float32) - mx::power(b1, step_f);
    auto bc2 = mx::array(1.0f, mx::float32) - mx::power(b2, step_f);
    auto m_new = b1 * m + mx::array(1.0f - beta1, mx::float32) * grad;
    auto v_new = b2 * v + mx::array(1.0f - beta2, mx::float32) * mx::square(grad);
    auto m_hat = m_new / bc1;
    auto v_hat = v_new / bc2;
    auto mean_new =
        mean + mx::array(lr, mx::float32) * m_hat / (mx::sqrt(v_hat) + mx::array(eps, mx::float32));
    return {mean_new, m_new, v_new};
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_adam_ascent",
      {"mean", "m", "v", "grad", "step_f", "hparams"},
      {"mean_out", "m_out", "v_out"},
      R"(
        uint idx = thread_position_in_grid.x;
        uint n = mean_shape[0];
        if (idx >= n) return;

        float lr = hparams[0];
        float beta1 = hparams[1];
        float beta2 = hparams[2];
        float eps = hparams[3];
        float t = step_f[0];

        float bc1 = 1.0f - metal::pow(beta1, t);
        float bc2 = 1.0f - metal::pow(beta2, t);

        float g = grad[idx];
        float m_val = beta1 * m[idx] + (1.0f - beta1) * g;
        float v_val = beta2 * v[idx] + (1.0f - beta2) * g * g;
        float m_hat = m_val / bc1;
        float v_hat = v_val / bc2;

        m_out[idx] = m_val;
        v_out[idx] = v_val;
        mean_out[idx] = mean[idx] + lr * m_hat / (metal::sqrt(v_hat) + eps);
      )");

  int n = mean.shape(0);
  auto hparams = mx::array({lr, beta1, beta2, eps}, mx::float32);
  int tg = pick_threadgroup_x(n);
  auto outputs = kernel(
      {mean, m, v, grad, step_f, hparams},
      {{n}, {n}, {n}},
      {mx::float32, mx::float32, mx::float32},
      {n, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return {outputs[0], outputs[1], outputs[2]};
}

// ============================================================================
// Fused SNES natural gradient update kernel:
//   sigma = exp(log_sigma)
//   mean_new = mean + lr_mean * sigma * grad_mean
//   log_sigma_new = clamp(log_sigma + 0.5 * lr_sigma * grad_sigma, log_min, log_max)
// ============================================================================
inline std::pair<mx::array, mx::array> fused_snes_update(
    const mx::array& mean,
    const mx::array& log_sigma,
    const mx::array& grad_mean,
    const mx::array& grad_sigma,
    float lr_mean,
    float lr_sigma,
    float log_sigma_min,
    float log_sigma_max) {
  if (!is_gpu_active()) {
    auto sigma = mx::exp(log_sigma);
    auto mean_new = mean + mx::array(lr_mean, mx::float32) * sigma * grad_mean;
    auto log_sigma_new = mx::clip(
        log_sigma + mx::array(0.5f * lr_sigma, mx::float32) * grad_sigma,
        mx::array(log_sigma_min, mx::float32),
        mx::array(log_sigma_max, mx::float32));
    return {mean_new, log_sigma_new};
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_snes_update",
      {"mean", "log_sigma", "grad_mean", "grad_sigma", "hparams"},
      {"mean_out", "log_sigma_out"},
      R"(
        uint idx = thread_position_in_grid.x;
        uint n = mean_shape[0];
        if (idx >= n) return;

        float lr_m = hparams[0];
        float half_lr_s = 0.5f * hparams[1];
        float log_min = hparams[2];
        float log_max = hparams[3];

        float ls = log_sigma[idx];
        float sigma = metal::exp(ls);
        mean_out[idx] = mean[idx] + lr_m * sigma * grad_mean[idx];
        float next_ls = ls + half_lr_s * grad_sigma[idx];
        log_sigma_out[idx] = metal::clamp(next_ls, log_min, log_max);
      )");

  int n = mean.shape(0);
  auto hparams = mx::array({lr_mean, lr_sigma, log_sigma_min, log_sigma_max}, mx::float32);
  int tg = pick_threadgroup_x(n);
  auto outputs = kernel(
      {mean, log_sigma, grad_mean, grad_sigma, hparams},
      {{n}, {n}},
      {mx::float32, mx::float32},
      {n, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return {outputs[0], outputs[1]};
}

// ============================================================================
// Single-dispatch fused antithetic ask kernel (eliminates neg + concat + mul + add):
//   solutions[p, d]          = mean[d] + sigma[d or 0] * z_half[p, d]
//   solutions[half + p, d]   = mean[d] - sigma[d or 0] * z_half[p, d]
// ============================================================================
inline mx::array fused_antithetic_ask(
    const mx::array& mean,
    const mx::array& sigma,
    const mx::array& z_half,
    bool vector_sigma) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_antithetic_ask",
      {"mean", "sigma", "z_half", "meta"},
      {"solutions"},
      R"(
        uint d = thread_position_in_grid.x;
        uint p = thread_position_in_grid.y;
        uint half_p = uint(meta[0]);
        uint D = uint(meta[1]);
        int vec_sig = meta[2];
        if (p >= half_p || d >= D) return;

        float mu = mean[d];
        float s = vec_sig != 0 ? metal::exp(sigma[d]) : sigma[0];
        float delta = s * z_half[p * D + d];
        solutions[p * D + d] = mu + delta;
        solutions[(half_p + p) * D + d] = mu - delta;
      )");

  int half_p = z_half.shape(0);
  int D = mean.shape(0);
  auto sig_1d = vector_sigma ? sigma : mx::reshape(sigma, {1});
  auto meta = mx::array({half_p, D, vector_sigma ? 1 : 0}, mx::int32);
  int tgx = std::min(32, D);
  int tgy = std::min(8, half_p);
  return kernel(
      {mean, sig_1d, z_half, meta},
      {{half_p * 2, D}},
      {mx::float32},
      {D, half_p, 1},
      {tgx, tgy, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Single-sort O(P) tie-aware rank / utility scatter kernels:
//   Given `order = argsort(fitness)` and `f_sorted = take(fitness, order)`,
//   assigns exact average rank / average utility across tied fitness values
//   so antithetic [+z, -z] populations have zero bias on flat/saturated plateaus.
// ============================================================================
inline mx::array fused_centered_rank_from_order(
    const mx::array& order,
    const mx::array& f_sorted) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_centered_rank_scatter_ties",
      {"order", "f_sorted"},
      {"out"},
      R"(
        uint k = thread_position_in_grid.x;
        uint n = order_shape[0];
        if (k >= n) return;
        float fk = f_sorted[k];
        uint lo = k;
        while (lo > 0 && f_sorted[lo - 1] == fk) {
          --lo;
        }
        uint hi = k;
        while (hi + 1 < n && f_sorted[hi + 1] == fk) {
          ++hi;
        }
        float avg_rank = 0.5f * float(lo + hi);
        float val = (n > 1) ? (avg_rank / float(n - 1) - 0.5f) : 0.0f;
        out[uint(order[k])] = val;
      )");
  int n = order.shape(0);
  int tg = pick_threadgroup_x(n);
  return kernel(
      {order, f_sorted},
      {{n}},
      {mx::float32},
      {n, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

inline mx::array fused_utility_scatter_from_order(
    const mx::array& order,
    const mx::array& f_sorted,
    const mx::array& util_table) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_utility_scatter_ties",
      {"order", "f_sorted", "util_table"},
      {"out"},
      R"(
        uint k = thread_position_in_grid.x;
        uint n = order_shape[0];
        if (k >= n) return;
        float fk = f_sorted[k];
        uint lo = k;
        while (lo > 0 && f_sorted[lo - 1] == fk) {
          --lo;
        }
        uint hi = k;
        while (hi + 1 < n && f_sorted[hi + 1] == fk) {
          ++hi;
        }
        float sum_u = 0.0f;
        for (uint j = lo; j <= hi; ++j) {
          sum_u += util_table[j];
        }
        out[uint(order[k])] = sum_u / float(hi - lo + 1);
      )");
  int n = order.shape(0);
  int tg = pick_threadgroup_x(n);
  return kernel(
      {order, f_sorted, util_table},
      {{n}},
      {mx::float32},
      {n, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Fused vectorized CartPole physics step kernel (updates obs, done, reward, steps
// in a single Metal dispatch):
//   state: (B, 4) float32 -> [x, x_dot, theta, theta_dot]
//   action: (B,) int32 -> 0 (left) or 1 (right)
//   done_in: (B,) bool
//   reward_in: (B,) float32
//   steps_in: (B,) int32
//   Returns: (next_state (B, 4), done_out (B,), reward_out (B,), steps_out (B,))
// ============================================================================
inline std::tuple<mx::array, mx::array, mx::array, mx::array> fused_cartpole_step(
    const mx::array& state,
    const mx::array& action,
    const mx::array& done_in,
    const mx::array& reward_in,
    const mx::array& steps_in) {
  constexpr float kGravity = 9.8f;
  constexpr float kMassCart = 1.0f;
  constexpr float kMassPole = 0.1f;
  constexpr float kTotalMass = kMassCart + kMassPole;
  constexpr float kHalfLength = 0.5f;
  constexpr float kPoleMassLength = kMassPole * kHalfLength;
  constexpr float kForceMag = 10.0f;
  constexpr float kTau = 0.02f;
  constexpr float kXThreshold = 2.4f;
  constexpr float kThetaThreshold = 12.0f * 2.0f * 3.14159265358979323846f / 360.0f;

  if (!is_gpu_active()) {
    auto x = mx::take(state, 0, 1);
    auto x_dot = mx::take(state, 1, 1);
    auto theta = mx::take(state, 2, 1);
    auto theta_dot = mx::take(state, 3, 1);

    auto force = mx::where(
        action > mx::array(0, mx::int32),
        mx::array(kForceMag, mx::float32),
        mx::array(-kForceMag, mx::float32));
    auto cos_theta = mx::cos(theta);
    auto sin_theta = mx::sin(theta);

    auto temp = (force + mx::array(kPoleMassLength, mx::float32) * mx::square(theta_dot) * sin_theta) /
                mx::array(kTotalMass, mx::float32);
    auto theta_acc = (mx::array(kGravity, mx::float32) * sin_theta - cos_theta * temp) /
                     (mx::array(kHalfLength, mx::float32) *
                      (mx::array(4.0f / 3.0f, mx::float32) -
                       mx::array(kMassPole, mx::float32) * mx::square(cos_theta) /
                           mx::array(kTotalMass, mx::float32)));
    auto x_acc = temp - mx::array(kPoleMassLength, mx::float32) * theta_acc * cos_theta /
                            mx::array(kTotalMass, mx::float32);

    auto tau = mx::array(kTau, mx::float32);
    auto next_x = x + tau * x_dot;
    auto next_x_dot = x_dot + tau * x_acc;
    auto next_theta = theta + tau * theta_dot;
    auto next_theta_dot = theta_dot + tau * theta_acc;

    auto out_of_bounds = mx::logical_or(
        mx::abs(next_x) > mx::array(kXThreshold, mx::float32),
        mx::abs(next_theta) > mx::array(kThetaThreshold, mx::float32));

    auto alive = mx::logical_not(done_in);
    auto reward_out = reward_in + mx::astype(alive, mx::float32);
    auto steps_out = steps_in + mx::astype(alive, mx::int32);
    auto done_out = mx::logical_or(done_in, out_of_bounds);

    auto raw_next = mx::stack({next_x, next_x_dot, next_theta, next_theta_dot}, 1);
    auto next_state = mx::where(mx::expand_dims(done_in, 1), state, raw_next);
    return {next_state, done_out, reward_out, steps_out};
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cartpole_step_v2",
      {"state", "action", "done_in", "reward_in", "steps_in"},
      {"next_state", "done_out", "reward_out", "steps_out"},
      R"(
        uint b = thread_position_in_grid.x;
        uint batch_size = state_shape[0];
        if (b >= batch_size) return;

        uint base = b * 4;
        float x = state[base + 0];
        float x_dot = state[base + 1];
        float theta = state[base + 2];
        float theta_dot = state[base + 3];

        if (done_in[b]) {
          next_state[base + 0] = x;
          next_state[base + 1] = x_dot;
          next_state[base + 2] = theta;
          next_state[base + 3] = theta_dot;
          done_out[b] = true;
          reward_out[b] = reward_in[b];
          steps_out[b] = steps_in[b];
          return;
        }

        const float gravity = 9.8f;
        const float masspole = 0.1f;
        const float total_mass = 1.1f;
        const float half_length = 0.5f;
        const float polemass_length = 0.05f;
        const float tau = 0.02f;
        const float x_threshold = 2.4f;
        const float theta_threshold = 0.20943951023931953f;

        float force = (action[b] > 0) ? 10.0f : -10.0f;
        float cos_t = metal::cos(theta);
        float sin_t = metal::sin(theta);

        float temp = (force + polemass_length * theta_dot * theta_dot * sin_t) / total_mass;
        float theta_acc = (gravity * sin_t - cos_t * temp) /
                          (half_length * (1.3333333333333333f - masspole * cos_t * cos_t / total_mass));
        float x_acc = temp - polemass_length * theta_acc * cos_t / total_mass;

        float nx = x + tau * x_dot;
        float nx_dot = x_dot + tau * x_acc;
        float ntheta = theta + tau * theta_dot;
        float ntheta_dot = theta_dot + tau * theta_acc;

        bool failed = (metal::abs(nx) > x_threshold) || (metal::abs(ntheta) > theta_threshold);

        next_state[base + 0] = nx;
        next_state[base + 1] = nx_dot;
        next_state[base + 2] = ntheta;
        next_state[base + 3] = ntheta_dot;
        done_out[b] = failed;
        reward_out[b] = reward_in[b] + 1.0f;
        steps_out[b] = steps_in[b] + 1;
      )");

  int batch_size = state.shape(0);
  int tg = pick_threadgroup_x(batch_size);
  auto outputs = kernel(
      {state, action, done_in, reward_in, steps_in},
      {{batch_size, 4}, {batch_size}, {batch_size}, {batch_size}},
      {mx::float32, mx::bool_, mx::float32, mx::int32},
      {batch_size, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return {outputs[0], outputs[1], outputs[2], outputs[3]};
}

// ============================================================================
// Single-dispatch fused Metal CartPole + 2-layer tanh MLP rollout kernel:
//   Runs ALL `max_steps` timesteps of BOTH the [4, H, 2] MLP forward pass
//   and CartPole physics entirely in GPU registers in ONE kernel launch.
//   Zero intermediate global memory writes, zero chunk syncs, instant per-thread
//   early exit on pole failure.
// ============================================================================
inline mx::array fused_cartpole_rollout_mlp2(
    const mx::array& params,
    const mx::array& init_obs,
    int popsize,
    int num_episodes,
    int hidden_dim,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cartpole_rollout_mlp2",
      {"params", "init_obs", "meta"},
      {"ep_returns"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint popsize = uint(meta[0]);
        uint num_ep = uint(meta[1]);
        uint H = uint(meta[2]);
        int max_steps = meta[3];
        uint total = popsize * num_ep;
        if (tid >= total) return;

        uint p = tid / num_ep;
        uint stride = 7 * H + 2;
        device const float* w1 = params + p * stride;
        device const float* b1 = w1 + 4 * H;
        device const float* w2 = b1 + H;
        device const float* b2 = w2 + 2 * H;

        uint obs_base = tid * 4;
        float x = init_obs[obs_base + 0];
        float x_dot = init_obs[obs_base + 1];
        float theta = init_obs[obs_base + 2];
        float theta_dot = init_obs[obs_base + 3];

        float b2_0 = b2[0];
        float b2_1 = b2[1];
        float ret = 0.0f;

        const float gravity = 9.8f;
        const float masspole = 0.1f;
        const float total_mass = 1.1f;
        const float half_length = 0.5f;
        const float polemass_length = 0.05f;
        const float tau = 0.02f;
        const float x_threshold = 2.4f;
        const float theta_threshold = 0.20943951023931953f;

        for (int t = 0; t < max_steps; ++t) {
          float logit0 = b2_0;
          float logit1 = b2_1;
          for (uint j = 0; j < H; ++j) {
            float pre = b1[j]
                      + x * w1[j]
                      + x_dot * w1[H + j]
                      + theta * w1[2 * H + j]
                      + theta_dot * w1[3 * H + j];
            float act = metal::fast::tanh(pre);
            logit0 += act * w2[2 * j];
            logit1 += act * w2[2 * j + 1];
          }

          float force = (logit1 > logit0) ? 10.0f : -10.0f;
          float cos_t = metal::fast::cos(theta);
          float sin_t = metal::fast::sin(theta);

          float temp = (force + polemass_length * theta_dot * theta_dot * sin_t) / total_mass;
          float theta_acc = (gravity * sin_t - cos_t * temp) /
                            (half_length * (1.3333333333333333f - masspole * cos_t * cos_t / total_mass));
          float x_acc = temp - polemass_length * theta_acc * cos_t / total_mass;

          x += tau * x_dot;
          x_dot += tau * x_acc;
          theta += tau * theta_dot;
          theta_dot += tau * theta_acc;

          ret += 1.0f;
          if (metal::abs(x) > x_threshold || metal::abs(theta) > theta_threshold) {
            break;
          }
        }
        ep_returns[tid] = ret;
      )");

  int total = checked_total_threads(popsize, num_episodes, 1, "fused_cartpole_rollout_mlp2");
  auto meta = mx::array({popsize, num_episodes, hidden_dim, max_steps}, mx::int32);
  int tg = pick_threadgroup_x(total);
  auto outputs = kernel(
      {params, init_obs, meta},
      {{popsize, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return outputs[0];
}

// ============================================================================
// Single-dispatch fused Metal kernels for 2D (popsize, num_dims) black-box suites
// ============================================================================
inline mx::array fused_sphere_2d(const mx::array& x) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_sphere_2d",
      {"x"},
      {"out"},
      R"(
        uint p = thread_position_in_grid.x;
        uint pop = x_shape[0];
        uint d = x_shape[1];
        if (p >= pop) return;
        device const float* row = x + p * d;
        float acc = 0.0f;
        for (uint i = 0; i < d; ++i) {
          float v = row[i];
          acc += v * v;
        }
        out[p] = -acc;
      )");
  int pop = x.shape(0);
  int tg = pick_threadgroup_x(pop);
  return kernel({x}, {{pop}}, {mx::float32}, {pop, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, mx::default_device())[0];
}

inline mx::array fused_rosenbrock_2d(const mx::array& x) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_rosenbrock_2d",
      {"x"},
      {"out"},
      R"(
        uint p = thread_position_in_grid.x;
        uint pop = x_shape[0];
        uint d = x_shape[1];
        if (p >= pop) return;
        device const float* row = x + p * d;
        float acc = 0.0f;
        for (uint i = 0; i + 1 < d; ++i) {
          float xi = row[i];
          float xnext = row[i + 1];
          float a = xnext - xi * xi;
          float b = 1.0f - xi;
          acc += 100.0f * a * a + b * b;
        }
        out[p] = -acc;
      )");
  int pop = x.shape(0);
  int tg = pick_threadgroup_x(pop);
  return kernel({x}, {{pop}}, {mx::float32}, {pop, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, mx::default_device())[0];
}

inline mx::array fused_rastrigin_2d(const mx::array& x) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_rastrigin_2d",
      {"x"},
      {"out"},
      R"(
        uint p = thread_position_in_grid.x;
        uint pop = x_shape[0];
        uint d = x_shape[1];
        if (p >= pop) return;
        device const float* row = x + p * d;
        const float two_pi = 6.28318530717958647692f;
        float acc = 10.0f * float(d);
        for (uint i = 0; i < d; ++i) {
          float v = row[i];
          acc += v * v - 10.0f * metal::cos(two_pi * v);
        }
        out[p] = -acc;
      )");
  int pop = x.shape(0);
  int tg = pick_threadgroup_x(pop);
  return kernel({x}, {{pop}}, {mx::float32}, {pop, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, mx::default_device())[0];
}

// ============================================================================
// Fused CMA-ES symmetric covariance matrix update kernel
// ============================================================================
inline mx::array fused_cma_cov_update(
    const mx::array& C,
    const mx::array& p_c,
    const mx::array& rank_mu,
    const mx::array& decay,
    float c1,
    float cmu) {
  auto decay_1d = mx::astype(mx::reshape(decay, {1}), mx::float32);
  if (!is_gpu_active()) {
    auto C_sym = mx::array(0.5f, mx::float32) * (C + mx::transpose(C));
    auto r_sym = mx::array(0.5f, mx::float32) * (rank_mu + mx::transpose(rank_mu));
    auto outer_pc = mx::expand_dims(p_c, 1) * mx::expand_dims(p_c, 0);
    auto next_C = decay_1d * C_sym + mx::array(c1, mx::float32) * outer_pc +
                  mx::array(cmu, mx::float32) * r_sym;
    return mx::array(0.5f, mx::float32) * (next_C + mx::transpose(next_C));
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cma_cov_update",
      {"C", "p_c", "rank_mu", "decay_arr", "hparams"},
      {"C_out"},
      R"(
        uint j = thread_position_in_grid.x;
        uint i = thread_position_in_grid.y;
        uint n = C_shape[0];
        if (i >= n || j >= n) return;

        float decay = decay_arr[0];
        float c1 = hparams[0];
        float cmu = hparams[1];

        uint ij = i * n + j;
        uint ji = j * n + i;

        float c_sym = 0.5f * (C[ij] + C[ji]);
        float r_sym = 0.5f * (rank_mu[ij] + rank_mu[ji]);
        float pc_ij = p_c[i] * p_c[j];

        C_out[ij] = decay * c_sym + c1 * pc_ij + cmu * r_sym;
      )");

  int n = C.shape(0);
  auto hparams = mx::array({c1, cmu}, mx::float32);
  int tg = std::min(16, n);
  auto outputs = kernel(
      {C, p_c, rank_mu, decay_1d, hparams},
      {{n, n}},
      {mx::float32},
      {n, n, 1},
      {tg, tg, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return outputs[0];
}

// ============================================================================
// Single-dispatch fused Metal CSR forward pass for variable-topology NEAT DAGs:
//   Templated on MAX_N (16/32/64/128) so thread-local activations stay in GPU
//   registers with zero spilling.
// ============================================================================
inline int pick_neat_max_n_bucket(int max_nodes) {
  if (max_nodes <= 0 || max_nodes > 128) {
    throw std::invalid_argument("NEAT Metal kernel requires 1 <= max_nodes <= 128");
  }
  if (max_nodes <= 16) return 16;
  if (max_nodes <= 32) return 32;
  if (max_nodes <= 64) return 64;
  return 128;
}

inline mx::array fused_neat_forward(
    const mx::array& node_bias,
    const mx::array& node_act,
    const mx::array& node_count,
    const mx::array& edge_start,
    const mx::array& edge_end,
    const mx::array& edge_src,
    const mx::array& edge_weight,
    const mx::array& x,
    int popsize,
    int batch_size,
    int num_inputs,
    int num_outputs,
    int max_nodes,
    int max_conns,
    bool shared_x) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_neat_forward_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight", "x", "meta"},
      {"out"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint B = uint(meta[1]);
        uint n_in = uint(meta[2]);
        uint n_out = uint(meta[3]);
        uint max_n = uint(meta[4]);
        uint max_c = uint(meta[5]);
        int shared = meta[6];
        if (tid >= P * B) return;

        uint p = tid / B;
        uint b = tid % B;
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;

        float act[MAX_N];
        uint x_base = (shared != 0 ? b : tid) * n_in;
        for (uint i = 0; i < n_in; ++i) {
          act[i] = x[x_base + i];
        }

        for (uint n = n_in; n < n_total; ++n) {
          float sum = node_bias[n_base + n];
          int e0 = edge_start[n_base + n];
          int e1 = edge_end[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
          }
          int ak = node_act[n_base + n];
          if (ak == 1) {
            act[n] = metal::tanh(sum);
          } else if (ak == 2) {
            act[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
          } else if (ak == 3) {
            act[n] = sum > 0.0f ? sum : 0.0f;
          } else if (ak == 4) {
            act[n] = metal::sin(3.14159265358979323846f * sum);
          } else if (ak == 5) {
            act[n] = metal::exp(-sum * sum);
          } else if (ak == 6) {
            act[n] = metal::abs(sum);
          } else if (ak == 7) {
            act[n] = metal::cos(3.14159265358979323846f * sum);
          } else if (ak == 8) {
            float sq = sum * sum;
            act[n] = sq > 16.0f ? 16.0f : sq;
          } else if (ak == 9) {
            act[n] = sum > 0.0f ? 1.0f : -1.0f;
          } else if (ak == 10) {
            float h = 1.0f - metal::abs(sum);
            act[n] = h > 0.0f ? h : 0.0f;
          } else {
            act[n] = sum;
          }
        }

        uint out_start = n_total - n_out;
        uint out_base = tid * n_out;
        for (uint o = 0; o < n_out; ++o) {
          out[out_base + o] = act[out_start + o];
        }
      )");

  int total = checked_total_threads(popsize, batch_size, 1, "fused_neat_forward");
  int bucket = pick_neat_max_n_bucket(max_nodes);
  auto meta = mx::array(
      {popsize, batch_size, num_inputs, num_outputs, max_nodes, max_conns, shared_x ? 1 : 0},
      mx::int32);
  int tg = pick_threadgroup_x(total);
  return kernel(
      {node_bias, node_act, node_count, edge_start, edge_end, edge_src, edge_weight, x, meta},
      {{popsize, batch_size, num_outputs}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Single-dispatch fused Metal CartPole rollout for variable-topology NEAT DAGs:
//   Stores per-thread activations in on-chip threadgroup SRAM (eliminating
//   dynamically indexed device-memory register spills for larger ES-HyperNEAT
//   and NEAT graphs up to 128 nodes!).
// ============================================================================
inline mx::array fused_neat_cartpole_rollout(
    const mx::array& node_bias,
    const mx::array& node_act,
    const mx::array& node_count,
    const mx::array& edge_start,
    const mx::array& edge_end,
    const mx::array& edge_src,
    const mx::array& edge_weight,
    const mx::array& init_obs,
    int popsize,
    int num_episodes,
    int max_nodes,
    int max_conns,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_neat_cartpole_rollout_tg",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight", "init_obs", "meta"},
      {"ep_returns"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint ltid = thread_position_in_threadgroup.x;
        uint P = uint(meta[0]);
        uint E = uint(meta[1]);
        uint max_n = uint(meta[2]);
        uint max_c = uint(meta[3]);
        int max_steps = meta[4];
        if (tid >= P * E) return;

        uint p = tid / E;
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;
        uint out_start = n_total - 2;

        uint obs_base = tid * 4;
        float x = init_obs[obs_base + 0];
        float x_dot = init_obs[obs_base + 1];
        float theta = init_obs[obs_base + 2];
        float theta_dot = init_obs[obs_base + 3];
        float ret = 0.0f;

        // On-chip threadgroup SRAM padded to (MAX_N + 1) to eliminate 32-way bank conflicts!
        constexpr uint ACT_STRIDE = MAX_N + 1;
        threadgroup float tg_act[TG_MAX * ACT_STRIDE];
        threadgroup float* act = tg_act + ltid * ACT_STRIDE;

        const float gravity = 9.8f;
        const float masspole = 0.1f;
        const float total_mass = 1.1f;
        const float half_length = 0.5f;
        const float polemass_length = 0.05f;
        const float tau = 0.02f;
        const float x_threshold = 2.4f;
        const float theta_threshold = 0.20943951023931953f;

        // Detect common uniform-tanh hidden activation fast path once per episode
        bool all_hid_tanh = (n_total > 6);
        for (uint n = 4; all_hid_tanh && n < out_start; ++n) {
          if (node_act[n_base + n] != 1) all_hid_tanh = false;
        }
        int out_ak0 = node_act[n_base + out_start];
        int out_ak1 = node_act[n_base + out_start + 1];
        bool fast_out = (out_ak0 <= 3 && out_ak1 <= 3);

        for (int t = 0; t < max_steps; ++t) {
          float logit0, logit1;
          if (n_total == 6 && fast_out) {
            // Register-only fast path for minimal 0-hidden-node topology (4 -> 2)
            float s0 = node_bias[n_base + 4];
            for (int e = edge_start[n_base + 4]; e < edge_end[n_base + 4]; ++e) {
              int src = edge_src[e_base + e];
              float xv = (src == 0) ? x : (src == 1) ? x_dot : (src == 2) ? theta : theta_dot;
              s0 += edge_weight[e_base + e] * xv;
            }
            float s1 = node_bias[n_base + 5];
            for (int e = edge_start[n_base + 5]; e < edge_end[n_base + 5]; ++e) {
              int src = edge_src[e_base + e];
              float xv = (src == 0) ? x : (src == 1) ? x_dot : (src == 2) ? theta : theta_dot;
              s1 += edge_weight[e_base + e] * xv;
            }
            logit0 = (out_ak0 == 1) ? metal::fast::tanh(s0)
                   : (out_ak0 == 2) ? (1.0f / (1.0f + metal::fast::exp(-4.9f * s0)))
                   : (out_ak0 == 3) ? (s0 > 0.0f ? s0 : 0.0f) : s0;
            logit1 = (out_ak1 == 1) ? metal::fast::tanh(s1)
                   : (out_ak1 == 2) ? (1.0f / (1.0f + metal::fast::exp(-4.9f * s1)))
                   : (out_ak1 == 3) ? (s1 > 0.0f ? s1 : 0.0f) : s1;
          } else if (all_hid_tanh && fast_out) {
            // Zero-branch hidden-layer fast path for classic NEAT & ES-HyperNEAT (tanh hidden)
            act[0] = x;
            act[1] = x_dot;
            act[2] = theta;
            act[3] = theta_dot;
            for (uint n = 4; n < out_start; ++n) {
              float sum = node_bias[n_base + n];
              int e0 = edge_start[n_base + n];
              int e1 = edge_end[n_base + n];
              for (int e = e0; e < e1; ++e) {
                sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
              }
              act[n] = metal::fast::tanh(sum);
            }
            float s0 = node_bias[n_base + out_start];
            for (int e = edge_start[n_base + out_start]; e < edge_end[n_base + out_start]; ++e) {
              s0 += edge_weight[e_base + e] * act[edge_src[e_base + e]];
            }
            float s1 = node_bias[n_base + out_start + 1];
            for (int e = edge_start[n_base + out_start + 1]; e < edge_end[n_base + out_start + 1]; ++e) {
              s1 += edge_weight[e_base + e] * act[edge_src[e_base + e]];
            }
            logit0 = (out_ak0 == 1) ? metal::fast::tanh(s0)
                   : (out_ak0 == 2) ? (1.0f / (1.0f + metal::fast::exp(-4.9f * s0)))
                   : (out_ak0 == 3) ? (s0 > 0.0f ? s0 : 0.0f) : s0;
            logit1 = (out_ak1 == 1) ? metal::fast::tanh(s1)
                   : (out_ak1 == 2) ? (1.0f / (1.0f + metal::fast::exp(-4.9f * s1)))
                   : (out_ak1 == 3) ? (s1 > 0.0f ? s1 : 0.0f) : s1;
          } else {
            act[0] = x;
            act[1] = x_dot;
            act[2] = theta;
            act[3] = theta_dot;

            for (uint n = 4; n < n_total; ++n) {
              float sum = node_bias[n_base + n];
              int e0 = edge_start[n_base + n];
              int e1 = edge_end[n_base + n];
              for (int e = e0; e < e1; ++e) {
                sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
              }
              int ak = node_act[n_base + n];
              if (ak == 1) {
                act[n] = metal::fast::tanh(sum);
              } else if (ak == 2) {
                act[n] = 1.0f / (1.0f + metal::fast::exp(-4.9f * sum));
              } else if (ak == 3) {
                act[n] = sum > 0.0f ? sum : 0.0f;
              } else if (ak == 4) {
                act[n] = metal::fast::sin(3.14159265358979323846f * sum);
              } else if (ak == 5) {
                act[n] = metal::fast::exp(-sum * sum);
              } else if (ak == 6) {
                act[n] = metal::abs(sum);
              } else if (ak == 7) {
                act[n] = metal::fast::cos(3.14159265358979323846f * sum);
              } else if (ak == 8) {
                float sq = sum * sum;
                act[n] = sq > 16.0f ? 16.0f : sq;
              } else if (ak == 9) {
                act[n] = sum > 0.0f ? 1.0f : -1.0f;
              } else if (ak == 10) {
                float h = 1.0f - metal::abs(sum);
                act[n] = h > 0.0f ? h : 0.0f;
              } else {
                act[n] = sum;
              }
            }
            logit0 = act[out_start];
            logit1 = act[out_start + 1];
          }

          float force = (logit1 > logit0) ? 10.0f : -10.0f;
          float cos_t = metal::fast::cos(theta);
          float sin_t = metal::fast::sin(theta);

          float temp = (force + polemass_length * theta_dot * theta_dot * sin_t) / total_mass;
          float theta_acc = (gravity * sin_t - cos_t * temp) /
                            (half_length * (1.3333333333333333f - masspole * cos_t * cos_t / total_mass));
          float x_acc = temp - polemass_length * theta_acc * cos_t / total_mass;

          x += tau * x_dot;
          x_dot += tau * x_acc;
          theta += tau * theta_dot;
          theta_dot += tau * theta_acc;

          ret += 1.0f;
          if (metal::abs(x) > x_threshold || metal::abs(theta) > theta_threshold) {
            break;
          }
        }
        ep_returns[tid] = ret;
      )");

  int total = checked_total_threads(popsize, num_episodes, 1, "fused_neat_cartpole_rollout");
  int bucket = pick_neat_max_n_bucket(max_nodes);
  // Use 32-thread (1 SIMDgroup) TGs for MAX_N >= 64 to maximize GPU core occupancy & keep SRAM <= 16 KB
  int tg_max = (bucket <= 16) ? 64 : (bucket <= 32) ? 64 : 32;
  int tg = std::max(1, std::min(tg_max, total));
  auto meta = mx::array({popsize, num_episodes, max_nodes, max_conns, max_steps}, mx::int32);
  return kernel(
      {node_bias, node_act, node_count, edge_start, edge_end, edge_src, edge_weight, init_obs, meta},
      {{popsize, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}, {"TG_MAX", tg_max}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Single-dispatch fused Metal HyperNEAT CPPN-to-Substrate decoder:
//   Evaluates all (P, Q) CPPN substrate queries + continuous weight expression
//   thresholding (or LEO gating) + bias scaling in ONE GPU kernel launch,
//   outputting a flat (P, num_params) MLP parameter tensor ready for
//   batched_mlp_forward or cartpole_rollout_mlp!
// ============================================================================
inline mx::array fused_hyperneat_decode(
    const mx::array& node_bias,
    const mx::array& node_act,
    const mx::array& node_count,
    const mx::array& edge_start,
    const mx::array& edge_end,
    const mx::array& edge_src,
    const mx::array& edge_weight,
    const mx::array& queries,
    const mx::array& is_bias,
    int popsize,
    int num_queries,
    int cppn_inputs,
    int cppn_outputs,
    int max_nodes,
    int max_conns,
    float weight_threshold,
    float weight_scale,
    float bias_scale,
    bool query_bias,
    bool use_leo) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_hyperneat_decode_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight", "queries", "is_bias", "meta", "hparams"},
      {"params_out"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint Q = uint(meta[1]);
        uint n_in = uint(meta[2]);
        uint n_out = uint(meta[3]);
        uint max_n = uint(meta[4]);
        uint max_c = uint(meta[5]);
        int do_bias = meta[6];
        int leo = meta[7];
        if (tid >= P * Q) return;

        uint p = tid / Q;
        uint q = tid % Q;

        int bias_flag = is_bias[q];
        if (bias_flag != 0 && do_bias == 0) {
          params_out[tid] = 0.0f;
          return;
        }

        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;

        float act[MAX_N];
        uint q_base = q * n_in;
        for (uint i = 0; i < n_in; ++i) {
          act[i] = queries[q_base + i];
        }

        for (uint n = n_in; n < n_total; ++n) {
          float sum = node_bias[n_base + n];
          int e0 = edge_start[n_base + n];
          int e1 = edge_end[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
          }
          int ak = node_act[n_base + n];
          if (ak == 1) {
            act[n] = metal::tanh(sum);
          } else if (ak == 2) {
            act[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
          } else if (ak == 3) {
            act[n] = sum > 0.0f ? sum : 0.0f;
          } else if (ak == 4) {
            act[n] = metal::sin(3.14159265358979323846f * sum);
          } else if (ak == 5) {
            act[n] = metal::exp(-sum * sum);
          } else if (ak == 6) {
            act[n] = metal::abs(sum);
          } else if (ak == 7) {
            act[n] = metal::cos(3.14159265358979323846f * sum);
          } else if (ak == 8) {
            float sq = sum * sum;
            act[n] = sq > 16.0f ? 16.0f : sq;
          } else if (ak == 9) {
            act[n] = sum > 0.0f ? 1.0f : -1.0f;
          } else if (ak == 10) {
            float h = 1.0f - metal::abs(sum);
            act[n] = h > 0.0f ? h : 0.0f;
          } else {
            act[n] = sum;
          }
        }

        uint out_start = n_total - n_out;
        float raw = act[out_start];
        float tau = hparams[0];
        float w_scale = hparams[1];
        float b_scale = hparams[2];

        if (bias_flag != 0) {
          params_out[tid] = raw * b_scale;
        } else if (leo != 0 && n_out >= 2) {
          // Link Expression Output (Verbancsics & Stanley, 2011): express iff output[1] > 0
          float gate = act[out_start + 1];
          params_out[tid] = (gate > 0.0f) ? (raw * w_scale) : 0.0f;
        } else {
          // Canonical HyperNEAT continuous weight expression thresholding (Stanley et al., 2009)
          float mag = metal::abs(raw);
          if (mag < tau) {
            params_out[tid] = 0.0f;
          } else {
            float denom = (tau < 0.9999f) ? (1.0f - tau) : 1.0f;
            float rescaled = (mag - tau) / denom;
            params_out[tid] = (raw >= 0.0f ? rescaled : -rescaled) * w_scale;
          }
        }
      )");

  int total = checked_total_threads(popsize, num_queries, 1, "fused_hyperneat_decode");
  int bucket = pick_neat_max_n_bucket(max_nodes);
  auto meta = mx::array(
      {popsize,
       num_queries,
       cppn_inputs,
       cppn_outputs,
       max_nodes,
       max_conns,
       query_bias ? 1 : 0,
       use_leo ? 1 : 0},
      mx::int32);
  auto hparams = mx::array({weight_threshold, weight_scale, bias_scale}, mx::float32);
  int tg = pick_threadgroup_x(total);
  return kernel(
      {node_bias,
       node_act,
       node_count,
       edge_start,
       edge_end,
       edge_src,
       edge_weight,
       queries,
       is_bias,
       meta,
       hparams},
      {{popsize, num_queries}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Single-dispatch fused Metal 2D CPPN image renderer (zero coordinate buffer!):
//   Generates normalized (x, y, [r], [t]) coordinates on-the-fly in registers
//   and evaluates all P variable-topology CPPNs over an (H, W) canvas in ONE
//   GPU launch. Output shape: (P, H, W, num_outputs) float32.
// ============================================================================
inline mx::array fused_cppn_render_2d(
    const mx::array& node_bias,
    const mx::array& node_act,
    const mx::array& node_count,
    const mx::array& edge_start,
    const mx::array& edge_end,
    const mx::array& edge_src,
    const mx::array& edge_weight,
    int popsize,
    int height,
    int width,
    int num_inputs,
    int num_outputs,
    int max_nodes,
    int max_conns,
    bool include_radius,
    bool include_time,
    float scale,
    float center_x,
    float center_y,
    float time_val) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cppn_render_2d_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight", "meta", "fparams"},
      {"images"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint H = uint(meta[1]);
        uint W = uint(meta[2]);
        uint n_in = uint(meta[3]);
        uint n_out = uint(meta[4]);
        uint max_n = uint(meta[5]);
        uint max_c = uint(meta[6]);
        int inc_r = meta[7];
        int inc_t = meta[8];

        uint hw = H * W;
        if (tid >= P * hw) return;

        uint p = tid / hw;
        uint rem = tid % hw;
        uint row = rem / W;
        uint col = rem % W;

        float scale = fparams[0];
        float cx = fparams[1];
        float cy = fparams[2];
        float t_val = fparams[3];

        float x = (W > 1) ? (cx + scale * (-1.0f + 2.0f * float(col) / float(W - 1))) : cx;
        float y = (H > 1) ? (cy + scale * (-1.0f + 2.0f * float(row) / float(H - 1))) : cy;

        float act[MAX_N];
        uint idx = 0;
        if (idx < n_in) act[idx++] = x;
        if (idx < n_in) act[idx++] = y;
        if (inc_r != 0 && idx < n_in) act[idx++] = metal::sqrt(x * x + y * y);
        if (inc_t != 0 && idx < n_in) act[idx++] = t_val;
        while (idx < n_in) act[idx++] = 0.0f;

        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;

        for (uint n = n_in; n < n_total; ++n) {
          float sum = node_bias[n_base + n];
          int e0 = edge_start[n_base + n];
          int e1 = edge_end[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
          }
          int ak = node_act[n_base + n];
          if (ak == 1) {
            act[n] = metal::tanh(sum);
          } else if (ak == 2) {
            act[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
          } else if (ak == 3) {
            act[n] = sum > 0.0f ? sum : 0.0f;
          } else if (ak == 4) {
            act[n] = metal::sin(3.14159265358979323846f * sum);
          } else if (ak == 5) {
            act[n] = metal::exp(-sum * sum);
          } else if (ak == 6) {
            act[n] = metal::abs(sum);
          } else if (ak == 7) {
            act[n] = metal::cos(3.14159265358979323846f * sum);
          } else if (ak == 8) {
            float sq = sum * sum;
            act[n] = sq > 16.0f ? 16.0f : sq;
          } else if (ak == 9) {
            act[n] = sum > 0.0f ? 1.0f : -1.0f;
          } else if (ak == 10) {
            float h = 1.0f - metal::abs(sum);
            act[n] = h > 0.0f ? h : 0.0f;
          } else {
            act[n] = sum;
          }
        }

        uint out_start = n_total - n_out;
        uint out_base = tid * n_out;
        for (uint o = 0; o < n_out; ++o) {
          images[out_base + o] = act[out_start + o];
        }
      )");

  int total = checked_total_threads(popsize, height, width, "fused_cppn_render_2d");
  int bucket = pick_neat_max_n_bucket(max_nodes);
  auto meta = mx::array(
      {popsize,
       height,
       width,
       num_inputs,
       num_outputs,
       max_nodes,
       max_conns,
       include_radius ? 1 : 0,
       include_time ? 1 : 0},
      mx::int32);
  auto fparams = mx::array({scale, center_x, center_y, time_val}, mx::float32);
  int tg = pick_threadgroup_x(total);
  return kernel(
      {node_bias, node_act, node_count, edge_start, edge_end, edge_src, edge_weight, meta, fparams},
      {{popsize, height, width, num_outputs}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// ============================================================================
// Single-dispatch fused Metal Multi-Agent Cooperative Pursuit Rollout:
//   Each GPU thread simulates one full multi-agent episode (K predators vs 1
//   evading prey in [-1, 1]^2) with per-agent 2-layer [6, H, 2] tanh MLPs
//   decoded by Multiagent HyperNEAT. Zero intermediate memory writes!
// ============================================================================
inline mx::array fused_ma_pursuit_rollout_mlp2(
    const mx::array& team_params,
    const mx::array& init_agents,
    const mx::array& init_prey,
    int popsize,
    int num_agents,
    int num_episodes,
    int hidden_dim,
    int max_steps) {
  if (num_agents <= 0 || num_agents > 32) {
    throw std::invalid_argument("fused_ma_pursuit_rollout_mlp2 requires 1 <= num_agents <= 32");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_ma_pursuit_rollout_mlp2",
      {"team_params", "init_agents", "init_prey", "meta"},
      {"ep_returns"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint K = uint(meta[1]);
        uint E = uint(meta[2]);
        uint H = uint(meta[3]);
        int max_steps = meta[4];
        if (tid >= P * E) return;

        uint p = tid / E;
        uint stride = 9 * H + 2;  // [6, H, 2] MLP: 6*H + H + H*2 + 2
        device const float* team_base = team_params + p * K * stride;

        float px[32];
        float py[32];
        uint a_base = tid * K * 2;
        for (uint k = 0; k < K; ++k) {
          px[k] = init_agents[a_base + k * 2 + 0];
          py[k] = init_agents[a_base + k * 2 + 1];
        }
        float prey_x = init_prey[tid * 2 + 0];
        float prey_y = init_prey[tid * 2 + 1];

        const float v_pred = 0.036f;
        const float v_prey = 0.035f;
        const float capture_r = 0.11f;

        float min_dist_ever = 10.0f;
        bool captured = false;
        int capture_step = max_steps;

        for (int t = 0; t < max_steps; ++t) {
          float next_px[32];
          float next_py[32];

          // 1. Evaluate all K heterogeneous agent policies in registers
          for (uint k = 0; k < K; ++k) {
            float ax = px[k];
            float ay = py[k];
            float pdx = prey_x - ax;
            float pdy = prey_y - ay;

            // Nearest teammate relative vector
            float adx = 0.0f;
            float ady = 0.0f;
            float best_a2 = 1e9f;
            for (uint j = 0; j < K; ++j) {
              if (j == k) continue;
              float dx = px[j] - ax;
              float dy = py[j] - ay;
              float d2 = dx * dx + dy * dy;
              if (d2 < best_a2) {
                best_a2 = d2;
                adx = dx;
                ady = dy;
              }
            }

            device const float* w1 = team_base + k * stride;
            device const float* b1 = w1 + 6 * H;
            device const float* w2 = b1 + H;
            device const float* b2 = w2 + 2 * H;

            float o0 = b2[0];
            float o1 = b2[1];
            for (uint h = 0; h < H; ++h) {
              float pre = b1[h]
                        + ax * w1[0 * H + h]
                        + ay * w1[1 * H + h]
                        + pdx * w1[2 * H + h]
                        + pdy * w1[3 * H + h]
                        + adx * w1[4 * H + h]
                        + ady * w1[5 * H + h];
              float act = metal::fast::tanh(pre);
              o0 += act * w2[2 * h + 0];
              o1 += act * w2[2 * h + 1];
            }
            float vx = metal::fast::tanh(o0);
            float vy = metal::fast::tanh(o1);
            float vn = metal::sqrt(vx * vx + vy * vy);
            if (vn > 1.0f) {
              vx /= vn;
              vy /= vn;
            }
            next_px[k] = metal::clamp(ax + v_pred * vx, -0.98f, 0.98f);
            next_py[k] = metal::clamp(ay + v_pred * vy, -0.98f, 0.98f);
          }

          // 2. Evading prey flees inverse-square weighted from all predators + wall repulsion
          float fx = -0.8f * prey_x * prey_x * prey_x;
          float fy = -0.8f * prey_y * prey_y * prey_y;
          for (uint k = 0; k < K; ++k) {
            float dx = prey_x - px[k];
            float dy = prey_y - py[k];
            float inv_d2 = 1.0f / (dx * dx + dy * dy + 0.04f);
            fx += dx * inv_d2;
            fy += dy * inv_d2;
          }
          float fn = metal::sqrt(fx * fx + fy * fy + 1e-8f);
          prey_x = metal::clamp(prey_x + v_prey * (fx / fn), -0.96f, 0.96f);
          prey_y = metal::clamp(prey_y + v_prey * (fy / fn), -0.96f, 0.96f);

          // 3. Commit predator positions & check capture
          float step_min_d = 10.0f;
          for (uint k = 0; k < K; ++k) {
            px[k] = next_px[k];
            py[k] = next_py[k];
            float dx = prey_x - px[k];
            float dy = prey_y - py[k];
            float d = metal::sqrt(dx * dx + dy * dy);
            if (d < step_min_d) step_min_d = d;
          }
          if (step_min_d < min_dist_ever) min_dist_ever = step_min_d;
          if (step_min_d < capture_r) {
            captured = true;
            capture_step = t + 1;
            break;
          }
        }

        // Compute final mean distance and angular encirclement spread around prey
        float sum_d = 0.0f;
        float sum_ux = 0.0f;
        float sum_uy = 0.0f;
        for (uint k = 0; k < K; ++k) {
          float dx = px[k] - prey_x;
          float dy = py[k] - prey_y;
          float d = metal::sqrt(dx * dx + dy * dy + 1e-8f);
          sum_d += d;
          sum_ux += dx / d;
          sum_uy += dy / d;
        }
        float mean_d = sum_d / float(K);
        float mean_u = metal::sqrt(sum_ux * sum_ux + sum_uy * sum_uy) / float(K);
        float encirclement = metal::clamp(1.0f - mean_u, 0.0f, 1.0f);

        float ret = 0.0f;
        if (captured) {
          float speed_bonus = 1.0f - float(capture_step) / float(max_steps);
          ret = 10.0f + 5.0f * speed_bonus + 2.0f * encirclement;
        } else {
          ret = 2.0f * metal::max(0.0f, 1.0f - min_dist_ever * 0.5f)
              + 1.0f * metal::max(0.0f, 1.0f - mean_d * 0.5f)
              + 1.5f * encirclement;
        }
        ep_returns[tid] = ret;
      )");

  int total = checked_total_threads(popsize, num_episodes, 1, "fused_ma_pursuit_rollout_mlp2");
  auto meta = mx::array({popsize, num_agents, num_episodes, hidden_dim, max_steps}, mx::int32);
  int tg = pick_threadgroup_x(total);
  return kernel(
      {team_params, init_agents, init_prey, meta},
      {{popsize, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

} // namespace mane::kernels
