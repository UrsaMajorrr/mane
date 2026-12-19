#pragma once

#include <algorithm>
#include <cmath>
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

// ============================================================================
// Fused Adam ascent update kernel for OpenAI-ES:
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
// Fused vectorized CartPole physics step kernel:
//   Executes the entire Barto-Sutton-Anderson CartPole-v1 step for all
//   parallel environments in a single Metal dispatch (1 thread per env).
//   state: (B, 4) float32 -> [x, x_dot, theta, theta_dot]
//   action: (B,) int32 -> 0 (left) or 1 (right)
//   done_in: (B,) bool -> whether env already terminated
//   Returns: (next_state (B, 4), reward (B,), done_out (B,))
// ============================================================================
inline std::tuple<mx::array, mx::array, mx::array> fused_cartpole_step(
    const mx::array& state,
    const mx::array& action,
    const mx::array& done_in) {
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
    auto reward = mx::astype(alive, mx::float32);
    auto done_out = mx::logical_or(done_in, out_of_bounds);

    auto raw_next = mx::stack({next_x, next_x_dot, next_theta, next_theta_dot}, 1);
    auto next_state = mx::where(mx::expand_dims(done_in, 1), state, raw_next);
    return {next_state, reward, done_out};
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cartpole_step",
      {"state", "action", "done_in"},
      {"next_state", "reward", "done_out"},
      R"(
        uint b = thread_position_in_grid.x;
        uint batch_size = state_shape[0];
        if (b >= batch_size) return;

        uint base = b * 4;
        float x = state[base + 0];
        float x_dot = state[base + 1];
        float theta = state[base + 2];
        float theta_dot = state[base + 3];

        bool already_done = done_in[b];
        if (already_done) {
          next_state[base + 0] = x;
          next_state[base + 1] = x_dot;
          next_state[base + 2] = theta;
          next_state[base + 3] = theta_dot;
          reward[b] = 0.0f;
          done_out[b] = true;
          return;
        }

        const float gravity = 9.8f;
        const float masspole = 0.1f;
        const float total_mass = 1.1f;
        const float half_length = 0.5f;
        const float polemass_length = 0.05f;
        const float tau = 0.02f;
        const float x_threshold = 2.4f;
        const float theta_threshold = 0.20943951023931953f; // 12 deg in rad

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
        reward[b] = 1.0f;
        done_out[b] = failed;
      )");

  int batch_size = state.shape(0);
  int tg = pick_threadgroup_x(batch_size);
  auto outputs = kernel(
      {state, action, done_in},
      {{batch_size, 4}, {batch_size}, {batch_size}},
      {mx::float32, mx::float32, mx::bool_},
      {batch_size, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return {outputs[0], outputs[1], outputs[2]};
}

// ============================================================================
// Fused CMA-ES symmetric covariance matrix update kernel:
//   C_out[i, j] = decay * 0.5*(C[i,j] + C[j,i])
//                 + c1 * p_c[i] * p_c[j]
//                 + cmu * 0.5*(rank_mu[i,j] + rank_mu[j,i])
//   Eliminates the temporary N x N outer product and enforces exact symmetry
//   in a single Metal pass.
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

} // namespace mane::kernels
