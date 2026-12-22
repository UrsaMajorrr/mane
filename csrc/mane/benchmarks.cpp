#include "mane/benchmarks.hpp"
#include "mane/metal_kernels.hpp"

#include <cmath>
#include <stdexcept>

namespace mane {

// ============================================================================
// Black-Box Optimization Benchmarks
// ============================================================================

mx::array sphere_fitness(const mx::array& x) {
  auto xf = mx::astype(x, mx::float32);
  if (xf.ndim() < 1) {
    throw std::invalid_argument("Sphere requires at least 1 dimension");
  }
  if (kernels::is_gpu_active() && xf.ndim() == 2 && xf.shape(0) > 0 && xf.shape(1) <= 1024) {
    return kernels::fused_sphere_2d(xf);
  }
  int axis = static_cast<int>(xf.ndim()) - 1;
  return -mx::sum(mx::square(xf), std::vector<int>{axis}, false);
}

mx::array rosenbrock_fitness(const mx::array& x) {
  auto xf = mx::astype(x, mx::float32);
  int ndim = static_cast<int>(xf.ndim());
  if (ndim < 1 || xf.shape(ndim - 1) < 2) {
    throw std::invalid_argument("Rosenbrock requires at least 2 dimensions");
  }
  if (kernels::is_gpu_active() && ndim == 2 && xf.shape(0) > 0 && xf.shape(1) <= 1024) {
    return kernels::fused_rosenbrock_2d(xf);
  }

  int d = xf.shape(ndim - 1);
  mx::Shape start_i(ndim, 0);
  mx::Shape stop_i(xf.shape().begin(), xf.shape().end());
  stop_i[ndim - 1] = d - 1;

  mx::Shape start_next(ndim, 0);
  start_next[ndim - 1] = 1;
  mx::Shape stop_next(xf.shape().begin(), xf.shape().end());

  mx::Shape strides(ndim, 1);

  auto x_i = mx::slice(xf, start_i, stop_i, strides);
  auto x_next = mx::slice(xf, start_next, stop_next, strides);

  auto term1 = mx::array(100.0f, mx::float32) * mx::square(x_next - mx::square(x_i));
  auto term2 = mx::square(mx::array(1.0f, mx::float32) - x_i);
  return -mx::sum(term1 + term2, std::vector<int>{ndim - 1}, false);
}

mx::array rastrigin_fitness(const mx::array& x) {
  auto xf = mx::astype(x, mx::float32);
  int ndim = static_cast<int>(xf.ndim());
  if (ndim < 1) {
    throw std::invalid_argument("Rastrigin requires at least 1 dimension");
  }
  if (kernels::is_gpu_active() && ndim == 2 && xf.shape(0) > 0 && xf.shape(1) <= 1024) {
    return kernels::fused_rastrigin_2d(xf);
  }
  int d = xf.shape(ndim - 1);
  constexpr float kTwoPi = 2.0f * 3.14159265358979323846f;
  auto ten = mx::array(10.0f, mx::float32);
  auto body = mx::square(xf) - ten * mx::cos(mx::array(kTwoPi, mx::float32) * xf);
  auto loss = mx::array(10.0f * static_cast<float>(d), mx::float32) +
              mx::sum(body, std::vector<int>{ndim - 1}, false);
  return -loss;
}

// ============================================================================
// Vectorized Pure-MLX C++ CartPole-v1 Environment
// ============================================================================

CartPoleState cartpole_reset(int batch_size, const mx::array& rng_key) {
  if (batch_size <= 0) {
    throw std::invalid_argument("cartpole_reset: batch_size must be > 0");
  }
  auto obs = mx::random::uniform(-0.05f, 0.05f, {batch_size, 4}, mx::float32, rng_key);
  auto done = mx::zeros({batch_size}, mx::bool_);
  auto total_reward = mx::zeros({batch_size}, mx::float32);
  auto steps = mx::zeros({batch_size}, mx::int32);
  return CartPoleState{obs, done, total_reward, steps};
}

CartPoleState cartpole_step(const CartPoleState& state, const mx::array& action) {
  if (state.obs.ndim() != 2 || state.obs.shape(0) <= 0 || state.obs.shape(1) != 4) {
    throw std::invalid_argument("cartpole_step: state.obs must have shape (batch_size > 0, 4)");
  }
  auto act_i32 = mx::reshape(mx::astype(action, mx::int32), {state.obs.shape(0)});
  auto [next_obs, done_out, next_reward, next_steps] = kernels::fused_cartpole_step(
      state.obs, act_i32, state.done, state.total_reward, state.steps);
  return CartPoleState{next_obs, done_out, next_reward, next_steps};
}

// ============================================================================
// Fast C++ Batched MLP Policy & Zero-Python-Loop CartPole Rollout
// ============================================================================

int mlp_num_params(const std::vector<int>& layer_sizes) {
  if (layer_sizes.size() < 2) {
    throw std::invalid_argument("layer_sizes must contain at least input and output sizes");
  }
  int total = 0;
  for (size_t i = 0; i + 1 < layer_sizes.size(); ++i) {
    if (layer_sizes[i] <= 0 || layer_sizes[i + 1] <= 0) {
      throw std::invalid_argument("All layer sizes must be > 0");
    }
    total += layer_sizes[i] * layer_sizes[i + 1] + layer_sizes[i + 1];
  }
  return total;
}

mx::array batched_mlp_forward(
    const mx::array& params,
    const mx::array& x,
    const std::vector<int>& layer_sizes) {
  int expected = mlp_num_params(layer_sizes);
  if (params.ndim() != 2 || params.shape(1) != expected) {
    throw std::invalid_argument(
        "params must have shape (popsize, " + std::to_string(expected) + ")");
  }
  int popsize = params.shape(0);
  bool squeeze_ep = (x.ndim() == 2);
  mx::array h = squeeze_ep ? mx::expand_dims(mx::astype(x, mx::float32), 1)
                           : mx::astype(x, mx::float32);
  if (h.ndim() != 3 || h.shape(0) != popsize || h.shape(2) != layer_sizes.front()) {
    throw std::invalid_argument("x shape mismatch for batched_mlp_forward");
  }

  auto p = mx::astype(params, mx::float32);
  int offset = 0;
  size_t num_layers = layer_sizes.size() - 1;
  for (size_t i = 0; i < num_layers; ++i) {
    int in_dim = layer_sizes[i];
    int out_dim = layer_sizes[i + 1];
    int w_size = in_dim * out_dim;

    auto w_flat = mx::slice(p, {0, offset}, {popsize, offset + w_size}, {1, 1});
    offset += w_size;
    auto b_flat = mx::slice(p, {0, offset}, {popsize, offset + out_dim}, {1, 1});
    offset += out_dim;

    auto w = mx::reshape(w_flat, {popsize, in_dim, out_dim});
    auto b = mx::reshape(b_flat, {popsize, 1, out_dim});

    h = mx::matmul(h, w) + b;
    if (i + 1 < num_layers) {
      h = mx::tanh(h);
    }
  }

  return squeeze_ep ? mx::squeeze(h, 1) : h;
}

mx::array cartpole_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (layer_sizes.size() < 2 || layer_sizes.front() != 4 || layer_sizes.back() != 2) {
    throw std::invalid_argument("CartPole MLP must have input size 4 and output size 2");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("num_episodes and max_steps must be > 0");
  }
  int expected = mlp_num_params(layer_sizes);
  if (params.ndim() != 2 || params.shape(1) != expected) {
    throw std::invalid_argument(
        "params must have shape (popsize, " + std::to_string(expected) + ")");
  }

  int popsize = params.shape(0);
  if (popsize <= 0) {
    throw std::invalid_argument("cartpole_rollout_mlp: params popsize must be > 0");
  }
  int total_envs = kernels::checked_total_threads(popsize, num_episodes, 1, "cartpole_rollout_mlp");
  auto p = mx::astype(params, mx::float32);

  // Fast path: single-dispatch fused Metal kernel for 2-layer [4, H, 2] MLPs on GPU!
  if (kernels::is_gpu_active() && layer_sizes.size() == 3) {
    auto init_obs = mx::random::uniform(-0.05f, 0.05f, {total_envs, 4}, mx::float32, rng_key);
    auto returns = kernels::fused_cartpole_rollout_mlp2(
        p, init_obs, popsize, num_episodes, layer_sizes[1], max_steps);
    return mx::mean(returns, std::vector<int>{1}, false);
  }

  // General path (CPU or multi-hidden-layer MLPs): unpack weights once before loop
  std::vector<mx::array> weights;
  std::vector<mx::array> biases;
  size_t num_layers = layer_sizes.size() - 1;
  weights.reserve(num_layers);
  biases.reserve(num_layers);

  int offset = 0;
  for (size_t i = 0; i < num_layers; ++i) {
    int in_dim = layer_sizes[i];
    int out_dim = layer_sizes[i + 1];
    int w_size = in_dim * out_dim;
    auto w_flat = mx::slice(p, {0, offset}, {popsize, offset + w_size}, {1, 1});
    offset += w_size;
    auto b_flat = mx::slice(p, {0, offset}, {popsize, offset + out_dim}, {1, 1});
    offset += out_dim;
    weights.push_back(mx::reshape(w_flat, {popsize, in_dim, out_dim}));
    biases.push_back(mx::reshape(b_flat, {popsize, 1, out_dim}));
  }

  CartPoleState env = cartpole_reset(total_envs, rng_key);

  // Evaluate periodically in chunks so the lazy graph stays compact and fast
  constexpr int kEvalChunk = 32;
  for (int t = 0; t < max_steps; ++t) {
    auto h = mx::reshape(env.obs, {popsize, num_episodes, 4});
    for (size_t i = 0; i < num_layers; ++i) {
      h = mx::matmul(h, weights[i]) + biases[i];
      if (i + 1 < num_layers) {
        h = mx::tanh(h);
      }
    }
    auto actions = mx::reshape(mx::argmax(h, 2), {total_envs});
    env = cartpole_step(env, actions);

    if ((t + 1) % kEvalChunk == 0) {
      mx::eval({env.obs, env.done, env.total_reward, env.steps});
      // Early exit if every environment in the entire population has terminated!
      auto any_alive = mx::any(mx::logical_not(env.done));
      mx::eval(any_alive);
      if (!any_alive.item<bool>()) {
        break;
      }
    }
  }

  auto returns = mx::reshape(env.total_reward, {popsize, num_episodes});
  return mx::mean(returns, std::vector<int>{1}, false);
}

// ============================================================================
// Multi-Agent Cooperative Pursuit / Predator-Prey Benchmark
// ============================================================================

namespace {

inline float clampf_bm(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

void eval_mlp_cpu_single(
    const float* params,
    const std::vector<int>& layer_sizes,
    const float* obs,
    float* out_buf) {
  std::vector<float> cur(obs, obs + layer_sizes.front());
  std::vector<float> nxt;
  size_t off = 0;
  size_t n_layers = layer_sizes.size() - 1;
  for (size_t l = 0; l < n_layers; ++l) {
    int in_d = layer_sizes[l];
    int out_d = layer_sizes[l + 1];
    const float* w = params + off;
    off += static_cast<size_t>(in_d * out_d);
    const float* b = params + off;
    off += static_cast<size_t>(out_d);
    nxt.assign(static_cast<size_t>(out_d), 0.0f);
    for (int j = 0; j < out_d; ++j) {
      float sum = b[j];
      for (int i = 0; i < in_d; ++i) {
        sum += cur[static_cast<size_t>(i)] * w[static_cast<size_t>(i * out_d + j)];
      }
      nxt[static_cast<size_t>(j)] = (l + 1 < n_layers) ? std::tanh(sum) : sum;
    }
    cur.swap(nxt);
  }
  for (int j = 0; j < layer_sizes.back(); ++j) {
    out_buf[j] = cur[static_cast<size_t>(j)];
  }
}

float simulate_ma_pursuit_episode_cpu(
    const float* team_base,
    int K,
    int stride,
    const std::vector<int>& layer_sizes,
    const float* init_a,
    float prey_x,
    float prey_y,
    int max_steps,
    std::vector<float>* traj_agents,
    std::vector<float>* traj_prey,
    bool* out_captured,
    int* out_capture_step) {
  std::vector<float> px(static_cast<size_t>(K));
  std::vector<float> py(static_cast<size_t>(K));
  std::vector<float> next_px(static_cast<size_t>(K));
  std::vector<float> next_py(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    px[static_cast<size_t>(k)] = init_a[k * 2 + 0];
    py[static_cast<size_t>(k)] = init_a[k * 2 + 1];
  }

  auto record_step = [&]() {
    if (traj_agents && traj_prey) {
      for (int k = 0; k < K; ++k) {
        traj_agents->push_back(px[static_cast<size_t>(k)]);
        traj_agents->push_back(py[static_cast<size_t>(k)]);
      }
      traj_prey->push_back(prey_x);
      traj_prey->push_back(prey_y);
    }
  };
  record_step();

  constexpr float kVPred = 0.036f;
  constexpr float kVPrey = 0.035f;
  constexpr float kCaptureR = 0.11f;

  float min_dist_ever = 10.0f;
  bool captured = false;
  int capture_step = max_steps;
  float obs[6];
  float logits[2];

  for (int t = 0; t < max_steps; ++t) {
    for (int k = 0; k < K; ++k) {
      float ax = px[static_cast<size_t>(k)];
      float ay = py[static_cast<size_t>(k)];
      float adx = 0.0f, ady = 0.0f, best_a2 = 1e9f;
      for (int j = 0; j < K; ++j) {
        if (j == k) continue;
        float dx = px[static_cast<size_t>(j)] - ax;
        float dy = py[static_cast<size_t>(j)] - ay;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_a2) {
          best_a2 = d2;
          adx = dx;
          ady = dy;
        }
      }
      obs[0] = ax;
      obs[1] = ay;
      obs[2] = prey_x - ax;
      obs[3] = prey_y - ay;
      obs[4] = adx;
      obs[5] = ady;

      eval_mlp_cpu_single(
          team_base + static_cast<size_t>(k) * static_cast<size_t>(stride),
          layer_sizes,
          obs,
          logits);

      float vx = std::tanh(logits[0]);
      float vy = std::tanh(logits[1]);
      float vn = std::sqrt(vx * vx + vy * vy);
      if (vn > 1.0f) {
        vx /= vn;
        vy /= vn;
      }
      next_px[static_cast<size_t>(k)] = clampf_bm(ax + kVPred * vx, -0.98f, 0.98f);
      next_py[static_cast<size_t>(k)] = clampf_bm(ay + kVPred * vy, -0.98f, 0.98f);
    }

    float fx = -0.8f * prey_x * prey_x * prey_x;
    float fy = -0.8f * prey_y * prey_y * prey_y;
    for (int k = 0; k < K; ++k) {
      float dx = prey_x - px[static_cast<size_t>(k)];
      float dy = prey_y - py[static_cast<size_t>(k)];
      float inv_d2 = 1.0f / (dx * dx + dy * dy + 0.04f);
      fx += dx * inv_d2;
      fy += dy * inv_d2;
    }
    float fn = std::sqrt(fx * fx + fy * fy + 1e-8f);
    prey_x = clampf_bm(prey_x + kVPrey * (fx / fn), -0.96f, 0.96f);
    prey_y = clampf_bm(prey_y + kVPrey * (fy / fn), -0.96f, 0.96f);

    float step_min_d = 10.0f;
    for (int k = 0; k < K; ++k) {
      px[static_cast<size_t>(k)] = next_px[static_cast<size_t>(k)];
      py[static_cast<size_t>(k)] = next_py[static_cast<size_t>(k)];
      float dx = prey_x - px[static_cast<size_t>(k)];
      float dy = prey_y - py[static_cast<size_t>(k)];
      float d = std::sqrt(dx * dx + dy * dy);
      if (d < step_min_d) step_min_d = d;
    }
    record_step();
    if (step_min_d < min_dist_ever) min_dist_ever = step_min_d;
    if (step_min_d < kCaptureR) {
      captured = true;
      capture_step = t + 1;
      break;
    }
  }

  float sum_d = 0.0f, sum_ux = 0.0f, sum_uy = 0.0f;
  for (int k = 0; k < K; ++k) {
    float dx = px[static_cast<size_t>(k)] - prey_x;
    float dy = py[static_cast<size_t>(k)] - prey_y;
    float d = std::sqrt(dx * dx + dy * dy + 1e-8f);
    sum_d += d;
    sum_ux += dx / d;
    sum_uy += dy / d;
  }
  float mean_d = sum_d / static_cast<float>(K);
  float mean_u = std::sqrt(sum_ux * sum_ux + sum_uy * sum_uy) / static_cast<float>(K);
  float encirclement = clampf_bm(1.0f - mean_u, 0.0f, 1.0f);

  if (out_captured) *out_captured = captured;
  if (out_capture_step) *out_capture_step = capture_step;

  if (captured) {
    float speed_bonus = 1.0f - static_cast<float>(capture_step) / static_cast<float>(max_steps);
    return 10.0f + 5.0f * speed_bonus + 2.0f * encirclement;
  }
  return 2.0f * std::max(0.0f, 1.0f - min_dist_ever * 0.5f) +
         1.0f * std::max(0.0f, 1.0f - mean_d * 0.5f) + 1.5f * encirclement;
}

} // namespace

mx::array multiagent_pursuit_rollout(
    const mx::array& team_params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (layer_sizes.size() < 2 || layer_sizes.front() != 6 || layer_sizes.back() != 2) {
    throw std::invalid_argument("multiagent_pursuit_rollout requires layer_sizes starting with 6 and ending with 2");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("multiagent_pursuit_rollout: num_episodes and max_steps must be > 0");
  }
  int expected = mlp_num_params(layer_sizes);
  if (team_params.ndim() != 3 || team_params.shape(0) <= 0 || team_params.shape(1) <= 0 ||
      team_params.shape(2) != expected) {
    throw std::invalid_argument(
        "team_params must have shape (popsize > 0, num_agents > 0, " + std::to_string(expected) + ")");
  }

  int P = team_params.shape(0);
  int K = team_params.shape(1);
  int total_eps = kernels::checked_total_threads(P, num_episodes, 1, "multiagent_pursuit_rollout");

  auto [k_agents, k_prey] = mx::random::split(rng_key);
  // Predators start near center with tiny jitter so homogeneous teams clump while heterogeneous teams fan out
  auto init_agents = mx::random::uniform(-0.08f, 0.08f, {total_eps, K, 2}, mx::float32, k_agents);
  auto prey_theta = mx::random::uniform(0.0f, 6.28318530717958647692f, {total_eps}, mx::float32, k_prey);
  auto init_prey = mx::stack(
      {mx::array(0.68f, mx::float32) * mx::cos(prey_theta),
       mx::array(0.68f, mx::float32) * mx::sin(prey_theta)},
      1);

  auto p_f32 = mx::contiguous(mx::astype(team_params, mx::float32));

  if (kernels::is_gpu_active() && layer_sizes.size() == 3 && K <= 32) {
    auto ep_returns = kernels::fused_ma_pursuit_rollout_mlp2(
        p_f32, init_agents, init_prey, P, K, num_episodes, layer_sizes[1], max_steps);
    return mx::mean(ep_returns, std::vector<int>{1}, false);
  }

  // Exact CPU fallback (supports arbitrary MLP depth and any K)
  auto ia_c = mx::contiguous(init_agents);
  auto ip_c = mx::contiguous(init_prey);
  mx::eval({p_f32, ia_c, ip_c});

  const float* tp_p = p_f32.data<float>();
  const float* ia_p = ia_c.data<float>();
  const float* ip_p = ip_c.data<float>();

  std::vector<float> mean_returns(static_cast<size_t>(P), 0.0f);
  for (int p = 0; p < P; ++p) {
    const float* team_base = tp_p + static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(expected);
    float sum_r = 0.0f;
    for (int ep = 0; ep < num_episodes; ++ep) {
      int tid = p * num_episodes + ep;
      sum_r += simulate_ma_pursuit_episode_cpu(
          team_base,
          K,
          expected,
          layer_sizes,
          ia_p + static_cast<size_t>(tid) * static_cast<size_t>(K) * 2,
          ip_p[tid * 2 + 0],
          ip_p[tid * 2 + 1],
          max_steps,
          nullptr,
          nullptr,
          nullptr,
          nullptr);
    }
    mean_returns[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(mean_returns.data(), {P}, mx::float32);
}

MultiAgentPursuitTrajectory multiagent_pursuit_record(
    const mx::array& team_params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int max_steps) {
  if (layer_sizes.size() < 2 || layer_sizes.front() != 6 || layer_sizes.back() != 2) {
    throw std::invalid_argument("multiagent_pursuit_record requires layer_sizes starting with 6 and ending with 2");
  }
  if (max_steps <= 0) {
    throw std::invalid_argument("multiagent_pursuit_record: max_steps must be > 0");
  }
  int expected = mlp_num_params(layer_sizes);
  mx::array tp = team_params;
  if (tp.ndim() == 3 && tp.shape(0) == 1) {
    tp = mx::squeeze(tp, 0);
  }
  if (tp.ndim() != 2 || tp.shape(0) <= 0 || tp.shape(1) != expected) {
    throw std::invalid_argument(
        "team_params must have shape (num_agents, " + std::to_string(expected) +
        ") or (1, num_agents, " + std::to_string(expected) + ")");
  }

  int K = tp.shape(0);
  auto [k_agents, k_prey] = mx::random::split(rng_key);
  auto init_agents = mx::contiguous(mx::random::uniform(-0.08f, 0.08f, {K, 2}, mx::float32, k_agents));
  auto prey_theta = mx::random::uniform(0.0f, 6.28318530717958647692f, {1}, mx::float32, k_prey);
  auto tp_c = mx::contiguous(mx::astype(tp, mx::float32));
  mx::eval({tp_c, init_agents, prey_theta});

  float th = prey_theta.data<float>()[0];
  float prey_x = 0.68f * std::cos(th);
  float prey_y = 0.68f * std::sin(th);

  std::vector<float> traj_agents;
  std::vector<float> traj_prey;
  traj_agents.reserve(static_cast<size_t>(max_steps + 1) * static_cast<size_t>(K) * 2);
  traj_prey.reserve(static_cast<size_t>(max_steps + 1) * 2);

  bool captured = false;
  int capture_step = max_steps;
  float total_ret = simulate_ma_pursuit_episode_cpu(
      tp_c.data<float>(),
      K,
      expected,
      layer_sizes,
      init_agents.data<float>(),
      prey_x,
      prey_y,
      max_steps,
      &traj_agents,
      &traj_prey,
      &captured,
      &capture_step);

  int T = static_cast<int>(traj_prey.size() / 2);
  return MultiAgentPursuitTrajectory{
      mx::array(traj_agents.data(), {T, K, 2}, mx::float32),
      mx::array(traj_prey.data(), {T, 2}, mx::float32),
      captured,
      capture_step,
      total_ret};
}

} // namespace mane
