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

} // namespace mane
