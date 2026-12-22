#include "mane/strategies.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mane {

namespace {

mx::array sample_antithetic_noise(int popsize, int num_dims, const mx::array& key) {
  int half = popsize / 2;
  if (half == 0) {
    return mx::random::normal({popsize, num_dims}, mx::float32, key);
  }
  auto [k1, k2] = mx::random::split(key);
  auto z_half = mx::random::normal({half, num_dims}, mx::float32, k1);
  if (popsize % 2 == 0) {
    return mx::concatenate({z_half, -z_half}, 0);
  }
  auto z_extra = mx::random::normal({1, num_dims}, mx::float32, k2);
  return mx::concatenate({z_half, -z_half, z_extra}, 0);
}

std::pair<mx::array, mx::array> update_best(
    const mx::array& prev_best_params,
    const mx::array& prev_best_fitness,
    const mx::array& solutions,
    const mx::array& fitness) {
  auto best_idx = mx::argmax(fitness);
  auto gen_best_fitness = mx::take(fitness, best_idx);
  auto gen_best_params = mx::squeeze(mx::take(solutions, mx::reshape(best_idx, {1}), 0), 0);
  auto improved = gen_best_fitness > prev_best_fitness;
  auto best_fitness = mx::where(improved, gen_best_fitness, prev_best_fitness);
  auto best_params = mx::where(improved, gen_best_params, prev_best_params);
  return {best_params, best_fitness};
}

mx::array resolve_init_mean(int num_dims, const std::optional<mx::array>& init_mean) {
  if (!init_mean.has_value()) {
    return mx::zeros({num_dims}, mx::float32);
  }
  auto m = mx::astype(mx::reshape(*init_mean, {num_dims}), mx::float32);
  return m;
}

void validate_dims_pop(int num_dims, int popsize, const char* name) {
  if (num_dims <= 0) {
    throw std::invalid_argument(std::string(name) + ": num_dims must be > 0");
  }
  if (popsize <= 0) {
    throw std::invalid_argument(std::string(name) + ": popsize must be > 0");
  }
}

void validate_solutions_shape(
    const mx::array& solutions,
    int popsize,
    int num_dims,
    const char* name) {
  if (solutions.ndim() != 2 || solutions.shape(0) != popsize || solutions.shape(1) != num_dims) {
    throw std::invalid_argument(
        std::string(name) + ": solutions must have shape (" + std::to_string(popsize) + ", " +
        std::to_string(num_dims) + ")");
  }
}

} // namespace

// ============================================================================
// Fitness Shaping Utilities
// ============================================================================

mx::array centered_rank_shaping(const mx::array& fitness) {
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {-1});
  int n = f.shape(0);
  if (n <= 1) {
    return mx::zeros({n}, mx::float32);
  }
  auto order = mx::argsort(f);
  auto f_sorted = mx::take(f, order);
  if (kernels::is_gpu_active()) {
    return kernels::fused_centered_rank_from_order(order, f_sorted);
  }
  // Exact tie-aware average centered rank on CPU matching GPU kernel
  auto order_c = mx::contiguous(mx::astype(order, mx::int32));
  auto fs_c = mx::contiguous(f_sorted);
  mx::eval({order_c, fs_c});
  const int32_t* ord_p = order_c.data<int32_t>();
  const float* fs_p = fs_c.data<float>();
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  float inv_nm1 = 1.0f / static_cast<float>(n - 1);
  int i = 0;
  while (i < n) {
    int j = i;
    while (j + 1 < n && fs_p[j + 1] == fs_p[i]) {
      ++j;
    }
    float val = 0.5f * static_cast<float>(i + j) * inv_nm1 - 0.5f;
    for (int k = i; k <= j; ++k) {
      out[static_cast<size_t>(ord_p[k])] = val;
    }
    i = j + 1;
  }
  return mx::array(out.data(), {n}, mx::float32);
}

namespace {

const mx::array& cached_snes_utility_table(int n) {
  static std::mutex mu;
  static std::unordered_map<int, mx::array> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(n);
  if (it != cache.end()) {
    return it->second;
  }
  std::vector<float> util(static_cast<size_t>(n), 0.0f);
  float log_half_plus_one = std::log(static_cast<float>(n) * 0.5f + 1.0f);
  float sum_u = 0.0f;
  for (int k = 0; k < n; ++k) {
    int rank_from_best = n - k;
    float v = std::max(0.0f, log_half_plus_one - std::log(static_cast<float>(rank_from_best)));
    util[static_cast<size_t>(k)] = v;
    sum_u += v;
  }
  float inv_n = 1.0f / static_cast<float>(n);
  if (sum_u > 0.0f) {
    for (float& v : util) {
      v = (v / sum_u) - inv_n;
    }
  }
  auto arr = mx::array(util.data(), {n}, mx::float32);
  auto [inserted, _] = cache.emplace(n, std::move(arr));
  return inserted->second;
}

struct CMAWeightsEntry {
  mx::array weights;
  double mu_eff;
};

const CMAWeightsEntry& cached_cma_weights(int mu_count) {
  static std::mutex mtx;
  static std::unordered_map<int, CMAWeightsEntry> cache;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(mu_count);
  if (it != cache.end()) {
    return it->second;
  }
  std::vector<float> w_vec(static_cast<size_t>(mu_count), 0.0f);
  double sum_w = 0.0;
  for (int i = 0; i < mu_count; ++i) {
    double raw = std::log(static_cast<double>(mu_count) + 0.5) - std::log(static_cast<double>(i + 1));
    w_vec[static_cast<size_t>(i)] = static_cast<float>(raw);
    sum_w += raw;
  }
  double sum_w2 = 0.0;
  for (float& w : w_vec) {
    w = static_cast<float>(static_cast<double>(w) / sum_w);
    sum_w2 += static_cast<double>(w) * static_cast<double>(w);
  }
  auto arr = mx::array(w_vec.data(), {mu_count}, mx::float32);
  auto [inserted, _] = cache.emplace(mu_count, CMAWeightsEntry{std::move(arr), 1.0 / sum_w2});
  return inserted->second;
}

} // namespace

mx::array snes_utility_shaping(const mx::array& fitness) {
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {-1});
  int n = f.shape(0);
  if (n <= 1) {
    return mx::zeros({n}, mx::float32);
  }
  const auto& util_table = cached_snes_utility_table(n);
  auto order = mx::argsort(f);
  auto f_sorted = mx::take(f, order);
  if (kernels::is_gpu_active()) {
    return kernels::fused_utility_scatter_from_order(order, f_sorted, util_table);
  }
  // Exact tie-aware average utility on CPU matching GPU kernel
  auto order_c = mx::contiguous(mx::astype(order, mx::int32));
  auto fs_c = mx::contiguous(f_sorted);
  auto ut_c = mx::contiguous(util_table);
  mx::eval({order_c, fs_c, ut_c});
  const int32_t* ord_p = order_c.data<int32_t>();
  const float* fs_p = fs_c.data<float>();
  const float* ut_p = ut_c.data<float>();
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  int i = 0;
  while (i < n) {
    int j = i;
    while (j + 1 < n && fs_p[j + 1] == fs_p[i]) {
      ++j;
    }
    float sum_u = 0.0f;
    for (int k = i; k <= j; ++k) {
      sum_u += ut_p[k];
    }
    float avg_u = sum_u / static_cast<float>(j - i + 1);
    for (int k = i; k <= j; ++k) {
      out[static_cast<size_t>(ord_p[k])] = avg_u;
    }
    i = j + 1;
  }
  return mx::array(out.data(), {n}, mx::float32);
}

mx::array zscore_shaping(const mx::array& fitness, float eps) {
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {-1});
  auto mu = mx::mean(f);
  auto centered = f - mu;
  auto std_dev = mx::sqrt(mx::mean(mx::square(centered)) + mx::array(eps, mx::float32));
  return centered / std_dev;
}

// ============================================================================
// 1. SimpleGA
// ============================================================================

SimpleGAState simple_ga_init(
    const SimpleGAConfig& config,
    uint64_t seed,
    const std::optional<mx::array>& init_mean) {
  validate_dims_pop(config.num_dims, config.popsize, "SimpleGA");
  if (config.sigma_init < 0.0f || config.sigma_min < 0.0f) {
    throw std::invalid_argument("SimpleGA: sigma_init and sigma_min must be >= 0");
  }
  if (config.elite_ratio <= 0.0f || config.elite_ratio > 1.0f) {
    throw std::invalid_argument("SimpleGA: elite_ratio must be in (0, 1]");
  }
  if (config.crossover_rate < 0.0f || config.crossover_rate > 1.0f) {
    throw std::invalid_argument("SimpleGA: crossover_rate must be in [0, 1]");
  }
  auto key = mx::random::key(seed);
  auto [next_key, init_key] = mx::random::split(key);

  auto center = resolve_init_mean(config.num_dims, init_mean);
  auto noise = mx::random::normal({config.popsize, config.num_dims}, mx::float32, init_key);
  auto pop = center + mx::array(config.init_std, mx::float32) * noise;

  return SimpleGAState{
      pop,
      center,
      mx::array(-std::numeric_limits<float>::infinity(), mx::float32),
      mx::array(config.sigma_init, mx::float32),
      mx::array(0, mx::int32),
      next_key};
}

std::pair<mx::array, SimpleGAState> simple_ga_ask(
    const SimpleGAState& state,
    const SimpleGAConfig& /*config*/) {
  return {state.population, state};
}

SimpleGAState simple_ga_tell(
    const SimpleGAState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const SimpleGAConfig& config) {
  validate_solutions_shape(solutions, config.popsize, config.num_dims, "SimpleGA");
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {config.popsize});
  auto [best_params, best_fitness] =
      update_best(state.best_params, state.best_fitness, solutions, f);

  int num_elites = std::max(
      1,
      std::min(
          config.popsize,
          static_cast<int>(std::round(config.elite_ratio * config.popsize))));
  int num_children = config.popsize - num_elites;

  // Sort indices descending by fitness (best first)
  auto sorted_desc = mx::argsort(-f);
  auto elite_indices = mx::slice(sorted_desc, {0}, {num_elites}, {1});
  auto elites = mx::take(solutions, elite_indices, 0);

  auto [next_key, k_work] = mx::random::split(state.rng_key);
  mx::array next_pop = elites;

  if (num_children > 0) {
    auto [k_parent1, k_rest] = mx::random::split(k_work);
    auto [k_parent2, k_rest2] = mx::random::split(k_rest);
    auto [k_cross, k_mut] = mx::random::split(k_rest2);

    auto p1_idx = mx::random::randint(0, num_elites, {num_children}, mx::int32, k_parent1);
    auto children = mx::take(elites, p1_idx, 0);

    if (config.crossover_rate > 0.0f && num_elites > 1) {
      auto p2_idx = mx::random::randint(0, num_elites, {num_children}, mx::int32, k_parent2);
      auto parents2 = mx::take(elites, p2_idx, 0);
      auto cross_mask = mx::random::uniform({num_children, config.num_dims}, mx::float32, k_cross) <
                        mx::array(config.crossover_rate * 0.5f, mx::float32);
      children = mx::where(cross_mask, parents2, children);
    }

    auto mutation = mx::random::normal({num_children, config.num_dims}, mx::float32, k_mut);
    children = children + state.sigma * mutation;
    next_pop = mx::concatenate({elites, children}, 0);
  }

  auto next_sigma = mx::maximum(
      state.sigma * mx::array(config.sigma_decay, mx::float32),
      mx::array(config.sigma_min, mx::float32));
  auto next_gen = state.generation + mx::array(1, mx::int32);

  return SimpleGAState{next_pop, best_params, best_fitness, next_sigma, next_gen, next_key};
}

// ============================================================================
// 2. OpenAI-ES
// ============================================================================

OpenAIESState openai_es_init(
    const OpenAIESConfig& config,
    uint64_t seed,
    const std::optional<mx::array>& init_mean) {
  validate_dims_pop(config.num_dims, config.popsize, "OpenAIES");
  if (config.sigma_init <= 0.0f || config.sigma_min <= 0.0f) {
    throw std::invalid_argument("OpenAIES: sigma_init and sigma_min must be > 0");
  }
  if (config.beta1 <= 0.0f || config.beta1 >= 1.0f || config.beta2 <= 0.0f || config.beta2 >= 1.0f) {
    throw std::invalid_argument("OpenAIES: beta1 and beta2 must be in (0, 1)");
  }
  if (config.eps <= 0.0f) {
    throw std::invalid_argument("OpenAIES: eps must be > 0");
  }
  auto mean = resolve_init_mean(config.num_dims, init_mean);
  return OpenAIESState{
      mean,
      mx::zeros({config.num_dims}, mx::float32),
      mx::zeros({config.num_dims}, mx::float32),
      mx::array(config.sigma_init, mx::float32),
      mean,
      mx::array(-std::numeric_limits<float>::infinity(), mx::float32),
      mx::array(0, mx::int32),
      mx::random::key(seed)};
}

std::pair<mx::array, OpenAIESState> openai_es_ask(
    const OpenAIESState& state,
    const OpenAIESConfig& config) {
  auto [next_key, noise_key] = mx::random::split(state.rng_key);
  mx::array solutions = state.mean;
  if (kernels::is_gpu_active() && config.popsize >= 2 && (config.popsize % 2 == 0)) {
    auto [k1, k2] = mx::random::split(noise_key);
    auto z_half = mx::random::normal({config.popsize / 2, config.num_dims}, mx::float32, k1);
    solutions = kernels::fused_antithetic_ask(state.mean, state.sigma, z_half, false);
  } else {
    auto eps = sample_antithetic_noise(config.popsize, config.num_dims, noise_key);
    solutions = state.mean + state.sigma * eps;
  }

  OpenAIESState next_state = state;
  next_state.rng_key = next_key;
  return {solutions, next_state};
}

OpenAIESState openai_es_tell(
    const OpenAIESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const OpenAIESConfig& config) {
  validate_solutions_shape(solutions, config.popsize, config.num_dims, "OpenAIES");
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {config.popsize});
  auto [best_params, best_fitness] =
      update_best(state.best_params, state.best_fitness, solutions, f);

  auto next_gen = state.generation + mx::array(1, mx::int32);
  auto shaped = config.use_rank_shaping ? centered_rank_shaping(f) : zscore_shaping(f);
  auto eps = (solutions - state.mean) / state.sigma;
  auto inv_scale = mx::array(1.0f / static_cast<float>(config.popsize), mx::float32) / state.sigma;
  auto grad = mx::matmul(shaped, eps) * inv_scale;
  if (config.l2_decay > 0.0f) {
    grad = grad - mx::array(config.l2_decay, mx::float32) * state.mean;
  }
  auto [next_mean, next_m, next_v] = kernels::fused_adam_ascent(
      state.mean,
      state.m,
      state.v,
      grad,
      next_gen,
      config.lr,
      config.beta1,
      config.beta2,
      config.eps);

  auto next_sigma = mx::maximum(
      state.sigma * mx::array(config.sigma_decay, mx::float32),
      mx::array(config.sigma_min, mx::float32));

  return OpenAIESState{
      next_mean,
      next_m,
      next_v,
      next_sigma,
      best_params,
      best_fitness,
      next_gen,
      state.rng_key};
}

// ============================================================================
// 3. SNES (Separable Natural Evolution Strategies)
// ============================================================================

SNESState snes_init(
    const SNESConfig& config,
    uint64_t seed,
    const std::optional<mx::array>& init_mean) {
  validate_dims_pop(config.num_dims, config.popsize, "SNES");
  if (config.sigma_init <= 0.0f || config.sigma_min <= 0.0f || config.sigma_max < config.sigma_min) {
    throw std::invalid_argument("SNES: require sigma_init > 0 and 0 < sigma_min <= sigma_max");
  }
  auto mean = resolve_init_mean(config.num_dims, init_mean);
  float log_s0 = std::log(config.sigma_init);
  auto log_sigma = mx::full({config.num_dims}, mx::array(log_s0, mx::float32));
  return SNESState{
      mean,
      log_sigma,
      mean,
      mx::array(-std::numeric_limits<float>::infinity(), mx::float32),
      mx::array(0, mx::int32),
      mx::random::key(seed)};
}

std::pair<mx::array, SNESState> snes_ask(
    const SNESState& state,
    const SNESConfig& config) {
  auto [next_key, noise_key] = mx::random::split(state.rng_key);
  mx::array solutions = state.mean;
  if (kernels::is_gpu_active() && config.popsize >= 2 && (config.popsize % 2 == 0)) {
    auto [k1, k2] = mx::random::split(noise_key);
    auto z_half = mx::random::normal({config.popsize / 2, config.num_dims}, mx::float32, k1);
    solutions = kernels::fused_antithetic_ask(state.mean, state.log_sigma, z_half, true);
  } else {
    auto eps = sample_antithetic_noise(config.popsize, config.num_dims, noise_key);
    auto sigma = mx::exp(state.log_sigma);
    solutions = state.mean + sigma * eps;
  }

  SNESState next_state = state;
  next_state.rng_key = next_key;
  return {solutions, next_state};
}

SNESState snes_tell(
    const SNESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const SNESConfig& config) {
  validate_solutions_shape(solutions, config.popsize, config.num_dims, "SNES");
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {config.popsize});
  auto [best_params, best_fitness] =
      update_best(state.best_params, state.best_fitness, solutions, f);

  float lr_sigma = config.lr_sigma;
  if (lr_sigma <= 0.0f) {
    float d = static_cast<float>(config.num_dims);
    lr_sigma = (3.0f + std::log(d)) / (5.0f * std::sqrt(d));
  }

  auto u = snes_utility_shaping(f);  // (popsize,) — single-sort Metal scatter on GPU!
  auto sigma = mx::exp(state.log_sigma);
  auto eps = (solutions - state.mean) / sigma;

  auto grad_mean = mx::matmul(u, eps);                                 // (num_dims,)
  auto grad_sigma = mx::matmul(u, mx::square(eps) - mx::array(1.0f));  // (num_dims,)

  auto [next_mean, next_log_sigma] = kernels::fused_snes_update(
      state.mean,
      state.log_sigma,
      grad_mean,
      grad_sigma,
      config.lr_mean,
      lr_sigma,
      std::log(config.sigma_min),
      std::log(config.sigma_max));

  auto next_gen = state.generation + mx::array(1, mx::int32);
  return SNESState{
      next_mean,
      next_log_sigma,
      best_params,
      best_fitness,
      next_gen,
      state.rng_key};
}

// ============================================================================
// 4. CMA-ES (Canonical (mu/mu_w, lambda)-CMA-ES, Hansen 2016)
// ============================================================================

int cma_es_default_popsize(int num_dims) {
  if (num_dims <= 0) {
    throw std::invalid_argument("CMAES: num_dims must be > 0");
  }
  return 4 + static_cast<int>(std::floor(3.0 * std::log(static_cast<double>(num_dims))));
}

namespace {

int resolve_cma_popsize(const CMAESConfig& config) {
  if (config.num_dims <= 0) {
    throw std::invalid_argument("CMAES: num_dims must be > 0");
  }
  return (config.popsize > 0) ? config.popsize : cma_es_default_popsize(config.num_dims);
}

} // namespace

CMAESState cma_es_init(
    const CMAESConfig& config,
    uint64_t seed,
    const std::optional<mx::array>& init_mean) {
  int popsize = resolve_cma_popsize(config);
  validate_dims_pop(config.num_dims, popsize, "CMAES");
  if (config.sigma_init <= 0.0f || config.sigma_min <= 0.0f || config.sigma_max < config.sigma_min) {
    throw std::invalid_argument("CMAES: require sigma_init > 0 and 0 < sigma_min <= sigma_max");
  }
  if (config.elite_ratio <= 0.0f || config.elite_ratio > 1.0f) {
    throw std::invalid_argument("CMAES: elite_ratio must be in (0, 1]");
  }
  if (config.eig_eps <= 0.0f) {
    throw std::invalid_argument("CMAES: eig_eps must be > 0");
  }

  int n = config.num_dims;
  auto mean = resolve_init_mean(n, init_mean);
  auto eye = mx::eye(n, mx::float32);

  return CMAESState{
      mean,
      mx::array(config.sigma_init, mx::float32),
      mx::zeros({n}, mx::float32),
      mx::zeros({n}, mx::float32),
      eye,
      eye,
      mx::ones({n}, mx::float32),
      eye,
      mean,
      mx::array(-std::numeric_limits<float>::infinity(), mx::float32),
      mx::array(0, mx::int32),
      mx::random::key(seed),
      0};
}

std::pair<mx::array, CMAESState> cma_es_ask(
    const CMAESState& state,
    const CMAESConfig& config) {
  int popsize = resolve_cma_popsize(config);
  int n = config.num_dims;

  auto [next_key, noise_key] = mx::random::split(state.rng_key);
  mx::array z = config.antithetic
                    ? sample_antithetic_noise(popsize, n, noise_key)
                    : mx::random::normal({popsize, n}, mx::float32, noise_key);

  // y_k = B @ (D * z_k)  =>  row form: Y = (Z * D) @ B^T
  auto y = mx::matmul(z * state.D, mx::transpose(state.B));
  auto solutions = state.mean + state.sigma * y;

  CMAESState next_state = state;
  next_state.rng_key = next_key;
  return {solutions, next_state};
}

CMAESState cma_es_tell(
    const CMAESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const CMAESConfig& config) {
  int popsize = resolve_cma_popsize(config);
  int n = config.num_dims;
  double nd = static_cast<double>(n);

  validate_solutions_shape(solutions, popsize, n, "CMAES");
  auto f = mx::reshape(mx::astype(fitness, mx::float32), {popsize});
  auto [best_params, best_fitness] =
      update_best(state.best_params, state.best_fitness, solutions, f);

  // Number of parents mu and cached log-recombination weights (Hansen 2016)
  int mu = std::max(
      1,
      std::min(popsize, static_cast<int>(std::floor(config.elite_ratio * popsize))));

  const auto& w_entry = cached_cma_weights(mu);
  const auto& weights = w_entry.weights;
  double mu_eff = w_entry.mu_eff;

  // Hansen 2016 strategy constants
  double c_sigma = (mu_eff + 2.0) / (nd + mu_eff + 5.0);
  double d_sigma =
      1.0 + 2.0 * std::max(0.0, std::sqrt((mu_eff - 1.0) / (nd + 1.0)) - 1.0) + c_sigma;
  double chi_n = std::sqrt(nd) * (1.0 - 1.0 / (4.0 * nd) + 1.0 / (21.0 * nd * nd));

  double c_c = (4.0 + mu_eff / nd) / (nd + 4.0 + 2.0 * mu_eff / nd);
  double c_1 = 2.0 / ((nd + 1.3) * (nd + 1.3) + mu_eff);
  double c_mu = std::min(
      1.0 - c_1,
      2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nd + 2.0) * (nd + 2.0) + mu_eff));

  // Select top-mu elites (descending fitness)
  auto sorted_desc = mx::argsort(-f);
  auto elite_idx = mx::slice(sorted_desc, {0}, {mu}, {1});
  auto elites = mx::take(solutions, elite_idx, 0);  // (mu, N)

  // Unscaled displacements y_i = (x_i - m) / sigma
  auto y_elites = (elites - state.mean) / state.sigma;  // (mu, N)
  auto y_w = mx::matmul(weights, y_elites);             // (N,)
  auto next_mean = state.mean + mx::array(config.c_m, mx::float32) * state.sigma * y_w;

  // Step-size evolution path p_sigma (CSA)
  float ps_coeff = static_cast<float>(std::sqrt(c_sigma * (2.0 - c_sigma) * mu_eff));
  auto c_inv_y = mx::matmul(y_w, state.invsqrtC);  // invsqrtC is symmetric
  auto next_p_sigma = mx::array(static_cast<float>(1.0 - c_sigma), mx::float32) * state.p_sigma +
                      mx::array(ps_coeff, mx::float32) * c_inv_y;

  auto norm_ps = mx::sqrt(mx::sum(mx::square(next_p_sigma)) + mx::array(1e-20f, mx::float32));

  // Generation counter (1-indexed step t for h_sigma)
  auto next_gen = state.generation + mx::array(1, mx::int32);
  auto t_f = mx::astype(next_gen, mx::float32);

  // Heaviside stall indicator h_sigma (pure lazy on-device)
  auto one_minus_cs = mx::array(static_cast<float>(1.0 - c_sigma), mx::float32);
  auto ps_denom = mx::sqrt(
      mx::array(1.0f, mx::float32) - mx::power(one_minus_cs, mx::array(2.0f, mx::float32) * t_f));
  float h_thresh = static_cast<float>((1.4 + 2.0 / (nd + 1.0)) * chi_n);
  auto h_sig = mx::astype((norm_ps / ps_denom) < mx::array(h_thresh, mx::float32), mx::float32);

  // Step-size adaptation with exponent clamp for outlier safety
  auto exp_arg = mx::clip(
      mx::array(static_cast<float>(c_sigma / d_sigma), mx::float32) *
          (norm_ps / mx::array(static_cast<float>(chi_n), mx::float32) -
           mx::array(1.0f, mx::float32)),
      mx::array(-1.0f, mx::float32),
      mx::array(1.0f, mx::float32));
  auto next_sigma = mx::clip(
      state.sigma * mx::exp(exp_arg),
      mx::array(config.sigma_min, mx::float32),
      mx::array(config.sigma_max, mx::float32));

  // Covariance evolution path p_c
  float pc_coeff = static_cast<float>(std::sqrt(c_c * (2.0 - c_c) * mu_eff));
  auto next_p_c = mx::array(static_cast<float>(1.0 - c_c), mx::float32) * state.p_c +
                  h_sig * mx::array(pc_coeff, mx::float32) * y_w;

  // Rank-mu covariance estimate: sum_i w_i y_i y_i^T = Y^T diag(w) Y
  auto weighted_y = mx::expand_dims(weights, 1) * y_elites;
  auto rank_mu = mx::matmul(mx::transpose(y_elites), weighted_y);

  // Fused rank-1 + rank-mu symmetric covariance update (Metal kernel on GPU)
  auto delta_h = (mx::array(1.0f, mx::float32) - h_sig) *
                 mx::array(static_cast<float>(c_c * (2.0 - c_c)), mx::float32);
  auto cov_decay = mx::array(static_cast<float>(1.0 - c_1 - c_mu), mx::float32) +
                   mx::array(static_cast<float>(c_1), mx::float32) * delta_h;
  auto next_C = kernels::fused_cma_cov_update(
      state.C,
      next_p_c,
      rank_mu,
      cov_decay,
      static_cast<float>(c_1),
      static_cast<float>(c_mu));

  // Lazy eigendecomposition: Hansen (2016) Appendix A recommends every floor(1 / (10 * N * (c_1 + c_mu))) gens
  int next_step = state.step + 1;
  int interval = config.eig_interval;
  if (interval <= 0) {
    interval = std::max(1, static_cast<int>(std::floor(0.1 / ((c_1 + c_mu) * nd))));
  }

  mx::array next_B = state.B;
  mx::array next_D = state.D;
  mx::array next_invsqrtC = state.invsqrtC;
  if (next_step % interval == 0) {
    auto [eigvals, B_new] = mx::linalg::eigh(next_C, "L", mx::Device::cpu);
    auto D_new = mx::sqrt(mx::maximum(eigvals, mx::array(config.eig_eps, mx::float32)));
    auto inv_D = mx::array(1.0f, mx::float32) / D_new;
    next_B = std::move(B_new);
    next_D = std::move(D_new);
    next_invsqrtC = mx::matmul(next_B * inv_D, mx::transpose(next_B));
  }

  return CMAESState{
      next_mean,
      next_sigma,
      next_p_sigma,
      next_p_c,
      next_C,
      next_B,
      next_D,
      next_invsqrtC,
      best_params,
      best_fitness,
      next_gen,
      state.rng_key,
      next_step};
}

} // namespace mane
