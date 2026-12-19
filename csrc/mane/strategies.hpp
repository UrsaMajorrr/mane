#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Fitness Shaping Utilities (pure functional, C++ / MLX)
// ============================================================================

/// Centered rank transform in [-0.5, +0.5] (Salimans et al., 2017).
mx::array centered_rank_shaping(const mx::array& fitness);

/// SNES log-utility weights summing to 0 (Schaul et al., 2011).
mx::array snes_utility_shaping(const mx::array& fitness);

/// Z-score fitness normalization: (f - mean(f)) / (std(f) + eps).
mx::array zscore_shaping(const mx::array& fitness, float eps = 1e-8f);

// ============================================================================
// 1. SimpleGA (Elitism + Truncation/Tournament Selection + Crossover + Gaussian Mutation)
// ============================================================================

struct SimpleGAConfig {
  int num_dims = 0;
  int popsize = 64;
  float sigma_init = 0.1f;
  float sigma_decay = 0.999f;
  float sigma_min = 0.001f;
  float elite_ratio = 0.25f;
  float crossover_rate = 0.0f;
  float init_std = 0.1f;
};

struct SimpleGAState {
  mx::array population;    // (popsize, num_dims) float32
  mx::array best_params;   // (num_dims,) float32
  mx::array best_fitness;  // () float32
  mx::array sigma;         // () float32
  mx::array generation;    // () int32
  mx::array rng_key;       // (2,) uint32
};

SimpleGAState simple_ga_init(
    const SimpleGAConfig& config,
    uint64_t seed = 0,
    const std::optional<mx::array>& init_mean = std::nullopt);

std::pair<mx::array, SimpleGAState> simple_ga_ask(
    const SimpleGAState& state,
    const SimpleGAConfig& config);

SimpleGAState simple_ga_tell(
    const SimpleGAState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const SimpleGAConfig& config);

// ============================================================================
// 2. OpenAI-ES (Antithetic Sampling + Centered Rank Shaping + Fused Adam Ascent)
// ============================================================================

struct OpenAIESConfig {
  int num_dims = 0;
  int popsize = 64;
  float sigma_init = 0.1f;
  float sigma_decay = 0.999f;
  float sigma_min = 0.001f;
  float lr = 0.05f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float l2_decay = 0.0f;
  bool use_rank_shaping = true;
};

struct OpenAIESState {
  mx::array mean;          // (num_dims,) float32
  mx::array m;             // (num_dims,) float32
  mx::array v;             // (num_dims,) float32
  mx::array sigma;         // () float32
  mx::array best_params;   // (num_dims,) float32
  mx::array best_fitness;  // () float32
  mx::array generation;    // () int32
  mx::array rng_key;       // (2,) uint32
};

OpenAIESState openai_es_init(
    const OpenAIESConfig& config,
    uint64_t seed = 0,
    const std::optional<mx::array>& init_mean = std::nullopt);

std::pair<mx::array, OpenAIESState> openai_es_ask(
    const OpenAIESState& state,
    const OpenAIESConfig& config);

OpenAIESState openai_es_tell(
    const OpenAIESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const OpenAIESConfig& config);

// ============================================================================
// 3. SNES (Separable Natural Evolution Strategies with Diagonal Covariance Adaptation)
// ============================================================================

struct SNESConfig {
  int num_dims = 0;
  int popsize = 64;
  float sigma_init = 0.5f;
  float sigma_min = 1e-4f;
  float sigma_max = 10.0f;
  float lr_mean = 1.0f;
  float lr_sigma = -1.0f;  // <= 0 auto-computes theoretical (3 + ln(d)) / (5 * sqrt(d))
};

struct SNESState {
  mx::array mean;          // (num_dims,) float32
  mx::array log_sigma;     // (num_dims,) float32
  mx::array best_params;   // (num_dims,) float32
  mx::array best_fitness;  // () float32
  mx::array generation;    // () int32
  mx::array rng_key;       // (2,) uint32
};

SNESState snes_init(
    const SNESConfig& config,
    uint64_t seed = 0,
    const std::optional<mx::array>& init_mean = std::nullopt);

std::pair<mx::array, SNESState> snes_ask(
    const SNESState& state,
    const SNESConfig& config);

SNESState snes_tell(
    const SNESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const SNESConfig& config);

// ============================================================================
// 4. CMA-ES (Canonical (mu/mu_w, lambda)-CMA-ES, Hansen 2016)
// ============================================================================

struct CMAESConfig {
  int num_dims = 0;
  int popsize = 0;  // <= 0 auto-computes Hansen default: 4 + floor(3 * ln(num_dims))
  float sigma_init = 0.5f;
  float sigma_min = 1e-6f;
  float sigma_max = 1e6f;
  float elite_ratio = 0.5f;
  float c_m = 1.0f;
  float eig_eps = 1e-12f;
  bool antithetic = false;
  int eig_interval = 0;  // <= 0 auto lazy eigendecomposition; >= 1 decompose every k gens
};

struct CMAESState {
  mx::array mean;          // (num_dims,) float32
  mx::array sigma;         // () float32
  mx::array p_sigma;       // (num_dims,) float32
  mx::array p_c;           // (num_dims,) float32
  mx::array C;             // (num_dims, num_dims) float32
  mx::array B;             // (num_dims, num_dims) float32
  mx::array D;             // (num_dims,) float32
  mx::array invsqrtC;      // (num_dims, num_dims) float32
  mx::array best_params;   // (num_dims,) float32
  mx::array best_fitness;  // () float32
  mx::array generation;    // () int32
  mx::array rng_key;       // (2,) uint32
  int step = 0;            // host-side generation counter for zero-sync lazy eigh
};

/// Resolve effective CMA-ES population size (handles popsize <= 0 Hansen default).
int cma_es_default_popsize(int num_dims);

CMAESState cma_es_init(
    const CMAESConfig& config,
    uint64_t seed = 0,
    const std::optional<mx::array>& init_mean = std::nullopt);

std::pair<mx::array, CMAESState> cma_es_ask(
    const CMAESState& state,
    const CMAESConfig& config);

CMAESState cma_es_tell(
    const CMAESState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const CMAESConfig& config);

} // namespace mane
