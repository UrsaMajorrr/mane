#include "mane/qd_emitters.hpp"
#include "mane/metal_kernels.hpp"
#include "mane/strategies.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mane {

namespace {

struct FastRng {
  uint64_t s;
  explicit FastRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform() {
    return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
  }
  int randint(int bound) {
    return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
  }
  float normal() {
    float u1 = std::max(1e-7f, uniform());
    float u2 = uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
  }
};

mx::array sample_init_point(const MapElitesConfig& cfg, FastRng& rng) {
  int N = cfg.num_dims;
  std::vector<float> buf(static_cast<size_t>(N));
  bool finite_box = std::isfinite(cfg.min_bound) && std::isfinite(cfg.max_bound);
  for (int i = 0; i < N; ++i) {
    float v = finite_box
                  ? (cfg.min_bound + rng.uniform() * (cfg.max_bound - cfg.min_bound))
                  : (cfg.init_mean + cfg.init_sigma * rng.normal());
    if (std::isfinite(cfg.min_bound) && v < cfg.min_bound) v = cfg.min_bound;
    if (std::isfinite(cfg.max_bound) && v > cfg.max_bound) v = cfg.max_bound;
    buf[static_cast<size_t>(i)] = v;
  }
  return mx::array(buf.data(), {N}, mx::float32);
}

mx::array sample_archive_elite_or_init(
    const MapElitesState& archive,
    const MapElitesConfig& cfg,
    FastRng& rng) {
  if (archive.num_filled <= 0) {
    return sample_init_point(cfg, rng);
  }
  // Only evaluate lightweight 1D occupancy — NEVER copy the entire (C, N) elite_params to CPU!
  auto occ_c = mx::contiguous(archive.occupied);
  mx::eval(occ_c);
  const bool* occ = occ_c.data<bool>();
  std::vector<int> filled;
  filled.reserve(static_cast<size_t>(archive.num_filled));
  for (int c = 0; c < archive.num_cells; ++c) {
    if (occ[c]) filled.push_back(c);
  }
  if (filled.empty()) return sample_init_point(cfg, rng);
  int32_t pick = filled[static_cast<size_t>(rng.randint(static_cast<int>(filled.size())))];
  return mx::squeeze(mx::take(archive.elite_params, mx::array(&pick, {1}, mx::int32), 0), 0);
}

mx::array sample_unit_dir(int D, FastRng& rng) {
  std::vector<float> v(static_cast<size_t>(D));
  float norm2 = 0.0f;
  for (int d = 0; d < D; ++d) {
    v[static_cast<size_t>(d)] = rng.normal();
    norm2 += v[static_cast<size_t>(d)] * v[static_cast<size_t>(d)];
  }
  float inv = 1.0f / std::sqrt(std::max(1e-12f, norm2));
  for (float& x : v) x *= inv;
  return mx::array(v.data(), {D}, mx::float32);
}

mx::array clamp_box(const mx::array& x, float lo, float hi) {
  mx::array out = x;
  if (std::isfinite(lo)) out = mx::maximum(out, mx::array(lo, mx::float32));
  if (std::isfinite(hi)) out = mx::minimum(out, mx::array(hi, mx::float32));
  return out;
}

struct CachedCmaWeights {
  mx::array weights;
  double mu_eff;
};

// Cached canonical Hansen (2016) log-recombination weights for `mu` selected parents
const CachedCmaWeights& cached_qd_cma_weights(int mu) {
  static std::mutex mtx;
  static std::unordered_map<int, CachedCmaWeights> cache;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(mu);
  if (it != cache.end()) return it->second;

  std::vector<float> w(static_cast<size_t>(mu));
  double sum_w = 0.0;
  for (int i = 0; i < mu; ++i) {
    double wi = std::log(static_cast<double>(mu) + 0.5) - std::log(static_cast<double>(i + 1));
    w[static_cast<size_t>(i)] = static_cast<float>(wi);
    sum_w += wi;
  }
  double sum_w2 = 0.0;
  for (int i = 0; i < mu; ++i) {
    w[static_cast<size_t>(i)] = static_cast<float>(w[static_cast<size_t>(i)] / sum_w);
    double wi = static_cast<double>(w[static_cast<size_t>(i)]);
    sum_w2 += wi * wi;
  }
  double mu_eff = 1.0 / std::max(1e-12, sum_w2);
  auto arr = mx::array(w.data(), {mu}, mx::float32);
  auto [ins, _] = cache.emplace(mu, CachedCmaWeights{std::move(arr), mu_eff});
  return ins->second;
}

// Batched multi-emitter Hansen (2016) CMA-ES update (eliminates per-emitter GPU syncs!):
//   Phase 1: build y_w, p_sigma, norm_ps lazily for all active emitters -> 1 batched mx::eval
//   Phase 2: update sigma, p_c, C (via fused Metal kernel) & queue needed eigh -> 1 batched mx::eval
//   Phase 3: validate eigenvalues and rebuild B, D, invsqrtC lazily.
struct PendingCmaUpdate {
  int emitter_idx = -1;
  mx::array* mean = nullptr;
  float* sigma = nullptr;
  mx::array* p_sigma = nullptr;
  mx::array* p_c = nullptr;
  mx::array* C = nullptr;
  mx::array* B = nullptr;
  mx::array* D = nullptr;
  mx::array* invsqrtC = nullptr;
  int* step_count = nullptr;
  int* eig_steps = nullptr;
  mx::array y_ranked = mx::zeros({0}, mx::float32);
  int dim = 0;
  double mu_eff = 1.0;
  double c_sigma = 0.0;
  double d_sigma = 1.0;
  double chi_n = 1.0;
  double c_c = 0.0;
  double c_1 = 0.0;
  double c_mu = 0.0;
  mx::array y_w = mx::zeros({0}, mx::float32);
  mx::array norm_ps_arr = mx::zeros({0}, mx::float32);
  bool ok = true;
  bool needs_eig = false;
  mx::array eigvals = mx::zeros({0}, mx::float32);
  mx::array eigvecs = mx::zeros({0}, mx::float32);
};

void run_batched_cma_updates(
    std::vector<PendingCmaUpdate>& jobs,
    int eig_interval,
    float sigma_min,
    float sigma_max,
    float eig_eps,
    bool update_mean) {
  if (jobs.empty()) return;

  // Phase 1: build mean, p_sigma, and norm_ps lazily across all active emitters
  std::vector<mx::array> ps_norms;
  ps_norms.reserve(jobs.size());
  for (auto& j : jobs) {
    int mu = j.y_ranked.shape(0);
    j.dim = j.y_ranked.shape(1);
    if (mu <= 0) {
      j.ok = false;
      continue;
    }
    double nd = static_cast<double>(j.dim);
    const auto& we = cached_qd_cma_weights(mu);
    j.mu_eff = we.mu_eff;
    j.c_sigma = (j.mu_eff + 2.0) / (nd + j.mu_eff + 5.0);
    j.d_sigma = 1.0 + 2.0 * std::max(0.0, std::sqrt((j.mu_eff - 1.0) / (nd + 1.0)) - 1.0) + j.c_sigma;
    j.chi_n = std::sqrt(nd) * (1.0 - 1.0 / (4.0 * nd) + 1.0 / (21.0 * nd * nd));
    j.c_c = (4.0 + j.mu_eff / nd) / (nd + 4.0 + 2.0 * j.mu_eff / nd);
    j.c_1 = 2.0 / ((nd + 1.3) * (nd + 1.3) + j.mu_eff);
    j.c_mu = std::min(
        1.0 - j.c_1,
        2.0 * (j.mu_eff - 2.0 + 1.0 / j.mu_eff) / ((nd + 2.0) * (nd + 2.0) + j.mu_eff));

    j.y_w = mx::matmul(we.weights, j.y_ranked);
    if (update_mean) {
      *j.mean = *j.mean + mx::array(*j.sigma, mx::float32) * j.y_w;
    }

    float ps_coeff = static_cast<float>(std::sqrt(j.c_sigma * (2.0 - j.c_sigma) * j.mu_eff));
    auto c_inv_y = mx::matmul(j.y_w, *j.invsqrtC);
    *j.p_sigma = mx::array(static_cast<float>(1.0 - j.c_sigma), mx::float32) * (*j.p_sigma) +
                 mx::array(ps_coeff, mx::float32) * c_inv_y;
    *(j.step_count) += 1;
    j.norm_ps_arr = mx::sqrt(mx::sum(mx::square(*j.p_sigma)) + mx::array(1e-20f, mx::float32));
    ps_norms.push_back(j.norm_ps_arr);
  }
  if (!ps_norms.empty()) mx::eval(ps_norms);

  // Phase 2: step-size adaptation, fused covariance update, and single batched eigh dispatch
  std::vector<size_t> eig_job_indices;
  std::vector<mx::array> eig_C_list;
  eig_job_indices.reserve(jobs.size());
  eig_C_list.reserve(jobs.size());
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    auto& j = jobs[ji];
    if (!j.ok) continue;
    float norm_ps = j.norm_ps_arr.item<float>();
    if (!std::isfinite(norm_ps)) {
      j.ok = false;
      continue;
    }

    double nd = static_cast<double>(j.dim);
    double ps_denom = std::sqrt(std::max(1e-12, 1.0 - std::pow(1.0 - j.c_sigma, 2.0 * (*j.step_count))));
    double h_thresh = (1.4 + 2.0 / (nd + 1.0)) * j.chi_n;
    float h_sig = ((static_cast<double>(norm_ps) / ps_denom) < h_thresh) ? 1.0f : 0.0f;

    double exp_arg = std::max(-1.0, std::min(1.0, (j.c_sigma / j.d_sigma) * (norm_ps / j.chi_n - 1.0)));
    *j.sigma = static_cast<float>((*j.sigma) * std::exp(exp_arg));
    if (!std::isfinite(*j.sigma) || *j.sigma < sigma_min || *j.sigma > sigma_max) {
      j.ok = false;
      continue;
    }

    float pc_coeff = static_cast<float>(h_sig * std::sqrt(j.c_c * (2.0 - j.c_c) * j.mu_eff));
    *j.p_c = mx::array(static_cast<float>(1.0 - j.c_c), mx::float32) * (*j.p_c) +
             mx::array(pc_coeff, mx::float32) * j.y_w;

    const auto& we = cached_qd_cma_weights(j.y_ranked.shape(0));
    auto weighted_y = mx::expand_dims(we.weights, 1) * j.y_ranked;
    auto rank_mu = mx::matmul(mx::transpose(j.y_ranked), weighted_y);
    double delta_h = (1.0 - static_cast<double>(h_sig)) * j.c_c * (2.0 - j.c_c);
    float c_keep = static_cast<float>(1.0 - j.c_1 - j.c_mu + j.c_1 * delta_h);
    *j.C = kernels::fused_cma_cov_update(
        *j.C,
        *j.p_c,
        rank_mu,
        mx::array(c_keep, mx::float32),
        static_cast<float>(j.c_1),
        static_cast<float>(j.c_mu));

    *(j.eig_steps) += 1;
    // Hansen (2016) O(N^2) eigendecomposition cadence (matching strategies.cpp)
    int eff_eig_interval = (eig_interval > 0)
                               ? eig_interval
                               : std::max(1, static_cast<int>(std::floor(0.1 / std::max(1e-9, nd * (j.c_1 + j.c_mu)))));
    if (*j.eig_steps >= eff_eig_interval) {
      *j.eig_steps = 0;
      j.needs_eig = true;
      eig_job_indices.push_back(ji);
      eig_C_list.push_back(*j.C);
    }
  }

  // Run ONE batched (M, dim, dim) eigh + ONE sync instead of M separate GPU->CPU->GPU roundtrips!
  if (!eig_C_list.empty()) {
    auto C_stack = mx::stack(eig_C_list, 0);  // (M, dim, dim)
    auto [ev_all, evec_all] = mx::linalg::eigh(C_stack, "L", mx::Device::cpu);
    auto ev_c = mx::contiguous(ev_all);
    mx::eval({ev_c, evec_all});

    int M = static_cast<int>(eig_job_indices.size());
    int dim = jobs[eig_job_indices[0]].dim;
    const float* ev_ptr = ev_c.data<float>();

    // Phase 3: validate eigenvalues and rebuild B, D, invsqrtC in batched matmul
    auto clamped_all = mx::maximum(ev_c, mx::array(eig_eps, mx::float32));
    auto D_all = mx::sqrt(clamped_all);                                       // (M, dim)
    auto inv_D_all = mx::array(1.0f, mx::float32) / D_all;                    // (M, dim)
    auto invsqrt_all = mx::matmul(
        evec_all * mx::expand_dims(inv_D_all, 1),
        mx::swapaxes(evec_all, 1, 2));                                        // (M, dim, dim)

    for (int m = 0; m < M; ++m) {
      auto& j = jobs[eig_job_indices[static_cast<size_t>(m)]];
      const float* ev = ev_ptr + static_cast<size_t>(m * dim);
      float min_ev = ev[0];
      float max_ev = ev[dim - 1];
      if (!std::isfinite(min_ev) || !std::isfinite(max_ev) ||
          max_ev > 1e14f * std::max(eig_eps, min_ev)) {
        j.ok = false;
        continue;
      }
      *j.D = mx::squeeze(mx::slice(D_all, {m, 0}, {m + 1, dim}), 0);
      *j.B = mx::squeeze(mx::slice(evec_all, {m, 0, 0}, {m + 1, dim, dim}), 0);
      *j.invsqrtC = mx::squeeze(mx::slice(invsqrt_all, {m, 0, 0}, {m + 1, dim, dim}), 0);
    }
  }
}

void adam_ascent_step_lazy(
    mx::array& param,
    mx::array& m,
    mx::array& v,
    int& t,
    const mx::array& grad,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float min_bound,
    float max_bound) {
  t += 1;
  auto [next_p, next_m, next_v] = kernels::fused_adam_ascent(
      param, m, v, grad, mx::array(t, mx::int32), lr, beta1, beta2, eps);
  param = clamp_box(next_p, min_bound, max_bound);
  m = std::move(next_m);
  v = std::move(next_v);
}

} // namespace

// ============================================================================
// 1. ME-ES (Colas et al., 2020)
// ============================================================================

MeesState mees_init(const MeesConfig& config, uint64_t seed) {
  if (config.emitter_types.empty() || config.batch_size < 2 || config.sigma <= 0.0f) {
    throw std::invalid_argument("MeesConfig: require >= 1 emitter, batch_size >= 2, sigma > 0");
  }
  FastRng rng(seed ? seed : 0x9e3779b97f4a7c15ULL);
  auto archive = map_elites_init(config.archive, rng.next_u64());
  NoveltyConfig ncfg = config.novelty;
  ncfg.descriptor_dim = config.archive.descriptor_dim;
  auto novelty = novelty_init(ncfg, rng.next_u64());

  int N = config.archive.num_dims;
  std::vector<MeesEmitterSlot> slots;
  slots.reserve(config.emitter_types.size());
  for (auto t : config.emitter_types) {
    slots.push_back(MeesEmitterSlot{
        t,
        sample_init_point(config.archive, rng),
        mx::zeros({N}, mx::float32),
        mx::zeros({N}, mx::float32),
        mx::zeros({config.batch_size, N}, mx::float32),
        0,
        0,
        0});
  }
  return MeesState{std::move(archive), std::move(novelty), std::move(slots), 0, 0, rng.s};
}

std::pair<mx::array, MeesState> mees_ask(const MeesState& state, const MeesConfig& config) {
  MeesState next = state;
  FastRng rng(next.rng_state);
  int E = static_cast<int>(next.emitters.size());
  int B = config.batch_size;
  int N = config.archive.num_dims;

  // Generate ALL normal noise on device in ONE dispatch (no C++ scalar Box-Muller loop!)
  int start_idx = (B >= 3) ? 1 : 0;
  int rem = B - start_idx;
  mx::array eps_all = mx::zeros({E, B, N}, mx::float32);
  auto key = mx::random::key(rng.next_u64());
  if (config.antithetic && rem >= 2) {
    int half = rem / 2;
    auto [k1, k2] = mx::random::split(key);
    auto z_half = mx::random::normal({E, half, N}, mx::float32, 0.0f, 1.0f, k1);
    std::vector<mx::array> parts;
    if (start_idx > 0) parts.push_back(mx::zeros({E, 1, N}, mx::float32));
    parts.push_back(z_half);
    parts.push_back(-z_half);
    if (rem % 2 == 1) {
      parts.push_back(mx::random::normal({E, 1, N}, mx::float32, 0.0f, 1.0f, k2));
    }
    eps_all = mx::concatenate(parts, 1);
  } else {
    auto z_rem = mx::random::normal({E, rem, N}, mx::float32, 0.0f, 1.0f, key);
    if (start_idx > 0) {
      eps_all = mx::concatenate({mx::zeros({E, 1, N}, mx::float32), z_rem}, 1);
    } else {
      eps_all = z_rem;
    }
  }

  std::vector<mx::array> chunks;
  chunks.reserve(static_cast<size_t>(E));
  auto sig_arr = mx::array(config.sigma, mx::float32);
  for (int e = 0; e < E; ++e) {
    auto& slot = next.emitters[static_cast<size_t>(e)];
    auto eps_mx = mx::squeeze(mx::slice(eps_all, {e, 0, 0}, {e + 1, B, N}), 0);
    auto sols = clamp_box(
        slot.mean + sig_arr * eps_mx,
        config.archive.min_bound,
        config.archive.max_bound);
    // Store actual realized perturbation (after any box clamping) for exact ES gradient
    slot.last_eps = (sols - slot.mean) / sig_arr;
    chunks.push_back(sols);
  }
  next.rng_state = rng.s;
  return {mx::concatenate(chunks, 0), std::move(next)};
}

std::pair<mx::array, mx::array> mees_tell_inplace(
    MeesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MeesConfig& config) {
  int E = static_cast<int>(state.emitters.size());
  int B = config.batch_size;
  int N = config.archive.num_dims;
  if (solutions.shape(0) != E * B) {
    throw std::invalid_argument("mees_tell: solutions rows must equal num_emitters * batch_size");
  }

  // 1. Snapshot occupied archive descriptors BEFORE insertion for Colas et al. (2020) Explore ES:
  //    Scoring each perturbation against the existing archive ONLY (excluding the emitter's own
  //    antithetic perturbation cloud!) preserves a crisp, non-canceling novelty ES gradient!
  bool has_explore = false;
  for (const auto& s : state.emitters) {
    if (s.type == MeesEmitterType::Explore) has_explore = true;
  }

  mx::array nov_all = mx::zeros({E * B}, mx::float32);
  if (has_explore) {
    if (state.archive.num_filled > 0) {
      auto occ_c = mx::contiguous(state.archive.occupied);
      auto ed_c = mx::contiguous(state.archive.elite_descriptors);
      mx::eval({occ_c, ed_c});
      const bool* occ = occ_c.data<bool>();
      const float* ed = ed_c.data<float>();
      int D = config.archive.descriptor_dim;
      std::vector<float> ref_buf;
      ref_buf.reserve(static_cast<size_t>(state.archive.num_filled * D));
      for (int c = 0; c < state.archive.num_cells; ++c) {
        if (occ[c]) {
          ref_buf.insert(ref_buf.end(), ed + static_cast<size_t>(c * D),
                         ed + static_cast<size_t>((c + 1) * D));
        }
      }
      int R = static_cast<int>(ref_buf.size() / static_cast<size_t>(D));
      if (R > 0) {
        auto ref_mx = mx::array(ref_buf.data(), {R, D}, mx::float32);
        nov_all = novelty_score_against_ref(descriptors, ref_mx, config.novelty.k);
      }
    } else {
      NoveltyConfig ncfg = config.novelty;
      ncfg.descriptor_dim = config.archive.descriptor_dim;
      auto [nv, _] = novelty_update_inplace(state.novelty, descriptors, ncfg, fitness);
      nov_all = nv;
    }
  }

  // 2. Insert all evaluated solutions into MAP-Elites archive
  auto ins = map_elites_insert_detailed(state.archive, solutions, descriptors, fitness, config.archive);

  auto fit_flat = mx::reshape(mx::astype(fitness, mx::float32), {E * B});
  FastRng rng(state.rng_state);

  // 3. Step each ES emitter with fused rank-shaped OpenAI-ES + Adam (lazy, single batched eval!)
  for (int e = 0; e < E; ++e) {
    auto& slot = state.emitters[static_cast<size_t>(e)];
    int s0 = e * B;
    int s1 = s0 + B;
    auto score_e = (slot.type == MeesEmitterType::Explore)
                       ? mx::slice(nov_all, {s0}, {s1}, {1})
                       : mx::slice(fit_flat, {s0}, {s1}, {1});
    auto shaped = centered_rank_shaping(score_e);  // (B,)
    // ES ascent gradient: (1 / (B * sigma)) * sum_i shaped_i * eps_i
    auto grad = mx::matmul(shaped, slot.last_eps) /
                mx::array(static_cast<float>(B) * config.sigma, mx::float32);
    adam_ascent_step_lazy(
        slot.mean, slot.adam_m, slot.adam_v, slot.adam_t, grad,
        config.lr, config.adam_beta1, config.adam_beta2, config.adam_eps,
        config.archive.min_bound, config.archive.max_bound);

    slot.steps_since_restart += 1;
    if (config.steps_per_restart > 0 && slot.steps_since_restart >= config.steps_per_restart &&
        state.archive.num_filled > 0) {
      slot.mean = sample_archive_elite_or_init(state.archive, config.archive, rng);
      slot.adam_m = mx::zeros({N}, mx::float32);
      slot.adam_v = mx::zeros({N}, mx::float32);
      slot.adam_t = 0;
      slot.steps_since_restart = 0;
      slot.restarts += 1;
      state.total_restarts += 1;
    }
  }

  std::vector<mx::array> to_eval;
  to_eval.reserve(static_cast<size_t>(E * 3));
  for (auto& slot : state.emitters) {
    to_eval.push_back(slot.mean);
    to_eval.push_back(slot.adam_m);
    to_eval.push_back(slot.adam_v);
  }
  mx::eval(to_eval);

  state.generation += 1;
  state.rng_state = rng.s;
  return {ins.cells, ins.inserted};
}

// ============================================================================
// 2 & 3. CMA-ME (Fontaine et al., 2020) & CMA-MAE (Fontaine & Nikolaidis, 2023)
// ============================================================================

namespace {

CmaEmitterSlot make_fresh_cma_slot(
    CmaEmitterType type,
    const mx::array& mean,
    const CmaQdConfig& cfg,
    FastRng& rng) {
  int N = cfg.archive.num_dims;
  int D = cfg.archive.descriptor_dim;
  auto eye = mx::eye(N, mx::float32);
  return CmaEmitterSlot{
      type,
      mean,
      cfg.sigma0,
      mx::zeros({N}, mx::float32),
      mx::zeros({N}, mx::float32),
      eye,
      eye,
      mx::ones({N}, mx::float32),
      eye,
      sample_unit_dir(D, rng),
      0,
      0,
      0,
      0};
}

} // namespace

CmaQdState cma_qd_init(const CmaQdConfig& config, uint64_t seed) {
  if (config.emitter_types.empty() || config.batch_size < 2 || config.sigma0 <= 0.0f) {
    throw std::invalid_argument("CmaQdConfig: require >= 1 emitter, batch_size >= 2, sigma0 > 0");
  }
  FastRng rng(seed ? seed : 0x9e3779b97f4a7c15ULL);
  auto archive = map_elites_init(config.archive, rng.next_u64());
  std::vector<CmaEmitterSlot> slots;
  slots.reserve(config.emitter_types.size());
  for (auto t : config.emitter_types) {
    slots.push_back(make_fresh_cma_slot(t, sample_init_point(config.archive, rng), config, rng));
  }
  return CmaQdState{std::move(archive), std::move(slots), 0, 0, rng.s};
}

std::pair<mx::array, CmaQdState> cma_qd_ask(const CmaQdState& state, const CmaQdConfig& config) {
  CmaQdState next = state;
  FastRng rng(next.rng_state);
  int E = static_cast<int>(next.emitters.size());
  int B = config.batch_size;
  int N = config.archive.num_dims;

  // Generate ALL E x B x N normal samples on device in ONE dispatch (no C++ scalar RNG loop!)
  auto z_all = mx::random::normal({E, B, N}, mx::float32, 0.0f, 1.0f, mx::random::key(rng.next_u64()));
  std::vector<mx::array> chunks;
  chunks.reserve(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    const auto& slot = next.emitters[static_cast<size_t>(e)];
    auto z = mx::squeeze(mx::slice(z_all, {e, 0, 0}, {e + 1, B, N}), 0);
    auto y = mx::matmul(z * slot.D, mx::transpose(slot.B));
    auto sols = clamp_box(
        slot.mean + mx::array(slot.sigma, mx::float32) * y,
        config.archive.min_bound,
        config.archive.max_bound);
    chunks.push_back(sols);
  }
  next.rng_state = rng.s;
  return {mx::concatenate(chunks, 0), std::move(next)};
}

std::pair<mx::array, mx::array> cma_qd_tell_inplace(
    CmaQdState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const CmaQdConfig& config) {
  int E = static_cast<int>(state.emitters.size());
  int B = config.batch_size;
  int D = config.archive.descriptor_dim;
  if (solutions.shape(0) != E * B) {
    throw std::invalid_argument("cma_qd_tell: solutions rows must equal num_emitters * batch_size");
  }

  auto ins = map_elites_insert_detailed(state.archive, solutions, descriptors, fitness, config.archive);

  auto sol_c = mx::astype(solutions, mx::float32);
  auto desc_c = mx::contiguous(mx::astype(descriptors, mx::float32));
  auto fit_c = mx::contiguous(mx::reshape(mx::astype(fitness, mx::float32), {E * B}));
  auto st_c = mx::contiguous(ins.status);
  auto dl_c = mx::contiguous(ins.delta);
  auto in_c = mx::contiguous(ins.inserted);
  std::vector<mx::array> init_evals = {desc_c, fit_c, st_c, dl_c, in_c};
  std::vector<mx::array> rd_arrs(static_cast<size_t>(E), mx::zeros({0}, mx::float32));
  for (int e = 0; e < E; ++e) {
    if (state.emitters[static_cast<size_t>(e)].type == CmaEmitterType::RandomDirection) {
      rd_arrs[static_cast<size_t>(e)] = mx::contiguous(state.emitters[static_cast<size_t>(e)].rand_dir);
      init_evals.push_back(rd_arrs[static_cast<size_t>(e)]);
    }
  }
  mx::eval(init_evals);

  const float* dp = desc_c.data<float>();
  const float* fp = fit_c.data<float>();
  const int32_t* stp = st_c.data<int32_t>();
  const float* dlp = dl_c.data<float>();
  const bool* inp = in_c.data<bool>();

  bool annealing = (config.archive.archive_lr < 1.0f);
  FastRng rng(state.rng_state);

  auto do_restart = [&](CmaEmitterSlot& slot) {
    int prev_r = slot.restarts;
    auto start_pt = sample_archive_elite_or_init(state.archive, config.archive, rng);
    slot = make_fresh_cma_slot(slot.type, start_pt, config, rng);
    slot.restarts = prev_r + 1;
    state.total_restarts += 1;
  };

  std::vector<PendingCmaUpdate> jobs;
  jobs.reserve(static_cast<size_t>(E));

  for (int e = 0; e < E; ++e) {
    auto& slot = state.emitters[static_cast<size_t>(e)];
    int s0 = e * B;
    std::vector<int> accepted;
    accepted.reserve(static_cast<size_t>(B));
    bool any_true_elite = false;
    float max_delta = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < B; ++i) {
      if (stp[s0 + i] > 0) {
        accepted.push_back(s0 + i);
        if (dlp[s0 + i] > max_delta) max_delta = dlp[s0 + i];
      }
      if (inp[s0 + i]) any_true_elite = true;
    }

    if (any_true_elite) {
      slot.no_elite_steps = 0;
    } else {
      slot.no_elite_steps += 1;
    }

    bool stagnant = annealing && config.stagnation_steps > 0 &&
                    slot.no_elite_steps >= config.stagnation_steps;
    bool flat_delta = annealing && slot.step_count >= 5 && max_delta < config.tol_fun;
    if (accepted.empty() || stagnant || flat_delta) {
      if (config.restart_on_empty) do_restart(slot);
      continue;
    }

    // Rank accepted candidates according to emitter type (CMA-ME 2-tier vs CMA-MAE annealed)
    if (slot.type == CmaEmitterType::Improvement) {
      if (annealing) {
        std::sort(accepted.begin(), accepted.end(), [&](int a, int b) { return dlp[a] > dlp[b]; });
      } else {
        std::sort(accepted.begin(), accepted.end(), [&](int a, int b) {
          if (stp[a] != stp[b]) return stp[a] > stp[b];
          return dlp[a] > dlp[b];
        });
      }
    } else if (slot.type == CmaEmitterType::Optimizing) {
      std::sort(accepted.begin(), accepted.end(), [&](int a, int b) { return fp[a] > fp[b]; });
    } else {  // RandomDirection
      const float* rd = rd_arrs[static_cast<size_t>(e)].data<float>();
      std::vector<float> proj(static_cast<size_t>(B), 0.0f);
      for (int idx : accepted) {
        float p = 0.0f;
        for (int d = 0; d < D; ++d) p += dp[static_cast<size_t>(idx * D + d)] * rd[d];
        proj[static_cast<size_t>(idx - s0)] = p;
      }
      std::sort(accepted.begin(), accepted.end(), [&](int a, int b) {
        if (!annealing && stp[a] != stp[b]) return stp[a] > stp[b];
        return proj[static_cast<size_t>(a - s0)] > proj[static_cast<size_t>(b - s0)];
      });
    }

    int mu = std::min(static_cast<int>(accepted.size()), std::max(1, B / 2));
    std::vector<int32_t> acc_idx(static_cast<size_t>(mu));
    for (int i = 0; i < mu; ++i) acc_idx[static_cast<size_t>(i)] = accepted[static_cast<size_t>(i)];
    auto x_mx = mx::take(sol_c, mx::array(acc_idx.data(), {mu}, mx::int32), 0);
    auto y_ranked = (x_mx - slot.mean) / mx::array(slot.sigma, mx::float32);

    PendingCmaUpdate job;
    job.emitter_idx = e;
    job.mean = &slot.mean;
    job.sigma = &slot.sigma;
    job.p_sigma = &slot.p_sigma;
    job.p_c = &slot.p_c;
    job.C = &slot.C;
    job.B = &slot.B;
    job.D = &slot.D;
    job.invsqrtC = &slot.invsqrtC;
    job.step_count = &slot.step_count;
    job.eig_steps = &slot.eig_steps;
    job.y_ranked = std::move(y_ranked);
    jobs.push_back(std::move(job));
  }

  run_batched_cma_updates(
      jobs, config.eig_interval, config.sigma_min, config.sigma_max, config.eig_eps,
      /*update_mean=*/true);

  for (const auto& j : jobs) {
    auto& slot = state.emitters[static_cast<size_t>(j.emitter_idx)];
    if (!j.ok) {
      do_restart(slot);
    } else {
      slot.mean = clamp_box(slot.mean, config.archive.min_bound, config.archive.max_bound);
    }
  }

  // Single batched eval across all emitters so lazy graph stays bounded with minimal syncs!
  std::vector<mx::array> to_eval;
  to_eval.reserve(static_cast<size_t>(E * 7));
  for (auto& slot : state.emitters) {
    to_eval.push_back(slot.mean);
    to_eval.push_back(slot.p_sigma);
    to_eval.push_back(slot.p_c);
    to_eval.push_back(slot.C);
    to_eval.push_back(slot.B);
    to_eval.push_back(slot.D);
    to_eval.push_back(slot.invsqrtC);
  }
  mx::eval(to_eval);

  state.generation += 1;
  state.rng_state = rng.s;
  return {ins.cells, ins.inserted};
}

// ============================================================================
// 4. CMA-MEGA (Fontaine & Nikolaidis, 2021 NeurIPS) & CMA-MAEGA (2023)
// ============================================================================

namespace {

CmaMegaEmitterSlot make_fresh_mega_slot(
    const mx::array& theta,
    const CmaMegaConfig& cfg) {
  int N = cfg.archive.num_dims;
  int K = cfg.archive.descriptor_dim + 1;  // coefficient dim = 1 + D
  auto eye_k = mx::eye(K, mx::float32);
  return CmaMegaEmitterSlot{
      theta,
      mx::zeros({N}, mx::float32),
      mx::zeros({N}, mx::float32),
      0,
      mx::zeros({K}, mx::float32),
      cfg.sigma_g,
      mx::zeros({K}, mx::float32),
      mx::zeros({K}, mx::float32),
      eye_k,
      eye_k,
      mx::ones({K}, mx::float32),
      eye_k,
      mx::zeros({cfg.batch_size, K}, mx::float32),
      mx::zeros({K, N}, mx::float32),
      0,
      0};
}

} // namespace

CmaMegaState cma_mega_init(const CmaMegaConfig& config, uint64_t seed) {
  if (config.num_emitters <= 0 || config.batch_size < 2 || config.sigma_g <= 0.0f) {
    throw std::invalid_argument("CmaMegaConfig: require num_emitters > 0, batch_size >= 2, sigma_g > 0");
  }
  FastRng rng(seed ? seed : 0x9e3779b97f4a7c15ULL);
  auto archive = map_elites_init(config.archive, rng.next_u64());
  std::vector<CmaMegaEmitterSlot> slots;
  slots.reserve(static_cast<size_t>(config.num_emitters));
  for (int e = 0; e < config.num_emitters; ++e) {
    slots.push_back(make_fresh_mega_slot(sample_init_point(config.archive, rng), config));
  }
  return CmaMegaState{std::move(archive), std::move(slots), 0, 0, rng.s};
}

mx::array cma_mega_solution_points(const CmaMegaState& state) {
  std::vector<mx::array> pts;
  pts.reserve(state.emitters.size());
  for (const auto& s : state.emitters) {
    pts.push_back(mx::expand_dims(s.theta, 0));
  }
  return mx::concatenate(pts, 0);
}

std::pair<mx::array, CmaMegaState> cma_mega_ask(
    const CmaMegaState& state,
    const mx::array& grad_f,
    const mx::array& jac_bd,
    const CmaMegaConfig& config) {
  int E = static_cast<int>(state.emitters.size());
  int N = config.archive.num_dims;
  int D = config.archive.descriptor_dim;
  int K = D + 1;
  int B = config.batch_size;
  if (grad_f.ndim() != 2 || grad_f.shape(0) != E || grad_f.shape(1) != N) {
    throw std::invalid_argument("cma_mega_ask: grad_f must have shape (num_emitters, num_dims)");
  }
  if (jac_bd.ndim() != 3 || jac_bd.shape(0) != E || jac_bd.shape(1) != D || jac_bd.shape(2) != N) {
    throw std::invalid_argument("cma_mega_ask: jac_bd must have shape (num_emitters, descriptor_dim, num_dims)");
  }

  CmaMegaState next = state;
  FastRng rng(next.rng_state);
  auto gf = mx::astype(grad_f, mx::float32);
  auto jb = mx::astype(jac_bd, mx::float32);

  // Sample ALL E x B x K coefficient normals on device in ONE dispatch!
  auto z_all = mx::random::normal({E, B, K}, mx::float32, 0.0f, 1.0f, mx::random::key(rng.next_u64()));

  std::vector<mx::array> chunks;
  chunks.reserve(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    auto& slot = next.emitters[static_cast<size_t>(e)];
    // Stack [grad_f[e]; jac_bd[e]] -> (D+1, N) and normalize each gradient row
    auto g0 = mx::slice(gf, {e, 0}, {e + 1, N}, {1, 1});         // (1, N)
    auto gm = mx::squeeze(mx::slice(jb, {e, 0, 0}, {e + 1, D, N}, {1, 1, 1}), 0);  // (D, N)
    auto G = mx::concatenate({g0, gm}, 0);  // (K, N)
    if (config.normalize_grads) {
      auto norms = mx::sqrt(mx::sum(mx::square(G), std::vector<int>{1}, true) +
                            mx::array(config.grad_eps * config.grad_eps, mx::float32));
      G = G / norms;
    }

    auto z = mx::squeeze(mx::slice(z_all, {e, 0, 0}, {e + 1, B, K}), 0);
    auto c_raw = slot.coeff_mean + mx::array(slot.sigma, mx::float32) *
                                       mx::matmul(z * slot.D, mx::transpose(slot.B));
    // Enforce non-negative objective coefficient c_0 = |c_0| (Fontaine & Nikolaidis 2021 Alg. 1)
    auto c0 = mx::abs(mx::slice(c_raw, {0, 0}, {B, 1}, {1, 1}));
    auto cm = mx::slice(c_raw, {0, 1}, {B, K}, {1, 1});
    auto coeffs = mx::concatenate({c0, cm}, 1);  // (B, K)

    // Gradient Arborescence: theta^(i) = theta + sum_k c_k^(i) * g_hat_k
    auto branches = clamp_box(
        slot.theta + mx::matmul(coeffs, G),
        config.archive.min_bound,
        config.archive.max_bound);

    slot.last_coeffs = coeffs;
    slot.last_norm_grads = G;
    chunks.push_back(branches);
  }
  next.rng_state = rng.s;
  return {mx::concatenate(chunks, 0), std::move(next)};
}

std::pair<mx::array, mx::array> cma_mega_tell_inplace(
    CmaMegaState& state,
    const mx::array& branches,
    const mx::array& descriptors,
    const mx::array& fitness,
    const CmaMegaConfig& config) {
  int E = static_cast<int>(state.emitters.size());
  int B = config.batch_size;
  if (branches.shape(0) != E * B) {
    throw std::invalid_argument("cma_mega_tell: branches rows must equal num_emitters * batch_size");
  }

  auto ins = map_elites_insert_detailed(state.archive, branches, descriptors, fitness, config.archive);
  auto st_c = mx::contiguous(ins.status);
  auto dl_c = mx::contiguous(ins.delta);
  mx::eval({st_c, dl_c});
  const int32_t* stp = st_c.data<int32_t>();
  const float* dlp = dl_c.data<float>();

  bool annealing = (config.archive.archive_lr < 1.0f);
  FastRng rng(state.rng_state);

  auto do_restart = [&](CmaMegaEmitterSlot& slot) {
    int prev_r = slot.restarts;
    auto start_pt = sample_archive_elite_or_init(state.archive, config.archive, rng);
    slot = make_fresh_mega_slot(start_pt, config);
    slot.restarts = prev_r + 1;
    state.total_restarts += 1;
  };

  std::vector<PendingCmaUpdate> jobs;
  std::vector<int> dummy_eig_steps(static_cast<size_t>(E), 0);
  jobs.reserve(static_cast<size_t>(E));

  for (int e = 0; e < E; ++e) {
    auto& slot = state.emitters[static_cast<size_t>(e)];
    int s0 = e * B;
    std::vector<int> accepted;
    accepted.reserve(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
      if (stp[s0 + i] > 0) accepted.push_back(i);  // local index in [0, B)
    }

    if (accepted.empty()) {
      do_restart(slot);
      continue;
    }

    // Rank accepted branches (CMA-MEGA 2-tier or CMA-MAEGA annealed delta)
    if (annealing) {
      std::sort(accepted.begin(), accepted.end(), [&](int a, int b) {
        return dlp[s0 + a] > dlp[s0 + b];
      });
    } else {
      std::sort(accepted.begin(), accepted.end(), [&](int a, int b) {
        if (stp[s0 + a] != stp[s0 + b]) return stp[s0 + a] > stp[s0 + b];
        return dlp[s0 + a] > dlp[s0 + b];
      });
    }

    // Select top lambda/2 branches on device via mx::take (zero CPU roundtrip!)
    int mu = std::min(static_cast<int>(accepted.size()), std::max(1, B / 2));
    std::vector<int32_t> acc_idx(static_cast<size_t>(mu));
    for (int i = 0; i < mu; ++i) acc_idx[static_cast<size_t>(i)] = accepted[static_cast<size_t>(i)];
    auto c_mx = mx::take(slot.last_coeffs, mx::array(acc_idx.data(), {mu}, mx::int32), 0);

    // 1. Recombination-weighted directional gradient step + lazy fused Adam update on theta
    const auto& we = cached_qd_cma_weights(mu);
    auto c_step = mx::matmul(we.weights, c_mx);                 // (K,)
    auto g_step = mx::matmul(c_step, slot.last_norm_grads);     // (N,)
    adam_ascent_step_lazy(
        slot.theta, slot.adam_m, slot.adam_v, slot.adam_t, g_step,
        config.lr, config.adam_beta1, config.adam_beta2, config.adam_eps,
        config.archive.min_bound, config.archive.max_bound);

    // 2. Queue (D+1)-D CMA-ES covariance & step size update for batched execution
    PendingCmaUpdate job;
    job.emitter_idx = e;
    job.mean = &slot.coeff_mean;
    job.sigma = &slot.sigma;
    job.p_sigma = &slot.p_sigma;
    job.p_c = &slot.p_c;
    job.C = &slot.C;
    job.B = &slot.B;
    job.D = &slot.D;
    job.invsqrtC = &slot.invsqrtC;
    job.step_count = &slot.step_count;
    job.eig_steps = &dummy_eig_steps[static_cast<size_t>(e)];
    job.y_ranked = (c_mx - slot.coeff_mean) / mx::array(slot.sigma, mx::float32);
    jobs.push_back(std::move(job));
  }

  run_batched_cma_updates(
      jobs, /*eig_interval=*/1, config.sigma_min, config.sigma_max, 1e-12f,
      /*update_mean=*/false);

  for (const auto& j : jobs) {
    if (!j.ok) {
      do_restart(state.emitters[static_cast<size_t>(j.emitter_idx)]);
    }
  }

  // Single batched eval across all emitters to bound lazy graph without per-emitter stalls
  std::vector<mx::array> to_eval;
  to_eval.reserve(static_cast<size_t>(E * 9));
  for (auto& slot : state.emitters) {
    to_eval.push_back(slot.theta);
    to_eval.push_back(slot.adam_m);
    to_eval.push_back(slot.adam_v);
    to_eval.push_back(slot.p_sigma);
    to_eval.push_back(slot.p_c);
    to_eval.push_back(slot.C);
    to_eval.push_back(slot.B);
    to_eval.push_back(slot.D);
    to_eval.push_back(slot.invsqrtC);
  }
  mx::eval(to_eval);

  state.generation += 1;
  state.rng_state = rng.s;
  return {ins.cells, ins.inserted};
}

} // namespace mane
