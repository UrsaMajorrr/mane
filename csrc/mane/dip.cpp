#include "mane/dip.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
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

struct Nsga2NdResult {
  std::vector<int32_t> rank;
  std::vector<float> crowding;
  std::vector<float> score;
  int front0_size = 0;
};

// Exact Deb et al. (2002) M-objective NSGA-II fast non-dominated sorting + crowding distance
Nsga2NdResult compute_nsga2_nd(const float* obj_raw, int N, int M) {
  Nsga2NdResult res;
  res.rank.assign(static_cast<size_t>(N), 0);
  res.crowding.assign(static_cast<size_t>(N), 0.0f);
  res.score.assign(static_cast<size_t>(N), 0.0f);
  if (N == 0 || M <= 0) return res;

  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> obj(static_cast<size_t>(N * M));
  for (int i = 0; i < N; ++i) {
    bool ok = true;
    for (int m = 0; m < M; ++m) {
      if (!std::isfinite(obj_raw[static_cast<size_t>(i * M + m)])) {
        ok = false;
        break;
      }
    }
    for (int m = 0; m < M; ++m) {
      obj[static_cast<size_t>(i * M + m)] = ok ? obj_raw[static_cast<size_t>(i * M + m)] : neg_inf;
    }
  }

  std::vector<std::vector<int>> dominated_by(static_cast<size_t>(N));
  std::vector<int> dom_count(static_cast<size_t>(N), 0);
  std::vector<std::vector<int>> fronts;
  fronts.emplace_back();

  for (int p = 0; p < N; ++p) {
    const float* po = obj.data() + static_cast<size_t>(p * M);
    for (int q = 0; q < N; ++q) {
      if (p == q) continue;
      const float* qo = obj.data() + static_cast<size_t>(q * M);
      bool p_ge_q = true;
      bool p_gt_q = false;
      bool q_ge_p = true;
      bool q_gt_p = false;
      for (int m = 0; m < M; ++m) {
        if (po[m] < qo[m]) p_ge_q = false;
        if (po[m] > qo[m]) p_gt_q = true;
        if (qo[m] < po[m]) q_ge_p = false;
        if (qo[m] > po[m]) q_gt_p = true;
      }
      if (p_ge_q && p_gt_q) {
        dominated_by[static_cast<size_t>(p)].push_back(q);
      } else if (q_ge_p && q_gt_p) {
        dom_count[static_cast<size_t>(p)] += 1;
      }
    }
    if (dom_count[static_cast<size_t>(p)] == 0) {
      res.rank[static_cast<size_t>(p)] = 0;
      fronts[0].push_back(p);
    }
  }

  int f_idx = 0;
  while (f_idx < static_cast<int>(fronts.size()) && !fronts[static_cast<size_t>(f_idx)].empty()) {
    std::vector<int> next_front;
    for (int p : fronts[static_cast<size_t>(f_idx)]) {
      for (int q : dominated_by[static_cast<size_t>(p)]) {
        dom_count[static_cast<size_t>(q)] -= 1;
        if (dom_count[static_cast<size_t>(q)] == 0) {
          res.rank[static_cast<size_t>(q)] = f_idx + 1;
          next_front.push_back(q);
        }
      }
    }
    ++f_idx;
    if (!next_front.empty()) fronts.push_back(std::move(next_front));
  }
  res.front0_size = fronts.empty() ? 0 : static_cast<int>(fronts[0].size());
  int max_rank = std::max(0, static_cast<int>(fronts.size()) - 1);

  for (const auto& front : fronts) {
    int sz = static_cast<int>(front.size());
    if (sz == 0) continue;
    if (sz <= 2) {
      for (int idx : front) res.crowding[static_cast<size_t>(idx)] = std::numeric_limits<float>::infinity();
      continue;
    }
    for (int m = 0; m < M; ++m) {
      std::vector<int> ord = front;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return obj[static_cast<size_t>(a * M + m)] < obj[static_cast<size_t>(b * M + m)];
      });
      res.crowding[static_cast<size_t>(ord.front())] = std::numeric_limits<float>::infinity();
      res.crowding[static_cast<size_t>(ord.back())] = std::numeric_limits<float>::infinity();
      float vmin = obj[static_cast<size_t>(ord.front() * M + m)];
      float vmax = obj[static_cast<size_t>(ord.back() * M + m)];
      float span = vmax - vmin;
      if (std::isfinite(span) && span > 1e-12f) {
        for (int j = 1; j < sz - 1; ++j) {
          float pv = obj[static_cast<size_t>(ord[static_cast<size_t>(j - 1)] * M + m)];
          float nv = obj[static_cast<size_t>(ord[static_cast<size_t>(j + 1)] * M + m)];
          if (std::isfinite(pv) && std::isfinite(nv) &&
              std::isfinite(res.crowding[static_cast<size_t>(ord[static_cast<size_t>(j)])])) {
            res.crowding[static_cast<size_t>(ord[static_cast<size_t>(j)])] += (nv - pv) / span;
          }
        }
      }
    }
  }

  for (const auto& front : fronts) {
    int sz = static_cast<int>(front.size());
    if (sz == 0) continue;
    std::vector<int> ord = front;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      float ca = res.crowding[static_cast<size_t>(a)];
      float cb = res.crowding[static_cast<size_t>(b)];
      if (ca != cb) return ca < cb;
      return obj[static_cast<size_t>(a * M)] < obj[static_cast<size_t>(b * M)];
    });
    float base = static_cast<float>(max_rank - res.rank[static_cast<size_t>(ord[0])]);
    for (int j = 0; j < sz; ++j) {
      float sub = (sz > 1) ? (0.8f * static_cast<float>(j) / static_cast<float>(sz - 1)) : 0.8f;
      res.score[static_cast<size_t>(ord[static_cast<size_t>(j)])] = base + sub;
    }
  }

  return res;
}

struct ResolvedDipMeta {
  int num_dims = 0;
  int num_modules = 0;
  int num_protected = 0;
  std::vector<int> offsets;           // size M + 1
  std::vector<int> mod_to_prot_slot;  // size M, -1 if unprotected else [0..K-1]
  std::vector<float> probs;           // size M
  std::vector<float> sigmas;          // size M
};

ResolvedDipMeta validate_dip_config(const DipConfig& cfg) {
  if (cfg.module_dims.empty()) {
    throw std::invalid_argument("DipConfig: module_dims must be non-empty");
  }
  if (cfg.protected_modules.empty()) {
    throw std::invalid_argument("DipConfig: protected_modules must contain at least 1 module index");
  }
  if (cfg.popsize < 2 || cfg.offspring_size < 1) {
    throw std::invalid_argument("DipConfig: require popsize >= 2 and offspring_size >= 1");
  }
  if (cfg.min_bound > cfg.max_bound) {
    throw std::invalid_argument("DipConfig: min_bound must be <= max_bound");
  }

  ResolvedDipMeta meta;
  meta.num_modules = static_cast<int>(cfg.module_dims.size());
  meta.offsets.resize(static_cast<size_t>(meta.num_modules + 1), 0);
  for (int m = 0; m < meta.num_modules; ++m) {
    if (cfg.module_dims[static_cast<size_t>(m)] <= 0) {
      throw std::invalid_argument("DipConfig: every module_dims entry must be > 0");
    }
    meta.offsets[static_cast<size_t>(m + 1)] =
        meta.offsets[static_cast<size_t>(m)] + cfg.module_dims[static_cast<size_t>(m)];
  }
  meta.num_dims = meta.offsets.back();

  meta.mod_to_prot_slot.assign(static_cast<size_t>(meta.num_modules), -1);
  meta.num_protected = static_cast<int>(cfg.protected_modules.size());
  for (int k = 0; k < meta.num_protected; ++k) {
    int mid = cfg.protected_modules[static_cast<size_t>(k)];
    if (mid < 0 || mid >= meta.num_modules) {
      throw std::invalid_argument("DipConfig: protected_modules index out of range");
    }
    if (meta.mod_to_prot_slot[static_cast<size_t>(mid)] != -1) {
      throw std::invalid_argument("DipConfig: duplicate index in protected_modules");
    }
    meta.mod_to_prot_slot[static_cast<size_t>(mid)] = k;
  }

  if (cfg.module_mutate_probs.empty()) {
    meta.probs.resize(static_cast<size_t>(meta.num_modules));
    for (int m = 0; m < meta.num_modules; ++m) {
      meta.probs[static_cast<size_t>(m)] =
          (meta.mod_to_prot_slot[static_cast<size_t>(m)] >= 0) ? 0.30f : 0.85f;
    }
  } else {
    if (static_cast<int>(cfg.module_mutate_probs.size()) != meta.num_modules) {
      throw std::invalid_argument("DipConfig: module_mutate_probs length must match module_dims");
    }
    meta.probs = cfg.module_mutate_probs;
  }

  if (cfg.module_mutate_sigmas.empty()) {
    meta.sigmas.assign(static_cast<size_t>(meta.num_modules), std::max(1e-4f, cfg.init_sigma * 0.25f));
  } else {
    if (static_cast<int>(cfg.module_mutate_sigmas.size()) != meta.num_modules) {
      throw std::invalid_argument("DipConfig: module_mutate_sigmas length must match module_dims");
    }
    meta.sigmas = cfg.module_mutate_sigmas;
  }

  return meta;
}

} // namespace

std::tuple<mx::array, mx::array, mx::array> nsga2_rank_and_crowding_nd(
    const mx::array& objectives) {
  if (objectives.ndim() != 2 || objectives.shape(0) <= 0 || objectives.shape(1) <= 0) {
    throw std::invalid_argument("nsga2_rank_and_crowding_nd: objectives must have shape (N > 0, M > 0)");
  }
  int N = objectives.shape(0);
  int M = objectives.shape(1);
  auto obj_c = mx::contiguous(mx::astype(objectives, mx::float32));
  mx::eval(obj_c);
  auto res = compute_nsga2_nd(obj_c.data<float>(), N, M);
  return {
      mx::array(res.rank.data(), {N}, mx::int32),
      mx::array(res.crowding.data(), {N}, mx::float32),
      mx::array(res.score.data(), {N}, mx::float32)};
}

DipState dip_init(const DipConfig& config, uint64_t seed) {
  auto meta = validate_dip_config(config);
  int N = meta.num_dims;
  int K = meta.num_protected;
  return DipState{
      mx::zeros({0, N}, mx::float32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0, K}, mx::int32),
      mx::zeros({0}, mx::int32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0, K}, mx::int32),
      mx::zeros({N}, mx::float32),
      mx::zeros({K}, mx::int32),
      -std::numeric_limits<float>::infinity(),
      N,
      0,
      0,
      0,
      false,
      seed ? seed : 0x9e3779b97f4a7c15ULL};
}

std::pair<mx::array, DipState> dip_ask(const DipState& state, const DipConfig& config) {
  auto meta = validate_dip_config(config);
  DipState next = state;
  FastRng rng(next.rng_state);
  int N = meta.num_dims;
  int M = meta.num_modules;
  int K = meta.num_protected;

  auto clamp_b = [&](float v) {
    if (std::isfinite(config.min_bound) && v < config.min_bound) v = config.min_bound;
    if (std::isfinite(config.max_bound) && v > config.max_bound) v = config.max_bound;
    return v;
  };

  if (!state.initialized) {
    int P = config.popsize;
    std::vector<float> p_buf(static_cast<size_t>(P * N));
    bool finite_box = std::isfinite(config.min_bound) && std::isfinite(config.max_bound);
    for (int i = 0; i < P * N; ++i) {
      float v = finite_box
                    ? (config.min_bound + rng.uniform() * (config.max_bound - config.min_bound))
                    : (config.init_sigma * rng.normal());
      p_buf[static_cast<size_t>(i)] = clamp_b(v);
    }
    std::vector<int32_t> ages(static_cast<size_t>(P * K), 0);
    next.offspring_ages = mx::array(ages.data(), {P, K}, mx::int32);
    next.rng_state = rng.s;
    return {mx::array(p_buf.data(), {P, N}, mx::float32), std::move(next)};
  }

  int L = config.offspring_size;
  auto pop_p = mx::contiguous(state.pop_params);
  auto pop_a = mx::contiguous(state.pop_ages);
  auto pop_r = mx::contiguous(state.pop_rank);
  auto pop_c = mx::contiguous(state.pop_crowding);
  mx::eval({pop_p, pop_a, pop_r, pop_c});

  int P = pop_p.shape(0);
  const float* pp = pop_p.data<float>();
  const int32_t* pa = pop_a.data<int32_t>();
  const int32_t* pr = pop_r.data<int32_t>();
  const float* pc = pop_c.data<float>();

  auto tournament_pick = [&]() -> int {
    int a = rng.randint(P);
    int b = rng.randint(P);
    bool a_wins = (pr[a] < pr[b]) || (pr[a] == pr[b] && pc[a] > pc[b]);
    return a_wins ? a : b;
  };

  std::vector<float> off_p(static_cast<size_t>(L * N));
  std::vector<int32_t> off_a(static_cast<size_t>(L * K), 0);
  int upstream_resets = 0;

  // Pick a default unprotected downstream module (last unprotected, or last module)
  int default_down = M - 1;
  for (int m = M - 1; m >= 0; --m) {
    if (meta.mod_to_prot_slot[static_cast<size_t>(m)] < 0) {
      default_down = m;
      break;
    }
  }

  for (int i = 0; i < L; ++i) {
    int p1 = tournament_pick();
    int p2 = (rng.uniform() < config.crossover_rate) ? tournament_pick() : p1;
    float* dst = off_p.data() + static_cast<size_t>(i * N);
    int32_t* dst_age = off_a.data() + static_cast<size_t>(i * K);

    bool any_mutated = false;
    for (int m = 0; m < M; ++m) {
      int src_parent = (p2 != p1 && rng.uniform() < 0.5f) ? p2 : p1;
      int off0 = meta.offsets[static_cast<size_t>(m)];
      int off1 = meta.offsets[static_cast<size_t>(m + 1)];
      const float* src = pp + static_cast<size_t>(src_parent * N);

      bool do_mut = (rng.uniform() < meta.probs[static_cast<size_t>(m)]);
      float sig = meta.sigmas[static_cast<size_t>(m)];
      if (do_mut) {
        any_mutated = true;
        for (int d = off0; d < off1; ++d) {
          dst[d] = clamp_b(src[d] + sig * rng.normal());
        }
      } else {
        std::copy(src + off0, src + off1, dst + off0);
      }

      // Deep Innovation Protection age update for protected upstream module k:
      //   mutated -> age resets to 0 (shielded on Pareto front!)
      //   not mutated -> inherits parent's age + 1 (allowing downstream co-adaptation!)
      int k_slot = meta.mod_to_prot_slot[static_cast<size_t>(m)];
      if (k_slot >= 0) {
        if (do_mut) {
          dst_age[k_slot] = 0;
          ++upstream_resets;
        } else {
          int32_t a = pa[static_cast<size_t>(src_parent * K + k_slot)] + 1;
          if (config.age_cap > 0 && a > config.age_cap) a = config.age_cap;
          dst_age[k_slot] = a;
        }
      }
    }

    if (!any_mutated && config.always_mutate_downstream) {
      int off0 = meta.offsets[static_cast<size_t>(default_down)];
      int off1 = meta.offsets[static_cast<size_t>(default_down + 1)];
      float sig = meta.sigmas[static_cast<size_t>(default_down)];
      for (int d = off0; d < off1; ++d) {
        dst[d] = clamp_b(dst[d] + sig * rng.normal());
      }
      int k_slot = meta.mod_to_prot_slot[static_cast<size_t>(default_down)];
      if (k_slot >= 0) {
        dst_age[k_slot] = 0;
        ++upstream_resets;
      }
    }
  }

  next.offspring_ages = mx::array(off_a.data(), {L, K}, mx::int32);
  next.total_upstream_innovations += upstream_resets;
  next.rng_state = rng.s;
  return {mx::array(off_p.data(), {L, N}, mx::float32), std::move(next)};
}

std::pair<mx::array, mx::array> dip_tell_inplace(
    DipState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const DipConfig& config) {
  auto meta = validate_dip_config(config);
  int N = meta.num_dims;
  int K = meta.num_protected;
  int B = solutions.shape(0);
  if (solutions.ndim() != 2 || B <= 0 || solutions.shape(1) != N) {
    throw std::invalid_argument("dip_tell: solutions must have shape (B > 0, sum(module_dims))");
  }
  if (static_cast<int>(fitness.size()) != B) {
    throw std::invalid_argument("dip_tell: fitness size must match solutions rows");
  }

  auto off_p = mx::contiguous(mx::astype(solutions, mx::float32));
  auto off_f = mx::contiguous(mx::reshape(mx::astype(fitness, mx::float32), {B}));
  auto off_a = (state.offspring_ages.shape(0) == B)
                   ? mx::contiguous(state.offspring_ages)
                   : mx::zeros({B, K}, mx::int32);

  // Increment surviving parents' ages by +1 before (mu + lambda) NSGA-II survival
  mx::array pool_p = off_p;
  mx::array pool_f = off_f;
  mx::array pool_a = off_a;
  if (state.initialized) {
    auto aged_p = state.pop_ages + mx::array(1, mx::int32);
    if (config.age_cap > 0) {
      aged_p = mx::minimum(aged_p, mx::array(config.age_cap, mx::int32));
    }
    pool_p = mx::contiguous(mx::concatenate({state.pop_params, off_p}, 0));
    pool_f = mx::contiguous(mx::concatenate({state.pop_fitness, off_f}, 0));
    pool_a = mx::contiguous(mx::concatenate({aged_p, off_a}, 0));
  }
  mx::eval({pool_p, pool_f, pool_a});

  int M_pool = pool_p.shape(0);
  int M_obj = 1 + K;
  const float* pp = pool_p.data<float>();
  const float* pf = pool_f.data<float>();
  const int32_t* pa = pool_a.data<int32_t>();

  // Build (1 + K)-objective matrix: [task_fitness, -age_0, ..., -age_{K-1}] (all maximized!)
  std::vector<float> objs(static_cast<size_t>(M_pool * M_obj));
  for (int i = 0; i < M_pool; ++i) {
    objs[static_cast<size_t>(i * M_obj + 0)] = pf[i];
    for (int k = 0; k < K; ++k) {
      objs[static_cast<size_t>(i * M_obj + 1 + k)] = -static_cast<float>(pa[static_cast<size_t>(i * K + k)]);
    }
    if (std::isfinite(pf[i]) && pf[i] > state.best_fitness) {
      state.best_fitness = pf[i];
      state.best_params = mx::array(pp + static_cast<size_t>(i * N), {N}, mx::float32);
      state.best_ages = mx::array(pa + static_cast<size_t>(i * K), {K}, mx::int32);
    }
  }

  auto nsga = compute_nsga2_nd(objs.data(), M_pool, M_obj);
  state.pareto_front_size = nsga.front0_size;

  int keep = std::min(config.popsize, M_pool);
  std::vector<int> surv(static_cast<size_t>(M_pool));
  std::iota(surv.begin(), surv.end(), 0);
  std::sort(surv.begin(), surv.end(), [&](int a, int b) {
    if (nsga.rank[static_cast<size_t>(a)] != nsga.rank[static_cast<size_t>(b)]) {
      return nsga.rank[static_cast<size_t>(a)] < nsga.rank[static_cast<size_t>(b)];
    }
    if (nsga.crowding[static_cast<size_t>(a)] != nsga.crowding[static_cast<size_t>(b)]) {
      return nsga.crowding[static_cast<size_t>(a)] > nsga.crowding[static_cast<size_t>(b)];
    }
    return pf[a] > pf[b];
  });
  surv.resize(static_cast<size_t>(keep));

  std::vector<float> next_p(static_cast<size_t>(keep * N));
  std::vector<float> next_f(static_cast<size_t>(keep));
  std::vector<int32_t> next_a(static_cast<size_t>(keep * K));
  std::vector<int32_t> next_r(static_cast<size_t>(keep));
  std::vector<float> next_c(static_cast<size_t>(keep));
  for (int i = 0; i < keep; ++i) {
    int idx = surv[static_cast<size_t>(i)];
    std::copy_n(pp + static_cast<size_t>(idx * N), N, next_p.data() + static_cast<size_t>(i * N));
    next_f[static_cast<size_t>(i)] = pf[idx];
    std::copy_n(pa + static_cast<size_t>(idx * K), K, next_a.data() + static_cast<size_t>(i * K));
    next_r[static_cast<size_t>(i)] = nsga.rank[static_cast<size_t>(idx)];
    next_c[static_cast<size_t>(i)] = nsga.crowding[static_cast<size_t>(idx)];
  }

  state.pop_params = mx::array(next_p.data(), {keep, N}, mx::float32);
  state.pop_fitness = mx::array(next_f.data(), {keep}, mx::float32);
  state.pop_ages = mx::array(next_a.data(), {keep, K}, mx::int32);
  state.pop_rank = mx::array(next_r.data(), {keep}, mx::int32);
  state.pop_crowding = mx::array(next_c.data(), {keep}, mx::float32);
  state.initialized = true;
  state.generation += 1;
  return {state.pop_rank, state.pop_ages};
}

DipState dip_tell(
    const DipState& state,
    const mx::array& solutions,
    const mx::array& fitness,
    const DipConfig& config) {
  DipState next = state;
  (void)dip_tell_inplace(next, solutions, fitness, config);
  return next;
}

} // namespace mane
