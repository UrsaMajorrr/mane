#include "mane/novelty.hpp"
#include "mane/metal_kernels.hpp"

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

void validate_novelty_config(const NoveltyConfig& cfg) {
  if (cfg.descriptor_dim <= 0) {
    throw std::invalid_argument("NoveltyConfig: descriptor_dim must be > 0");
  }
  if (cfg.k <= 0 || cfg.k > 64) {
    throw std::invalid_argument("NoveltyConfig: k must be in [1, 64]");
  }
  if (cfg.threshold_init < 0.0f || cfg.threshold_min < 0.0f || cfg.threshold_max < cfg.threshold_min) {
    throw std::invalid_argument("NoveltyConfig: require 0 <= threshold_min <= threshold_max and threshold_init >= 0");
  }
  if (cfg.archive_add_prob < 0.0f || cfg.archive_add_prob > 1.0f) {
    throw std::invalid_argument("NoveltyConfig: archive_add_prob must be in [0, 1]");
  }
  if (cfg.max_archive_size <= 0) {
    throw std::invalid_argument("NoveltyConfig: max_archive_size must be > 0");
  }
}

void validate_nslc_config(const NslcConfig& cfg) {
  if (cfg.num_dims <= 0 || cfg.descriptor_dim <= 0 || cfg.popsize < 2) {
    throw std::invalid_argument("NslcConfig: require num_dims > 0, descriptor_dim > 0, popsize >= 2");
  }
  if (cfg.k <= 0 || cfg.k > 64) {
    throw std::invalid_argument("NslcConfig: k must be in [1, 64]");
  }
  if (cfg.min_bound > cfg.max_bound) {
    throw std::invalid_argument("NslcConfig: min_bound must be <= max_bound");
  }
  if (cfg.archive_sample_rate < 0.0f || cfg.archive_sample_rate > 1.0f) {
    throw std::invalid_argument("NslcConfig: archive_sample_rate must be in [0, 1]");
  }
  if (cfg.max_archive_size <= 0) {
    throw std::invalid_argument("NslcConfig: max_archive_size must be > 0");
  }
}

int pick_k_bucket(int k) {
  if (k <= 16) return 16;
  if (k <= 32) return 32;
  return 64;
}

struct KnnQuad {
  mx::array novelty;
  mx::array local_comp;
  mx::array nn_arch_idx;
  mx::array nn_arch_dist;
};

// Single-dispatch fused Metal k-NN novelty, NSLC local-competition, AND nearest-archive-neighbor kernel:
//   Each thread i in [0, P) scans all M = P + A reference descriptors (skipping j == i),
//   maintains a register-resident sorted top-k list of (dist2, ref_fit), AND tracks the closest
//   archive point (j >= P) for zero-overhead NSLC local niche replacement.
KnnQuad compute_knn_quad(
    const mx::array& pop_desc,
    const mx::array& ref_desc,
    const mx::array& pop_fit,
    const mx::array& ref_fit,
    int k,
    bool has_fitness) {
  int P = pop_desc.shape(0);
  int M = ref_desc.shape(0);
  int D = pop_desc.shape(1);

  if (kernels::is_gpu_active()) {
    static const auto kernel = mx::fast::metal_kernel(
        "mane_fused_novelty_knn_v2_t",
        {"pop_desc", "ref_desc", "pop_fit", "ref_fit", "meta"},
        {"novelty_out", "lc_out", "nn_arch_idx", "nn_arch_dist"},
        R"(
          uint i = thread_position_in_grid.x;
          uint P = uint(meta[0]);
          uint M = uint(meta[1]);
          uint D = uint(meta[2]);
          int K = meta[3];
          int use_fit = meta[4];
          if (i >= P) return;

          int k_eff = min(K, int(M) - 1);
          if (k_eff <= 0) {
            novelty_out[i] = 0.0f;
            lc_out[i] = 0.0f;
            nn_arch_idx[i] = -1;
            nn_arch_dist[i] = 1e30f;
            return;
          }

          float top_d2[MAX_K];
          float top_f[MAX_K];
          for (int r = 0; r < k_eff; ++r) {
            top_d2[r] = 1e30f;
            top_f[r] = 0.0f;
          }
          int best_a = -1;
          float best_a_d2 = 1e30f;

          device const float* qi = pop_desc + i * D;
          for (uint j = 0; j < M; ++j) {
            if (j == i) continue;
            device const float* rj = ref_desc + j * D;
            float d2 = 0.0f;
            for (uint d = 0; d < D; ++d) {
              float diff = qi[d] - rj[d];
              d2 += diff * diff;
            }
            if (j >= P && d2 < best_a_d2) {
              best_a_d2 = d2;
              best_a = int(j - P);
            }
            if (d2 < top_d2[k_eff - 1]) {
              float fj = (use_fit != 0) ? ref_fit[j] : 0.0f;
              int pos = k_eff - 1;
              while (pos > 0 && d2 < top_d2[pos - 1]) {
                top_d2[pos] = top_d2[pos - 1];
                top_f[pos] = top_f[pos - 1];
                --pos;
              }
              top_d2[pos] = d2;
              top_f[pos] = fj;
            }
          }

          float sum_d = 0.0f;
          float wins = 0.0f;
          float fi = (use_fit != 0) ? pop_fit[i] : 0.0f;
          bool fi_ok = (use_fit != 0) && metal::isfinite(fi);
          for (int r = 0; r < k_eff; ++r) {
            sum_d += metal::sqrt(metal::max(0.0f, top_d2[r]));
            if (fi_ok && (!metal::isfinite(top_f[r]) || fi > top_f[r])) {
              wins += 1.0f;
            }
          }
          float inv_k = 1.0f / float(k_eff);
          novelty_out[i] = sum_d * inv_k;
          lc_out[i] = (use_fit != 0) ? (wins * inv_k) : 0.0f;
          nn_arch_idx[i] = best_a;
          nn_arch_dist[i] = (best_a >= 0) ? metal::sqrt(metal::max(0.0f, best_a_d2)) : 1e30f;
        )");

    int bucket = pick_k_bucket(k);
    auto meta = mx::array({P, M, D, k, has_fitness ? 1 : 0}, mx::int32);
    int tg = kernels::pick_threadgroup_x(P);
    auto outs = kernel(
        {pop_desc, ref_desc, pop_fit, ref_fit, meta},
        {{P}, {P}, {P}, {P}},
        {mx::float32, mx::float32, mx::int32, mx::float32},
        {P, 1, 1},
        {tg, 1, 1},
        {{"MAX_K", bucket}},
        std::nullopt,
        false,
        mx::default_device());
    return {outs[0], outs[1], outs[2], outs[3]};
  }

  // Exact CPU fallback mirroring Metal k-NN kernel
  mx::eval({pop_desc, ref_desc, pop_fit, ref_fit});
  int k_eff = std::min(k, M - 1);
  std::vector<float> nov_out(static_cast<size_t>(P), 0.0f);
  std::vector<float> lc_out(static_cast<size_t>(P), 0.0f);
  std::vector<int32_t> nn_idx(static_cast<size_t>(P), -1);
  std::vector<float> nn_dist(static_cast<size_t>(P), 1e30f);
  if (k_eff <= 0) {
    return {
        mx::array(nov_out.data(), {P}, mx::float32),
        mx::array(lc_out.data(), {P}, mx::float32),
        mx::array(nn_idx.data(), {P}, mx::int32),
        mx::array(nn_dist.data(), {P}, mx::float32)};
  }

  const float* pd = pop_desc.data<float>();
  const float* rd = ref_desc.data<float>();
  const float* pf = pop_fit.data<float>();
  const float* rf = ref_fit.data<float>();

  float top_d2[64];
  float top_f[64];

  for (int i = 0; i < P; ++i) {
    for (int r = 0; r < k_eff; ++r) {
      top_d2[r] = 1e30f;
      top_f[r] = 0.0f;
    }
    int best_a = -1;
    float best_a_d2 = 1e30f;
    const float* qi = pd + static_cast<size_t>(i * D);
    for (int j = 0; j < M; ++j) {
      if (j == i) continue;
      const float* rj = rd + static_cast<size_t>(j * D);
      float d2 = 0.0f;
      for (int d = 0; d < D; ++d) {
        float diff = qi[d] - rj[d];
        d2 += diff * diff;
      }
      if (j >= P && d2 < best_a_d2) {
        best_a_d2 = d2;
        best_a = j - P;
      }
      if (d2 < top_d2[k_eff - 1]) {
        float fj = has_fitness ? rf[j] : 0.0f;
        int pos = k_eff - 1;
        while (pos > 0 && d2 < top_d2[pos - 1]) {
          top_d2[pos] = top_d2[pos - 1];
          top_f[pos] = top_f[pos - 1];
          --pos;
        }
        top_d2[pos] = d2;
        top_f[pos] = fj;
      }
    }
    float sum_d = 0.0f;
    float wins = 0.0f;
    float fi = has_fitness ? pf[i] : 0.0f;
    bool fi_ok = has_fitness && std::isfinite(fi);
    for (int r = 0; r < k_eff; ++r) {
      sum_d += std::sqrt(std::max(0.0f, top_d2[r]));
      if (fi_ok && (!std::isfinite(top_f[r]) || fi > top_f[r])) wins += 1.0f;
    }
    float inv_k = 1.0f / static_cast<float>(k_eff);
    nov_out[static_cast<size_t>(i)] = sum_d * inv_k;
    lc_out[static_cast<size_t>(i)] = has_fitness ? (wins * inv_k) : 0.0f;
    nn_idx[static_cast<size_t>(i)] = best_a;
    nn_dist[static_cast<size_t>(i)] = (best_a >= 0) ? std::sqrt(std::max(0.0f, best_a_d2)) : 1e30f;
  }

  return {
      mx::array(nov_out.data(), {P}, mx::float32),
      mx::array(lc_out.data(), {P}, mx::float32),
      mx::array(nn_idx.data(), {P}, mx::int32),
      mx::array(nn_dist.data(), {P}, mx::float32)};
}

struct Nsga2Result {
  std::vector<int32_t> rank;
  std::vector<float> crowding;
  std::vector<float> score;
  int front0_size = 0;
};

// Exact Deb et al. (2002) NSGA-II fast non-dominated sorting + crowding distance
// for two maximized objectives (f1, f2).
Nsga2Result compute_nsga2_2d(const float* f1_raw, const float* f2_raw, int N) {
  Nsga2Result res;
  res.rank.assign(static_cast<size_t>(N), 0);
  res.crowding.assign(static_cast<size_t>(N), 0.0f);
  res.score.assign(static_cast<size_t>(N), 0.0f);
  if (N == 0) return res;

  std::vector<float> f1(static_cast<size_t>(N));
  std::vector<float> f2(static_cast<size_t>(N));
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < N; ++i) {
    bool ok = std::isfinite(f1_raw[i]) && std::isfinite(f2_raw[i]);
    f1[static_cast<size_t>(i)] = ok ? f1_raw[i] : neg_inf;
    f2[static_cast<size_t>(i)] = ok ? f2_raw[i] : neg_inf;
  }

  std::vector<std::vector<int>> dominated_by(static_cast<size_t>(N));
  std::vector<int> dom_count(static_cast<size_t>(N), 0);
  std::vector<std::vector<int>> fronts;
  fronts.emplace_back();

  for (int p = 0; p < N; ++p) {
    float p1 = f1[static_cast<size_t>(p)];
    float p2 = f2[static_cast<size_t>(p)];
    for (int q = 0; q < N; ++q) {
      if (p == q) continue;
      float q1 = f1[static_cast<size_t>(q)];
      float q2 = f2[static_cast<size_t>(q)];
      bool p_dom_q = (p1 >= q1 && p2 >= q2) && (p1 > q1 || p2 > q2);
      bool q_dom_p = (q1 >= p1 && q2 >= p2) && (q1 > p1 || q2 > p2);
      if (p_dom_q) {
        dominated_by[static_cast<size_t>(p)].push_back(q);
      } else if (q_dom_p) {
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
    if (!next_front.empty()) {
      fronts.push_back(std::move(next_front));
    }
  }
  res.front0_size = fronts.empty() ? 0 : static_cast<int>(fronts[0].size());
  int max_rank = std::max(0, static_cast<int>(fronts.size()) - 1);

  // Crowding distance within each front (boundary points receive +inf)
  for (const auto& front : fronts) {
    int m = static_cast<int>(front.size());
    if (m == 0) continue;
    if (m <= 2) {
      for (int idx : front) res.crowding[static_cast<size_t>(idx)] = std::numeric_limits<float>::infinity();
      continue;
    }
    for (int obj = 0; obj < 2; ++obj) {
      const auto& vals = (obj == 0) ? f1 : f2;
      std::vector<int> ord = front;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return vals[static_cast<size_t>(a)] < vals[static_cast<size_t>(b)];
      });
      res.crowding[static_cast<size_t>(ord.front())] = std::numeric_limits<float>::infinity();
      res.crowding[static_cast<size_t>(ord.back())] = std::numeric_limits<float>::infinity();
      float vmin = vals[static_cast<size_t>(ord.front())];
      float vmax = vals[static_cast<size_t>(ord.back())];
      float span = vmax - vmin;
      if (std::isfinite(span) && span > 1e-12f) {
        for (int j = 1; j < m - 1; ++j) {
          float prev_v = vals[static_cast<size_t>(ord[static_cast<size_t>(j - 1)])];
          float next_v = vals[static_cast<size_t>(ord[static_cast<size_t>(j + 1)])];
          if (std::isfinite(prev_v) && std::isfinite(next_v) &&
              std::isfinite(res.crowding[static_cast<size_t>(ord[static_cast<size_t>(j)])])) {
            res.crowding[static_cast<size_t>(ord[static_cast<size_t>(j)])] += (next_v - prev_v) / span;
          }
        }
      }
    }
  }

  // Monotonic composite Pareto score: strictly preserves (rank asc, crowding desc)
  for (const auto& front : fronts) {
    int m = static_cast<int>(front.size());
    if (m == 0) continue;
    std::vector<int> ord = front;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      float ca = res.crowding[static_cast<size_t>(a)];
      float cb = res.crowding[static_cast<size_t>(b)];
      if (ca != cb) return ca < cb;  // ascending crowding -> highest gets largest sub-rank
      return (f1[static_cast<size_t>(a)] + f2[static_cast<size_t>(a)]) <
             (f1[static_cast<size_t>(b)] + f2[static_cast<size_t>(b)]);
    });
    float base = static_cast<float>(max_rank - res.rank[static_cast<size_t>(ord[0])]);
    for (int j = 0; j < m; ++j) {
      float sub = (m > 1) ? (0.8f * static_cast<float>(j) / static_cast<float>(m - 1)) : 0.8f;
      res.score[static_cast<size_t>(ord[static_cast<size_t>(j)])] = base + sub;
    }
  }

  return res;
}

} // namespace

// ============================================================================
// NoveltyArchive Functional Core
// ============================================================================

NoveltyState novelty_init(const NoveltyConfig& config, uint64_t seed) {
  validate_novelty_config(config);
  return NoveltyState{
      mx::zeros({0, config.descriptor_dim}, mx::float32),
      mx::zeros({0}, mx::float32),
      0,
      config.threshold_init,
      0,
      0,
      0,
      seed ? seed : 0x9e3779b97f4a7c15ULL};
}

std::pair<mx::array, mx::array> novelty_score(
    const NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness) {
  validate_novelty_config(config);
  if (descriptors.ndim() != 2 || descriptors.shape(0) <= 0 ||
      descriptors.shape(1) != config.descriptor_dim) {
    throw std::invalid_argument(
        "novelty_score: descriptors must have shape (popsize > 0, " +
        std::to_string(config.descriptor_dim) + ")");
  }

  int P = descriptors.shape(0);
  auto pop_desc = mx::contiguous(mx::astype(descriptors, mx::float32));
  bool has_fit = fitness.has_value();
  mx::array pop_fit = has_fit
                          ? mx::contiguous(mx::reshape(mx::astype(*fitness, mx::float32), {P}))
                          : mx::zeros({P}, mx::float32);

  mx::array ref_desc = (state.archive_size > 0)
                           ? mx::contiguous(mx::concatenate({pop_desc, state.archive_descriptors}, 0))
                           : pop_desc;
  mx::array ref_fit = (state.archive_size > 0)
                          ? mx::contiguous(mx::concatenate({pop_fit, state.archive_fitness}, 0))
                          : pop_fit;

  auto quad = compute_knn_quad(pop_desc, ref_desc, pop_fit, ref_fit, config.k, has_fit);
  return {quad.novelty, quad.local_comp};
}

mx::array novelty_score_against_ref(
    const mx::array& query_descriptors,
    const mx::array& ref_descriptors,
    int k) {
  int P = query_descriptors.shape(0);
  int R = ref_descriptors.shape(0);
  int D = query_descriptors.shape(1);
  if (P <= 0 || R <= 0 || D <= 0 || ref_descriptors.shape(1) != D) {
    return mx::zeros({std::max(0, P)}, mx::float32);
  }
  int k_eff = std::max(1, std::min(k, std::min(R, 64)));
  auto q_c = mx::contiguous(mx::astype(query_descriptors, mx::float32));
  auto r_c = mx::contiguous(mx::astype(ref_descriptors, mx::float32));

  if (kernels::is_gpu_active()) {
    static const auto kernel = mx::fast::metal_kernel(
        "mane_novelty_knn_ref_only_t",
        {"q_desc", "r_desc", "meta"},
        {"nov_out"},
        R"(
          uint i = thread_position_in_grid.x;
          uint P = uint(meta[0]);
          uint R = uint(meta[1]);
          uint D = uint(meta[2]);
          int K = meta[3];
          if (i >= P) return;

          float top_d2[MAX_K];
          for (int r = 0; r < K; ++r) top_d2[r] = 1e30f;

          device const float* qi = q_desc + i * D;
          for (uint j = 0; j < R; ++j) {
            device const float* rj = r_desc + j * D;
            float d2 = 0.0f;
            for (uint d = 0; d < D; ++d) {
              float diff = qi[d] - rj[d];
              d2 += diff * diff;
            }
            if (d2 < top_d2[K - 1]) {
              int pos = K - 1;
              while (pos > 0 && d2 < top_d2[pos - 1]) {
                top_d2[pos] = top_d2[pos - 1];
                --pos;
              }
              top_d2[pos] = d2;
            }
          }
          float sum_d = 0.0f;
          for (int r = 0; r < K; ++r) sum_d += metal::sqrt(metal::max(0.0f, top_d2[r]));
          nov_out[i] = sum_d / float(K);
        )");
    int bucket = pick_k_bucket(k_eff);
    auto meta = mx::array({P, R, D, k_eff}, mx::int32);
    int tg = kernels::pick_threadgroup_x(P);
    return kernel(
        {q_c, r_c, meta},
        {{P}},
        {mx::float32},
        {P, 1, 1},
        {tg, 1, 1},
        {{"MAX_K", bucket}},
        std::nullopt,
        false,
        mx::default_device())[0];
  }

  mx::eval({q_c, r_c});
  const float* qp = q_c.data<float>();
  const float* rp = r_c.data<float>();
  std::vector<float> out(static_cast<size_t>(P), 0.0f);
  float top_d2[64];
  for (int i = 0; i < P; ++i) {
    for (int r = 0; r < k_eff; ++r) top_d2[r] = 1e30f;
    const float* qi = qp + static_cast<size_t>(i * D);
    for (int j = 0; j < R; ++j) {
      const float* rj = rp + static_cast<size_t>(j * D);
      float d2 = 0.0f;
      for (int d = 0; d < D; ++d) {
        float diff = qi[d] - rj[d];
        d2 += diff * diff;
      }
      if (d2 < top_d2[k_eff - 1]) {
        int pos = k_eff - 1;
        while (pos > 0 && d2 < top_d2[pos - 1]) {
          top_d2[pos] = top_d2[pos - 1];
          --pos;
        }
        top_d2[pos] = d2;
      }
    }
    float sum_d = 0.0f;
    for (int r = 0; r < k_eff; ++r) sum_d += std::sqrt(std::max(0.0f, top_d2[r]));
    out[static_cast<size_t>(i)] = sum_d / static_cast<float>(k_eff);
  }
  return mx::array(out.data(), {P}, mx::float32);
}

std::pair<mx::array, mx::array> novelty_update_inplace(
    NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness) {
  auto [nov, lc] = novelty_score(state, descriptors, config, fitness);

  int P = descriptors.shape(0);
  int D = config.descriptor_dim;
  auto pop_desc = mx::contiguous(mx::astype(descriptors, mx::float32));
  auto pop_fit = fitness.has_value()
                     ? mx::contiguous(mx::reshape(mx::astype(*fitness, mx::float32), {P}))
                     : mx::zeros({P}, mx::float32);
  auto nov_c = mx::contiguous(nov);
  mx::eval({nov_c, pop_desc, pop_fit});

  const float* nov_p = nov_c.data<float>();
  const float* desc_p = pop_desc.data<float>();
  const float* fit_p = pop_fit.data<float>();

  FastRng rng(state.rng_state);

  std::vector<int> order(static_cast<size_t>(P));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    float na = std::isfinite(nov_p[a]) ? nov_p[a] : -1.0f;
    float nb = std::isfinite(nov_p[b]) ? nov_p[b] : -1.0f;
    return na > nb;
  });

  std::vector<int> to_add;
  int threshold_hits = 0;
  for (int idx : order) {
    float nv = nov_p[idx];
    if (!std::isfinite(nv)) continue;
    bool pass_thresh = (nv > state.threshold);
    if (pass_thresh) ++threshold_hits;
    bool pass_prob = (config.archive_add_prob > 0.0f) && (rng.uniform() < config.archive_add_prob);
    if (pass_thresh || pass_prob) {
      to_add.push_back(idx);
      if (config.max_add_per_gen > 0 && static_cast<int>(to_add.size()) >= config.max_add_per_gen) {
        break;
      }
    }
  }
  if (state.archive_size == 0 && to_add.empty() && !order.empty() && std::isfinite(nov_p[order[0]])) {
    to_add.push_back(order[0]);
  }

  if (!to_add.empty()) {
    int n_add = static_cast<int>(to_add.size());
    std::vector<float> add_d(static_cast<size_t>(n_add * D));
    std::vector<float> add_f(static_cast<size_t>(n_add));
    for (int i = 0; i < n_add; ++i) {
      int idx = to_add[static_cast<size_t>(i)];
      for (int d = 0; d < D; ++d) {
        add_d[static_cast<size_t>(i * D + d)] = desc_p[static_cast<size_t>(idx * D + d)];
      }
      add_f[static_cast<size_t>(i)] = fit_p[idx];
    }
    auto new_d = mx::array(add_d.data(), {n_add, D}, mx::float32);
    auto new_f = mx::array(add_f.data(), {n_add}, mx::float32);

    if (state.archive_size == 0) {
      state.archive_descriptors = new_d;
      state.archive_fitness = new_f;
    } else {
      state.archive_descriptors = mx::concatenate({state.archive_descriptors, new_d}, 0);
      state.archive_fitness = mx::concatenate({state.archive_fitness, new_f}, 0);
    }

    int new_sz = state.archive_size + n_add;
    if (new_sz > config.max_archive_size) {
      int drop = new_sz - config.max_archive_size;
      state.archive_descriptors = mx::contiguous(
          mx::slice(state.archive_descriptors, {drop, 0}, {new_sz, D}, {1, 1}));
      state.archive_fitness = mx::contiguous(
          mx::slice(state.archive_fitness, {drop}, {new_sz}, {1}));
      new_sz = config.max_archive_size;
    } else {
      state.archive_descriptors = mx::contiguous(state.archive_descriptors);
      state.archive_fitness = mx::contiguous(state.archive_fitness);
    }
    mx::eval({state.archive_descriptors, state.archive_fitness});
    state.archive_size = new_sz;
    state.total_added += n_add;
    state.gens_since_add = 0;
  } else {
    state.gens_since_add += 1;
  }

  if (threshold_hits > config.target_add_high) {
    state.threshold = std::min(config.threshold_max, state.threshold * config.threshold_inc);
  } else if (state.gens_since_add >= config.adjust_gens) {
    state.threshold = std::max(config.threshold_min, state.threshold * config.threshold_dec);
    state.gens_since_add = 0;
  }

  state.generation += 1;
  state.rng_state = rng.s;
  return {nov, lc};
}

std::tuple<mx::array, mx::array, NoveltyState> novelty_update(
    const NoveltyState& state,
    const mx::array& descriptors,
    const NoveltyConfig& config,
    const std::optional<mx::array>& fitness) {
  NoveltyState next = state;
  auto [nov, lc] = novelty_update_inplace(next, descriptors, config, fitness);
  return {nov, lc, std::move(next)};
}

// ============================================================================
// NSGA-II Fast Non-Dominated Sorting + Crowding Distance
// ============================================================================

std::tuple<mx::array, mx::array, mx::array> nsga2_rank_and_crowding(
    const mx::array& obj1,
    const mx::array& obj2) {
  if (obj1.size() == 0 || obj1.size() != obj2.size()) {
    throw std::invalid_argument("nsga2_rank_and_crowding: obj1 and obj2 must be non-empty with equal size");
  }
  int N = static_cast<int>(obj1.size());
  auto a1 = mx::contiguous(mx::reshape(mx::astype(obj1, mx::float32), {N}));
  auto a2 = mx::contiguous(mx::reshape(mx::astype(obj2, mx::float32), {N}));
  mx::eval({a1, a2});

  auto res = compute_nsga2_2d(a1.data<float>(), a2.data<float>(), N);
  return {
      mx::array(res.rank.data(), {N}, mx::int32),
      mx::array(res.crowding.data(), {N}, mx::float32),
      mx::array(res.score.data(), {N}, mx::float32)};
}

// ============================================================================
// First-Class Quality-Diversity NSLC (Lehman & Stanley, 2011 GECCO)
// ============================================================================

NslcState nslc_init(const NslcConfig& config, uint64_t seed) {
  validate_nslc_config(config);
  return NslcState{
      mx::zeros({0, config.num_dims}, mx::float32),
      mx::zeros({0, config.descriptor_dim}, mx::float32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0}, mx::int32),
      mx::zeros({0}, mx::float32),
      mx::zeros({0, config.num_dims}, mx::float32),
      mx::zeros({0, config.descriptor_dim}, mx::float32),
      mx::zeros({0}, mx::float32),
      mx::zeros({config.num_dims}, mx::float32),
      mx::zeros({config.descriptor_dim}, mx::float32),
      -std::numeric_limits<float>::infinity(),
      0,
      config.threshold_init,
      0,
      0,
      0,
      0,
      0,
      false,
      seed ? seed : 0x9e3779b97f4a7c15ULL};
}

std::pair<mx::array, NslcState> nslc_ask(const NslcState& state, const NslcConfig& config) {
  validate_nslc_config(config);
  NslcState next = state;
  FastRng rng(next.rng_state);
  int P = config.popsize;
  int N = config.num_dims;
  std::vector<float> out(static_cast<size_t>(P * N));

  auto clamp_bound = [&](float v) {
    if (std::isfinite(config.min_bound) && v < config.min_bound) v = config.min_bound;
    if (std::isfinite(config.max_bound) && v > config.max_bound) v = config.max_bound;
    return v;
  };

  if (!state.initialized) {
    bool finite_box = std::isfinite(config.min_bound) && std::isfinite(config.max_bound);
    for (int i = 0; i < P * N; ++i) {
      float v = finite_box
                    ? (config.min_bound + rng.uniform() * (config.max_bound - config.min_bound))
                    : (config.init_mean + config.init_sigma * rng.normal());
      out[static_cast<size_t>(i)] = clamp_bound(v);
    }
    next.rng_state = rng.s;
    return {mx::array(out.data(), {P, N}, mx::float32), std::move(next)};
  }

  auto pop_p = mx::contiguous(state.pop_params);
  auto pop_r = mx::contiguous(state.pop_rank);
  auto pop_c = mx::contiguous(state.pop_crowding);
  auto arc_p = mx::contiguous(state.archive_params);
  mx::eval({pop_p, pop_r, pop_c, arc_p});

  const float* pp = pop_p.data<float>();
  const int32_t* pr = pop_r.data<int32_t>();
  const float* pc = pop_c.data<float>();
  const float* ap = (state.archive_size > 0) ? arc_p.data<float>() : nullptr;
  int pop_sz = pop_p.shape(0);
  int arc_sz = state.archive_size;

  auto pick_parent_ptr = [&]() -> const float* {
    if (arc_sz > 0 && rng.uniform() < config.archive_sample_rate) {
      int a_idx = rng.randint(arc_sz);
      return ap + static_cast<size_t>(a_idx * N);
    }
    // NSGA-II binary tournament on (rank asc, crowding desc)
    int a = rng.randint(pop_sz);
    int b = rng.randint(pop_sz);
    bool a_wins = (pr[a] < pr[b]) || (pr[a] == pr[b] && pc[a] > pc[b]);
    int w = a_wins ? a : b;
    return pp + static_cast<size_t>(w * N);
  };

  // Iso+LineDD directional variation (Vassiliades & Mouret, 2018)
  for (int i = 0; i < P; ++i) {
    const float* p1 = pick_parent_ptr();
    const float* p2 = pick_parent_ptr();
    float line_z = config.line_sigma * rng.normal();
    float* dst = out.data() + static_cast<size_t>(i * N);
    for (int d = 0; d < N; ++d) {
      float v = p1[d] + config.iso_sigma * rng.normal() + line_z * (p2[d] - p1[d]);
      dst[d] = clamp_bound(v);
    }
  }

  next.rng_state = rng.s;
  return {mx::array(out.data(), {P, N}, mx::float32), std::move(next)};
}

std::tuple<mx::array, mx::array, mx::array> nslc_tell_inplace(
    NslcState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const NslcConfig& config) {
  validate_nslc_config(config);
  int B = solutions.shape(0);
  int N = config.num_dims;
  int D = config.descriptor_dim;
  if (solutions.ndim() != 2 || B <= 0 || solutions.shape(1) != N) {
    throw std::invalid_argument("nslc_tell: solutions must have shape (B > 0, num_dims)");
  }
  if (descriptors.ndim() != 2 || descriptors.shape(0) != B || descriptors.shape(1) != D) {
    throw std::invalid_argument("nslc_tell: descriptors must have shape (B, descriptor_dim)");
  }
  if (static_cast<int>(fitness.size()) != B) {
    throw std::invalid_argument("nslc_tell: fitness size must match solutions batch size");
  }

  auto off_p = mx::contiguous(mx::astype(solutions, mx::float32));
  auto off_d = mx::contiguous(mx::astype(descriptors, mx::float32));
  auto off_f = mx::contiguous(mx::reshape(mx::astype(fitness, mx::float32), {B}));

  // 1. Build (mu + lambda) pool for elitist NSGA-II survival selection
  mx::array pool_p = state.initialized ? mx::contiguous(mx::concatenate({state.pop_params, off_p}, 0)) : off_p;
  mx::array pool_d = state.initialized ? mx::contiguous(mx::concatenate({state.pop_descriptors, off_d}, 0)) : off_d;
  mx::array pool_f = state.initialized ? mx::contiguous(mx::concatenate({state.pop_fitness, off_f}, 0)) : off_f;
  int M_pool = pool_p.shape(0);

  // 2. Single-dispatch Metal k-NN novelty + local competition + nearest archive neighbor
  mx::array ref_d = (state.archive_size > 0)
                        ? mx::contiguous(mx::concatenate({pool_d, state.archive_descriptors}, 0))
                        : pool_d;
  mx::array ref_f = (state.archive_size > 0)
                        ? mx::contiguous(mx::concatenate({pool_f, state.archive_fitness}, 0))
                        : pool_f;

  auto quad = compute_knn_quad(pool_d, ref_d, pool_f, ref_f, config.k, true);
  mx::eval({pool_p, pool_d, pool_f, quad.novelty, quad.local_comp, quad.nn_arch_idx, quad.nn_arch_dist});

  const float* pool_pp = pool_p.data<float>();
  const float* pool_dp = pool_d.data<float>();
  const float* pool_fp = pool_f.data<float>();
  const float* nov_p = quad.novelty.data<float>();
  const float* lc_p = quad.local_comp.data<float>();
  const int32_t* nn_a_idx = quad.nn_arch_idx.data<int32_t>();
  const float* nn_a_dist = quad.nn_arch_dist.data<float>();

  // 3. Exact NSGA-II non-dominated sorting + crowding distance on (novelty, local_competition)
  auto nsga = compute_nsga2_2d(nov_p, lc_p, M_pool);
  state.pareto_front_size = nsga.front0_size;

  // Select top mu = min(config.popsize, M_pool) survivors by (rank asc, crowding desc)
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
    return nov_p[a] > nov_p[b];
  });
  surv.resize(static_cast<size_t>(keep));

  std::vector<float> next_pp(static_cast<size_t>(keep * N));
  std::vector<float> next_dp(static_cast<size_t>(keep * D));
  std::vector<float> next_fp(static_cast<size_t>(keep));
  std::vector<float> next_nov(static_cast<size_t>(keep));
  std::vector<float> next_lc(static_cast<size_t>(keep));
  std::vector<int32_t> next_rk(static_cast<size_t>(keep));
  std::vector<float> next_cr(static_cast<size_t>(keep));
  for (int i = 0; i < keep; ++i) {
    int idx = surv[static_cast<size_t>(i)];
    std::copy_n(pool_pp + static_cast<size_t>(idx * N), N, next_pp.data() + static_cast<size_t>(i * N));
    std::copy_n(pool_dp + static_cast<size_t>(idx * D), D, next_dp.data() + static_cast<size_t>(i * D));
    next_fp[static_cast<size_t>(i)] = pool_fp[idx];
    next_nov[static_cast<size_t>(i)] = nov_p[idx];
    next_lc[static_cast<size_t>(i)] = lc_p[idx];
    next_rk[static_cast<size_t>(i)] = nsga.rank[static_cast<size_t>(idx)];
    next_cr[static_cast<size_t>(i)] = nsga.crowding[static_cast<size_t>(idx)];
  }
  state.pop_params = mx::array(next_pp.data(), {keep, N}, mx::float32);
  state.pop_descriptors = mx::array(next_dp.data(), {keep, D}, mx::float32);
  state.pop_fitness = mx::array(next_fp.data(), {keep}, mx::float32);
  state.pop_novelty = mx::array(next_nov.data(), {keep}, mx::float32);
  state.pop_local_comp = mx::array(next_lc.data(), {keep}, mx::float32);
  state.pop_rank = mx::array(next_rk.data(), {keep}, mx::int32);
  state.pop_crowding = mx::array(next_cr.data(), {keep}, mx::float32);

  // 4. Update global best objective solution across newly evaluated offspring
  int off_offset = state.initialized ? (M_pool - B) : 0;
  for (int i = off_offset; i < M_pool; ++i) {
    if (std::isfinite(pool_fp[i]) && pool_fp[i] > state.best_fitness) {
      state.best_fitness = pool_fp[i];
      state.best_params = mx::array(pool_pp + static_cast<size_t>(i * N), {N}, mx::float32);
      state.best_descriptor = mx::array(pool_dp + static_cast<size_t>(i * D), {D}, mx::float32);
    }
  }

  // 5. Update unstructured QD archive from newly evaluated offspring:
  //    (a) Add novel niches (nov > threshold, up to max_add_per_gen)
  //    (b) Local elitist competition replacement: if nearest archive niche is within local_radius
  //        and offspring fitness > archive neighbor's fitness, replace that archive niche!
  std::vector<float> arch_p_buf, arch_d_buf, arch_f_buf;
  int A = state.archive_size;
  if (A > 0) {
    auto ap_c = mx::contiguous(state.archive_params);
    auto ad_c = mx::contiguous(state.archive_descriptors);
    auto af_c = mx::contiguous(state.archive_fitness);
    mx::eval({ap_c, ad_c, af_c});
    arch_p_buf.assign(ap_c.data<float>(), ap_c.data<float>() + static_cast<size_t>(A * N));
    arch_d_buf.assign(ad_c.data<float>(), ad_c.data<float>() + static_cast<size_t>(A * D));
    arch_f_buf.assign(af_c.data<float>(), af_c.data<float>() + static_cast<size_t>(A));
  }

  std::vector<int> off_ord(static_cast<size_t>(B));
  for (int i = 0; i < B; ++i) off_ord[static_cast<size_t>(i)] = off_offset + i;
  std::sort(off_ord.begin(), off_ord.end(), [&](int a, int b) {
    float na = std::isfinite(nov_p[a]) ? nov_p[a] : -1.0f;
    float nb = std::isfinite(nov_p[b]) ? nov_p[b] : -1.0f;
    return na > nb;
  });

  float loc_rad = (config.local_radius > 0.0f)
                      ? config.local_radius
                      : (config.local_radius_ratio * state.threshold);
  int threshold_hits = 0;
  int n_added = 0;
  int n_replaced = 0;

  for (int idx : off_ord) {
    float nv = nov_p[idx];
    float fv = pool_fp[idx];
    if (!std::isfinite(nv) || !std::isfinite(fv)) continue;

    bool pass_thresh = (nv > state.threshold);
    if (pass_thresh) ++threshold_hits;

    if (pass_thresh && (config.max_add_per_gen <= 0 || n_added < config.max_add_per_gen)) {
      arch_p_buf.insert(arch_p_buf.end(), pool_pp + static_cast<size_t>(idx * N),
                        pool_pp + static_cast<size_t>((idx + 1) * N));
      arch_d_buf.insert(arch_d_buf.end(), pool_dp + static_cast<size_t>(idx * D),
                        pool_dp + static_cast<size_t>((idx + 1) * D));
      arch_f_buf.push_back(fv);
      ++n_added;
    } else if (A > 0 && nn_a_idx[idx] >= 0 && nn_a_idx[idx] < A && nn_a_dist[idx] <= loc_rad) {
      // Local competition elitist niche upgrade
      int a_slot = nn_a_idx[idx];
      if (!std::isfinite(arch_f_buf[static_cast<size_t>(a_slot)]) || fv > arch_f_buf[static_cast<size_t>(a_slot)]) {
        std::copy_n(pool_pp + static_cast<size_t>(idx * N), N,
                    arch_p_buf.data() + static_cast<size_t>(a_slot * N));
        std::copy_n(pool_dp + static_cast<size_t>(idx * D), D,
                    arch_d_buf.data() + static_cast<size_t>(a_slot * D));
        arch_f_buf[static_cast<size_t>(a_slot)] = fv;
        ++n_replaced;
      }
    }
  }
  // Seed empty archive on first generation
  if (A == 0 && n_added == 0 && !off_ord.empty()) {
    int idx = off_ord[0];
    if (std::isfinite(pool_fp[idx])) {
      arch_p_buf.insert(arch_p_buf.end(), pool_pp + static_cast<size_t>(idx * N),
                        pool_pp + static_cast<size_t>((idx + 1) * N));
      arch_d_buf.insert(arch_d_buf.end(), pool_dp + static_cast<size_t>(idx * D),
                        pool_dp + static_cast<size_t>((idx + 1) * D));
      arch_f_buf.push_back(pool_fp[idx]);
      ++n_added;
    }
  }

  int new_sz = static_cast<int>(arch_f_buf.size());
  if (new_sz > config.max_archive_size) {
    int drop = new_sz - config.max_archive_size;
    arch_p_buf.erase(arch_p_buf.begin(), arch_p_buf.begin() + static_cast<size_t>(drop * N));
    arch_d_buf.erase(arch_d_buf.begin(), arch_d_buf.begin() + static_cast<size_t>(drop * D));
    arch_f_buf.erase(arch_f_buf.begin(), arch_f_buf.begin() + static_cast<size_t>(drop));
    new_sz = config.max_archive_size;
  }

  if (new_sz > 0) {
    state.archive_params = mx::array(arch_p_buf.data(), {new_sz, N}, mx::float32);
    state.archive_descriptors = mx::array(arch_d_buf.data(), {new_sz, D}, mx::float32);
    state.archive_fitness = mx::array(arch_f_buf.data(), {new_sz}, mx::float32);
  }
  state.archive_size = new_sz;
  state.total_added += n_added;
  state.total_replaced += n_replaced;
  if (n_added > 0) {
    state.gens_since_add = 0;
  } else {
    state.gens_since_add += 1;
  }

  if (threshold_hits > config.target_add_high) {
    state.threshold = std::min(config.threshold_max, state.threshold * config.threshold_inc);
  } else if (state.gens_since_add >= config.adjust_gens) {
    state.threshold = std::max(config.threshold_min, state.threshold * config.threshold_dec);
    state.gens_since_add = 0;
  }

  state.initialized = true;
  state.generation += 1;
  return {state.pop_novelty, state.pop_local_comp, state.pop_rank};
}

NslcState nslc_tell(
    const NslcState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const NslcConfig& config) {
  NslcState next = state;
  (void)nslc_tell_inplace(next, solutions, descriptors, fitness, config);
  return next;
}

} // namespace mane
