#include "mane/map_elites.hpp"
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

int validate_map_elites_config(const MapElitesConfig& cfg) {
  if (cfg.num_dims <= 0 || cfg.descriptor_dim <= 0 || cfg.batch_size <= 0) {
    throw std::invalid_argument("MapElitesConfig: require num_dims > 0, descriptor_dim > 0, batch_size > 0");
  }
  if (static_cast<int>(cfg.bd_min.size()) != cfg.descriptor_dim ||
      static_cast<int>(cfg.bd_max.size()) != cfg.descriptor_dim) {
    throw std::invalid_argument("MapElitesConfig: bd_min and bd_max must have length descriptor_dim");
  }
  for (int d = 0; d < cfg.descriptor_dim; ++d) {
    if (!(cfg.bd_max[static_cast<size_t>(d)] > cfg.bd_min[static_cast<size_t>(d)])) {
      throw std::invalid_argument("MapElitesConfig: every bd_max[d] must be > bd_min[d]");
    }
  }
  if (cfg.min_bound > cfg.max_bound) {
    throw std::invalid_argument("MapElitesConfig: min_bound must be <= max_bound");
  }
  if (cfg.archive_lr < 0.0f || cfg.archive_lr > 1.0f) {
    throw std::invalid_argument("MapElitesConfig: archive_lr must be in [0, 1]");
  }

  if (cfg.mode == MapElitesMode::Grid) {
    if (static_cast<int>(cfg.grid_shape.size()) != cfg.descriptor_dim) {
      throw std::invalid_argument("MapElitesConfig: grid_shape must have length descriptor_dim");
    }
    int64_t prod = 1;
    for (int n : cfg.grid_shape) {
      if (n <= 0) throw std::invalid_argument("MapElitesConfig: grid_shape entries must be > 0");
      prod *= n;
      if (prod > 5000000LL) {
        throw std::invalid_argument("MapElitesConfig: total grid cells exceeds 5,000,000; use CVT mode instead");
      }
    }
    return static_cast<int>(prod);
  } else {
    if (cfg.num_centroids <= 0) {
      throw std::invalid_argument("MapElitesConfig: num_centroids must be > 0 for CVT mode");
    }
    if (cfg.cvt_samples < cfg.num_centroids) {
      throw std::invalid_argument("MapElitesConfig: cvt_samples must be >= num_centroids");
    }
    return cfg.num_centroids;
  }
}

// Single-dispatch Metal nearest-centroid assignment kernel (zero B x C matrix allocation!)
mx::array cvt_assign_metal(const mx::array& desc, const mx::array& centroids) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_cvt_assign_cell",
      {"desc", "centroids", "meta"},
      {"cell_out"},
      R"(
        uint b = thread_position_in_grid.x;
        uint B = uint(meta[0]);
        uint C = uint(meta[1]);
        uint D = uint(meta[2]);
        if (b >= B) return;

        device const float* qb = desc + b * D;
        int best_c = 0;
        float best_d2 = 1e30f;
        for (uint c = 0; c < C; ++c) {
          device const float* cc = centroids + c * D;
          float d2 = 0.0f;
          for (uint d = 0; d < D; ++d) {
            float diff = qb[d] - cc[d];
            d2 += diff * diff;
          }
          if (d2 < best_d2) {
            best_d2 = d2;
            best_c = int(c);
          }
        }
        cell_out[b] = best_c;
      )");

  int B = desc.shape(0);
  int C = centroids.shape(0);
  int D = desc.shape(1);
  auto meta = mx::array({B, C, D}, mx::int32);
  int tg = kernels::pick_threadgroup_x(B);
  auto outs = kernel(
      {desc, centroids, meta},
      {{B}},
      {mx::int32},
      {B, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());
  return outs[0];
}

// Generate Centroidal Voronoi Tessellation (CVT) centroids inside [bd_min, bd_max]
// via k-means++ seeding + Lloyd's iterations (Vassiliades et al., 2018).
mx::array generate_cvt_centroids(const MapElitesConfig& cfg, FastRng& rng) {
  int C = cfg.num_centroids;
  int D = cfg.descriptor_dim;
  int S = cfg.cvt_samples;

  std::vector<float> samples(static_cast<size_t>(S * D));
  for (int s = 0; s < S; ++s) {
    for (int d = 0; d < D; ++d) {
      float lo = cfg.bd_min[static_cast<size_t>(d)];
      float hi = cfg.bd_max[static_cast<size_t>(d)];
      samples[static_cast<size_t>(s * D + d)] = lo + rng.uniform() * (hi - lo);
    }
  }

  // Initialize centroids from the first C random samples (uniformly distributed)
  std::vector<float> cent(static_cast<size_t>(C * D));
  std::copy_n(samples.data(), static_cast<size_t>(C * D), cent.data());

  // Use Metal nearest-centroid assignment inside Lloyd iterations when GPU is active!
  auto samples_mx = mx::array(samples.data(), {S, D}, mx::float32);
  std::vector<float> sum_buf(static_cast<size_t>(C * D), 0.0f);
  std::vector<int> cnt_buf(static_cast<size_t>(C), 0);

  for (int it = 0; it < cfg.cvt_iters; ++it) {
    auto cent_mx = mx::array(cent.data(), {C, D}, mx::float32);
    std::vector<int32_t> assign(static_cast<size_t>(S), 0);

    if (kernels::is_gpu_active()) {
      auto a_mx = cvt_assign_metal(samples_mx, cent_mx);
      mx::eval(a_mx);
      std::copy_n(a_mx.data<int32_t>(), S, assign.data());
    } else {
      for (int s = 0; s < S; ++s) {
        const float* qs = samples.data() + static_cast<size_t>(s * D);
        int best_c = 0;
        float best_d2 = 1e30f;
        for (int c = 0; c < C; ++c) {
          const float* cc = cent.data() + static_cast<size_t>(c * D);
          float d2 = 0.0f;
          for (int d = 0; d < D; ++d) {
            float diff = qs[d] - cc[d];
            d2 += diff * diff;
          }
          if (d2 < best_d2) {
            best_d2 = d2;
            best_c = c;
          }
        }
        assign[static_cast<size_t>(s)] = best_c;
      }
    }

    std::fill(sum_buf.begin(), sum_buf.end(), 0.0f);
    std::fill(cnt_buf.begin(), cnt_buf.end(), 0);
    for (int s = 0; s < S; ++s) {
      int c = assign[static_cast<size_t>(s)];
      cnt_buf[static_cast<size_t>(c)] += 1;
      for (int d = 0; d < D; ++d) {
        sum_buf[static_cast<size_t>(c * D + d)] += samples[static_cast<size_t>(s * D + d)];
      }
    }
    for (int c = 0; c < C; ++c) {
      if (cnt_buf[static_cast<size_t>(c)] > 0) {
        float inv = 1.0f / static_cast<float>(cnt_buf[static_cast<size_t>(c)]);
        for (int d = 0; d < D; ++d) {
          cent[static_cast<size_t>(c * D + d)] = sum_buf[static_cast<size_t>(c * D + d)] * inv;
        }
      }
    }
  }

  return mx::array(cent.data(), {C, D}, mx::float32);
}

} // namespace

MapElitesState map_elites_init(const MapElitesConfig& config, uint64_t seed) {
  int C = validate_map_elites_config(config);
  int N = config.num_dims;
  int D = config.descriptor_dim;
  FastRng rng(seed ? seed : 0x9e3779b97f4a7c15ULL);

  mx::array cents = (config.mode == MapElitesMode::CVT)
                        ? generate_cvt_centroids(config, rng)
                        : mx::zeros({0, D}, mx::float32);

  std::vector<float> neg_inf(static_cast<size_t>(C), -std::numeric_limits<float>::infinity());
  float t_init = (config.archive_lr < 1.0f && std::isfinite(config.threshold_min))
                     ? config.threshold_min
                     : -std::numeric_limits<float>::infinity();
  std::vector<float> init_thresh(static_cast<size_t>(C), t_init);
  return MapElitesState{
      mx::zeros({C, N}, mx::float32),
      mx::zeros({C, D}, mx::float32),
      mx::array(neg_inf.data(), {C}, mx::float32),
      mx::zeros({C}, mx::bool_),
      mx::zeros({C}, mx::float32),
      std::move(cents),
      mx::array(init_thresh.data(), {C}, mx::float32),
      mx::zeros({N}, mx::float32),
      mx::zeros({D}, mx::float32),
      -std::numeric_limits<float>::infinity(),
      C,
      0,
      0.0f,
      0.0f,
      0,
      0,
      0,
      {},
      rng.s};
}

mx::array map_elites_assign_cells(
    const mx::array& descriptors,
    const MapElitesState& state,
    const MapElitesConfig& config) {
  (void)validate_map_elites_config(config);
  int B = descriptors.shape(0);
  int D = config.descriptor_dim;
  if (descriptors.ndim() != 2 || B <= 0 || descriptors.shape(1) != D) {
    throw std::invalid_argument("map_elites_assign_cells: descriptors must have shape (B > 0, descriptor_dim)");
  }

  auto desc_c = mx::contiguous(mx::astype(descriptors, mx::float32));
  if (config.mode == MapElitesMode::CVT) {
    auto cent_c = mx::contiguous(state.centroids);
    if (kernels::is_gpu_active()) {
      return cvt_assign_metal(desc_c, cent_c);
    }
    mx::eval({desc_c, cent_c});
    int C = cent_c.shape(0);
    const float* dp = desc_c.data<float>();
    const float* cp = cent_c.data<float>();
    std::vector<int32_t> cells(static_cast<size_t>(B), 0);
    for (int b = 0; b < B; ++b) {
      const float* qb = dp + static_cast<size_t>(b * D);
      int best_c = 0;
      float best_d2 = 1e30f;
      for (int c = 0; c < C; ++c) {
        const float* cc = cp + static_cast<size_t>(c * D);
        float d2 = 0.0f;
        for (int d = 0; d < D; ++d) {
          float diff = qb[d] - cc[d];
          d2 += diff * diff;
        }
        if (d2 < best_d2) {
          best_d2 = d2;
          best_c = c;
        }
      }
      cells[static_cast<size_t>(b)] = best_c;
    }
    return mx::array(cells.data(), {B}, mx::int32);
  }

  // Grid mode: O(1) row-major cell indexing with [bd_min, bd_max] clamping
  mx::eval(desc_c);
  const float* dp = desc_c.data<float>();
  std::vector<int32_t> cells(static_cast<size_t>(B), 0);
  std::vector<int> strides(static_cast<size_t>(D), 1);
  for (int d = D - 2; d >= 0; --d) {
    strides[static_cast<size_t>(d)] =
        strides[static_cast<size_t>(d + 1)] * config.grid_shape[static_cast<size_t>(d + 1)];
  }
  for (int b = 0; b < B; ++b) {
    int flat = 0;
    bool valid = true;
    for (int d = 0; d < D; ++d) {
      float v = dp[static_cast<size_t>(b * D + d)];
      if (!std::isfinite(v)) {
        valid = false;
        break;
      }
      float lo = config.bd_min[static_cast<size_t>(d)];
      float hi = config.bd_max[static_cast<size_t>(d)];
      int n = config.grid_shape[static_cast<size_t>(d)];
      float norm = (v - lo) / (hi - lo);
      int idx = static_cast<int>(std::floor(norm * static_cast<float>(n)));
      idx = std::max(0, std::min(n - 1, idx));
      flat += idx * strides[static_cast<size_t>(d)];
    }
    cells[static_cast<size_t>(b)] = valid ? flat : -1;
  }
  return mx::array(cells.data(), {B}, mx::int32);
}

std::pair<mx::array, MapElitesState> map_elites_ask(
    const MapElitesState& state,
    const MapElitesConfig& config) {
  (void)validate_map_elites_config(config);
  MapElitesState next = state;
  FastRng rng(next.rng_state);
  int B = config.batch_size;
  int N = config.num_dims;
  std::vector<float> out(static_cast<size_t>(B * N));
  next.last_parent_cells.assign(static_cast<size_t>(B), -1);

  auto clamp_bound = [&](float v) {
    if (std::isfinite(config.min_bound) && v < config.min_bound) v = config.min_bound;
    if (std::isfinite(config.max_bound) && v > config.max_bound) v = config.max_bound;
    return v;
  };

  if (state.generation < config.init_batches || state.num_filled == 0) {
    bool finite_box = std::isfinite(config.min_bound) && std::isfinite(config.max_bound);
    for (int i = 0; i < B * N; ++i) {
      float v = finite_box
                    ? (config.min_bound + rng.uniform() * (config.max_bound - config.min_bound))
                    : (config.init_mean + config.init_sigma * rng.normal());
      out[static_cast<size_t>(i)] = clamp_bound(v);
    }
    next.rng_state = rng.s;
    return {mx::array(out.data(), {B, N}, mx::float32), std::move(next)};
  }

  auto ep_c = mx::contiguous(state.elite_params);
  auto occ_c = mx::contiguous(state.occupied);
  auto cur_c = mx::contiguous(state.curiosity);
  mx::eval({ep_c, occ_c, cur_c});
  const float* ep = ep_c.data<float>();
  const bool* occ = occ_c.data<bool>();
  const float* cur = cur_c.data<float>();

  std::vector<int> filled_ids;
  filled_ids.reserve(static_cast<size_t>(state.num_filled));
  for (int c = 0; c < state.num_cells; ++c) {
    if (occ[c]) filled_ids.push_back(c);
  }
  int F_cnt = static_cast<int>(filled_ids.size());

  // Optional curiosity-proportionate parent selection (Cully & Demiris, 2018)
  std::vector<float> cdf;
  if (config.use_curiosity && F_cnt > 1) {
    cdf.resize(static_cast<size_t>(F_cnt));
    float min_c = cur[filled_ids[0]];
    for (int c : filled_ids) min_c = std::min(min_c, cur[c]);
    float shift = (min_c < 0.0f) ? (-min_c + 1.0f) : 1.0f;
    float running = 0.0f;
    for (int i = 0; i < F_cnt; ++i) {
      running += cur[filled_ids[static_cast<size_t>(i)]] + shift;
      cdf[static_cast<size_t>(i)] = running;
    }
    float inv = 1.0f / std::max(1e-8f, running);
    for (float& v : cdf) v *= inv;
    cdf.back() = 1.0f;
  }

  auto sample_elite_cell = [&]() -> int {
    if (!cdf.empty()) {
      float u = rng.uniform();
      auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
      int pos = static_cast<int>(std::min<ptrdiff_t>(it - cdf.begin(), F_cnt - 1));
      return filled_ids[static_cast<size_t>(pos)];
    }
    return filled_ids[static_cast<size_t>(rng.randint(F_cnt))];
  };

  // Iso+LineDD directional variation (Vassiliades & Mouret, 2018)
  for (int b = 0; b < B; ++b) {
    int c1 = sample_elite_cell();
    int c2 = (F_cnt > 1) ? sample_elite_cell() : c1;
    next.last_parent_cells[static_cast<size_t>(b)] = c1;
    const float* p1 = ep + static_cast<size_t>(c1 * N);
    const float* p2 = ep + static_cast<size_t>(c2 * N);
    float line_z = config.line_sigma * rng.normal();
    float* dst = out.data() + static_cast<size_t>(b * N);
    for (int d = 0; d < N; ++d) {
      float v = p1[d] + config.iso_sigma * rng.normal() + line_z * (p2[d] - p1[d]);
      dst[d] = clamp_bound(v);
    }
  }

  next.rng_state = rng.s;
  return {mx::array(out.data(), {B, N}, mx::float32), std::move(next)};
}

MapElitesInsertResult map_elites_insert_detailed(
    MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config) {
  (void)validate_map_elites_config(config);
  int B = solutions.shape(0);
  int N = config.num_dims;
  int D = config.descriptor_dim;
  int C = state.num_cells;
  if (solutions.ndim() != 2 || B <= 0 || solutions.shape(1) != N) {
    throw std::invalid_argument("map_elites_tell: solutions must have shape (B > 0, num_dims)");
  }
  if (descriptors.ndim() != 2 || descriptors.shape(0) != B || descriptors.shape(1) != D) {
    throw std::invalid_argument("map_elites_tell: descriptors must have shape (B, descriptor_dim)");
  }
  if (static_cast<int>(fitness.size()) != B) {
    throw std::invalid_argument("map_elites_tell: fitness size must match batch size");
  }

  auto sol_c = mx::contiguous(mx::astype(solutions, mx::float32));
  auto desc_c = mx::contiguous(mx::astype(descriptors, mx::float32));
  auto fit_c = mx::contiguous(mx::reshape(mx::astype(fitness, mx::float32), {B}));
  auto cells_mx = map_elites_assign_cells(desc_c, state, config);

  auto ep_c = mx::contiguous(state.elite_params);
  auto ed_c = mx::contiguous(state.elite_descriptors);
  auto ef_c = mx::contiguous(state.elite_fitness);
  auto occ_c = mx::contiguous(state.occupied);
  auto cur_c = mx::contiguous(state.curiosity);
  auto thr_c = mx::contiguous(state.thresholds);
  mx::eval({sol_c, desc_c, fit_c, cells_mx, ep_c, ed_c, ef_c, occ_c, cur_c, thr_c});

  const float* sp = sol_c.data<float>();
  const float* dp = desc_c.data<float>();
  const float* fp = fit_c.data<float>();
  const int32_t* cp = cells_mx.data<int32_t>();

  std::vector<float> ep_buf(ep_c.data<float>(), ep_c.data<float>() + static_cast<size_t>(C * N));
  std::vector<float> ed_buf(ed_c.data<float>(), ed_c.data<float>() + static_cast<size_t>(C * D));
  std::vector<float> ef_buf(ef_c.data<float>(), ef_c.data<float>() + static_cast<size_t>(C));
  std::vector<uint8_t> occ_buf(static_cast<size_t>(C), 0);
  const bool* occ_raw = occ_c.data<bool>();
  for (int c = 0; c < C; ++c) occ_buf[static_cast<size_t>(c)] = occ_raw[c] ? 1 : 0;
  std::vector<float> cur_buf(cur_c.data<float>(), cur_c.data<float>() + static_cast<size_t>(C));
  std::vector<float> thr_buf(thr_c.data<float>(), thr_c.data<float>() + static_cast<size_t>(C));
  // Snapshot pre-batch thresholds & occupancy for exact batch MAP-Annealing deltas
  std::vector<float> pre_thr = thr_buf;
  std::vector<float> pre_ef = ef_buf;
  std::vector<uint8_t> pre_occ = occ_buf;

  std::vector<uint8_t> inserted(static_cast<size_t>(B), 0);
  std::vector<int32_t> status(static_cast<size_t>(B), 0);
  std::vector<float> delta(static_cast<size_t>(B), 0.0f);

  bool annealing = (config.archive_lr < 1.0f);
  // Per-cell batch annealing accumulators (Fontaine & Nikolaidis 2023 Eq. 5)
  std::vector<int> anneal_cnt(static_cast<size_t>(C), 0);
  std::vector<double> anneal_sum(static_cast<size_t>(C), 0.0);

  // Process batch in descending fitness order so best individual wins when multiple hit the same cell
  std::vector<int> order(static_cast<size_t>(B));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    float fa = std::isfinite(fp[a]) ? fp[a] : -std::numeric_limits<float>::infinity();
    float fb = std::isfinite(fp[b]) ? fp[b] : -std::numeric_limits<float>::infinity();
    return fa > fb;
  });

  bool has_parents = static_cast<int>(state.last_parent_cells.size()) == B;
  for (int b : order) {
    int c = cp[b];
    float fv = fp[b];
    bool ok = (c >= 0 && c < C && std::isfinite(fv));
    bool won_elite = false;
    if (ok) {
      bool was_occ_before_batch = pre_occ[static_cast<size_t>(c)] != 0;
      bool was_occ_now = occ_buf[static_cast<size_t>(c)] != 0;

      if (annealing) {
        // CMA-MAE soft acceptance: accepted if f > pre_batch threshold t_c
        float tc = pre_thr[static_cast<size_t>(c)];
        float tc_eff = std::isfinite(tc) ? tc : -1e30f;
        if (fv > tc_eff) {
          status[static_cast<size_t>(b)] = was_occ_before_batch ? 1 : 2;
          delta[static_cast<size_t>(b)] = std::isfinite(tc) ? (fv - tc) : fv;
          anneal_cnt[static_cast<size_t>(c)] += 1;
          anneal_sum[static_cast<size_t>(c)] += static_cast<double>(fv);
        }
      }

      // Strict elitism for actual archive elite storage (always monotonic!)
      if (!was_occ_now || fv > ef_buf[static_cast<size_t>(c)]) {
        float prev_f = ef_buf[static_cast<size_t>(c)];
        std::copy_n(sp + static_cast<size_t>(b * N), N, ep_buf.data() + static_cast<size_t>(c * N));
        std::copy_n(dp + static_cast<size_t>(b * D), D, ed_buf.data() + static_cast<size_t>(c * D));
        ef_buf[static_cast<size_t>(c)] = fv;
        occ_buf[static_cast<size_t>(c)] = 1;
        inserted[static_cast<size_t>(b)] = 1;
        won_elite = true;
        if (!annealing) {
          status[static_cast<size_t>(b)] = was_occ_now ? 1 : 2;
          delta[static_cast<size_t>(b)] = was_occ_now ? (fv - prev_f) : fv;
          thr_buf[static_cast<size_t>(c)] = fv;
        }
        if (was_occ_now) {
          state.total_improved += 1;
        } else {
          state.total_added += 1;
          state.num_filled += 1;
        }
        if (fv > state.best_fitness) {
          state.best_fitness = fv;
          state.best_params = mx::array(sp + static_cast<size_t>(b * N), {N}, mx::float32);
          state.best_descriptor = mx::array(dp + static_cast<size_t>(b * D), {D}, mx::float32);
        }
      }
    }
    if (config.use_curiosity && has_parents) {
      int pc = state.last_parent_cells[static_cast<size_t>(b)];
      if (pc >= 0 && pc < C) {
        cur_buf[static_cast<size_t>(pc)] += won_elite ? 1.0f : -0.5f;
      }
    }
  }

  // Exact batch MAP-Annealing threshold update (Fontaine & Nikolaidis 2023 Eq. 5):
  //   t_c <- (1 - alpha)^v * t_c + (1 - (1 - alpha)^v) * mean_f
  if (annealing) {
    double alpha = static_cast<double>(config.archive_lr);
    for (int c = 0; c < C; ++c) {
      int v = anneal_cnt[static_cast<size_t>(c)];
      if (v > 0) {
        double mean_f = anneal_sum[static_cast<size_t>(c)] / static_cast<double>(v);
        if (!std::isfinite(thr_buf[static_cast<size_t>(c)])) {
          thr_buf[static_cast<size_t>(c)] = static_cast<float>(mean_f);
        } else {
          double decay = std::pow(1.0 - alpha, static_cast<double>(v));
          double next_t = decay * static_cast<double>(thr_buf[static_cast<size_t>(c)]) +
                          (1.0 - decay) * mean_f;
          thr_buf[static_cast<size_t>(c)] = static_cast<float>(next_t);
        }
      }
    }
  }

  // Recompute exact coverage & QD-score
  double qd = 0.0;
  int filled = 0;
  for (int c = 0; c < C; ++c) {
    if (occ_buf[static_cast<size_t>(c)]) {
      ++filled;
      qd += static_cast<double>(ef_buf[static_cast<size_t>(c)] - config.qd_score_offset);
    }
  }
  state.num_filled = filled;
  state.coverage = static_cast<float>(filled) / static_cast<float>(C);
  state.qd_score = static_cast<float>(qd);
  state.generation += 1;

  state.elite_params = mx::array(ep_buf.data(), {C, N}, mx::float32);
  state.elite_descriptors = mx::array(ed_buf.data(), {C, D}, mx::float32);
  state.elite_fitness = mx::array(ef_buf.data(), {C}, mx::float32);
  state.occupied = mx::astype(mx::array(occ_buf.data(), {C}, mx::uint8), mx::bool_);
  state.curiosity = mx::array(cur_buf.data(), {C}, mx::float32);
  state.thresholds = mx::array(thr_buf.data(), {C}, mx::float32);

  return MapElitesInsertResult{
      cells_mx,
      mx::array(status.data(), {B}, mx::int32),
      mx::array(delta.data(), {B}, mx::float32),
      mx::astype(mx::array(inserted.data(), {B}, mx::uint8), mx::bool_)};
}

std::pair<mx::array, mx::array> map_elites_tell_inplace(
    MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config) {
  auto res = map_elites_insert_detailed(state, solutions, descriptors, fitness, config);
  return {res.cells, res.inserted};
}

MapElitesState map_elites_tell(
    const MapElitesState& state,
    const mx::array& solutions,
    const mx::array& descriptors,
    const mx::array& fitness,
    const MapElitesConfig& config) {
  MapElitesState next = state;
  (void)map_elites_tell_inplace(next, solutions, descriptors, fitness, config);
  return next;
}

} // namespace mane
