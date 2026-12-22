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

int pick_k_bucket(int k) {
  if (k <= 16) return 16;
  if (k <= 32) return 32;
  return 64;
}

// Single-dispatch fused Metal k-NN novelty & NSLC local-competition kernel:
//   Each thread i in [0, P) scans all M = P + A reference descriptors, skips self (j == i),
//   maintains a register-resident sorted top-k list of (dist2, ref_fit), and outputs:
//     novelty[i]    = mean_{r=0..k_eff-1} sqrt(top_d2[r])
//     local_comp[i] = count(pop_fit[i] > top_fit[r]) / k_eff
std::pair<mx::array, mx::array> metal_novelty_knn(
    const mx::array& pop_desc,
    const mx::array& ref_desc,
    const mx::array& pop_fit,
    const mx::array& ref_fit,
    int k,
    bool has_fitness) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_novelty_knn_t",
      {"pop_desc", "ref_desc", "pop_fit", "ref_fit", "meta"},
      {"novelty_out", "lc_out"},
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
          return;
        }

        float top_d2[MAX_K];
        float top_f[MAX_K];
        for (int r = 0; r < k_eff; ++r) {
          top_d2[r] = 1e30f;
          top_f[r] = 0.0f;
        }

        device const float* qi = pop_desc + i * D;
        for (uint j = 0; j < M; ++j) {
          if (j == i) continue;  // exclude self in combined [pop; archive]
          device const float* rj = ref_desc + j * D;
          float d2 = 0.0f;
          for (uint d = 0; d < D; ++d) {
            float diff = qi[d] - rj[d];
            d2 += diff * diff;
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
        for (int r = 0; r < k_eff; ++r) {
          sum_d += metal::sqrt(metal::max(0.0f, top_d2[r]));
          if (use_fit != 0 && fi > top_f[r]) {
            wins += 1.0f;
          }
        }
        float inv_k = 1.0f / float(k_eff);
        novelty_out[i] = sum_d * inv_k;
        lc_out[i] = (use_fit != 0) ? (wins * inv_k) : 0.0f;
      )");

  int P = pop_desc.shape(0);
  int M = ref_desc.shape(0);
  int D = pop_desc.shape(1);
  int bucket = pick_k_bucket(k);
  auto meta = mx::array({P, M, D, k, has_fitness ? 1 : 0}, mx::int32);
  int tg = kernels::pick_threadgroup_x(P);
  auto outs = kernel(
      {pop_desc, ref_desc, pop_fit, ref_fit, meta},
      {{P}, {P}},
      {mx::float32, mx::float32},
      {P, 1, 1},
      {tg, 1, 1},
      {{"MAX_K", bucket}},
      std::nullopt,
      false,
      mx::default_device());
  return {outs[0], outs[1]};
}

} // namespace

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
  int D = config.descriptor_dim;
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

  if (kernels::is_gpu_active()) {
    return metal_novelty_knn(pop_desc, ref_desc, pop_fit, ref_fit, config.k, has_fit);
  }

  // Exact CPU fallback mirroring Metal k-NN kernel
  mx::eval({pop_desc, ref_desc, pop_fit, ref_fit});
  int M = ref_desc.shape(0);
  int k_eff = std::min(config.k, M - 1);
  std::vector<float> nov_out(static_cast<size_t>(P), 0.0f);
  std::vector<float> lc_out(static_cast<size_t>(P), 0.0f);
  if (k_eff <= 0) {
    return {mx::array(nov_out.data(), {P}, mx::float32), mx::array(lc_out.data(), {P}, mx::float32)};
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
    const float* qi = pd + static_cast<size_t>(i * D);
    for (int j = 0; j < M; ++j) {
      if (j == i) continue;
      const float* rj = rd + static_cast<size_t>(j * D);
      float d2 = 0.0f;
      for (int d = 0; d < D; ++d) {
        float diff = qi[d] - rj[d];
        d2 += diff * diff;
      }
      if (d2 < top_d2[k_eff - 1]) {
        float fj = has_fit ? rf[j] : 0.0f;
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
    float fi = has_fit ? pf[i] : 0.0f;
    for (int r = 0; r < k_eff; ++r) {
      sum_d += std::sqrt(std::max(0.0f, top_d2[r]));
      if (has_fit && fi > top_f[r]) wins += 1.0f;
    }
    float inv_k = 1.0f / static_cast<float>(k_eff);
    nov_out[static_cast<size_t>(i)] = sum_d * inv_k;
    lc_out[static_cast<size_t>(i)] = has_fit ? (wins * inv_k) : 0.0f;
  }

  return {mx::array(nov_out.data(), {P}, mx::float32), mx::array(lc_out.data(), {P}, mx::float32)};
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

  // Select candidates passing threshold (or probabilistic add), prioritizing most novel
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
  // Always seed an empty archive with the most novel individual if none exceeded threshold_init
  if (state.archive_size == 0 && to_add.empty() && !order.empty() && std::isfinite(nov_p[order[0]])) {
    to_add.push_back(order[0]);
  }

  // Append newly discovered novel behaviors to the archive (FIFO cap at max_archive_size)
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

  // Dynamic threshold adaptation (Lehman & Stanley, 2011 §3.1)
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

} // namespace mane
