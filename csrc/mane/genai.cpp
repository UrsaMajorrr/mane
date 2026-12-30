#include "mane/genai.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

namespace mane {

namespace {

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline float rand_u(uint64_t& rng) {
  return static_cast<float>((splitmix64(rng) >> 40) & 0xFFFFFF) / 16777216.0f;
}

inline int rand_int(uint64_t& rng, int lo, int hi_exc) {
  if (hi_exc <= lo) return lo;
  return lo + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(hi_exc - lo));
}

inline float rand_n(uint64_t& rng) {
  float u1 = std::max(1e-7f, rand_u(rng));
  float u2 = rand_u(rng);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

inline float clampf(float x, float lo, float hi) {
  return std::max(lo, std::min(hi, x));
}

} // namespace

// ============================================================================
// 1. Parameter-Space (PS) Model Merging Ops (Akiba 2024 / Yadav 2023 / Yu 2024)
// ============================================================================

mx::array merge_task_arithmetic(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights) {
  mx::array b = mx::astype(base, mx::float32);
  mx::array m = mx::astype(models, mx::float32);
  mx::array w = mx::reshape(mx::astype(weights, mx::float32), {-1});
  if (m.ndim() != b.ndim() + 1) {
    throw std::invalid_argument("merge_task_arithmetic: models must have shape (K, *base.shape)");
  }
  const int K = m.shape(0);
  if (w.shape(0) != K) {
    throw std::invalid_argument("merge_task_arithmetic: weights length must match K");
  }
  mx::Shape w_shape(m.ndim(), 1);
  w_shape[0] = K;
  mx::array w_exp = mx::reshape(w, w_shape);
  mx::array deltas = m - mx::expand_dims(b, 0);
  return b + mx::sum(w_exp * deltas, 0);
}

mx::array merge_slerp(
    const mx::array& w_a,
    const mx::array& w_b,
    float t) {
  mx::array a = mx::astype(w_a, mx::float32);
  mx::array b = mx::astype(w_b, mx::float32);
  float tc = clampf(t, 0.0f, 1.0f);

  // Pure lazy on-device SLERP with collinear fallback (zero host syncs!)
  mx::array af = mx::reshape(a, {-1});
  mx::array bf = mx::reshape(b, {-1});
  mx::array na = mx::sqrt(mx::sum(af * af) + mx::array(1e-12f, mx::float32));
  mx::array nb = mx::sqrt(mx::sum(bf * bf) + mx::array(1e-12f, mx::float32));
  mx::array dot = mx::sum((af / na) * (bf / nb));

  mx::array d_safe = mx::clip(dot, mx::array(-0.9995f, mx::float32), mx::array(0.9995f, mx::float32));
  mx::array omega = mx::arccos(d_safe);
  mx::array sin_o = mx::sin(omega);
  mx::array s0 = mx::sin(mx::array(1.0f - tc, mx::float32) * omega) / sin_o;
  mx::array s1 = mx::sin(mx::array(tc, mx::float32) * omega) / sin_o;

  mx::array slerp_out = s0 * a + s1 * b;
  mx::array lerp_out = mx::array(1.0f - tc, mx::float32) * a + mx::array(tc, mx::float32) * b;
  return mx::where(mx::abs(dot) > mx::array(0.9995f, mx::float32), lerp_out, slerp_out);
}

mx::array merge_ties(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights,
    const mx::array& densities,
    float global_scale) {
  mx::array b = mx::astype(base, mx::float32);
  mx::array m = mx::astype(models, mx::float32);
  mx::array w = mx::reshape(mx::astype(weights, mx::float32), {-1});
  mx::array d = mx::contiguous(mx::reshape(mx::astype(densities, mx::float32), {-1}));

  const int K = m.shape(0);
  const int N = static_cast<int>(b.size());
  if (N == 0) return b;

  mx::array b_flat = mx::reshape(b, {1, N});
  mx::array m_flat = mx::reshape(m, {K, N});
  mx::array deltas = m_flat - b_flat;  // (K, N)

  // Only read the tiny K-element densities vector; keep all (K, N) trimming & sign election on GPU!
  mx::eval(d);
  const float* d_ptr = d.data<float>();

  std::vector<mx::array> trimmed_rows;
  trimmed_rows.reserve(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    mx::array row = mx::slice(deltas, {k, 0}, {k + 1, N});  // (1, N)
    float dens = clampf(d_ptr[k], 0.01f, 1.0f);
    if (dens >= 0.999f) {
      trimmed_rows.push_back(std::move(row));
      continue;
    }
    int keep_idx = std::max(0, std::min(N - 1, static_cast<int>(std::floor((1.0f - dens) * static_cast<float>(N)))));
    mx::array abs_r = mx::abs(row);
    mx::array part = mx::partition(abs_r, keep_idx, 1);
    mx::array thresh = mx::slice(part, {0, keep_idx}, {1, keep_idx + 1});
    trimmed_rows.push_back(mx::where(abs_r >= thresh, row, mx::array(0.0f, mx::float32)));
  }

  mx::array trimmed = (K == 1) ? trimmed_rows[0] : mx::concatenate(trimmed_rows, 0);  // (K, N)
  mx::array w_col = mx::reshape(w, {K, 1});
  mx::array agg = mx::sum(w_col * trimmed, 0, /*keepdims=*/true);  // (1, N)
  mx::array elected = mx::where(agg >= mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32), mx::array(-1.0f, mx::float32));
  mx::array agree = mx::astype((trimmed * elected) > mx::array(0.0f, mx::float32), mx::float32);
  mx::array num = mx::sum(w_col * trimmed * agree, 0);
  mx::array cnt = mx::sum(agree, 0);
  mx::array merged_delta = mx::where(
      cnt > mx::array(0.5f, mx::float32),
      (mx::array(global_scale, mx::float32) * num) / mx::maximum(cnt, mx::array(1.0f, mx::float32)),
      mx::array(0.0f, mx::float32));
  return b + mx::reshape(merged_delta, b.shape());
}

mx::array merge_dare_ties(
    const mx::array& base,
    const mx::array& models,
    const mx::array& weights,
    const mx::array& drop_rates,
    const mx::array& rng_key,
    float global_scale) {
  mx::array b = mx::astype(base, mx::float32);
  mx::array m = mx::astype(models, mx::float32);
  mx::array w = mx::reshape(mx::astype(weights, mx::float32), {-1});
  mx::array p_drop = mx::reshape(mx::astype(drop_rates, mx::float32), {-1});

  const int K = m.shape(0);
  const int N = static_cast<int>(b.size());
  mx::array b_flat = mx::reshape(b, {1, N});
  mx::array m_flat = mx::reshape(m, {K, N});
  mx::array deltas = m_flat - b_flat;  // (K, N)

  mx::array p_clip = mx::clip(p_drop, mx::array(0.0f), mx::array(0.95f));
  mx::array keep_prob = 1.0f - p_clip;  // (K,)
  mx::array u = mx::random::uniform({K, N}, mx::float32, rng_key);
  mx::array mask = mx::astype(u < mx::reshape(keep_prob, {K, 1}), mx::float32);
  mx::array rescaled = (deltas * mask) / mx::reshape(mx::maximum(keep_prob, mx::array(0.05f)), {K, 1});

  // TIES sign election + disjoint merge on rescaled DARE task vectors (pure MLX GPU ops!)
  mx::array w_col = mx::reshape(w, {K, 1});
  mx::array agg = mx::sum(w_col * rescaled, 0, /*keepdims=*/true);  // (1, N)
  mx::array elected = mx::where(agg >= 0.0f, mx::array(1.0f), mx::array(-1.0f));
  mx::array agree = mx::astype((rescaled * elected) > 0.0f, mx::float32);
  mx::array num = mx::sum(w_col * rescaled * agree, 0);
  mx::array cnt = mx::sum(agree, 0);
  mx::array merged_delta = mx::where(cnt > 0.5f, (global_scale * num) / mx::maximum(cnt, mx::array(1.0f)), mx::array(0.0f));
  return b + mx::reshape(merged_delta, b.shape());
}

// ============================================================================
// 2. Data-Flow Space (DFS) Model Merging Evolution (Akiba et al., 2024)
// ============================================================================

namespace {

DfsMergeGenome dfs_random_genome(const DfsMergeConfig& cfg, int id, uint64_t& rng) {
  DfsMergeGenome g;
  g.id = id;
  g.steps.resize(cfg.max_steps);
  for (int s = 0; s < cfg.max_steps; ++s) {
    g.steps[s].model_idx = rand_int(rng, 0, cfg.num_models);
    // Bias initial layer order smoothly along depth while allowing arbitrary jumps
    int base_l = (s * cfg.num_layers_per_model) / std::max(1, cfg.max_steps);
    g.steps[s].layer_idx = std::max(0, std::min(cfg.num_layers_per_model - 1, base_l + rand_int(rng, -1, 2)));
    g.steps[s].scale = clampf(1.0f + 0.35f * rand_n(rng), 0.15f, 2.0f);
    g.steps[s].active = (s < cfg.num_layers_per_model) || (rand_u(rng) < 0.65f);
  }
  g.head_logits.resize(cfg.num_models);
  for (int k = 0; k < cfg.num_models; ++k) g.head_logits[k] = 0.5f * rand_n(rng);
  return g;
}

void dfs_mutate(DfsMergeGenome& g, const DfsMergeConfig& cfg, uint64_t& rng) {
  int n_ops = 1 + rand_int(rng, 0, 2);
  for (int op = 0; op < n_ops; ++op) {
    int s = rand_int(rng, 0, static_cast<int>(g.steps.size()));
    float r = rand_u(rng);
    if (r < 0.30f) {
      g.steps[s].model_idx = rand_int(rng, 0, cfg.num_models);
    } else if (r < 0.58f) {
      g.steps[s].layer_idx = rand_int(rng, 0, cfg.num_layers_per_model);
    } else if (r < 0.80f) {
      g.steps[s].scale = clampf(g.steps[s].scale + 0.25f * rand_n(rng), 0.10f, 2.2f);
    } else if (r < 0.92f) {
      g.steps[s].active = !g.steps[s].active;
    } else if (g.steps.size() >= 2) {
      int s2 = rand_int(rng, 0, static_cast<int>(g.steps.size()));
      std::swap(g.steps[s], g.steps[s2]);
    }
  }
  // Ensure at least 2 active steps
  int act_cnt = 0;
  for (const auto& st : g.steps) act_cnt += st.active ? 1 : 0;
  if (act_cnt < 2 && !g.steps.empty()) {
    g.steps[0].active = true;
    if (g.steps.size() > 1) g.steps.back().active = true;
  }
  for (float& hl : g.head_logits) {
    if (rand_u(rng) < 0.45f) hl = clampf(hl + 0.40f * rand_n(rng), -4.0f, 4.0f);
  }
}

} // namespace

DfsMergeState dfs_merge_init(const DfsMergeConfig& config, uint64_t seed) {
  DfsMergeState st;
  st.rng_state = seed ^ 0x9876543210ABCDEFULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.population.reserve(config.popsize);
  for (int i = 0; i < config.popsize; ++i) {
    st.population.push_back(dfs_random_genome(config, st.next_id++, st.rng_state));
  }
  return st;
}

std::vector<DfsMergeGenome> dfs_merge_ask(const DfsMergeState& state) {
  return state.population;
}

DfsMergeState dfs_merge_tell(
    const DfsMergeState& state,
    const std::vector<float>& fitness,
    const DfsMergeConfig& config) {
  if (fitness.size() != state.population.size()) {
    throw std::invalid_argument("dfs_merge_tell: fitness size mismatch");
  }
  DfsMergeState next = state;
  const int P = static_cast<int>(next.population.size());
  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(fitness[i]) ? fitness[i] : -1e9f;
    next.population[i].fitness = f;
    if (!next.has_best || f > next.best_fitness) {
      next.best_fitness = f;
      next.best_genome = next.population[i];
      next.has_best = true;
    }
  }

  std::vector<int> idx(P);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    return next.population[a].fitness > next.population[b].fitness;
  });

  std::vector<DfsMergeGenome> children;
  children.reserve(P);
  for (int e = 0; e < std::min(config.elitism, P); ++e) {
    children.push_back(next.population[idx[e]]);
  }

  auto tournament = [&]() -> const DfsMergeGenome& {
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.tournament_size; ++k) {
      int c = rand_int(next.rng_state, 0, P);
      if (next.population[c].fitness > next.population[best_i].fitness) best_i = c;
    }
    return next.population[best_i];
  };

  while (static_cast<int>(children.size()) < P) {
    const auto& p1 = tournament();
    DfsMergeGenome child = p1;
    child.id = next.next_id++;
    child.fitness = -std::numeric_limits<float>::infinity();
    if (rand_u(next.rng_state) < config.crossover_rate) {
      const auto& p2 = tournament();
      for (size_t s = 0; s < std::min(child.steps.size(), p2.steps.size()); ++s) {
        if (rand_u(next.rng_state) < 0.5f) child.steps[s] = p2.steps[s];
      }
      for (size_t k = 0; k < std::min(child.head_logits.size(), p2.head_logits.size()); ++k) {
        if (rand_u(next.rng_state) < 0.5f) child.head_logits[k] = p2.head_logits[k];
      }
    }
    if (rand_u(next.rng_state) < config.mutate_rate) {
      dfs_mutate(child, config, next.rng_state);
    }
    children.push_back(std::move(child));
  }

  next.population = std::move(children);
  next.generation += 1;
  return next;
}

// ============================================================================
// 3. MarioGAN-Style Platformer Jump-Physics A* Evaluator (LVE)
//    Tile codes: 0=Sky, 1=Ground/Brick, 2=Pipe/Block, 3=Coin, 4=Hazard/Enemy
// ============================================================================

namespace {

inline bool is_solid(int t) { return t == 1 || t == 2; }
inline bool is_passable(int t) { return t == 0 || t == 3; }

PlatformerEvalResult eval_grid_ptr(const int32_t* g, int H, int W) {
  PlatformerEvalResult res;
  auto at = [&](int r, int c) -> int {
    if (r < 0 || r >= H || c < 0 || c >= W) return 1;
    return static_cast<int>(g[r * W + c]);
  };

  int solid_cnt = 0, hazard_cnt = 0, gap_cnt = 0;
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < W; ++c) {
      int t = at(r, c);
      if (is_solid(t)) ++solid_cnt;
      if (t == 4) ++hazard_cnt;
    }
  }
  for (int c = 0; c < W; ++c) {
    bool has_floor = false;
    for (int r = H - 2; r < H; ++r) {
      if (is_solid(at(r, c))) has_floor = true;
    }
    if (!has_floor) ++gap_cnt;
  }
  res.solid_density = static_cast<float>(solid_cnt) / static_cast<float>(std::max(1, H * W));
  res.num_hazards = hazard_cnt;
  res.num_gaps = gap_cnt;

  // Find valid standing positions: cell (r, c) is passable and cell (r + 1, c) is solid!
  auto can_stand = [&](int r, int c) -> bool {
    if (r < 0 || r >= H - 1 || c < 0 || c >= W) return false;
    return is_passable(at(r, c)) && is_solid(at(r + 1, c));
  };

  // Start on the lowest valid standing row in column 0 (or col 1 if col 0 blocked)
  int start_r = -1, start_c = 0;
  for (int c = 0; c < std::min(2, W) && start_r < 0; ++c) {
    for (int r = H - 2; r >= 0; --r) {
      if (can_stand(r, c)) {
        start_r = r;
        start_c = c;
        break;
      }
    }
  }
  if (start_r < 0) return res;

  // BFS over standing positions with realistic Mario jump arcs:
  //   - Walk right: dx=1, dy=0 (or drop down onto lower platform)
  //   - Jump right: dx in [1..4], dy in [-3..+3] (negative dy = jump UP in row index!)
  const int N = H * W;
  std::vector<int> dist(N, -1);
  std::vector<int> parent(N, -1);
  std::vector<int> jumps_used(N, 0);
  std::queue<int> q;

  int s_id = start_r * W + start_c;
  dist[s_id] = 0;
  q.push(s_id);

  int best_col = start_c;
  int best_node = s_id;
  int goal_node = -1;

  // Helper: check if jump arc from (r0, c0) to (r1, c1) has clear air above intermediate columns
  auto arc_clear = [&](int r0, int c0, int r1, int c1) -> bool {
    int dx = c1 - c0;
    int dy = r1 - r0;  // < 0 means jumping UP
    if (dx <= 0 || dx > 4) return false;
    if (dy < -3 || dy > 4) return false;
    // Peak row of the jump arc
    int peak_r = std::max(0, std::min(r0, r1) - ((dx >= 2 || dy < 0) ? 1 : 0));
    // Verify upward launch clearance at c0
    for (int r = r0; r >= peak_r; --r) {
      if (!is_passable(at(r, c0))) return false;
    }
    // Verify horizontal clearance across intermediate columns at peak_r..min(r0,r1)
    for (int c = c0 + 1; c < c1; ++c) {
      bool col_ok = false;
      int lo_r = peak_r;
      int hi_r = std::min(H - 2, std::max(r0, r1));
      for (int r = lo_r; r <= hi_r; ++r) {
        if (is_passable(at(r, c))) { col_ok = true; break; }
      }
      if (!col_ok) return false;
    }
    // Verify landing clearance from peak_r down to r1 at c1
    for (int r = peak_r; r <= r1; ++r) {
      if (!is_passable(at(r, c1))) return false;
    }
    return true;
  };

  while (!q.empty()) {
    int cur = q.front();
    q.pop();
    int r0 = cur / W, c0 = cur % W;
    if (c0 > best_col) {
      best_col = c0;
      best_node = cur;
    }
    if (c0 >= W - 1 && goal_node < 0) {
      goal_node = cur;
      break;
    }

    for (int dx = 1; dx <= 4; ++dx) {
      int c1 = c0 + dx;
      if (c1 >= W) break;
      for (int dy = -3; dy <= 4; ++dy) {
        int r1 = r0 + dy;
        if (!can_stand(r1, c1)) continue;
        int nid = r1 * W + c1;
        if (dist[nid] >= 0) continue;
        // Walk (dx==1, dy==0) is clear immediately; otherwise check jump arc!
        bool is_jump = !(dx == 1 && dy == 0);
        if (is_jump && !arc_clear(r0, c0, r1, c1)) continue;
        // Jumping over a hazard at (r0, c0+1) counts as jump
        if (!is_jump && at(r1, c1) == 4) continue;
        dist[nid] = dist[cur] + 1;
        parent[nid] = cur;
        jumps_used[nid] = jumps_used[cur] + (is_jump ? 1 : 0);
        q.push(nid);
      }
    }
  }

  int end_node = (goal_node >= 0) ? goal_node : best_node;
  res.playable = (goal_node >= 0);
  res.progress = static_cast<float>(end_node % W) / static_cast<float>(std::max(1, W - 1));
  res.num_jumps = jumps_used[end_node];

  // Reconstruct winning trajectory with smooth intermediate jump-arc cells + count coins
  std::vector<std::pair<int, int>> nodes;
  int cur = end_node;
  while (cur >= 0) {
    nodes.emplace_back(cur % W, cur / W);
    cur = parent[cur];
  }
  std::reverse(nodes.begin(), nodes.end());

  std::vector<std::pair<int, int>> full_path;
  full_path.reserve(static_cast<size_t>(W) * 2);
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (i > 0) {
      int c0 = nodes[i - 1].first, r0 = nodes[i - 1].second;
      int c1 = nodes[i].first, r1 = nodes[i].second;
      int dx = c1 - c0;
      if (dx > 1) {
        int peak_r = std::max(0, std::min(r0, r1) - 1);
        for (int dc = 1; dc < dx; ++dc) {
          float frac = static_cast<float>(dc) / static_cast<float>(dx);
          float lin_r = (1.0f - frac) * static_cast<float>(r0) + frac * static_cast<float>(r1);
          float arc_lift = 4.0f * frac * (1.0f - frac) * (std::min(static_cast<float>(r0), static_cast<float>(r1)) - static_cast<float>(peak_r));
          int rr = std::max(0, std::min(H - 2, static_cast<int>(std::round(lin_r - arc_lift))));
          full_path.emplace_back(c0 + dc, rr);
        }
      }
    }
    full_path.push_back(nodes[i]);
  }
  res.path_length = static_cast<int>(full_path.size());

  int coins = 0;
  std::vector<bool> coin_seen(N, false);
  for (size_t i = 0; i < full_path.size(); ++i) {
    int c = full_path[i].first, r = full_path[i].second;
    for (int dr = -1; dr <= 0; ++dr) {
      int rr = r + dr;
      if (rr >= 0 && rr < H && at(rr, c) == 3 && !coin_seen[rr * W + c]) {
        coin_seen[rr * W + c] = true;
        ++coins;
      }
    }
  }
  res.coins_collected = coins;
  res.path_xy = std::move(full_path);

  // Normalized difficulty descriptor in [0, 1]: combines jumps + gaps + hazards
  float raw_diff = (static_cast<float>(res.num_jumps) * 0.11f) +
                   (static_cast<float>(res.num_gaps) * 0.09f) +
                   (static_cast<float>(res.num_hazards) * 0.08f);
  res.difficulty = clampf(raw_diff, 0.0f, 1.0f);
  return res;
}

} // namespace

PlatformerEvalResult evaluate_platformer_level(const mx::array& tile_grid) {
  mx::array g = mx::astype(tile_grid, mx::int32);
  mx::eval(g);
  if (g.ndim() != 2) {
    throw std::invalid_argument("evaluate_platformer_level: expected 2D (H, W) int32 grid");
  }
  return eval_grid_ptr(g.data<int32_t>(), g.shape(0), g.shape(1));
}

std::vector<PlatformerEvalResult> evaluate_platformer_batch(const mx::array& tile_grids) {
  mx::array g = mx::astype(tile_grids, mx::int32);
  mx::eval(g);
  if (g.ndim() != 3) {
    throw std::invalid_argument("evaluate_platformer_batch: expected 3D (P, H, W) int32 grids");
  }
  const int P = g.shape(0), H = g.shape(1), W = g.shape(2);
  const int32_t* ptr = g.data<int32_t>();
  std::vector<PlatformerEvalResult> out;
  out.reserve(P);
  for (int p = 0; p < P; ++p) {
    out.push_back(eval_grid_ptr(ptr + static_cast<size_t>(p) * H * W, H, W));
  }
  return out;
}

} // namespace mane
