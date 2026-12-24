#include "mane/poet.hpp"
#include "mane/benchmarks.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace mane {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kHalfPi = 1.57079632679489661923f;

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

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

inline void sample_terrain_cpu(
    float x,
    const float* heights,
    const float* pits,
    int n_seg,
    float x_start,
    float inv_dx,
    float& out_h,
    float& out_pit) {
  float fidx = (x - x_start) * inv_dx;
  int i0 = std::max(0, std::min(n_seg - 2, static_cast<int>(std::floor(fidx))));
  float frac = clampf(fidx - static_cast<float>(i0), 0.0f, 1.0f);
  out_h = heights[i0] + frac * (heights[i0 + 1] - heights[i0]);
  out_pit = (pits[i0] > 0.5f || pits[i0 + 1] > 0.5f) ? 1.0f : 0.0f;
}

inline void eval_mlp_cpu(
    const float* p_row,
    const std::vector<int>& layer_sizes,
    const float* obs,
    float* out_act) {
  float buf_a[128], buf_b[128];
  int d0 = layer_sizes[0];
  for (int i = 0; i < d0; ++i) buf_a[i] = obs[i];
  int off = 0;
  size_t nl = layer_sizes.size() - 1;
  for (size_t l = 0; l < nl; ++l) {
    int di = layer_sizes[l], do_ = layer_sizes[l + 1];
    const float* W = p_row + off;
    off += di * do_;
    const float* b = p_row + off;
    off += do_;
    bool is_last = (l + 1 == nl);
    for (int j = 0; j < do_; ++j) {
      float acc = b[j];
      for (int i = 0; i < di; ++i) acc += buf_a[i] * W[i * do_ + j];
      buf_b[j] = is_last ? acc : std::tanh(acc);
    }
    for (int j = 0; j < do_; ++j) buf_a[j] = buf_b[j];
  }
  for (int o = 0; o < layer_sizes.back(); ++o) out_act[o] = buf_a[o];
}

struct PoetWalkerCPU {
  float x = 0.0f, y = 0.78f, th = 0.0f;
  float vx = 0.0f, vy = 0.0f, om = 0.0f;
  float phi[2] = {0.15f, -0.15f};
  float dphi[2] = {0.0f, 0.0f};
  float psi[2] = {-0.35f, -0.35f};
  float dpsi[2] = {0.0f, 0.0f};
  float contact[2] = {0.0f, 0.0f};
};

inline void poet_walker_obs_cpu(
    const PoetWalkerCPU& s,
    const float* heights,
    const float* pits,
    int n_seg,
    float x_start,
    float inv_dx,
    float obs[24]) {
  float h_here = 0.0f, p_here = 0.0f;
  sample_terrain_cpu(s.x, heights, pits, n_seg, x_start, inv_dx, h_here, p_here);

  obs[0] = (s.y - h_here) - 0.75f;
  obs[1] = std::sin(s.th);
  obs[2] = std::cos(s.th);
  obs[3] = clampf(s.vx * 0.2f, -3.0f, 3.0f);
  obs[4] = clampf(s.vy * 0.2f, -3.0f, 3.0f);
  obs[5] = clampf(s.om * 0.2f, -3.0f, 3.0f);
  obs[6] = s.phi[0];
  obs[7] = clampf(s.dphi[0] * 0.1f, -3.0f, 3.0f);
  obs[8] = s.psi[0];
  obs[9] = clampf(s.dpsi[0] * 0.1f, -3.0f, 3.0f);
  obs[10] = s.contact[0];
  obs[11] = s.phi[1];
  obs[12] = clampf(s.dphi[1] * 0.1f, -3.0f, 3.0f);
  obs[13] = s.psi[1];
  obs[14] = clampf(s.dpsi[1] * 0.1f, -3.0f, 3.0f);
  obs[15] = s.contact[1];

  // 8 forward-looking terrain height/pit LiDAR previews (canonical POET terrain perception!)
  static constexpr float kLookahead[8] = {0.35f, 0.70f, 1.05f, 1.45f, 1.90f, 2.40f, 3.00f, 3.70f};
  for (int k = 0; k < 8; ++k) {
    float hk = 0.0f, pk = 0.0f;
    sample_terrain_cpu(s.x + kLookahead[k], heights, pits, n_seg, x_start, inv_dx, hk, pk);
    obs[16 + k] = (pk > 0.5f) ? -2.0f : clampf(hk - h_here, -2.0f, 2.0f);
  }
}

inline bool poet_walker_step_cpu(
    PoetWalkerCPU& s,
    const float act[4],
    const float* heights,
    const float* pits,
    int n_seg,
    float x_start,
    float inv_dx,
    float& step_reward) {
  const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
  const float M = 4.0f, It = 0.65f, I_hip = 0.20f, I_knee = 0.12f;
  const float G = 9.81f, dt_sub = 0.0025f;
  const float kg = 550.0f, cg = 28.0f, mu = 1.25f, cf = 55.0f, dj = 0.85f;

  float u[4];
  for (int i = 0; i < 4; ++i) u[i] = std::tanh(act[i]);
  float tau_hip[2] = {34.0f * u[0], 34.0f * u[2]};
  float tau_knee[2] = {26.0f * u[1], 26.0f * u[3]};

  float prev_x = s.x;
  s.contact[0] = 0.0f;
  s.contact[1] = 0.0f;

  for (int sub = 0; sub < 8; ++sub) {
    float ct = std::cos(s.th), st = std::sin(s.th);
    float Fx = -0.22f * s.vx;
    float Fy = -M * G - 0.22f * s.vy;
    float Tau_t = -0.6f * s.om - (tau_hip[0] + tau_hip[1]);
    float Tau_phi[2] = {tau_hip[0] - dj * s.dphi[0] - tau_knee[0],
                        tau_hip[1] - dj * s.dphi[1] - tau_knee[1]};
    float Tau_psi[2] = {tau_knee[0] - dj * s.dpsi[0], tau_knee[1] - dj * s.dpsi[1]};

    for (int l = 0; l < 2; ++l) {
      float sign = (l == 0) ? -1.0f : 1.0f;
      float hx = s.x + sign * Lt * ct;
      float hy = s.y + sign * Lt * st;
      float a = s.th - kHalfPi + s.phi[l];
      float kx = hx + L1 * std::cos(a);
      float ky = hy + L1 * std::sin(a);
      float b = a + s.psi[l];
      float fx_p = kx + L2 * std::cos(b);
      float fy_p = ky + L2 * std::sin(b);

      float gh = 0.0f, gp = 0.0f;
      sample_terrain_cpu(fx_p, heights, pits, n_seg, x_start, inv_dx, gh, gp);
      float eff_ground = (gp > 0.5f) ? (gh - 3.5f) : gh;

      if (fy_p < eff_ground) {
        s.contact[l] = 1.0f;
        float pen = eff_ground - fy_p;
        float rx = fx_p - s.x, ry = fy_p - s.y;
        float l1x = fx_p - hx, l1y = fy_p - hy;
        float l2x = fx_p - kx, l2y = fy_p - ky;
        float vfx = s.vx - ry * s.om - l1y * s.dphi[l] - l2y * s.dpsi[l];
        float vfy = s.vy + rx * s.om + l1x * s.dphi[l] + l2x * s.dpsi[l];

        float fn = std::max(0.0f, kg * pen - cg * vfy);
        float ft = clampf(-cf * vfx, -mu * fn, mu * fn);
        Fx += ft;
        Fy += fn;
        Tau_t += (-ry * ft + rx * fn);
        Tau_phi[l] += (-l1y * ft + l1x * fn);
        Tau_psi[l] += (-l2y * ft + l2x * fn);
      }

      if (s.phi[l] > 1.15f) Tau_phi[l] -= 180.0f * (s.phi[l] - 1.15f) + 8.0f * s.dphi[l];
      if (s.phi[l] < -1.15f) Tau_phi[l] -= 180.0f * (s.phi[l] + 1.15f) + 8.0f * s.dphi[l];
      if (s.psi[l] > 0.25f) Tau_psi[l] -= 180.0f * (s.psi[l] - 0.25f) + 6.0f * s.dpsi[l];
      if (s.psi[l] < -1.35f) Tau_psi[l] -= 180.0f * (s.psi[l] + 1.35f) + 6.0f * s.dpsi[l];

      // Torso end bumper against local terrain height (prevents tunneling through stumps/stairs)
      float th_g = 0.0f, tp_g = 0.0f;
      sample_terrain_cpu(hx, heights, pits, n_seg, x_start, inv_dx, th_g, tp_g);
      float torso_floor = (tp_g > 0.5f) ? (th_g - 3.5f) : (th_g + 0.08f);
      if (hy < torso_floor) {
        float pen = torso_floor - hy;
        float vhx = s.vx - (hy - s.y) * s.om;
        float vhy = s.vy + (hx - s.x) * s.om;
        float fn_h = std::max(0.0f, 600.0f * pen - 35.0f * vhy);
        float ft_h = clampf(-80.0f * vhx, -0.8f * fn_h, 0.8f * fn_h);
        Fx += ft_h;
        Fy += fn_h;
        Tau_t += (-(hy - s.y) * ft_h + (hx - s.x) * fn_h);
      }
    }

    s.vx = clampf(s.vx + dt_sub * (Fx / M), -12.0f, 12.0f);
    s.vy = clampf(s.vy + dt_sub * (Fy / M), -12.0f, 12.0f);
    s.om = clampf(s.om + dt_sub * (Tau_t / It), -15.0f, 15.0f);
    s.x += dt_sub * s.vx;
    s.y += dt_sub * s.vy;
    s.th += dt_sub * s.om;

    for (int l = 0; l < 2; ++l) {
      s.dphi[l] = clampf(s.dphi[l] + dt_sub * (Tau_phi[l] / I_hip), -18.0f, 18.0f);
      s.dpsi[l] = clampf(s.dpsi[l] + dt_sub * (Tau_psi[l] / I_knee), -20.0f, 20.0f);
      s.phi[l] += dt_sub * s.dphi[l];
      s.psi[l] += dt_sub * s.dpsi[l];
      if (s.phi[l] > 1.22f) { s.phi[l] = 1.22f; if (s.dphi[l] > 0.0f) s.dphi[l] = 0.0f; }
      if (s.phi[l] < -1.22f) { s.phi[l] = -1.22f; if (s.dphi[l] < 0.0f) s.dphi[l] = 0.0f; }
      if (s.psi[l] > 0.30f) { s.psi[l] = 0.30f; if (s.dpsi[l] > 0.0f) s.dpsi[l] = 0.0f; }
      if (s.psi[l] < -1.42f) { s.psi[l] = -1.42f; if (s.dpsi[l] < 0.0f) s.dpsi[l] = 0.0f; }
    }
  }

  float ch = 0.0f, cp = 0.0f;
  sample_terrain_cpu(s.x, heights, pits, n_seg, x_start, inv_dx, ch, cp);
  float rel_y = s.y - ch;
  float dx = s.x - prev_x;
  float ctrl = 0.0012f * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]);
  bool fell_pit = (cp > 0.5f && rel_y < -0.55f);
  bool fell = fell_pit || (std::abs(s.th) > 1.38f) || (rel_y < 0.20f);
  step_reward = 10.0f * dx + (fell ? -15.0f : 0.03f) - ctrl;
  return fell;
}

} // namespace

// ============================================================================
// Terrain Generators: Direct 5-Factor POET (2019) & Unbounded CPPN (2020)
// ============================================================================

PoetTerrainField poet_build_direct_terrain(
    const PoetTerrainParams& params,
    int num_samples,
    float dx,
    float x_start,
    float course_len) {
  if (num_samples < 16 || dx <= 0.0f) {
    throw std::invalid_argument("poet_build_direct_terrain: require num_samples >= 16 and dx > 0");
  }
  FastRng rng(params.terrain_seed ? static_cast<uint64_t>(params.terrain_seed) : 0x517cc1b727220a95ULL);
  std::vector<float> h(static_cast<size_t>(num_samples), 0.0f);
  std::vector<float> pit(static_cast<size_t>(num_samples), 0.0f);

  float rough = std::max(0.0f, params.roughness);
  float stump_h = std::max(0.0f, params.stump_height);
  float stump_sp = std::max(1.5f, params.stump_spacing);
  float pit_w = std::max(0.0f, params.pit_width);
  float stair_h = std::max(0.0f, params.stair_height);

  // Keep a safe flat starting runway for x <= 2.2m so every walker spawns cleanly!
  float cur_elev = 0.0f;
  float next_feat_x = 3.2f;
  int feat_idx = 0;
  std::vector<float> smooth_noise(static_cast<size_t>(num_samples), 0.0f);
  for (int i = 0; i < num_samples; ++i) {
    smooth_noise[static_cast<size_t>(i)] = (rng.uniform() * 2.0f - 1.0f);
  }

  for (int i = 0; i < num_samples; ++i) {
    float x = x_start + static_cast<float>(i) * dx;
    if (x <= 2.2f) {
      h[static_cast<size_t>(i)] = 0.0f;
      pit[static_cast<size_t>(i)] = 0.0f;
      continue;
    }

    // Smooth band-limited roughness
    float rn = 0.0f;
    if (rough > 1e-4f) {
      float n0 = smooth_noise[static_cast<size_t>(std::max(0, i - 1))];
      float n1 = smooth_noise[static_cast<size_t>(i)];
      float n2 = smooth_noise[static_cast<size_t>(std::min(num_samples - 1, i + 1))];
      rn = 0.14f * rough * (0.25f * n0 + 0.50f * n1 + 0.25f * n2);
    }

    // Procedural stairs, stumps, and pits spaced along the course
    if (x >= next_feat_x) {
      int mode = feat_idx % 3;
      ++feat_idx;
      if (mode == 0 && stair_h > 0.02f) {
        // Ascending/descending gentle stair plateau
        cur_elev = clampf(cur_elev + ((feat_idx % 2 == 0) ? stair_h : -0.6f * stair_h), -1.2f, 2.4f);
        next_feat_x = x + stump_sp * 0.85f;
      } else if (mode == 1 && stump_h > 0.02f) {
        // Rectangular raised stump (2 samples wide)
        for (int k = 0; k < 2 && (i + k) < num_samples; ++k) {
          h[static_cast<size_t>(i + k)] = cur_elev + stump_h;
        }
        next_feat_x = x + stump_sp * (0.8f + 0.4f * rng.uniform());
      } else if (mode == 2 && pit_w > 0.12f) {
        // Bottomless pit gap of width pit_w
        int pw_s = std::max(1, static_cast<int>(std::round(pit_w / dx)));
        for (int k = 0; k < pw_s && (i + k) < num_samples; ++k) {
          pit[static_cast<size_t>(i + k)] = 1.0f;
          h[static_cast<size_t>(i + k)] = cur_elev;
        }
        next_feat_x = x + pit_w + stump_sp * (0.75f + 0.35f * rng.uniform());
      } else {
        next_feat_x = x + 1.5f;
      }
    }

    if (pit[static_cast<size_t>(i)] < 0.5f && h[static_cast<size_t>(i)] == 0.0f) {
      h[static_cast<size_t>(i)] = cur_elev + rn;
    } else if (pit[static_cast<size_t>(i)] < 0.5f) {
      h[static_cast<size_t>(i)] += 0.25f * rn;
    }
  }

  return PoetTerrainField{
      mx::array(h.data(), {num_samples}, mx::float32),
      mx::array(pit.data(), {num_samples}, mx::float32),
      dx,
      x_start,
      course_len};
}

PoetTerrainField poet_build_cppn_terrain(
    const NeatGenome& cppn_genome,
    const NeatConfig& cppn_config,
    float difficulty_scale,
    float pit_threshold,
    int num_samples,
    float dx,
    float x_start,
    float course_len) {
  if (num_samples < 16 || dx <= 0.0f) {
    throw std::invalid_argument("poet_build_cppn_terrain: require num_samples >= 16 and dx > 0");
  }
  auto batch = neat_compile_batch({cppn_genome}, cppn_config);
  int n_in = cppn_config.num_inputs;
  int n_out = cppn_config.num_outputs;

  // Query CPPN along 1D world coordinate x (normalized [-1, 1] + periodic sin/cos harmonics)
  std::vector<float> q(static_cast<size_t>(num_samples * n_in), 0.0f);
  for (int i = 0; i < num_samples; ++i) {
    float x = x_start + static_cast<float>(i) * dx;
    float xn = (x / std::max(1.0f, course_len)) * 2.0f - 1.0f;
    q[static_cast<size_t>(i * n_in + 0)] = xn;
    if (n_in >= 2) q[static_cast<size_t>(i * n_in + 1)] = std::sin(0.6f * x);
    if (n_in >= 3) q[static_cast<size_t>(i * n_in + 2)] = std::cos(0.35f * x);
  }
  auto q_mx = mx::array(q.data(), {num_samples, n_in}, mx::float32);
  auto out_mx = neat_forward(batch, q_mx);  // (1, num_samples, n_out)
  mx::eval(out_mx);
  auto out_c = mx::contiguous(out_mx);
  mx::eval(out_c);
  const float* op = out_c.data<float>();

  std::vector<float> h(static_cast<size_t>(num_samples), 0.0f);
  std::vector<float> pit(static_cast<size_t>(num_samples), 0.0f);
  float base_h = 0.0f;
  int start_idx = std::max(0, std::min(num_samples - 1, static_cast<int>(std::round((2.2f - x_start) / dx))));
  base_h = op[static_cast<size_t>(start_idx * n_out + 0)];

  float d_scale = std::max(0.0f, difficulty_scale);
  int consec_pit = 0;
  for (int i = 0; i < num_samples; ++i) {
    float x = x_start + static_cast<float>(i) * dx;
    if (x <= 2.2f) {
      h[static_cast<size_t>(i)] = 0.0f;
      pit[static_cast<size_t>(i)] = 0.0f;
      continue;
    }
    // Smooth ramp-in over [2.2, 4.0] so start runway blends seamlessly into CPPN landscape
    float ramp = clampf((x - 2.2f) / 1.8f, 0.0f, 1.0f);
    float raw_e = op[static_cast<size_t>(i * n_out + 0)] - base_h;
    h[static_cast<size_t>(i)] = clampf(0.85f * d_scale * ramp * raw_e, -1.8f, 2.4f);

    if (n_out >= 2 && d_scale > 0.15f && x > 4.2f) {
      float p_logit = op[static_cast<size_t>(i * n_out + 1)];
      // Cap consecutive pit width so jumps remain physically crossable (~1.25m max)
      if (p_logit > pit_threshold && consec_pit < 4) {
        pit[static_cast<size_t>(i)] = 1.0f;
        ++consec_pit;
      } else {
        consec_pit = 0;
      }
    }
  }

  return PoetTerrainField{
      mx::array(h.data(), {num_samples}, mx::float32),
      mx::array(pit.data(), {num_samples}, mx::float32),
      dx,
      x_start,
      course_len};
}

// ============================================================================
// Single-Dispatch Coalesced Metal POET Walker Physics Kernel
// ============================================================================

namespace {

mx::array metal_poet_walker_mlp2(
    const mx::array& params,
    int hidden_dim,
    const PoetTerrainField& terrain,
    const mx::array& init_noise,
    int num_episodes,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_poet_walker_mlp2_coal",
      {"params_t", "heights", "pits", "init_noise", "meta", "fparams"},
      {"ep_returns"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), E = uint(meta[1]), H = uint(meta[2]), NSEG = uint(meta[3]);
        int max_steps = meta[4];

        // Cooperatively cache terrain heightfield & pit mask in fast threadgroup SRAM!
        threadgroup float tg_h[256];
        threadgroup float tg_p[256];
        uint lid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint n_load = min(NSEG, 256u);
        for (uint k = lid; k < n_load; k += tgs) {
          tg_h[k] = heights[k];
          tg_p[k] = pits[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid >= P * E) return;
        uint p = tid % P;
        uint e = tid / P;

        float x_start = fparams[0];
        float inv_dx = fparams[1];
        float course_len = fparams[2];

        uint nb = e * 6;
        float wx = 0.0f, wy = 0.78f + init_noise[nb + 0];
        float wth = init_noise[nb + 1];
        float wvx = 0.0f, wvy = 0.0f, wom = 0.0f;
        float phi0 = 0.15f + init_noise[nb + 2], phi1 = -0.15f + init_noise[nb + 3];
        float psi0 = -0.35f + init_noise[nb + 4], psi1 = -0.35f + init_noise[nb + 5];
        float dphi0 = 0.0f, dphi1 = 0.0f, dpsi0 = 0.0f, dpsi1 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, ret = 0.0f;

        // [24, H, 4] layout: W1=24*H, b1=H, W2=4*H, b2=4 -> b2 at 29*H
        const float b2_0 = params_t[(29 * H + 0) * P + p];
        const float b2_1 = params_t[(29 * H + 1) * P + p];
        const float b2_2 = params_t[(29 * H + 2) * P + p];
        const float b2_3 = params_t[(29 * H + 3) * P + p];

        const float look[8] = {0.35f, 0.70f, 1.05f, 1.45f, 1.90f, 2.40f, 3.00f, 3.70f};
        const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
        const float M = 4.0f, It = 0.65f, I_hip = 0.20f, I_knee = 0.12f;
        const float G = 9.81f, dt_sub = 0.0025f, HALF_PI = 1.5707963267948966f;
        const float kg = 550.0f, cg = 28.0f, mu = 1.25f, cf = 55.0f, dj = 0.85f;

        #define SAMPLE_T(sx, oh, op) do { \
          float _fi = ((sx) - x_start) * inv_dx; \
          int _i0 = clamp(int(metal::floor(_fi)), 0, int(n_load) - 2); \
          float _fr = metal::clamp(_fi - float(_i0), 0.0f, 1.0f); \
          (oh) = tg_h[_i0] + _fr * (tg_h[_i0 + 1] - tg_h[_i0]); \
          (op) = (tg_p[_i0] > 0.5f || tg_p[_i0 + 1] > 0.5f) ? 1.0f : 0.0f; \
        } while (0)

        for (int t = 0; t < max_steps; ++t) {
          float h_here, p_here;
          SAMPLE_T(wx, h_here, p_here);

          float o0 = (wy - h_here) - 0.75f;
          float o1 = metal::fast::sin(wth), o2 = metal::fast::cos(wth);
          float o3 = metal::clamp(wvx * 0.2f, -3.0f, 3.0f);
          float o4 = metal::clamp(wvy * 0.2f, -3.0f, 3.0f);
          float o5 = metal::clamp(wom * 0.2f, -3.0f, 3.0f);
          float o6 = phi0, o7 = metal::clamp(dphi0 * 0.1f, -3.0f, 3.0f);
          float o8 = psi0, o9 = metal::clamp(dpsi0 * 0.1f, -3.0f, 3.0f), o10 = c0;
          float o11 = phi1, o12 = metal::clamp(dphi1 * 0.1f, -3.0f, 3.0f);
          float o13 = psi1, o14 = metal::clamp(dpsi1 * 0.1f, -3.0f, 3.0f), o15 = c1;

          float l0, l1, l2, l3, l4, l5, l6, l7;
          for (int k = 0; k < 8; ++k) {
            float hk, pk;
            SAMPLE_T(wx + look[k], hk, pk);
            float lv = (pk > 0.5f) ? -2.0f : metal::clamp(hk - h_here, -2.0f, 2.0f);
            if (k == 0) l0 = lv; else if (k == 1) l1 = lv; else if (k == 2) l2 = lv; else if (k == 3) l3 = lv;
            else if (k == 4) l4 = lv; else if (k == 5) l5 = lv; else if (k == 6) l6 = lv; else l7 = lv;
          }

          float a0 = b2_0, a1 = b2_1, a2 = b2_2, a3 = b2_3;
          for (uint j = 0; j < H; ++j) {
            float pre = params_t[(24 * H + j) * P + p]
                      + o0 * params_t[(0 * H + j) * P + p] + o1 * params_t[(1 * H + j) * P + p]
                      + o2 * params_t[(2 * H + j) * P + p] + o3 * params_t[(3 * H + j) * P + p]
                      + o4 * params_t[(4 * H + j) * P + p] + o5 * params_t[(5 * H + j) * P + p]
                      + o6 * params_t[(6 * H + j) * P + p] + o7 * params_t[(7 * H + j) * P + p]
                      + o8 * params_t[(8 * H + j) * P + p] + o9 * params_t[(9 * H + j) * P + p]
                      + o10 * params_t[(10 * H + j) * P + p] + o11 * params_t[(11 * H + j) * P + p]
                      + o12 * params_t[(12 * H + j) * P + p] + o13 * params_t[(13 * H + j) * P + p]
                      + o14 * params_t[(14 * H + j) * P + p] + o15 * params_t[(15 * H + j) * P + p]
                      + l0 * params_t[(16 * H + j) * P + p] + l1 * params_t[(17 * H + j) * P + p]
                      + l2 * params_t[(18 * H + j) * P + p] + l3 * params_t[(19 * H + j) * P + p]
                      + l4 * params_t[(20 * H + j) * P + p] + l5 * params_t[(21 * H + j) * P + p]
                      + l6 * params_t[(22 * H + j) * P + p] + l7 * params_t[(23 * H + j) * P + p];
            float hv = metal::fast::tanh(pre);
            uint w2b = 25 * H + 4 * j;
            a0 += hv * params_t[(w2b + 0) * P + p];
            a1 += hv * params_t[(w2b + 1) * P + p];
            a2 += hv * params_t[(w2b + 2) * P + p];
            a3 += hv * params_t[(w2b + 3) * P + p];
          }

          float u0 = metal::fast::tanh(a0), u1 = metal::fast::tanh(a1);
          float u2 = metal::fast::tanh(a2), u3 = metal::fast::tanh(a3);
          float tau_hip0 = 34.0f * u0, tau_hip1 = 34.0f * u2;
          float tau_knee0 = 26.0f * u1, tau_knee1 = 26.0f * u3;
          float prev_x = wx;
          c0 = 0.0f; c1 = 0.0f;

          for (int sub = 0; sub < 8; ++sub) {
            float ct = metal::fast::cos(wth), st = metal::fast::sin(wth);
            float Fx = -0.22f * wvx;
            float Fy = -M * G - 0.22f * wvy;
            float Tau_t = -0.6f * wom - (tau_hip0 + tau_hip1);
            float Tphi0 = tau_hip0 - dj * dphi0 - tau_knee0;
            float Tphi1 = tau_hip1 - dj * dphi1 - tau_knee1;
            float Tpsi0 = tau_knee0 - dj * dpsi0;
            float Tpsi1 = tau_knee1 - dj * dpsi1;

            for (int l = 0; l < 2; ++l) {
              float sign = (l == 0) ? -1.0f : 1.0f;
              float ph = (l == 0) ? phi0 : phi1;
              float dph = (l == 0) ? dphi0 : dphi1;
              float ps = (l == 0) ? psi0 : psi1;
              float dps = (l == 0) ? dpsi0 : dpsi1;

              float hx = wx + sign * Lt * ct;
              float hy = wy + sign * Lt * st;
              float aa = wth - HALF_PI + ph;
              float kx = hx + L1 * metal::fast::cos(aa);
              float ky = hy + L1 * metal::fast::sin(aa);
              float bb = aa + ps;
              float fxp = kx + L2 * metal::fast::cos(bb);
              float fyp = ky + L2 * metal::fast::sin(bb);

              float gh, gp;
              SAMPLE_T(fxp, gh, gp);
              float eff_g = (gp > 0.5f) ? (gh - 3.5f) : gh;

              float tp_add = 0.0f, ts_add = 0.0f;
              if (fyp < eff_g) {
                if (l == 0) c0 = 1.0f; else c1 = 1.0f;
                float pen = eff_g - fyp;
                float rx = fxp - wx, ry = fyp - wy;
                float l1x = fxp - hx, l1y = fyp - hy;
                float l2x = fxp - kx, l2y = fyp - ky;
                float vfx = wvx - ry * wom - l1y * dph - l2y * dps;
                float vfy = wvy + rx * wom + l1x * dph + l2x * dps;
                float fn = metal::max(0.0f, kg * pen - cg * vfy);
                float ft = metal::clamp(-cf * vfx, -mu * fn, mu * fn);
                Fx += ft; Fy += fn;
                Tau_t += (-ry * ft + rx * fn);
                tp_add += (-l1y * ft + l1x * fn);
                ts_add += (-l2y * ft + l2x * fn);
              }
              if (ph > 1.15f) tp_add -= 180.0f * (ph - 1.15f) + 8.0f * dph;
              if (ph < -1.15f) tp_add -= 180.0f * (ph + 1.15f) + 8.0f * dph;
              if (ps > 0.25f) ts_add -= 180.0f * (ps - 0.25f) + 6.0f * dps;
              if (ps < -1.35f) ts_add -= 180.0f * (ps + 1.35f) + 6.0f * dps;
              if (l == 0) { Tphi0 += tp_add; Tpsi0 += ts_add; }
              else { Tphi1 += tp_add; Tpsi1 += ts_add; }

              float thg, tpg;
              SAMPLE_T(hx, thg, tpg);
              float t_fl = (tpg > 0.5f) ? (thg - 3.5f) : (thg + 0.08f);
              if (hy < t_fl) {
                float pen = t_fl - hy;
                float vhx = wvx - (hy - wy) * wom;
                float vhy = wvy + (hx - wx) * wom;
                float fnh = metal::max(0.0f, 600.0f * pen - 35.0f * vhy);
                float fth = metal::clamp(-80.0f * vhx, -0.8f * fnh, 0.8f * fnh);
                Fx += fth; Fy += fnh;
                Tau_t += (-(hy - wy) * fth + (hx - wx) * fnh);
              }
            }

            wvx = metal::clamp(wvx + dt_sub * (Fx / M), -12.0f, 12.0f);
            wvy = metal::clamp(wvy + dt_sub * (Fy / M), -12.0f, 12.0f);
            wom = metal::clamp(wom + dt_sub * (Tau_t / It), -15.0f, 15.0f);
            wx += dt_sub * wvx;
            wy += dt_sub * wvy;
            wth += dt_sub * wom;

            dphi0 = metal::clamp(dphi0 + dt_sub * (Tphi0 / I_hip), -18.0f, 18.0f);
            dphi1 = metal::clamp(dphi1 + dt_sub * (Tphi1 / I_hip), -18.0f, 18.0f);
            dpsi0 = metal::clamp(dpsi0 + dt_sub * (Tpsi0 / I_knee), -20.0f, 20.0f);
            dpsi1 = metal::clamp(dpsi1 + dt_sub * (Tpsi1 / I_knee), -20.0f, 20.0f);
            phi0 += dt_sub * dphi0; phi1 += dt_sub * dphi1;
            psi0 += dt_sub * dpsi0; psi1 += dt_sub * dpsi1;
            if (phi0 > 1.22f) { phi0 = 1.22f; if (dphi0 > 0.0f) dphi0 = 0.0f; }
            if (phi0 < -1.22f) { phi0 = -1.22f; if (dphi0 < 0.0f) dphi0 = 0.0f; }
            if (phi1 > 1.22f) { phi1 = 1.22f; if (dphi1 > 0.0f) dphi1 = 0.0f; }
            if (phi1 < -1.22f) { phi1 = -1.22f; if (dphi1 < 0.0f) dphi1 = 0.0f; }
            if (psi0 > 0.30f) { psi0 = 0.30f; if (dpsi0 > 0.0f) dpsi0 = 0.0f; }
            if (psi0 < -1.42f) { psi0 = -1.42f; if (dpsi0 < 0.0f) dpsi0 = 0.0f; }
            if (psi1 > 0.30f) { psi1 = 0.30f; if (dpsi1 > 0.0f) dpsi1 = 0.0f; }
            if (psi1 < -1.42f) { psi1 = -1.42f; if (dpsi1 < 0.0f) dpsi1 = 0.0f; }
          }

          float ch, cp;
          SAMPLE_T(wx, ch, cp);
          float rel_y = wy - ch;
          bool fell_pit = (cp > 0.5f && rel_y < -0.55f);
          bool fell = fell_pit || (metal::abs(wth) > 1.38f) || (rel_y < 0.20f);
          ret += 10.0f * (wx - prev_x) + (fell ? -15.0f : 0.03f) - 0.0012f * (u0*u0 + u1*u1 + u2*u2 + u3*u3);
          if (fell || wx >= course_len) break;
        }
        #undef SAMPLE_T
        ep_returns[p * E + e] = ret;
      )");

  int P = params.shape(0);
  int n_seg = terrain.heights.shape(0);
  int total = kernels::checked_total_threads(P, num_episodes, 1, "poet_walker_rollout_mlp");
  auto params_t = mx::contiguous(mx::transpose(mx::astype(params, mx::float32)));
  auto meta = mx::array({P, num_episodes, hidden_dim, n_seg, max_steps}, mx::int32);
  auto fparams = mx::array({terrain.x_start, 1.0f / terrain.dx, terrain.course_len}, mx::float32);
  int tg = kernels::pick_threadgroup_x(total);
  int grid_x = ((total + tg - 1) / tg) * tg;
  return kernel(
      {params_t, mx::contiguous(terrain.heights), mx::contiguous(terrain.pit_mask),
       init_noise, meta, fparams},
      {{P, num_episodes}},
      {mx::float32},
      {grid_x, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

} // namespace

mx::array poet_walker_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const PoetTerrainField& terrain,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (layer_sizes.size() < 2 || layer_sizes.front() != 24 || layer_sizes.back() != 4) {
    throw std::invalid_argument("poet_walker_rollout_mlp: MLP must have input size 24 and output size 4");
  }
  int expected_p = mlp_num_params(layer_sizes);
  if (params.ndim() != 2 || params.shape(0) <= 0 || params.shape(1) != expected_p) {
    throw std::invalid_argument("poet_walker_rollout_mlp: params shape mismatch");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("poet_walker_rollout_mlp: num_episodes and max_steps must be > 0");
  }

  auto init_noise = mx::random::uniform(-0.04f, 0.04f, {num_episodes, 6}, mx::float32, rng_key);
  if (kernels::is_gpu_active() && layer_sizes.size() == 3 && terrain.heights.shape(0) <= 256) {
    auto ep_ret = metal_poet_walker_mlp2(params, layer_sizes[1], terrain, init_noise, num_episodes, max_steps);
    return mx::mean(ep_ret, 1);
  }

  // Exact CPU fallback
  auto pc = mx::contiguous(mx::astype(params, mx::float32));
  auto hc = mx::contiguous(mx::astype(terrain.heights, mx::float32));
  auto pitc = mx::contiguous(mx::astype(terrain.pit_mask, mx::float32));
  auto nc = mx::contiguous(init_noise);
  mx::eval({pc, hc, pitc, nc});

  int P = pc.shape(0);
  int stride = pc.shape(1);
  int n_seg = hc.shape(0);
  float inv_dx = 1.0f / terrain.dx;
  const float* pp = pc.data<float>();
  const float* hp = hc.data<float>();
  const float* pitp = pitc.data<float>();
  const float* np_ = nc.data<float>();

  std::vector<float> out(static_cast<size_t>(P), 0.0f);
  float obs[24], act[4];
  for (int p = 0; p < P; ++p) {
    const float* row = pp + static_cast<size_t>(p * stride);
    float sum_r = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      PoetWalkerCPU s;
      s.y = 0.78f + np_[e * 6 + 0];
      s.th = np_[e * 6 + 1];
      s.phi[0] = 0.15f + np_[e * 6 + 2];
      s.phi[1] = -0.15f + np_[e * 6 + 3];
      s.psi[0] = -0.35f + np_[e * 6 + 4];
      s.psi[1] = -0.35f + np_[e * 6 + 5];
      float ret = 0.0f;
      for (int t = 0; t < max_steps; ++t) {
        poet_walker_obs_cpu(s, hp, pitp, n_seg, terrain.x_start, inv_dx, obs);
        eval_mlp_cpu(row, layer_sizes, obs, act);
        float sr = 0.0f;
        bool fell = poet_walker_step_cpu(s, act, hp, pitp, n_seg, terrain.x_start, inv_dx, sr);
        ret += sr;
        if (fell || s.x >= terrain.course_len) break;
      }
      sum_r += ret;
    }
    out[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(out.data(), {P}, mx::float32);
}

PoetWalkerTrajectory poet_walker_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const PoetTerrainField& terrain,
    const mx::array& rng_key,
    int max_steps) {
  auto flat = mx::contiguous(mx::reshape(mx::astype(params, mx::float32), {-1}));
  auto hc = mx::contiguous(mx::astype(terrain.heights, mx::float32));
  auto pitc = mx::contiguous(mx::astype(terrain.pit_mask, mx::float32));
  auto nc = mx::contiguous(mx::random::uniform(-0.04f, 0.04f, {6}, mx::float32, rng_key));
  mx::eval({flat, hc, pitc, nc});

  int n_seg = hc.shape(0);
  float inv_dx = 1.0f / terrain.dx;
  const float* row = flat.data<float>();
  const float* hp = hc.data<float>();
  const float* pitp = pitc.data<float>();
  const float* np_ = nc.data<float>();

  PoetWalkerCPU s;
  s.y = 0.78f + np_[0];
  s.th = np_[1];
  s.phi[0] = 0.15f + np_[2];
  s.phi[1] = -0.15f + np_[3];
  s.psi[0] = -0.35f + np_[4];
  s.psi[1] = -0.35f + np_[5];

  std::vector<float> xyth, kps, cts, rews;
  float obs[24], act[4], total = 0.0f;
  bool fell = false;
  int steps = 0;

  const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
  auto push_pose = [&](float r) {
    xyth.push_back(s.x);
    xyth.push_back(s.y);
    xyth.push_back(s.th);
    float ct = std::cos(s.th), st = std::sin(s.th);
    for (int l = 0; l < 2; ++l) {
      float sign = (l == 0) ? -1.0f : 1.0f;
      float hx = s.x + sign * Lt * ct, hy = s.y + sign * Lt * st;
      float a = s.th - kHalfPi + s.phi[l];
      float kx = hx + L1 * std::cos(a), ky = hy + L1 * std::sin(a);
      float b = a + s.psi[l];
      float fx = kx + L2 * std::cos(b), fy = ky + L2 * std::sin(b);
      kps.insert(kps.end(), {hx, hy, kx, ky, fx, fy});
    }
    cts.push_back(s.contact[0]);
    cts.push_back(s.contact[1]);
    rews.push_back(r);
  };

  for (int t = 0; t < max_steps; ++t) {
    poet_walker_obs_cpu(s, hp, pitp, n_seg, terrain.x_start, inv_dx, obs);
    eval_mlp_cpu(row, layer_sizes, obs, act);
    float sr = 0.0f;
    fell = poet_walker_step_cpu(s, act, hp, pitp, n_seg, terrain.x_start, inv_dx, sr);
    total += sr;
    ++steps;
    push_pose(sr);
    if (fell || s.x >= terrain.course_len) break;
  }

  return PoetWalkerTrajectory{
      mx::array(xyth.data(), {steps, 3}, mx::float32),
      mx::array(kps.data(), {steps, 12}, mx::float32),
      mx::array(cts.data(), {steps, 2}, mx::float32),
      mx::array(rews.data(), {steps}, mx::float32),
      total,
      s.x,
      steps,
      fell};
}

// ============================================================================
// Enhanced POET PATA-EC Descriptors & Fast k-NN Environment Novelty
// ============================================================================

mx::array poet_pata_ec_descriptors(
    const mx::array& score_matrix,
    float mc_lower,
    float mc_upper) {
  if (score_matrix.ndim() != 2 || score_matrix.shape(0) <= 0 || score_matrix.shape(1) <= 0) {
    throw std::invalid_argument("poet_pata_ec_descriptors: score_matrix must have shape (E > 0, K > 0)");
  }
  auto sc = mx::contiguous(mx::clip(
      mx::astype(score_matrix, mx::float32),
      mx::array(mc_lower, mx::float32),
      mx::array(mc_upper, mx::float32)));
  mx::eval(sc);

  int E = sc.shape(0), K = sc.shape(1);
  const float* sp = sc.data<float>();
  std::vector<float> out(static_cast<size_t>(E * K), 0.0f);
  std::vector<int> ord(static_cast<size_t>(K));

  // Canonical Wang et al. (2020) PATA-EC: average-tie rank normalization across K agents into [-0.5, +0.5]
  for (int e = 0; e < E; ++e) {
    const float* row = sp + static_cast<size_t>(e * K);
    float* dst = out.data() + static_cast<size_t>(e * K);
    if (K == 1) {
      dst[0] = 0.0f;
      continue;
    }
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] < row[b]; });
    int i = 0;
    while (i < K) {
      int j = i + 1;
      while (j < K && std::abs(row[ord[j]] - row[ord[i]]) <= 1e-6f) ++j;
      float avg_rank = 0.5f * static_cast<float>(i + j - 1);
      float norm_r = avg_rank / static_cast<float>(K - 1) - 0.5f;
      for (int t = i; t < j; ++t) dst[ord[t]] = norm_r;
      i = j;
    }
  }
  return mx::array(out.data(), {E, K}, mx::float32);
}

mx::array poet_knn_novelty(
    const mx::array& candidate_vecs,
    const mx::array& archive_vecs,
    int k) {
  if (candidate_vecs.ndim() != 2 || archive_vecs.ndim() != 2 ||
      candidate_vecs.shape(1) != archive_vecs.shape(1)) {
    throw std::invalid_argument("poet_knn_novelty: candidate_vecs (C, D) and archive_vecs (A, D) shape mismatch");
  }
  int C = candidate_vecs.shape(0), A = archive_vecs.shape(0);
  if (C <= 0 || A <= 0) return mx::zeros({std::max(0, C)}, mx::float32);

  auto q = mx::astype(candidate_vecs, mx::float32);
  auto r = mx::astype(archive_vecs, mx::float32);
  auto q_sq = mx::sum(mx::square(q), 1, true);
  auto r_sq = mx::sum(mx::square(r), 1);
  auto d2 = mx::maximum(
      mx::array(0.0f, mx::float32),
      q_sq + r_sq - mx::array(2.0f, mx::float32) * mx::matmul(q, mx::transpose(r)));
  int k_eff = std::max(1, std::min(k, A));
  auto sorted_d = mx::sqrt(mx::sort(d2, 1));
  auto top_k = mx::slice(sorted_d, {0, 0}, {C, k_eff});
  return mx::mean(top_k, 1);
}

} // namespace mane
