#include "mane/sodarace.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mane {

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

struct FastRng {
  uint64_t state;
  explicit FastRng(uint64_t seed)
      : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
  }
  float uniform() {
    return static_cast<float>((next_u64() >> 40) & 0xFFFFFFULL) / 16777216.0f;
  }
};

inline int pick_mass_bucket(int max_m) {
  if (max_m <= 16) return 16;
  if (max_m <= 32) return 32;
  if (max_m <= kSodaraceMaxMasses) return kSodaraceMaxMasses;
  throw std::invalid_argument(
      "Sodarace supports at most " + std::to_string(kSodaraceMaxMasses) + " masses per creature");
}

inline void validate_config(const SodaraceConfig& cfg) {
  if (cfg.dt <= 0.0f) {
    throw std::invalid_argument("SodaraceConfig.dt must be > 0");
  }
  if (cfg.substeps <= 0) {
    throw std::invalid_argument("SodaraceConfig.substeps must be > 0");
  }
  if (cfg.max_steps <= 0) {
    throw std::invalid_argument("SodaraceConfig.max_steps must be > 0");
  }
  if (cfg.spring_k < 0.0f || cfg.spring_damping < 0.0f) {
    throw std::invalid_argument("SodaraceConfig spring_k and spring_damping must be >= 0");
  }
  if (cfg.surface_friction < 0.0f) {
    throw std::invalid_argument("SodaraceConfig.surface_friction must be >= 0");
  }
  if (cfg.surface_restitution < 0.0f || cfg.surface_restitution > 1.0f) {
    throw std::invalid_argument("SodaraceConfig.surface_restitution must be in [0, 1]");
  }
}

inline void validate_terrain(const SodaraceTerrain& terrain) {
  if (terrain.heights.ndim() != 1 || terrain.heights.shape(0) < 2) {
    throw std::invalid_argument("SodaraceTerrain.heights must be 1D with length >= 2");
  }
  if (terrain.pit_mask.ndim() != 1 || terrain.pit_mask.shape(0) != terrain.heights.shape(0)) {
    throw std::invalid_argument("SodaraceTerrain.pit_mask must have the same shape as heights");
  }
  if (terrain.dx <= 0.0f) {
    throw std::invalid_argument("SodaraceTerrain.dx must be > 0");
  }
}

inline void sample_terrain_cpu(
    float x,
    const float* heights,
    const float* pits,
    int n_samples,
    float x_start,
    float inv_dx,
    float& out_h,
    float& out_slope,
    float& out_pit) {
  float f = (x - x_start) * inv_dx;
  int idx = static_cast<int>(std::floor(f));
  if (idx < 0) {
    idx = 0;
    f = 0.0f;
  } else if (idx >= n_samples - 1) {
    idx = n_samples - 2;
    f = static_cast<float>(idx + 1);
  }
  float frac = clampf(f - static_cast<float>(idx), 0.0f, 1.0f);
  float h0 = heights[idx];
  float h1 = heights[idx + 1];
  out_h = h0 + frac * (h1 - h0);
  out_slope = (h1 - h0) * inv_dx;
  out_pit = (pits[idx] > 0.5f && pits[idx + 1] > 0.5f) ? 1.0f : 0.0f;
}

inline float compute_fitness_cpu(
    SodaraceFitnessMode mode,
    float start_com_x,
    float final_com_x,
    float max_com_x,
    float max_height,
    float max_airborne,
    int finish_step,
    int max_steps,
    float finish_x) {
  float disp = final_com_x - start_com_x;
  switch (mode) {
    case SodaraceFitnessMode::Distance:
      return disp;
    case SodaraceFitnessMode::Sprint: {
      float score = disp;
      if (finish_step >= 0 && finish_x > start_com_x) {
        score += 10.0f * (1.0f - static_cast<float>(finish_step) / static_cast<float>(max_steps));
      }
      return score;
    }
    case SodaraceFitnessMode::Height:
      return max_height;
    case SodaraceFitnessMode::MaxDistance:
      return max_com_x - start_com_x;
    case SodaraceFitnessMode::AirborneJump:
      return max_airborne;
    default:
      return disp;
  }
}

// ============================================================================
// Single-Dispatch Metal GPU Rollout Kernel
// ============================================================================

SodaraceRolloutResult metal_sodarace_rollout_batch(
    const SodaraceBatch& batch,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_sodarace_rollout_v2_t",
      {"mass_count", "spring_count", "mass_init_xy", "mass_props",
       "spring_nodes", "spring_params", "spring_stiffness",
       "heights", "pits", "meta", "fparams"},
      {"fitness_out", "descriptors_out", "metrics_out", "kinematics_out"},
      R"(
        uint p = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        if (p >= P) return;

        int max_m = meta[1];
        int max_s = meta[2];
        int n_terr = meta[3];
        int max_steps = meta[4];
        int substeps = meta[5];
        int fit_mode = meta[6];
        int auto_place = meta[7];
        int use_walls = meta[8];
        int use_ceil = meta[9];

        float gravity = fparams[0];
        float air_damping = fparams[1];
        float spring_k = fparams[2];
        float spring_damping = fparams[3];
        float wave_speed = fparams[4];
        float wave_amp = fparams[5];
        float wave_phase = fparams[6];
        float surf_fric = fparams[7];
        float surf_rest = fparams[8];
        float dt_sub = fparams[9];
        float max_force = fparams[10];
        float start_clear = fparams[11];
        float x_start = fparams[12];
        float inv_dx = fparams[13];
        float finish_x = fparams[14];
        float wall_xmin = fparams[15];
        float wall_xmax = fparams[16];
        float ceil_y = fparams[17];
        float dt_outer = fparams[18];

        int n_m = mass_count[p];
        int n_s = spring_count[p];
        if (n_m <= 0) {
          fitness_out[p] = 0.0f;
          for (int k = 0; k < 4; ++k) {
            descriptors_out[p * 4 + k] = 0.0f;
            metrics_out[p * 4 + k] = 0.0f;
            kinematics_out[p * 4 + k] = 0.0f;
          }
          metrics_out[p * 4 + 3] = -1.0f;
          return;
        }
        if (n_m > MAX_M) n_m = MAX_M;

        float px[MAX_M];
        float py[MAX_M];
        float prev_rx[MAX_M];
        float prev_ry[MAX_M];
        float vx[MAX_M];
        float vy[MAX_M];
        float fx[MAX_M];
        float fy[MAX_M];
        float inv_m[MAX_M];
        float m_w[MAX_M];
        uint8_t fixed[MAX_M];

        int m_base = int(p) * max_m;
        int s_base = int(p) * max_s;
        bool any_fixed = false;
        float total_mass = 0.0f;

        for (int i = 0; i < n_m; ++i) {
          px[i] = mass_init_xy[(m_base + i) * 2 + 0];
          py[i] = mass_init_xy[(m_base + i) * 2 + 1];
          vx[i] = 0.0f;
          vy[i] = 0.0f;
          float mw = metal::max(0.05f, mass_props[(m_base + i) * 2 + 0]);
          uint8_t is_fix = (mass_props[(m_base + i) * 2 + 1] > 0.5f) ? 1 : 0;
          m_w[i] = mw;
          inv_m[i] = is_fix ? 0.0f : (1.0f / mw);
          fixed[i] = is_fix;
          if (is_fix) any_fixed = true;
          total_mass += mw;
        }
        float inv_total_mass = 1.0f / metal::max(1e-6f, total_mass);

        // Optional clean placement onto terrain if creature has no pinned masses
        if (auto_place != 0 && !any_fixed) {
          float min_gap = 1e9f;
          for (int i = 0; i < n_m; ++i) {
            float tf = (px[i] - x_start) * inv_dx;
            int idx = int(metal::floor(tf));
            if (idx < 0) { idx = 0; tf = 0.0f; }
            else if (idx >= n_terr - 1) { idx = n_terr - 2; tf = float(idx + 1); }
            float frac = metal::clamp(tf - float(idx), 0.0f, 1.0f);
            float th = heights[idx] + frac * (heights[idx + 1] - heights[idx]);
            float gap = py[i] - th;
            if (gap < min_gap) min_gap = gap;
          }
          float shift = start_clear - min_gap;
          for (int i = 0; i < n_m; ++i) {
            py[i] += shift;
          }
        }

        float start_com_x = 0.0f;
        float start_com_y = 0.0f;
        for (int i = 0; i < n_m; ++i) {
          start_com_x += m_w[i] * px[i];
          start_com_y += m_w[i] * py[i];
        }
        start_com_x *= inv_total_mass;
        start_com_y *= inv_total_mass;
        for (int i = 0; i < n_m; ++i) {
          prev_rx[i] = px[i] - start_com_x;
          prev_ry[i] = py[i] - start_com_y;
        }

        float max_com_x = start_com_x;
        float max_height = 0.0f;
        float max_airborne = 0.0f;
        float accum_angle = 0.0f;
        float prev_com_vy = 0.0f;
        float peak_accel_g = 0.0f;
        float muscle_effort = 0.0f;
        float sum_rel_h = 0.0f;
        float sum_rel_h2 = 0.0f;
        float sum_contact_frac = 0.0f;
        int finish_step = -1;

        float theta = wave_phase;
        float air_decay = metal::max(0.0f, 1.0f - air_damping * dt_sub);
        float rest_drag = metal::max(0.0f, 1.0f - surf_fric * 6.0f * dt_sub);
        float touch_drag = metal::max(0.0f, 1.0f - surf_fric * 4.0f * dt_sub);
        float inv_dt_outer = 1.0f / metal::max(1e-6f, dt_outer);
        float g_norm = metal::max(1.0f, metal::abs(gravity));

        for (int step = 0; step < max_steps; ++step) {
          int step_contacts = 0;
          for (int sub = 0; sub < substeps; ++sub) {
            theta += wave_speed * dt_sub;

            for (int i = 0; i < n_m; ++i) {
              fx[i] = 0.0f;
              fy[i] = 0.0f;
            }

            // Accumulate Hooke's Law + damper forces for all springs & muscles
            for (int s = 0; s < n_s; ++s) {
              int a = spring_nodes[(s_base + s) * 2 + 0];
              int b = spring_nodes[(s_base + s) * 2 + 1];
              if (a < 0 || a >= n_m || b < 0 || b >= n_m || a == b) continue;

              float l0 = metal::max(0.05f, spring_params[(s_base + s) * 4 + 0]);
              float is_m = spring_params[(s_base + s) * 4 + 1];
              float amp = metal::clamp(spring_params[(s_base + s) * 4 + 2], -0.75f, 0.75f);
              float ph = spring_params[(s_base + s) * 4 + 3];
              float k_s = spring_k * metal::clamp(spring_stiffness[s_base + s], 0.05f, 10.0f);

              float l_tgt = l0;
              if (is_m > 0.5f) {
                l_tgt = metal::max(0.15f * l0, l0 * (1.0f + wave_amp * amp * metal::sin(theta + ph)));
                if (sub == 0) {
                  muscle_effort += metal::abs(wave_amp * amp * metal::cos(theta + ph)) * dt_outer;
                }
              }

              float dx = px[b] - px[a];
              float dy = py[b] - py[a];
              float dist = metal::sqrt(dx * dx + dy * dy + 1e-8f);
              float inv_d = 1.0f / dist;
              float ux = dx * inv_d;
              float uy = dy * inv_d;
              float stretch = dist - l_tgt;
              float v_rel = (vx[b] - vx[a]) * ux + (vy[b] - vy[a]) * uy;
              float f_mag = metal::clamp(k_s * stretch + spring_damping * v_rel, -max_force, max_force);

              float fxs = f_mag * ux;
              float fys = f_mag * uy;
              fx[a] += fxs;
              fy[a] += fys;
              fx[b] -= fxs;
              fy[b] -= fys;
            }

            // Symplectic Euler integrate + exact terrain & wall contacts
            int sub_contacts = 0;
            for (int i = 0; i < n_m; ++i) {
              if (fixed[i] != 0) {
                vx[i] = 0.0f;
                vy[i] = 0.0f;
                continue;
              }
              float nvx = (vx[i] + fx[i] * inv_m[i] * dt_sub) * air_decay;
              float nvy = (vy[i] + (fy[i] * inv_m[i] - gravity) * dt_sub) * air_decay;
              nvx = metal::clamp(nvx, -30.0f, 30.0f);
              nvy = metal::clamp(nvy, -30.0f, 30.0f);
              float npx = px[i] + nvx * dt_sub;
              float npy = py[i] + nvy * dt_sub;

              // Sample piecewise-linear terrain
              float tf = (npx - x_start) * inv_dx;
              int idx = int(metal::floor(tf));
              if (idx < 0) { idx = 0; tf = 0.0f; }
              else if (idx >= n_terr - 1) { idx = n_terr - 2; tf = float(idx + 1); }
              float frac = metal::clamp(tf - float(idx), 0.0f, 1.0f);
              float h0 = heights[idx];
              float h1 = heights[idx + 1];
              float th = h0 + frac * (h1 - h0);
              float slope = (h1 - h0) * inv_dx;
              float is_pit = (pits[idx] > 0.5f && pits[idx + 1] > 0.5f) ? 1.0f : 0.0f;

              if (is_pit < 0.5f && npy < th) {
                if ((th - npy) > 0.24f) {
                  // Hit vertical chasm/pit wall from below the lip: bounce horizontally, do not teleport up!
                  npx = px[i];
                  nvx = -surf_rest * nvx;
                } else {
                  sub_contacts += 1;
                  float inv_n = 1.0f / metal::sqrt(1.0f + slope * slope);
                  float nx = -slope * inv_n;
                  float ny = inv_n;
                  float tx = ny;
                  float ty = -nx;

                  float pen = (th - npy) * ny;
                  npx += nx * pen;
                  npy += ny * pen;

                  float vn = nvx * nx + nvy * ny;
                  float vt = nvx * tx + nvy * ty;
                  if (vn < 0.0f) {
                    float e = (-vn > 0.35f) ? surf_rest : 0.0f;
                    float vn_new = -e * vn;
                    float jn = -(1.0f + e) * vn;
                    float max_jt = surf_fric * jn;
                    float vt_new = 0.0f;
                    if (metal::abs(vt) > max_jt) {
                      vt_new = vt - ((vt > 0.0f) ? max_jt : -max_jt);
                    }
                    if (vn_new == 0.0f) {
                      vt_new *= rest_drag;
                    }
                    nvx = vn_new * nx + vt_new * tx;
                    nvy = vn_new * ny + vt_new * ty;
                  } else {
                    vt *= touch_drag;
                    nvx = vn * nx + vt * tx;
                    nvy = vn * ny + vt * ty;
                  }
                }
              }

              if (use_walls != 0) {
                if (npx < wall_xmin) {
                  npx = wall_xmin;
                  if (nvx < 0.0f) nvx = -surf_rest * nvx;
                } else if (npx > wall_xmax) {
                  npx = wall_xmax;
                  if (nvx > 0.0f) nvx = -surf_rest * nvx;
                }
              }
              if (use_ceil != 0 && npy > ceil_y) {
                npy = ceil_y;
                if (nvy > 0.0f) nvy = -surf_rest * nvy;
              }
              if (npy < -12.0f) {
                npy = -12.0f;
                nvx *= 0.5f;
                nvy = 0.0f;
              }

              px[i] = npx;
              py[i] = npy;
              vx[i] = nvx;
              vy[i] = nvy;
            }
            if (sub == substeps - 1) {
              step_contacts = sub_contacts;
            }
          }

          // Compute CoM, body-frame rotation, airborne clearance, and QD stats
          float com_x = 0.0f;
          float com_y = 0.0f;
          float com_vy = 0.0f;
          float min_clear = 1e9f;
          for (int i = 0; i < n_m; ++i) {
            com_x += m_w[i] * px[i];
            com_y += m_w[i] * py[i];
            com_vy += m_w[i] * vy[i];
            float tf = (px[i] - x_start) * inv_dx;
            int idx = int(metal::floor(tf));
            if (idx < 0) { idx = 0; tf = 0.0f; }
            else if (idx >= n_terr - 1) { idx = n_terr - 2; tf = float(idx + 1); }
            float frac = metal::clamp(tf - float(idx), 0.0f, 1.0f);
            float th = heights[idx] + frac * (heights[idx + 1] - heights[idx]);
            float is_pit = (pits[idx] > 0.5f && pits[idx + 1] > 0.5f) ? 1.0f : 0.0f;
            float h_ref = (is_pit > 0.5f) ? 0.0f : th;
            float clr = py[i] - h_ref;
            if (clr < min_clear) min_clear = clr;
          }
          com_x *= inv_total_mass;
          com_y *= inv_total_mass;
          com_vy *= inv_total_mass;

          // Incremental Procrustes body-frame rotation around CoM
          float cross_s = 0.0f;
          float dot_s = 0.0f;
          for (int i = 0; i < n_m; ++i) {
            float rx = px[i] - com_x;
            float ry = py[i] - com_y;
            cross_s += m_w[i] * (prev_rx[i] * ry - prev_ry[i] * rx);
            dot_s += m_w[i] * (prev_rx[i] * rx + prev_ry[i] * ry);
            prev_rx[i] = rx;
            prev_ry[i] = ry;
          }
          if (cross_s * cross_s + dot_s * dot_s > 1e-8f) {
            accum_angle += metal::atan2(cross_s, dot_s);
          }

          if (step > 1) {
            float ag = metal::abs(com_vy - prev_com_vy) * inv_dt_outer / g_norm;
            if (ag > peak_accel_g) peak_accel_g = ag;
          }
          prev_com_vy = com_vy;

          if (min_clear > max_airborne) max_airborne = min_clear;

          float ctf = (com_x - x_start) * inv_dx;
          int cidx = int(metal::floor(ctf));
          if (cidx < 0) { cidx = 0; ctf = 0.0f; }
          else if (cidx >= n_terr - 1) { cidx = n_terr - 2; ctf = float(cidx + 1); }
          float cfrac = metal::clamp(ctf - float(cidx), 0.0f, 1.0f);
          float h_com = heights[cidx] + cfrac * (heights[cidx + 1] - heights[cidx]);
          float rel_h = metal::max(0.0f, com_y - h_com);

          sum_rel_h += rel_h;
          sum_rel_h2 += rel_h * rel_h;
          sum_contact_frac += float(step_contacts) / float(n_m);
          if (com_x > max_com_x) max_com_x = com_x;
          if (rel_h > max_height) max_height = rel_h;
          if (finish_step < 0 && com_x >= finish_x) {
            finish_step = step + 1;
          }
        }

        float final_com_x = 0.0f;
        for (int i = 0; i < n_m; ++i) {
          final_com_x += m_w[i] * px[i];
        }
        final_com_x *= inv_total_mass;

        float disp = final_com_x - start_com_x;
        float fit = disp;
        if (fit_mode == 1) {
          if (finish_step >= 0 && finish_x > start_com_x) {
            fit = disp + 10.0f * (1.0f - float(finish_step) / float(max_steps));
          }
        } else if (fit_mode == 2) {
          fit = max_height;
        } else if (fit_mode == 3) {
          fit = max_com_x - start_com_x;
        } else if (fit_mode == 4) {
          fit = max_airborne;
        }

        float inv_steps = 1.0f / float(max_steps);
        float mean_h = sum_rel_h * inv_steps;
        float var_h = metal::max(0.0f, sum_rel_h2 * inv_steps - mean_h * mean_h);
        float std_h = metal::sqrt(var_h);
        float mean_contact = sum_contact_frac * inv_steps;
        float mean_vx = disp / metal::max(1e-6f, float(max_steps) * dt_outer);
        float total_revs = metal::abs(accum_angle) / 6.28318530718f;
        float efficiency = metal::max(0.0f, disp) / (1.0f + muscle_effort);

        fitness_out[p] = fit;
        descriptors_out[p * 4 + 0] = mean_h;
        descriptors_out[p * 4 + 1] = std_h;
        descriptors_out[p * 4 + 2] = mean_contact;
        descriptors_out[p * 4 + 3] = mean_vx;
        metrics_out[p * 4 + 0] = start_com_x;
        metrics_out[p * 4 + 1] = final_com_x;
        metrics_out[p * 4 + 2] = max_com_x;
        metrics_out[p * 4 + 3] = float(finish_step);
        kinematics_out[p * 4 + 0] = max_airborne;
        kinematics_out[p * 4 + 1] = total_revs;
        kinematics_out[p * 4 + 2] = peak_accel_g;
        kinematics_out[p * 4 + 3] = efficiency;
      )");

  int P = batch.popsize;
  int max_m = batch.max_masses;
  int max_s = batch.max_springs;
  int bucket_m = pick_mass_bucket(max_m);
  int n_terr = terrain.heights.shape(0);

  auto meta = mx::array(
      {P, max_m, max_s, n_terr, config.max_steps, config.substeps,
       static_cast<int32_t>(config.fitness_mode),
       config.auto_place ? 1 : 0,
       terrain.use_walls ? 1 : 0,
       terrain.use_ceiling ? 1 : 0},
      mx::int32);
  float dt_sub = config.dt / static_cast<float>(config.substeps);
  auto fparams = mx::array(
      {config.gravity, config.air_damping, config.spring_k, config.spring_damping,
       config.wave_speed, config.wave_amplitude, config.wave_phase,
       config.surface_friction, config.surface_restitution, dt_sub,
       config.max_spring_force, config.start_clearance,
       terrain.x_start, 1.0f / terrain.dx, terrain.finish_x,
       terrain.wall_x_min, terrain.wall_x_max, terrain.ceiling_y, config.dt},
      mx::float32);

  int tg = kernels::pick_threadgroup_x(P);
  auto outs = kernel(
      {mx::contiguous(mx::astype(batch.mass_count, mx::int32)),
       mx::contiguous(mx::astype(batch.spring_count, mx::int32)),
       mx::contiguous(mx::astype(batch.mass_init_xy, mx::float32)),
       mx::contiguous(mx::astype(batch.mass_props, mx::float32)),
       mx::contiguous(mx::astype(batch.spring_nodes, mx::int32)),
       mx::contiguous(mx::astype(batch.spring_params, mx::float32)),
       mx::contiguous(mx::astype(batch.spring_stiffness, mx::float32)),
       mx::contiguous(mx::astype(terrain.heights, mx::float32)),
       mx::contiguous(mx::astype(terrain.pit_mask, mx::float32)),
       meta,
       fparams},
      {{P}, {P, 4}, {P, 4}, {P, 4}},
      {mx::float32, mx::float32, mx::float32, mx::float32},
      {P, 1, 1},
      {tg, 1, 1},
      {{"MAX_M", bucket_m}},
      std::nullopt,
      false,
      mx::default_device());

  return SodaraceRolloutResult{outs[0], outs[1], outs[2], outs[3]};
}

// ============================================================================
// Exact C++20 CPU Fallback Rollout
// ============================================================================

SodaraceRolloutResult cpu_sodarace_rollout_batch(
    const SodaraceBatch& batch,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config) {
  auto mc_a = mx::contiguous(mx::astype(batch.mass_count, mx::int32));
  auto sc_a = mx::contiguous(mx::astype(batch.spring_count, mx::int32));
  auto mxy_a = mx::contiguous(mx::astype(batch.mass_init_xy, mx::float32));
  auto mp_a = mx::contiguous(mx::astype(batch.mass_props, mx::float32));
  auto sn_a = mx::contiguous(mx::astype(batch.spring_nodes, mx::int32));
  auto sp_a = mx::contiguous(mx::astype(batch.spring_params, mx::float32));
  auto sk_a = mx::contiguous(mx::astype(batch.spring_stiffness, mx::float32));
  auto h_a = mx::contiguous(mx::astype(terrain.heights, mx::float32));
  auto pit_a = mx::contiguous(mx::astype(terrain.pit_mask, mx::float32));
  mx::eval({mc_a, sc_a, mxy_a, mp_a, sn_a, sp_a, sk_a, h_a, pit_a});

  const int32_t* mass_count = mc_a.data<int32_t>();
  const int32_t* spring_count = sc_a.data<int32_t>();
  const float* mass_init_xy = mxy_a.data<float>();
  const float* mass_props = mp_a.data<float>();
  const int32_t* spring_nodes = sn_a.data<int32_t>();
  const float* spring_params = sp_a.data<float>();
  const float* spring_stiffness = sk_a.data<float>();
  const float* heights = h_a.data<float>();
  const float* pits = pit_a.data<float>();

  int P = batch.popsize;
  int max_m = batch.max_masses;
  int max_s = batch.max_springs;
  int n_terr = terrain.heights.shape(0);
  float inv_dx = 1.0f / terrain.dx;
  float dt_sub = config.dt / static_cast<float>(config.substeps);
  float air_decay = std::max(0.0f, 1.0f - config.air_damping * dt_sub);
  float rest_drag = std::max(0.0f, 1.0f - config.surface_friction * 6.0f * dt_sub);
  float touch_drag = std::max(0.0f, 1.0f - config.surface_friction * 4.0f * dt_sub);

  std::vector<float> fit_out(static_cast<size_t>(P), 0.0f);
  std::vector<float> desc_out(static_cast<size_t>(P * 4), 0.0f);
  std::vector<float> met_out(static_cast<size_t>(P * 4), 0.0f);
  std::vector<float> kin_out(static_cast<size_t>(P * 4), 0.0f);

  float px[kSodaraceMaxMasses];
  float py[kSodaraceMaxMasses];
  float prev_rx[kSodaraceMaxMasses];
  float prev_ry[kSodaraceMaxMasses];
  float vx[kSodaraceMaxMasses];
  float vy[kSodaraceMaxMasses];
  float fx[kSodaraceMaxMasses];
  float fy[kSodaraceMaxMasses];
  float inv_m[kSodaraceMaxMasses];
  float m_w[kSodaraceMaxMasses];
  uint8_t fixed[kSodaraceMaxMasses];
  float inv_dt_outer = 1.0f / std::max(1e-6f, config.dt);
  float g_norm = std::max(1.0f, std::abs(config.gravity));

  for (int p = 0; p < P; ++p) {
    int n_m = std::min(mass_count[p], kSodaraceMaxMasses);
    int n_s = spring_count[p];
    if (n_m <= 0) {
      met_out[static_cast<size_t>(p * 4 + 3)] = -1.0f;
      continue;
    }

    int m_base = p * max_m;
    int s_base = p * max_s;
    bool any_fixed = false;
    float total_mass = 0.0f;

    for (int i = 0; i < n_m; ++i) {
      px[i] = mass_init_xy[(m_base + i) * 2 + 0];
      py[i] = mass_init_xy[(m_base + i) * 2 + 1];
      vx[i] = 0.0f;
      vy[i] = 0.0f;
      float mw = std::max(0.05f, mass_props[(m_base + i) * 2 + 0]);
      uint8_t is_fix = (mass_props[(m_base + i) * 2 + 1] > 0.5f) ? 1 : 0;
      m_w[i] = mw;
      inv_m[i] = is_fix ? 0.0f : (1.0f / mw);
      fixed[i] = is_fix;
      if (is_fix) any_fixed = true;
      total_mass += mw;
    }
    float inv_total_mass = 1.0f / std::max(1e-6f, total_mass);

    if (config.auto_place && !any_fixed) {
      float min_gap = 1e9f;
      for (int i = 0; i < n_m; ++i) {
        float th = 0.0f, ts = 0.0f, tp = 0.0f;
        sample_terrain_cpu(px[i], heights, pits, n_terr, terrain.x_start, inv_dx, th, ts, tp);
        min_gap = std::min(min_gap, py[i] - th);
      }
      float shift = config.start_clearance - min_gap;
      for (int i = 0; i < n_m; ++i) py[i] += shift;
    }

    float start_com_x = 0.0f;
    float start_com_y = 0.0f;
    for (int i = 0; i < n_m; ++i) {
      start_com_x += m_w[i] * px[i];
      start_com_y += m_w[i] * py[i];
    }
    start_com_x *= inv_total_mass;
    start_com_y *= inv_total_mass;
    for (int i = 0; i < n_m; ++i) {
      prev_rx[i] = px[i] - start_com_x;
      prev_ry[i] = py[i] - start_com_y;
    }

    float max_com_x = start_com_x;
    float max_height = 0.0f;
    float max_airborne = 0.0f;
    float accum_angle = 0.0f;
    float prev_com_vy = 0.0f;
    float peak_accel_g = 0.0f;
    float muscle_effort = 0.0f;
    float sum_rel_h = 0.0f;
    float sum_rel_h2 = 0.0f;
    float sum_contact_frac = 0.0f;
    int finish_step = -1;
    float theta = config.wave_phase;

    for (int step = 0; step < config.max_steps; ++step) {
      int step_contacts = 0;
      for (int sub = 0; sub < config.substeps; ++sub) {
        theta += config.wave_speed * dt_sub;

        for (int i = 0; i < n_m; ++i) {
          fx[i] = 0.0f;
          fy[i] = 0.0f;
        }

        for (int s = 0; s < n_s; ++s) {
          int a = spring_nodes[(s_base + s) * 2 + 0];
          int b = spring_nodes[(s_base + s) * 2 + 1];
          if (a < 0 || a >= n_m || b < 0 || b >= n_m || a == b) continue;

          float l0 = std::max(0.05f, spring_params[(s_base + s) * 4 + 0]);
          float is_m = spring_params[(s_base + s) * 4 + 1];
          float amp = clampf(spring_params[(s_base + s) * 4 + 2], -0.75f, 0.75f);
          float ph = spring_params[(s_base + s) * 4 + 3];
          float k_s = config.spring_k * clampf(spring_stiffness[s_base + s], 0.05f, 10.0f);

          float l_tgt = l0;
          if (is_m > 0.5f) {
            l_tgt = std::max(0.15f * l0, l0 * (1.0f + config.wave_amplitude * amp * std::sin(theta + ph)));
            if (sub == 0) {
              muscle_effort += std::abs(config.wave_amplitude * amp * std::cos(theta + ph)) * config.dt;
            }
          }

          float dx = px[b] - px[a];
          float dy = py[b] - py[a];
          float dist = std::sqrt(dx * dx + dy * dy + 1e-8f);
          float inv_d = 1.0f / dist;
          float ux = dx * inv_d;
          float uy = dy * inv_d;
          float stretch = dist - l_tgt;
          float v_rel = (vx[b] - vx[a]) * ux + (vy[b] - vy[a]) * uy;
          float f_mag = clampf(
              k_s * stretch + config.spring_damping * v_rel,
              -config.max_spring_force,
              config.max_spring_force);

          float fxs = f_mag * ux;
          float fys = f_mag * uy;
          fx[a] += fxs;
          fy[a] += fys;
          fx[b] -= fxs;
          fy[b] -= fys;
        }

        int sub_contacts = 0;
        for (int i = 0; i < n_m; ++i) {
          if (fixed[i] != 0) {
            vx[i] = 0.0f;
            vy[i] = 0.0f;
            continue;
          }
          float nvx = clampf((vx[i] + fx[i] * inv_m[i] * dt_sub) * air_decay, -30.0f, 30.0f);
          float nvy = clampf((vy[i] + (fy[i] * inv_m[i] - config.gravity) * dt_sub) * air_decay, -30.0f, 30.0f);
          float npx = px[i] + nvx * dt_sub;
          float npy = py[i] + nvy * dt_sub;

          float th = 0.0f, slope = 0.0f, is_pit = 0.0f;
          sample_terrain_cpu(npx, heights, pits, n_terr, terrain.x_start, inv_dx, th, slope, is_pit);

          if (is_pit < 0.5f && npy < th) {
            if ((th - npy) > 0.24f) {
              npx = px[i];
              nvx = -config.surface_restitution * nvx;
            } else {
              sub_contacts += 1;
              float inv_n = 1.0f / std::sqrt(1.0f + slope * slope);
              float nx = -slope * inv_n;
              float ny = inv_n;
              float tx = ny;
              float ty = -nx;

              float pen = (th - npy) * ny;
              npx += nx * pen;
              npy += ny * pen;

              float vn = nvx * nx + nvy * ny;
              float vt = nvx * tx + nvy * ty;
              if (vn < 0.0f) {
                float e = (-vn > 0.35f) ? config.surface_restitution : 0.0f;
                float vn_new = -e * vn;
                float jn = -(1.0f + e) * vn;
                float max_jt = config.surface_friction * jn;
                float vt_new = 0.0f;
                if (std::abs(vt) > max_jt) {
                  vt_new = vt - ((vt > 0.0f) ? max_jt : -max_jt);
                }
                if (vn_new == 0.0f) {
                  vt_new *= rest_drag;
                }
                nvx = vn_new * nx + vt_new * tx;
                nvy = vn_new * ny + vt_new * ty;
              } else {
                vt *= touch_drag;
                nvx = vn * nx + vt * tx;
                nvy = vn * ny + vt * ty;
              }
            }
          }

          if (terrain.use_walls) {
            if (npx < terrain.wall_x_min) {
              npx = terrain.wall_x_min;
              if (nvx < 0.0f) nvx = -config.surface_restitution * nvx;
            } else if (npx > terrain.wall_x_max) {
              npx = terrain.wall_x_max;
              if (nvx > 0.0f) nvx = -config.surface_restitution * nvx;
            }
          }
          if (terrain.use_ceiling && npy > terrain.ceiling_y) {
            npy = terrain.ceiling_y;
            if (nvy > 0.0f) nvy = -config.surface_restitution * nvy;
          }
          if (npy < -12.0f) {
            npy = -12.0f;
            nvx *= 0.5f;
            nvy = 0.0f;
          }

          px[i] = npx;
          py[i] = npy;
          vx[i] = nvx;
          vy[i] = nvy;
        }
        if (sub == config.substeps - 1) {
          step_contacts = sub_contacts;
        }
      }

      float com_x = 0.0f, com_y = 0.0f, com_vy = 0.0f;
      float min_clear = 1e9f;
      for (int i = 0; i < n_m; ++i) {
        com_x += m_w[i] * px[i];
        com_y += m_w[i] * py[i];
        com_vy += m_w[i] * vy[i];
        float th = 0.0f, ts = 0.0f, tp = 0.0f;
        sample_terrain_cpu(px[i], heights, pits, n_terr, terrain.x_start, inv_dx, th, ts, tp);
        float h_ref = (tp > 0.5f) ? 0.0f : th;
        min_clear = std::min(min_clear, py[i] - h_ref);
      }
      com_x *= inv_total_mass;
      com_y *= inv_total_mass;
      com_vy *= inv_total_mass;

      float cross_s = 0.0f, dot_s = 0.0f;
      for (int i = 0; i < n_m; ++i) {
        float rx = px[i] - com_x;
        float ry = py[i] - com_y;
        cross_s += m_w[i] * (prev_rx[i] * ry - prev_ry[i] * rx);
        dot_s += m_w[i] * (prev_rx[i] * rx + prev_ry[i] * ry);
        prev_rx[i] = rx;
        prev_ry[i] = ry;
      }
      if (cross_s * cross_s + dot_s * dot_s > 1e-8f) {
        accum_angle += std::atan2(cross_s, dot_s);
      }
      if (step > 1) {
        peak_accel_g = std::max(peak_accel_g, std::abs(com_vy - prev_com_vy) * inv_dt_outer / g_norm);
      }
      prev_com_vy = com_vy;
      max_airborne = std::max(max_airborne, min_clear);

      float h_com = 0.0f, s_com = 0.0f, p_com = 0.0f;
      sample_terrain_cpu(com_x, heights, pits, n_terr, terrain.x_start, inv_dx, h_com, s_com, p_com);
      float rel_h = std::max(0.0f, com_y - h_com);

      sum_rel_h += rel_h;
      sum_rel_h2 += rel_h * rel_h;
      sum_contact_frac += static_cast<float>(step_contacts) / static_cast<float>(n_m);
      max_com_x = std::max(max_com_x, com_x);
      max_height = std::max(max_height, rel_h);
      if (finish_step < 0 && com_x >= terrain.finish_x) {
        finish_step = step + 1;
      }
    }

    float final_com_x = 0.0f;
    for (int i = 0; i < n_m; ++i) final_com_x += m_w[i] * px[i];
    final_com_x *= inv_total_mass;

    float disp = final_com_x - start_com_x;
    fit_out[static_cast<size_t>(p)] = compute_fitness_cpu(
        config.fitness_mode, start_com_x, final_com_x, max_com_x, max_height, max_airborne,
        finish_step, config.max_steps, terrain.finish_x);

    float inv_steps = 1.0f / static_cast<float>(config.max_steps);
    float mean_h = sum_rel_h * inv_steps;
    float var_h = std::max(0.0f, sum_rel_h2 * inv_steps - mean_h * mean_h);
    float std_h = std::sqrt(var_h);
    float mean_contact = sum_contact_frac * inv_steps;
    float mean_vx = disp / std::max(1e-6f, static_cast<float>(config.max_steps) * config.dt);
    float total_revs = std::abs(accum_angle) / (2.0f * kPi);
    float efficiency = std::max(0.0f, disp) / (1.0f + muscle_effort);

    desc_out[static_cast<size_t>(p * 4 + 0)] = mean_h;
    desc_out[static_cast<size_t>(p * 4 + 1)] = std_h;
    desc_out[static_cast<size_t>(p * 4 + 2)] = mean_contact;
    desc_out[static_cast<size_t>(p * 4 + 3)] = mean_vx;
    met_out[static_cast<size_t>(p * 4 + 0)] = start_com_x;
    met_out[static_cast<size_t>(p * 4 + 1)] = final_com_x;
    met_out[static_cast<size_t>(p * 4 + 2)] = max_com_x;
    met_out[static_cast<size_t>(p * 4 + 3)] = static_cast<float>(finish_step);
    kin_out[static_cast<size_t>(p * 4 + 0)] = max_airborne;
    kin_out[static_cast<size_t>(p * 4 + 1)] = total_revs;
    kin_out[static_cast<size_t>(p * 4 + 2)] = peak_accel_g;
    kin_out[static_cast<size_t>(p * 4 + 3)] = efficiency;
  }

  return SodaraceRolloutResult{
      mx::array(fit_out.data(), {P}, mx::float32),
      mx::array(desc_out.data(), {P, 4}, mx::float32),
      mx::array(met_out.data(), {P, 4}, mx::float32),
      mx::array(kin_out.data(), {P, 4}, mx::float32),
  };
}

} // namespace

// ============================================================================
// Terrain Presets & POET Compatibility
// ============================================================================

SodaraceTerrain sodarace_terrain_preset(
    const std::string& name,
    float course_len,
    float dx,
    uint32_t seed) {
  if (course_len <= 2.0f || dx <= 0.0f) {
    throw std::invalid_argument("sodarace_terrain_preset: require course_len > 2.0 and dx > 0");
  }
  float x_start = -4.0f;
  float total_span = course_len + 12.0f;
  int n_samples = std::max(32, static_cast<int>(std::ceil(total_span / dx)) + 1);
  std::vector<float> h(static_cast<size_t>(n_samples), 0.0f);
  std::vector<float> pit(static_cast<size_t>(n_samples), 0.0f);

  bool use_walls = false;
  bool use_ceil = false;
  float wall_xmin = -3.0f;
  float wall_xmax = 12.0f;
  float ceil_y = 6.5f;
  float finish_x = course_len;

  auto ramp_in = [](float x, float x0, float width) {
    return clampf((x - x0) / width, 0.0f, 1.0f);
  };

  if (name == "flat") {
    // Classic 100m Sodarace flat sprint track (all zeros)
  } else if (name == "hills") {
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      float r = ramp_in(x, 2.5f, 2.0f);
      h[static_cast<size_t>(i)] = r * (0.45f * std::sin(0.55f * (x - 2.5f)) +
                                       0.22f * std::sin(1.25f * (x - 2.5f)));
    }
  } else if (name == "bumpy") {
    FastRng rng(seed ? static_cast<uint64_t>(seed) : 0x50da2aceULL);
    std::vector<float> raw(static_cast<size_t>(n_samples), 0.0f);
    for (int i = 0; i < n_samples; ++i) {
      raw[static_cast<size_t>(i)] = rng.uniform() * 2.0f - 1.0f;
    }
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      float r = ramp_in(x, 2.2f, 1.5f);
      float n0 = raw[static_cast<size_t>(std::max(0, i - 1))];
      float n1 = raw[static_cast<size_t>(i)];
      float n2 = raw[static_cast<size_t>(std::min(n_samples - 1, i + 1))];
      h[static_cast<size_t>(i)] = r * 0.24f * (0.25f * n0 + 0.50f * n1 + 0.25f * n2);
    }
  } else if (name == "stairs") {
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      if (x > 2.8f) {
        int step_idx = static_cast<int>(std::floor((x - 2.8f) / 1.8f));
        float local = (x - 2.8f) - static_cast<float>(step_idx) * 1.8f;
        float riser = clampf(local / 0.30f, 0.0f, 1.0f);
        h[static_cast<size_t>(i)] = 0.22f * (static_cast<float>(step_idx) + riser);
      }
    }
  } else if (name == "hurdles") {
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      if (x > 3.5f) {
        float phase = std::fmod(x - 3.5f, 4.5f);
        if (phase < 0.8f) {
          h[static_cast<size_t>(i)] = 0.42f * std::sin(kPi * phase / 0.8f);
        }
      }
    }
  } else if (name == "agility") {
    // Classic Sodarace AgilityZone: flat start -> gentle hill -> hurdle -> valley -> climb
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      float r = ramp_in(x, 2.5f, 1.5f);
      float base = 0.32f * std::sin(0.45f * (x - 2.5f));
      float bump = 0.0f;
      if (x > 5.0f) {
        float ph = std::fmod(x - 5.0f, 6.0f);
        if (ph < 0.9f) bump = 0.30f * std::sin(kPi * ph / 0.9f);
      }
      float climb = (x > 12.0f) ? 0.06f * (x - 12.0f) : 0.0f;
      h[static_cast<size_t>(i)] = r * (base + bump + climb);
    }
  } else if (name == "bowl") {
    // Classic SodaConstructor walled sandbox arena
    use_walls = true;
    use_ceil = true;
    wall_xmin = -3.0f;
    wall_xmax = std::min(12.0f, course_len);
    ceil_y = 6.5f;
    finish_x = wall_xmax - 0.5f;
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      if (x < wall_xmin + 1.2f) {
        float d = (wall_xmin + 1.2f) - x;
        h[static_cast<size_t>(i)] = 0.18f * d * d;
      } else if (x > wall_xmax - 1.2f) {
        float d = x - (wall_xmax - 1.2f);
        h[static_cast<size_t>(i)] = 0.18f * d * d;
      }
    }
  } else if (name == "chasm") {
    // Hardware Invention Challenge: Gap-Crossing Chasms (forces jumpers, vaulters, or truss bridges!)
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      // Gentle launch lip before each chasm
      if (x > 2.6f && x <= 3.8f) {
        h[static_cast<size_t>(i)] = 0.25f * ((x - 2.6f) / 1.2f);
      } else if (x > 3.8f && x < 6.0f) {
        pit[static_cast<size_t>(i)] = 1.0f;
        h[static_cast<size_t>(i)] = 0.0f;
      } else if (x > 10.6f && x <= 11.8f) {
        h[static_cast<size_t>(i)] = 0.30f * ((x - 10.6f) / 1.2f);
      } else if (x > 11.8f && x < 14.4f) {
        pit[static_cast<size_t>(i)] = 1.0f;
        h[static_cast<size_t>(i)] = 0.0f;
      }
    }
  } else if (name == "cliff") {
    // Hardware Invention Challenge: Steep Ascending Cliff Ledges
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      if (x > 2.5f) {
        int step_idx = static_cast<int>(std::floor((x - 2.5f) / 2.2f));
        float local = (x - 2.5f) - static_cast<float>(step_idx) * 2.2f;
        float riser = clampf(local / 0.25f, 0.0f, 1.0f);
        h[static_cast<size_t>(i)] = 0.42f * (static_cast<float>(step_idx) + riser);
      }
    }
  } else if (name == "tunnel") {
    // Hardware Invention Challenge: Low-Clearance Cave Tunnel (forces compact crawlers/snakes!)
    use_ceil = true;
    ceil_y = 1.65f;
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      float r = ramp_in(x, 2.2f, 1.5f);
      h[static_cast<size_t>(i)] = r * 0.22f * std::sin(0.95f * (x - 2.2f));
    }
  } else if (name == "ice") {
    // Hardware Invention Challenge: Near-Frictionless Ice (paired with low surface_friction in Python)
    for (int i = 0; i < n_samples; ++i) {
      float x = x_start + static_cast<float>(i) * dx;
      float r = ramp_in(x, 2.5f, 2.0f);
      h[static_cast<size_t>(i)] = r * 0.08f * std::sin(0.4f * (x - 2.5f));
    }
  } else {
    throw std::invalid_argument(
        "Unknown Sodarace terrain preset '" + name +
        "'. Expected one of: flat, hills, bumpy, stairs, hurdles, agility, bowl, chasm, cliff, tunnel, ice");
  }

  return SodaraceTerrain{
      mx::array(h.data(), {n_samples}, mx::float32),
      mx::array(pit.data(), {n_samples}, mx::float32),
      x_start,
      dx,
      finish_x,
      use_walls,
      wall_xmin,
      wall_xmax,
      use_ceil,
      ceil_y,
      name,
  };
}

SodaraceTerrain sodarace_terrain_from_poet(
    const PoetTerrainField& poet_terrain,
    const std::string& name) {
  return SodaraceTerrain{
      poet_terrain.heights,
      poet_terrain.pit_mask,
      poet_terrain.x_start,
      poet_terrain.dx,
      poet_terrain.course_len,
      false,
      poet_terrain.x_start,
      poet_terrain.course_len + 4.0f,
      false,
      12.0f,
      name,
  };
}

// ============================================================================
// Batch Compilation
// ============================================================================

SodaraceBatch sodarace_compile_batch(const std::vector<SodaraceCreature>& creatures) {
  if (creatures.empty()) {
    throw std::invalid_argument("sodarace_compile_batch: creatures list must not be empty");
  }
  int P = static_cast<int>(creatures.size());
  int max_m = 1;
  int max_s = 1;

  for (int p = 0; p < P; ++p) {
    const auto& c = creatures[static_cast<size_t>(p)];
    if (c.mass_x.size() != c.mass_y.size()) {
      throw std::invalid_argument("SodaraceCreature mass_x and mass_y must have equal length");
    }
    int nm = static_cast<int>(c.mass_x.size());
    int ns = static_cast<int>(c.spring_a.size());
    if (nm <= 0 || nm > kSodaraceMaxMasses) {
      throw std::invalid_argument(
          "SodaraceCreature must have between 1 and " + std::to_string(kSodaraceMaxMasses) + " masses");
    }
    if (ns > kSodaraceMaxSprings) {
      throw std::invalid_argument(
          "SodaraceCreature must have at most " + std::to_string(kSodaraceMaxSprings) + " springs");
    }
    if (c.spring_b.size() != c.spring_a.size()) {
      throw std::invalid_argument("SodaraceCreature spring_a and spring_b must have equal length");
    }
    max_m = std::max(max_m, nm);
    max_s = std::max(max_s, ns);
  }

  std::vector<int32_t> mc(static_cast<size_t>(P), 0);
  std::vector<int32_t> sc(static_cast<size_t>(P), 0);
  std::vector<float> mxy(static_cast<size_t>(P * max_m * 2), 0.0f);
  std::vector<float> mpr(static_cast<size_t>(P * max_m * 2), 0.0f);
  std::vector<int32_t> sn(static_cast<size_t>(P * max_s * 2), 0);
  std::vector<float> sp(static_cast<size_t>(P * max_s * 4), 0.0f);
  std::vector<float> sk(static_cast<size_t>(P * max_s), 1.0f);

  for (int p = 0; p < P; ++p) {
    const auto& c = creatures[static_cast<size_t>(p)];
    int nm = static_cast<int>(c.mass_x.size());
    int ns = static_cast<int>(c.spring_a.size());
    mc[static_cast<size_t>(p)] = nm;
    sc[static_cast<size_t>(p)] = ns;

    for (int i = 0; i < nm; ++i) {
      size_t idx = static_cast<size_t>((p * max_m + i) * 2);
      mxy[idx + 0] = c.mass_x[static_cast<size_t>(i)];
      mxy[idx + 1] = c.mass_y[static_cast<size_t>(i)];
      mpr[idx + 0] = (i < static_cast<int>(c.mass_weight.size()))
                         ? std::max(0.05f, c.mass_weight[static_cast<size_t>(i)])
                         : 1.0f;
      mpr[idx + 1] = (i < static_cast<int>(c.mass_fixed.size()) && c.mass_fixed[static_cast<size_t>(i)] != 0)
                         ? 1.0f
                         : 0.0f;
    }

    for (int s = 0; s < ns; ++s) {
      int a = c.spring_a[static_cast<size_t>(s)];
      int b = c.spring_b[static_cast<size_t>(s)];
      if (a < 0 || a >= nm || b < 0 || b >= nm || a == b) {
        throw std::invalid_argument(
            "SodaraceCreature spring endpoints out of range or self-loop at spring " + std::to_string(s));
      }
      size_t n_idx = static_cast<size_t>((p * max_s + s) * 2);
      sn[n_idx + 0] = a;
      sn[n_idx + 1] = b;

      float rest = (s < static_cast<int>(c.spring_rest.size())) ? c.spring_rest[static_cast<size_t>(s)] : 0.0f;
      if (rest <= 0.0f) {
        float dx = c.mass_x[static_cast<size_t>(b)] - c.mass_x[static_cast<size_t>(a)];
        float dy = c.mass_y[static_cast<size_t>(b)] - c.mass_y[static_cast<size_t>(a)];
        rest = std::max(0.05f, std::sqrt(dx * dx + dy * dy));
      }
      float is_m = (s < static_cast<int>(c.spring_is_muscle.size()) && c.spring_is_muscle[static_cast<size_t>(s)] != 0)
                       ? 1.0f
                       : 0.0f;
      float amp = (s < static_cast<int>(c.spring_amplitude.size())) ? c.spring_amplitude[static_cast<size_t>(s)] : 0.0f;
      float ph = (s < static_cast<int>(c.spring_phase.size())) ? c.spring_phase[static_cast<size_t>(s)] : 0.0f;
      float ks = (s < static_cast<int>(c.spring_k_scale.size())) ? c.spring_k_scale[static_cast<size_t>(s)] : 1.0f;

      size_t p_idx = static_cast<size_t>((p * max_s + s) * 4);
      sp[p_idx + 0] = rest;
      sp[p_idx + 1] = is_m;
      sp[p_idx + 2] = amp;
      sp[p_idx + 3] = ph;
      sk[static_cast<size_t>(p * max_s + s)] = std::max(0.05f, ks);
    }
  }

  return SodaraceBatch{
      P,
      max_m,
      max_s,
      mx::array(mc.data(), {P}, mx::int32),
      mx::array(sc.data(), {P}, mx::int32),
      mx::array(mxy.data(), {P, max_m, 2}, mx::float32),
      mx::array(mpr.data(), {P, max_m, 2}, mx::float32),
      mx::array(sn.data(), {P, max_s, 2}, mx::int32),
      mx::array(sp.data(), {P, max_s, 4}, mx::float32),
      mx::array(sk.data(), {P, max_s}, mx::float32),
  };
}

// ============================================================================
// Public Rollout & Trajectory Recording
// ============================================================================

SodaraceRolloutResult sodarace_rollout_batch(
    const SodaraceBatch& batch,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config) {
  if (batch.popsize <= 0) {
    throw std::invalid_argument("sodarace_rollout_batch: batch.popsize must be > 0");
  }
  validate_config(config);
  validate_terrain(terrain);
  if (kernels::is_gpu_active()) {
    return metal_sodarace_rollout_batch(batch, terrain, config);
  }
  return cpu_sodarace_rollout_batch(batch, terrain, config);
}

SodaraceTrajectory sodarace_record(
    const SodaraceCreature& creature,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config) {
  validate_config(config);
  validate_terrain(terrain);

  auto batch = sodarace_compile_batch({creature});
  auto mxy_a = mx::contiguous(mx::astype(batch.mass_init_xy, mx::float32));
  auto mp_a = mx::contiguous(mx::astype(batch.mass_props, mx::float32));
  auto sn_a = mx::contiguous(mx::astype(batch.spring_nodes, mx::int32));
  auto sp_a = mx::contiguous(mx::astype(batch.spring_params, mx::float32));
  auto sk_a = mx::contiguous(mx::astype(batch.spring_stiffness, mx::float32));
  auto h_a = mx::contiguous(mx::astype(terrain.heights, mx::float32));
  auto pit_a = mx::contiguous(mx::astype(terrain.pit_mask, mx::float32));
  mx::eval({mxy_a, mp_a, sn_a, sp_a, sk_a, h_a, pit_a});

  const float* mass_init_xy = mxy_a.data<float>();
  const float* mass_props = mp_a.data<float>();
  const int32_t* spring_nodes = sn_a.data<int32_t>();
  const float* spring_params = sp_a.data<float>();
  const float* spring_stiffness = sk_a.data<float>();
  const float* heights = h_a.data<float>();
  const float* pits = pit_a.data<float>();

  int n_m = static_cast<int>(creature.mass_x.size());
  int n_s = static_cast<int>(creature.spring_a.size());
  int n_terr = terrain.heights.shape(0);
  float inv_dx = 1.0f / terrain.dx;
  float dt_sub = config.dt / static_cast<float>(config.substeps);
  float air_decay = std::max(0.0f, 1.0f - config.air_damping * dt_sub);
  float rest_drag = std::max(0.0f, 1.0f - config.surface_friction * 6.0f * dt_sub);
  float touch_drag = std::max(0.0f, 1.0f - config.surface_friction * 4.0f * dt_sub);

  float px[kSodaraceMaxMasses];
  float py[kSodaraceMaxMasses];
  float vx[kSodaraceMaxMasses];
  float vy[kSodaraceMaxMasses];
  float fx[kSodaraceMaxMasses];
  float fy[kSodaraceMaxMasses];
  float inv_m[kSodaraceMaxMasses];
  float m_w[kSodaraceMaxMasses];
  uint8_t fixed[kSodaraceMaxMasses];
  uint8_t cflag[kSodaraceMaxMasses];

  bool any_fixed = false;
  float total_mass = 0.0f;
  for (int i = 0; i < n_m; ++i) {
    px[i] = mass_init_xy[i * 2 + 0];
    py[i] = mass_init_xy[i * 2 + 1];
    vx[i] = 0.0f;
    vy[i] = 0.0f;
    float mw = std::max(0.05f, mass_props[i * 2 + 0]);
    uint8_t is_fix = (mass_props[i * 2 + 1] > 0.5f) ? 1 : 0;
    m_w[i] = mw;
    inv_m[i] = is_fix ? 0.0f : (1.0f / mw);
    fixed[i] = is_fix;
    cflag[i] = 0;
    if (is_fix) any_fixed = true;
    total_mass += mw;
  }
  float inv_total_mass = 1.0f / std::max(1e-6f, total_mass);

  if (config.auto_place && !any_fixed) {
    float min_gap = 1e9f;
    for (int i = 0; i < n_m; ++i) {
      float th = 0.0f, ts = 0.0f, tp = 0.0f;
      sample_terrain_cpu(px[i], heights, pits, n_terr, terrain.x_start, inv_dx, th, ts, tp);
      min_gap = std::min(min_gap, py[i] - th);
    }
    float shift = config.start_clearance - min_gap;
    for (int i = 0; i < n_m; ++i) py[i] += shift;
  }

  int T = config.max_steps + 1;
  int rec_s = std::max(1, n_s);
  std::vector<float> traj_xy(static_cast<size_t>(T * n_m * 2), 0.0f);
  std::vector<float> traj_contacts(static_cast<size_t>(T * n_m), 0.0f);
  std::vector<float> traj_strain(static_cast<size_t>(T * rec_s), 0.0f);
  std::vector<float> traj_com(static_cast<size_t>(T * 2), 0.0f);
  std::vector<float> traj_theta(static_cast<size_t>(T), 0.0f);

  auto record_frame = [&](int t, float theta) {
    float cx = 0.0f, cy = 0.0f;
    for (int i = 0; i < n_m; ++i) {
      traj_xy[static_cast<size_t>((t * n_m + i) * 2 + 0)] = px[i];
      traj_xy[static_cast<size_t>((t * n_m + i) * 2 + 1)] = py[i];
      traj_contacts[static_cast<size_t>(t * n_m + i)] = static_cast<float>(cflag[i]);
      cx += m_w[i] * px[i];
      cy += m_w[i] * py[i];
    }
    traj_com[static_cast<size_t>(t * 2 + 0)] = cx * inv_total_mass;
    traj_com[static_cast<size_t>(t * 2 + 1)] = cy * inv_total_mass;
    traj_theta[static_cast<size_t>(t)] = theta;

    for (int s = 0; s < n_s; ++s) {
      int a = spring_nodes[s * 2 + 0];
      int b = spring_nodes[s * 2 + 1];
      float l0 = std::max(0.05f, spring_params[s * 4 + 0]);
      float dx = px[b] - px[a];
      float dy = py[b] - py[a];
      float dist = std::sqrt(dx * dx + dy * dy + 1e-8f);
      traj_strain[static_cast<size_t>(t * rec_s + s)] = (dist - l0) / l0;
    }
  };

  float theta = config.wave_phase;
  record_frame(0, theta);
  float start_com_x = traj_com[0];
  float start_com_y = traj_com[1];
  float prev_rx[kSodaraceMaxMasses];
  float prev_ry[kSodaraceMaxMasses];
  for (int i = 0; i < n_m; ++i) {
    prev_rx[i] = px[i] - start_com_x;
    prev_ry[i] = py[i] - start_com_y;
  }
  float max_com_x = start_com_x;
  float max_height = 0.0f;
  float max_airborne = 0.0f;
  float accum_angle = 0.0f;
  float prev_com_vy = 0.0f;
  float peak_accel_g = 0.0f;
  float muscle_effort = 0.0f;
  float sum_rel_h = 0.0f;
  float sum_rel_h2 = 0.0f;
  float sum_contact_frac = 0.0f;
  int finish_step = -1;
  float inv_dt_outer = 1.0f / std::max(1e-6f, config.dt);
  float g_norm = std::max(1.0f, std::abs(config.gravity));

  for (int step = 0; step < config.max_steps; ++step) {
    int step_contacts = 0;
    for (int sub = 0; sub < config.substeps; ++sub) {
      theta += config.wave_speed * dt_sub;

      for (int i = 0; i < n_m; ++i) {
        fx[i] = 0.0f;
        fy[i] = 0.0f;
        cflag[i] = 0;
      }

      for (int s = 0; s < n_s; ++s) {
        int a = spring_nodes[s * 2 + 0];
        int b = spring_nodes[s * 2 + 1];
        float l0 = std::max(0.05f, spring_params[s * 4 + 0]);
        float is_m = spring_params[s * 4 + 1];
        float amp = clampf(spring_params[s * 4 + 2], -0.75f, 0.75f);
        float ph = spring_params[s * 4 + 3];
        float k_s = config.spring_k * clampf(spring_stiffness[s], 0.05f, 10.0f);

        float l_tgt = l0;
        if (is_m > 0.5f) {
          l_tgt = std::max(0.15f * l0, l0 * (1.0f + config.wave_amplitude * amp * std::sin(theta + ph)));
          if (sub == 0) {
            muscle_effort += std::abs(config.wave_amplitude * amp * std::cos(theta + ph)) * config.dt;
          }
        }

        float dx = px[b] - px[a];
        float dy = py[b] - py[a];
        float dist = std::sqrt(dx * dx + dy * dy + 1e-8f);
        float inv_d = 1.0f / dist;
        float ux = dx * inv_d;
        float uy = dy * inv_d;
        float stretch = dist - l_tgt;
        float v_rel = (vx[b] - vx[a]) * ux + (vy[b] - vy[a]) * uy;
        float f_mag = clampf(
            k_s * stretch + config.spring_damping * v_rel,
            -config.max_spring_force,
            config.max_spring_force);

        float fxs = f_mag * ux;
        float fys = f_mag * uy;
        fx[a] += fxs;
        fy[a] += fys;
        fx[b] -= fxs;
        fy[b] -= fys;
      }

      int sub_contacts = 0;
      for (int i = 0; i < n_m; ++i) {
        if (fixed[i] != 0) {
          vx[i] = 0.0f;
          vy[i] = 0.0f;
          continue;
        }
        float nvx = clampf((vx[i] + fx[i] * inv_m[i] * dt_sub) * air_decay, -30.0f, 30.0f);
        float nvy = clampf((vy[i] + (fy[i] * inv_m[i] - config.gravity) * dt_sub) * air_decay, -30.0f, 30.0f);
        float npx = px[i] + nvx * dt_sub;
        float npy = py[i] + nvy * dt_sub;

        float th = 0.0f, slope = 0.0f, is_pit = 0.0f;
        sample_terrain_cpu(npx, heights, pits, n_terr, terrain.x_start, inv_dx, th, slope, is_pit);

        if (is_pit < 0.5f && npy < th) {
          if ((th - npy) > 0.24f) {
            npx = px[i];
            nvx = -config.surface_restitution * nvx;
          } else {
            cflag[i] = 1;
            sub_contacts += 1;
            float inv_n = 1.0f / std::sqrt(1.0f + slope * slope);
            float nx = -slope * inv_n;
            float ny = inv_n;
            float tx = ny;
            float ty = -nx;

            float pen = (th - npy) * ny;
            npx += nx * pen;
            npy += ny * pen;

            float vn = nvx * nx + nvy * ny;
            float vt = nvx * tx + nvy * ty;
            if (vn < 0.0f) {
              float e = (-vn > 0.35f) ? config.surface_restitution : 0.0f;
              float vn_new = -e * vn;
              float jn = -(1.0f + e) * vn;
              float max_jt = config.surface_friction * jn;
              float vt_new = 0.0f;
              if (std::abs(vt) > max_jt) {
                vt_new = vt - ((vt > 0.0f) ? max_jt : -max_jt);
              }
              if (vn_new == 0.0f) {
                vt_new *= rest_drag;
              }
              nvx = vn_new * nx + vt_new * tx;
              nvy = vn_new * ny + vt_new * ty;
            } else {
              vt *= touch_drag;
              nvx = vn * nx + vt * tx;
              nvy = vn * ny + vt * ty;
            }
          }
        }

        if (terrain.use_walls) {
          if (npx < terrain.wall_x_min) {
            npx = terrain.wall_x_min;
            if (nvx < 0.0f) nvx = -config.surface_restitution * nvx;
          } else if (npx > terrain.wall_x_max) {
            npx = terrain.wall_x_max;
            if (nvx > 0.0f) nvx = -config.surface_restitution * nvx;
          }
        }
        if (terrain.use_ceiling && npy > terrain.ceiling_y) {
          npy = terrain.ceiling_y;
          if (nvy > 0.0f) nvy = -config.surface_restitution * nvy;
        }
        if (npy < -12.0f) {
          npy = -12.0f;
          nvx *= 0.5f;
          nvy = 0.0f;
        }

        px[i] = npx;
        py[i] = npy;
        vx[i] = nvx;
        vy[i] = nvy;
      }
      if (sub == config.substeps - 1) {
        step_contacts = sub_contacts;
      }
    }

    record_frame(step + 1, theta);
    float com_x = traj_com[static_cast<size_t>((step + 1) * 2 + 0)];
    float com_y = traj_com[static_cast<size_t>((step + 1) * 2 + 1)];
    float com_vy = 0.0f;
    float min_clear = 1e9f;
    float cross_s = 0.0f, dot_s = 0.0f;
    for (int i = 0; i < n_m; ++i) {
      com_vy += m_w[i] * vy[i];
      float th = 0.0f, ts = 0.0f, tp = 0.0f;
      sample_terrain_cpu(px[i], heights, pits, n_terr, terrain.x_start, inv_dx, th, ts, tp);
      float h_ref = (tp > 0.5f) ? 0.0f : th;
      min_clear = std::min(min_clear, py[i] - h_ref);
      float rx = px[i] - com_x;
      float ry = py[i] - com_y;
      cross_s += m_w[i] * (prev_rx[i] * ry - prev_ry[i] * rx);
      dot_s += m_w[i] * (prev_rx[i] * rx + prev_ry[i] * ry);
      prev_rx[i] = rx;
      prev_ry[i] = ry;
    }
    com_vy *= inv_total_mass;
    if (cross_s * cross_s + dot_s * dot_s > 1e-8f) {
      accum_angle += std::atan2(cross_s, dot_s);
    }
    if (step > 1) {
      peak_accel_g = std::max(peak_accel_g, std::abs(com_vy - prev_com_vy) * inv_dt_outer / g_norm);
    }
    prev_com_vy = com_vy;
    max_airborne = std::max(max_airborne, min_clear);

    float h_com = 0.0f, s_com = 0.0f, p_com = 0.0f;
    sample_terrain_cpu(com_x, heights, pits, n_terr, terrain.x_start, inv_dx, h_com, s_com, p_com);
    float rel_h = std::max(0.0f, com_y - h_com);

    sum_rel_h += rel_h;
    sum_rel_h2 += rel_h * rel_h;
    sum_contact_frac += static_cast<float>(step_contacts) / static_cast<float>(n_m);
    max_com_x = std::max(max_com_x, com_x);
    max_height = std::max(max_height, rel_h);
    if (finish_step < 0 && com_x >= terrain.finish_x) {
      finish_step = step + 1;
    }
  }

  float final_com_x = traj_com[static_cast<size_t>((T - 1) * 2 + 0)];
  float disp = final_com_x - start_com_x;
  float fit = compute_fitness_cpu(
      config.fitness_mode, start_com_x, final_com_x, max_com_x, max_height, max_airborne,
      finish_step, config.max_steps, terrain.finish_x);

  float inv_steps = 1.0f / static_cast<float>(config.max_steps);
  float mean_h = sum_rel_h * inv_steps;
  float var_h = std::max(0.0f, sum_rel_h2 * inv_steps - mean_h * mean_h);
  float std_h = std::sqrt(var_h);
  float mean_contact = sum_contact_frac * inv_steps;
  float mean_vx = disp / std::max(1e-6f, static_cast<float>(config.max_steps) * config.dt);
  float total_revs = std::abs(accum_angle) / (2.0f * kPi);
  float efficiency = std::max(0.0f, disp) / (1.0f + muscle_effort);
  float desc_arr[4] = {mean_h, std_h, mean_contact, mean_vx};
  float kin_arr[4] = {max_airborne, total_revs, peak_accel_g, efficiency};

  return SodaraceTrajectory{
      mx::array(traj_xy.data(), {T, n_m, 2}, mx::float32),
      mx::array(traj_contacts.data(), {T, n_m}, mx::float32),
      mx::array(traj_strain.data(), {T, rec_s}, mx::float32),
      mx::array(traj_com.data(), {T, 2}, mx::float32),
      mx::array(traj_theta.data(), {T}, mx::float32),
      mx::array(desc_arr, {4}, mx::float32),
      mx::array(kin_arr, {4}, mx::float32),
      start_com_x,
      final_com_x,
      max_com_x,
      max_height,
      max_airborne,
      total_revs,
      disp,
      fit,
      finish_step,
  };
}

} // namespace mane
