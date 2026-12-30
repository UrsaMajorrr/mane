#include "mane/robots.hpp"
#include "mane/benchmarks.hpp"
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
constexpr float kHalfPi = 1.57079632679489661923f;

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

inline int pick_mlp_width_bucket(const std::vector<int>& layer_sizes) {
  int max_w = 0;
  for (int s : layer_sizes) {
    if (s > max_w) max_w = s;
  }
  if (max_w <= 0 || max_w > 128) {
    throw std::invalid_argument("Robot Metal MLP kernel requires 1 <= max_layer_width <= 128");
  }
  if (max_w <= 32) return 32;
  if (max_w <= 64) return 64;
  return 128;
}

inline void validate_mlp_robot(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    int expected_in,
    int expected_out,
    const char* name) {
  if (layer_sizes.size() < 2 || layer_sizes.size() > 5) {
    throw std::invalid_argument(
        std::string(name) + ": layer_sizes must have between 2 and 5 entries (1 to 4 layers)");
  }
  if (layer_sizes.front() != expected_in || layer_sizes.back() != expected_out) {
    throw std::invalid_argument(
        std::string(name) + ": MLP must have input size " + std::to_string(expected_in) +
        " and output size " + std::to_string(expected_out));
  }
  int expected_p = mlp_num_params(layer_sizes);
  if (params.ndim() != 2 || params.shape(0) <= 0 || params.shape(1) != expected_p) {
    throw std::invalid_argument(
        std::string(name) + ": params must have shape (popsize > 0, " +
        std::to_string(expected_p) + ")");
  }
  (void)pick_mlp_width_bucket(layer_sizes);
}

inline void validate_neat_robot(
    const NeatBatch& batch,
    int expected_in,
    int expected_out,
    const char* name) {
  if (batch.popsize <= 0) {
    throw std::invalid_argument(std::string(name) + ": batch.popsize must be > 0");
  }
  if (batch.num_inputs != expected_in || batch.num_outputs != expected_out) {
    throw std::invalid_argument(
        std::string(name) + ": NeatBatch must have num_inputs=" + std::to_string(expected_in) +
        " and num_outputs=" + std::to_string(expected_out));
  }
}

inline float apply_neat_act_cpu(float x, int ak) {
  switch (ak) {
    case 1: return std::tanh(x);
    case 2: return 1.0f / (1.0f + std::exp(-4.9f * x));
    case 3: return x > 0.0f ? x : 0.0f;
    case 4: return std::sin(kPi * x);
    case 5: return std::exp(-x * x);
    case 6: return std::abs(x);
    case 7: return std::cos(kPi * x);
    case 8: {
      float sq = x * x;
      return sq > 16.0f ? 16.0f : sq;
    }
    case 9: return x > 0.0f ? 1.0f : -1.0f;
    case 10: {
      float h = 1.0f - std::abs(x);
      return h > 0.0f ? h : 0.0f;
    }
    default: return x;
  }
}

inline void eval_mlp_cpu(
    const float* p_row,
    const std::vector<int>& layer_sizes,
    const float* in_obs,
    float* out_act) {
  float buf_a[128];
  float buf_b[128];
  int in_dim = layer_sizes[0];
  for (int i = 0; i < in_dim; ++i) buf_a[i] = in_obs[i];

  int off = 0;
  size_t num_layers = layer_sizes.size() - 1;
  for (size_t l = 0; l < num_layers; ++l) {
    int d_in = layer_sizes[l];
    int d_out = layer_sizes[l + 1];
    const float* W = p_row + off;
    off += d_in * d_out;
    const float* b = p_row + off;
    off += d_out;
    bool is_last = (l + 1 == num_layers);
    for (int j = 0; j < d_out; ++j) {
      float acc = b[j];
      for (int i = 0; i < d_in; ++i) {
        acc += buf_a[i] * W[i * d_out + j];
      }
      buf_b[j] = is_last ? acc : std::tanh(acc);
    }
    for (int j = 0; j < d_out; ++j) buf_a[j] = buf_b[j];
  }
  int out_dim = layer_sizes.back();
  for (int o = 0; o < out_dim; ++o) out_act[o] = buf_a[o];
}

inline void eval_neat_cpu(
    const float* bias_p,
    const int32_t* act_p,
    const int32_t* ncnt_p,
    const int32_t* estart_p,
    const int32_t* eend_p,
    const int32_t* esrc_p,
    const float* ew_p,
    int p_idx,
    int n_in,
    int n_out,
    int max_n,
    int max_c,
    const float* in_obs,
    float* out_act) {
  float act[128];
  int n_total = ncnt_p[p_idx];
  int n_base = p_idx * max_n;
  int e_base = p_idx * max_c;
  for (int i = 0; i < n_in; ++i) act[i] = in_obs[i];
  for (int n = n_in; n < n_total; ++n) {
    float sum = bias_p[n_base + n];
    int e0 = estart_p[n_base + n];
    int e1 = eend_p[n_base + n];
    for (int e = e0; e < e1; ++e) {
      sum += ew_p[e_base + e] * act[esrc_p[e_base + e]];
    }
    act[n] = apply_neat_act_cpu(sum, act_p[n_base + n]);
  }
  int out_start = n_total - n_out;
  for (int o = 0; o < n_out; ++o) out_act[o] = act[out_start + o];
}

// Pack layer sizes into fixed 6-int array: [num_layers, L0, L1, L2, L3, L4]
inline std::vector<int32_t> pack_layer_meta(const std::vector<int>& layer_sizes) {
  std::vector<int32_t> lm(6, 0);
  lm[0] = static_cast<int32_t>(layer_sizes.size() - 1);
  for (size_t i = 0; i < layer_sizes.size(); ++i) {
    lm[1 + i] = static_cast<int32_t>(layer_sizes[i]);
  }
  return lm;
}

// ============================================================================
// Shared CPU Physics Helpers (exact mirror of Metal kernel math!)
// ============================================================================

inline void maze_sense_cpu(
    float x,
    float y,
    float heading,
    const float* walls,
    int num_walls,
    float goal_x,
    float goal_y,
    float sensor_range,
    float* obs10) {
  static constexpr float kRayAngles[6] = {
      -1.57079633f, -0.78539816f, -0.26179939f, 0.26179939f, 0.78539816f, 1.57079633f};
  for (int r = 0; r < 6; ++r) {
    float ang = heading + kRayAngles[r];
    float dx = std::cos(ang);
    float dy = std::sin(ang);
    float best_t = sensor_range;
    for (int w = 0; w < num_walls; ++w) {
      float x1 = walls[w * 4 + 0];
      float y1 = walls[w * 4 + 1];
      float x2 = walls[w * 4 + 2];
      float y2 = walls[w * 4 + 3];
      float sx = x2 - x1;
      float sy = y2 - y1;
      float denom = dx * sy - dy * sx;
      if (std::abs(denom) > 1e-7f) {
        float qx = x1 - x;
        float qy = y1 - y;
        float t = (qx * sy - qy * sx) / denom;
        float u = (qx * dy - qy * dx) / denom;
        if (t >= 0.0f && u >= 0.0f && u <= 1.0f && t < best_t) {
          best_t = t;
        }
      }
    }
    obs10[r] = best_t / sensor_range;
  }

  float rel = std::atan2(goal_y - y, goal_x - x) - heading;
  while (rel > kPi) rel -= 2.0f * kPi;
  while (rel < -kPi) rel += 2.0f * kPi;
  obs10[6] = (std::abs(rel) <= 0.78539816f) ? 1.0f : 0.0f;                     // front
  obs10[7] = (rel > 0.78539816f && rel <= 2.35619449f) ? 1.0f : 0.0f;          // left
  obs10[8] = (std::abs(rel) > 2.35619449f) ? 1.0f : 0.0f;                      // back
  obs10[9] = (rel < -0.78539816f && rel >= -2.35619449f) ? 1.0f : 0.0f;        // right
}

inline void maze_step_cpu(
    float& x,
    float& y,
    float& heading,
    float a0,
    float a1,
    const float* walls,
    int num_walls,
    float robot_radius) {
  float v = 0.005f + 0.009f * std::tanh(a0);  // in [-0.004, +0.014]
  float omega = 0.14f * std::tanh(a1);
  heading += omega;
  if (heading > kPi) heading -= 2.0f * kPi;
  if (heading < -kPi) heading += 2.0f * kPi;

  float nx = x + v * std::cos(heading);
  float ny = y + v * std::sin(heading);

  // Two circle-vs-segment collision pushout passes (smooth sliding, zero wall tunneling)
  for (int iter = 0; iter < 2; ++iter) {
    for (int w = 0; w < num_walls; ++w) {
      float x1 = walls[w * 4 + 0];
      float y1 = walls[w * 4 + 1];
      float x2 = walls[w * 4 + 2];
      float y2 = walls[w * 4 + 3];
      float sx = x2 - x1;
      float sy = y2 - y1;
      float len2 = sx * sx + sy * sy + 1e-12f;
      float u = clampf(((nx - x1) * sx + (ny - y1) * sy) / len2, 0.0f, 1.0f);
      float cx = x1 + u * sx;
      float cy = y1 + u * sy;
      float px = nx - cx;
      float py = ny - cy;
      float d2 = px * px + py * py;
      if (d2 < robot_radius * robot_radius) {
        float d = std::sqrt(d2 + 1e-12f);
        float push = robot_radius - d;
        nx += (px / d) * push;
        ny += (py / d) * push;
      }
    }
  }
  x = clampf(nx, robot_radius, 1.0f - robot_radius);
  y = clampf(ny, robot_radius, 1.0f - robot_radius);
}

struct WalkerStateCPU {
  float x = 0.0f, y = 0.78f, th = 0.0f;
  float vx = 0.0f, vy = 0.0f, om = 0.0f;
  float phi[2] = {0.15f, -0.15f};
  float dphi[2] = {0.0f, 0.0f};
  float psi[2] = {-0.35f, -0.35f};
  float dpsi[2] = {0.0f, 0.0f};
  float contact[2] = {0.0f, 0.0f};
};

inline void walker_kinematics_cpu(const WalkerStateCPU& s, float kp[12]) {
  const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
  float ct = std::cos(s.th), st = std::sin(s.th);
  for (int l = 0; l < 2; ++l) {
    float sign = (l == 0) ? -1.0f : 1.0f;
    float hx = s.x + sign * Lt * ct;
    float hy = s.y + sign * Lt * st;
    float a = s.th - kHalfPi + s.phi[l];
    float kx = hx + L1 * std::cos(a);
    float ky = hy + L1 * std::sin(a);
    float b = a + s.psi[l];
    float fx = kx + L2 * std::cos(b);
    float fy = ky + L2 * std::sin(b);
    kp[l * 6 + 0] = hx;
    kp[l * 6 + 1] = hy;
    kp[l * 6 + 2] = kx;
    kp[l * 6 + 3] = ky;
    kp[l * 6 + 4] = fx;
    kp[l * 6 + 5] = fy;
  }
}

inline void walker_obs_cpu(const WalkerStateCPU& s, float obs[16]) {
  obs[0] = s.y - 0.75f;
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
}

inline bool walker_step_cpu(WalkerStateCPU& s, const float act[4], float& step_reward) {
  const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
  const float M = 4.0f, It = 0.65f, I_hip = 0.20f, I_knee = 0.12f;
  const float G = 9.81f, dt_sub = 0.0025f;
  const float kg = 550.0f, cg = 28.0f, mu = 1.25f, cf = 55.0f;
  const float dj = 0.85f;

  float u[4];
  for (int i = 0; i < 4; ++i) u[i] = std::tanh(act[i]);
  float tau_hip[2] = {32.0f * u[0], 32.0f * u[2]};
  float tau_knee[2] = {24.0f * u[1], 24.0f * u[3]};

  float prev_x = s.x;
  s.contact[0] = 0.0f;
  s.contact[1] = 0.0f;

  for (int sub = 0; sub < 8; ++sub) {
    float ct = std::cos(s.th), st = std::sin(s.th);
    float Fx = -0.25f * s.vx;
    float Fy = -M * G - 0.25f * s.vy;
    float Tau_t = -0.6f * s.om;
    float Tau_phi[2] = {tau_hip[0] - dj * s.dphi[0], tau_hip[1] - dj * s.dphi[1]};
    float Tau_psi[2] = {tau_knee[0] - dj * s.dpsi[0], tau_knee[1] - dj * s.dpsi[1]};

    // Newton's 3rd law internal motor reaction torques
    Tau_t -= (tau_hip[0] + tau_hip[1]);
    Tau_phi[0] -= tau_knee[0];
    Tau_phi[1] -= tau_knee[1];

    // Exact J^T F ground contact on both feet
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

      if (fy_p < 0.0f) {
        s.contact[l] = 1.0f;
        float rx = fx_p - s.x, ry = fy_p - s.y;
        float l1x = fx_p - hx, l1y = fy_p - hy;
        float l2x = fx_p - kx, l2y = fy_p - ky;

        float vfx = s.vx - ry * s.om - l1y * s.dphi[l] - l2y * s.dpsi[l];
        float vfy = s.vy + rx * s.om + l1x * s.dphi[l] + l2x * s.dpsi[l];

        float fn = std::max(0.0f, -kg * fy_p - cg * vfy);
        float ft = clampf(-cf * vfx, -mu * fn, mu * fn);

        Fx += ft;
        Fy += fn;
        Tau_t += (-ry * ft + rx * fn);
        Tau_phi[l] += (-l1y * ft + l1x * fn);
        Tau_psi[l] += (-l2y * ft + l2x * fn);
      }

      // Soft+hard joint limit stops
      if (s.phi[l] > 1.10f) Tau_phi[l] -= 180.0f * (s.phi[l] - 1.10f) + 8.0f * s.dphi[l];
      if (s.phi[l] < -1.10f) Tau_phi[l] -= 180.0f * (s.phi[l] + 1.10f) + 8.0f * s.dphi[l];
      if (s.psi[l] > 0.20f) Tau_psi[l] -= 180.0f * (s.psi[l] - 0.20f) + 6.0f * s.dpsi[l];
      if (s.psi[l] < -1.30f) Tau_psi[l] -= 180.0f * (s.psi[l] + 1.30f) + 6.0f * s.dpsi[l];

      // Torso end bumper ground contact so torso never tunnels floor
      if (hy < 0.08f) {
        float pen = 0.08f - hy;
        float vhx = s.vx - (hy - s.y) * s.om;
        float vhy = s.vy + (hx - s.x) * s.om;
        float fn_h = std::max(0.0f, 600.0f * pen - 35.0f * vhy);
        float ft_h = clampf(-80.0f * vhx, -0.8f * fn_h, 0.8f * fn_h);
        Fx += ft_h;
        Fy += fn_h;
        Tau_t += (-(hy - s.y) * ft_h + (hx - s.x) * fn_h);
      }
    }

    // Semi-implicit Euler integration with velocity safety bounds
    s.vx = clampf(s.vx + dt_sub * (Fx / M), -12.0f, 12.0f);
    s.vy = clampf(s.vy + dt_sub * (Fy / M), -12.0f, 12.0f);
    s.om = clampf(s.om + dt_sub * (Tau_t / It), -15.0f, 15.0f);
    s.x += dt_sub * s.vx;
    s.y = std::max(0.05f, s.y + dt_sub * s.vy);
    s.th += dt_sub * s.om;

    for (int l = 0; l < 2; ++l) {
      s.dphi[l] = clampf(s.dphi[l] + dt_sub * (Tau_phi[l] / I_hip), -18.0f, 18.0f);
      s.dpsi[l] = clampf(s.dpsi[l] + dt_sub * (Tau_psi[l] / I_knee), -20.0f, 20.0f);
      s.phi[l] += dt_sub * s.dphi[l];
      s.psi[l] += dt_sub * s.dpsi[l];
      if (s.phi[l] > 1.18f) { s.phi[l] = 1.18f; if (s.dphi[l] > 0.0f) s.dphi[l] = 0.0f; }
      if (s.phi[l] < -1.18f) { s.phi[l] = -1.18f; if (s.dphi[l] < 0.0f) s.dphi[l] = 0.0f; }
      if (s.psi[l] > 0.28f) { s.psi[l] = 0.28f; if (s.dpsi[l] > 0.0f) s.dpsi[l] = 0.0f; }
      if (s.psi[l] < -1.38f) { s.psi[l] = -1.38f; if (s.dpsi[l] < 0.0f) s.dpsi[l] = 0.0f; }
    }
  }

  float dx = s.x - prev_x;
  float ctrl_cost = 0.0015f * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]);
  bool fell = (std::abs(s.th) > 1.35f) || (s.y < 0.22f);
  step_reward = dx + (fell ? -0.5f : 0.002f) - ctrl_cost;
  return fell;
}

// ============================================================================
// Reusable Metal Shading Language (MSL) Snippets for MLP + NEAT Evaluation
// ============================================================================

// Shared MSL header string for arbitrary-depth MLP (1..4 layers, MAX_W template)
static const char* kMslMlpEvalFn = R"(
  int n_layers = layer_meta[0];
  float buf_a[MAX_W];
  float buf_b[MAX_W];
  int d0 = layer_meta[1];
  for (int i = 0; i < d0; ++i) buf_a[i] = obs[i];
  uint w_off = 0;
  for (int l = 0; l < n_layers; ++l) {
    int d_in = layer_meta[1 + l];
    int d_out = layer_meta[2 + l];
    device const float* W = p_row + w_off;
    w_off += uint(d_in * d_out);
    device const float* b = p_row + w_off;
    w_off += uint(d_out);
    bool is_last = (l + 1 == n_layers);
    for (int j = 0; j < d_out; ++j) {
      float acc = b[j];
      for (int i = 0; i < d_in; ++i) {
        acc += buf_a[i] * W[i * d_out + j];
      }
      buf_b[j] = is_last ? acc : metal::tanh(acc);
    }
    for (int j = 0; j < d_out; ++j) buf_a[j] = buf_b[j];
  }
)";

// Shared MSL block for NEAT CSR forward pass (MAX_N template)
static const char* kMslNeatEvalFn = R"(
  float nact[MAX_N];
  for (uint i = 0; i < n_in; ++i) nact[i] = obs[i];
  for (uint n = n_in; n < n_total; ++n) {
    float sum = node_bias[n_base + n];
    int e0 = edge_start[n_base + n];
    int e1 = edge_end[n_base + n];
    for (int e = e0; e < e1; ++e) {
      sum += edge_weight[e_base + e] * nact[edge_src[e_base + e]];
    }
    int ak = node_act[n_base + n];
    if (ak == 1) {
      nact[n] = metal::tanh(sum);
    } else if (ak == 2) {
      nact[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
    } else if (ak == 3) {
      nact[n] = sum > 0.0f ? sum : 0.0f;
    } else if (ak == 4) {
      nact[n] = metal::sin(3.14159265358979323846f * sum);
    } else if (ak == 5) {
      nact[n] = metal::exp(-sum * sum);
    } else if (ak == 6) {
      nact[n] = metal::abs(sum);
    } else if (ak == 7) {
      nact[n] = metal::cos(3.14159265358979323846f * sum);
    } else if (ak == 8) {
      float sq = sum * sum;
      nact[n] = sq > 16.0f ? 16.0f : sq;
    } else if (ak == 9) {
      nact[n] = sum > 0.0f ? 1.0f : -1.0f;
    } else if (ak == 10) {
      float h = 1.0f - metal::abs(sum);
      nact[n] = h > 0.0f ? h : 0.0f;
    } else {
      nact[n] = sum;
    }
  }
)";

// ============================================================================
// Metal Kernel Launchers
// ============================================================================

std::pair<mx::array, mx::array> metal_maze_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& walls,
    const MazeSpec& maze,
    int max_steps) {
  int P = params.shape(0);
  int W = walls.shape(0);
  int stride = params.shape(1);
  auto fparams = mx::array(
      {maze.start_x, maze.start_y, maze.start_heading, maze.goal_x, maze.goal_y,
       maze.goal_radius, maze.robot_radius, maze.sensor_range},
      mx::float32);

  // Coalesced zero-spill fast path for 2-layer [10, H, 2] MLPs (saturates Metal SIMD + SRAM wall cache!)
  if (layer_sizes.size() == 3 && W <= 64) {
    static const auto fast_kernel = mx::fast::metal_kernel(
        "mane_maze_robot_mlp2_coal",
        {"params_t", "walls", "meta", "fparams"},
        {"fitness_out", "final_xy"},
        R"(
          uint p = thread_position_in_grid.x;
          uint P = uint(meta[0]);
          uint W = uint(meta[1]);
          uint H = uint(meta[2]);
          int max_steps = meta[3];

          threadgroup float tg_w[256];
          uint lid = thread_position_in_threadgroup.x;
          uint tgs = threads_per_threadgroup.x;
          uint w4 = W * 4;
          for (uint k = lid; k < w4; k += tgs) tg_w[k] = walls[k];
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (p >= P) return;

          float x = fparams[0];
          float y = fparams[1];
          float heading = fparams[2];
          float gx = fparams[3];
          float gy = fparams[4];
          float goal_r = fparams[5];
          float rob_r = fparams[6];
          float s_range = fparams[7];
          float inv_sr = 1.0f / s_range;
          float rob_r2 = rob_r * rob_r;

          float start_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y)) + 1e-6f;
          bool reached = false;
          int goal_step = max_steps;
          const float PI = 3.14159265358979323846f;
          const float b2_0 = params_t[(13 * H + 0) * P + p];
          const float b2_1 = params_t[(13 * H + 1) * P + p];
          const float ray_ang[6] = {-1.57079633f, -0.78539816f, -0.26179939f, 0.26179939f, 0.78539816f, 1.57079633f};

          for (int t = 0; t < max_steps; ++t) {
            float o0, o1, o2, o3, o4, o5;
            for (int r = 0; r < 6; ++r) {
              float ang = heading + ray_ang[r];
              float dx = metal::fast::cos(ang);
              float dy = metal::fast::sin(ang);
              float best_t = s_range;
              for (uint w = 0; w < W; ++w) {
                float x1 = tg_w[w * 4 + 0], y1 = tg_w[w * 4 + 1];
                float x2 = tg_w[w * 4 + 2], y2 = tg_w[w * 4 + 3];
                float sx = x2 - x1, sy = y2 - y1;
                float denom = dx * sy - dy * sx;
                if (metal::abs(denom) > 1e-7f) {
                  float inv_d = 1.0f / denom;
                  float qx = x1 - x, qy = y1 - y;
                  float tt = (qx * sy - qy * sx) * inv_d;
                  float uu = (qx * dy - qy * dx) * inv_d;
                  if (tt >= 0.0f && uu >= 0.0f && uu <= 1.0f && tt < best_t) best_t = tt;
                }
              }
              float val = best_t * inv_sr;
              if (r == 0) o0 = val; else if (r == 1) o1 = val; else if (r == 2) o2 = val;
              else if (r == 3) o3 = val; else if (r == 4) o4 = val; else o5 = val;
            }
            float rel = metal::atan2(gy - y, gx - x) - heading;
            if (rel > PI) rel -= 2.0f * PI;
            if (rel < -PI) rel += 2.0f * PI;
            float o6 = (metal::abs(rel) <= 0.78539816f) ? 1.0f : 0.0f;
            float o7 = (rel > 0.78539816f && rel <= 2.35619449f) ? 1.0f : 0.0f;
            float o8 = (metal::abs(rel) > 2.35619449f) ? 1.0f : 0.0f;
            float o9 = (rel < -0.78539816f && rel >= -2.35619449f) ? 1.0f : 0.0f;

            // Zero-spill coalesced 2-layer MLP evaluation purely in registers!
            float a0 = b2_0;
            float a1 = b2_1;
            for (uint j = 0; j < H; ++j) {
              float pre = params_t[(10 * H + j) * P + p]
                        + o0 * params_t[(0 * H + j) * P + p]
                        + o1 * params_t[(1 * H + j) * P + p]
                        + o2 * params_t[(2 * H + j) * P + p]
                        + o3 * params_t[(3 * H + j) * P + p]
                        + o4 * params_t[(4 * H + j) * P + p]
                        + o5 * params_t[(5 * H + j) * P + p]
                        + o6 * params_t[(6 * H + j) * P + p]
                        + o7 * params_t[(7 * H + j) * P + p]
                        + o8 * params_t[(8 * H + j) * P + p]
                        + o9 * params_t[(9 * H + j) * P + p];
              float h = metal::fast::tanh(pre);
              a0 += h * params_t[(11 * H + 2 * j + 0) * P + p];
              a1 += h * params_t[(11 * H + 2 * j + 1) * P + p];
            }

            float v = 0.005f + 0.009f * metal::fast::tanh(a0);
            float om = 0.14f * metal::fast::tanh(a1);
            heading += om;
            if (heading > PI) heading -= 2.0f * PI;
            if (heading < -PI) heading += 2.0f * PI;
            float nx = x + v * metal::fast::cos(heading);
            float ny = y + v * metal::fast::sin(heading);
            for (int iter = 0; iter < 2; ++iter) {
              for (uint w = 0; w < W; ++w) {
                float x1 = tg_w[w * 4 + 0], y1 = tg_w[w * 4 + 1];
                float x2 = tg_w[w * 4 + 2], y2 = tg_w[w * 4 + 3];
                float sx = x2 - x1, sy = y2 - y1;
                float len2 = sx * sx + sy * sy + 1e-12f;
                float u = metal::clamp(((nx - x1) * sx + (ny - y1) * sy) / len2, 0.0f, 1.0f);
                float cx = x1 + u * sx, cy = y1 + u * sy;
                float px = nx - cx, py = ny - cy;
                float d2 = px * px + py * py;
                if (d2 < rob_r2) {
                  float d = metal::sqrt(d2 + 1e-12f);
                  float push = rob_r - d;
                  nx += (px / d) * push;
                  ny += (py / d) * push;
                }
              }
            }
            x = metal::clamp(nx, rob_r, 1.0f - rob_r);
            y = metal::clamp(ny, rob_r, 1.0f - rob_r);
            float gd2 = (gx - x) * (gx - x) + (gy - y) * (gy - y);
            if (gd2 <= goal_r * goal_r) {
              reached = true;
              goal_step = t + 1;
              break;
            }
          }
          float final_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
          float fit = 1.0f - final_d / start_d;
          if (reached) {
            fit += 1.0f + 0.5f * (1.0f - float(goal_step) / float(max_steps));
          }
          fitness_out[p] = fit;
          final_xy[p * 2 + 0] = x;
          final_xy[p * 2 + 1] = y;
        )");

    int H = layer_sizes[1];
    auto params_t = mx::contiguous(mx::transpose(mx::astype(params, mx::float32)));
    auto meta = mx::array({P, W, H, max_steps}, mx::int32);
    int tg = kernels::pick_threadgroup_x(P);
    int grid_x = ((P + tg - 1) / tg) * tg;
    auto outs = fast_kernel(
        {params_t, walls, meta, fparams},
        {{P}, {P, 2}},
        {mx::float32, mx::float32},
        {grid_x, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        mx::default_device());
    return {outs[0], outs[1]};
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_maze_robot_mlp_t",
      {"params", "walls", "layer_meta", "meta", "fparams"},
      {"fitness_out", "final_xy"},
      std::string(R"(
        uint p = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint W = uint(meta[1]);
        uint stride = uint(meta[2]);
        int max_steps = meta[3];
        if (p >= P) return;

        device const float* p_row = params + p * stride;
        float x = fparams[0];
        float y = fparams[1];
        float heading = fparams[2];
        float gx = fparams[3];
        float gy = fparams[4];
        float goal_r = fparams[5];
        float rob_r = fparams[6];
        float s_range = fparams[7];

        float start_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y)) + 1e-6f;
        bool reached = false;
        int goal_step = max_steps;
        const float PI = 3.14159265358979323846f;
        const float ray_ang[6] = {-1.57079633f, -0.78539816f, -0.26179939f, 0.26179939f, 0.78539816f, 1.57079633f};

        for (int t = 0; t < max_steps; ++t) {
          float obs[10];
          for (int r = 0; r < 6; ++r) {
            float ang = heading + ray_ang[r];
            float dx = metal::fast::cos(ang);
            float dy = metal::fast::sin(ang);
            float best_t = s_range;
            for (uint w = 0; w < W; ++w) {
              float x1 = walls[w * 4 + 0], y1 = walls[w * 4 + 1];
              float x2 = walls[w * 4 + 2], y2 = walls[w * 4 + 3];
              float sx = x2 - x1, sy = y2 - y1;
              float denom = dx * sy - dy * sx;
              if (metal::abs(denom) > 1e-7f) {
                float qx = x1 - x, qy = y1 - y;
                float tt = (qx * sy - qy * sx) / denom;
                float uu = (qx * dy - qy * dx) / denom;
                if (tt >= 0.0f && uu >= 0.0f && uu <= 1.0f && tt < best_t) best_t = tt;
              }
            }
            obs[r] = best_t / s_range;
          }
          float rel = metal::atan2(gy - y, gx - x) - heading;
          while (rel > PI) rel -= 2.0f * PI;
          while (rel < -PI) rel += 2.0f * PI;
          obs[6] = (metal::abs(rel) <= 0.78539816f) ? 1.0f : 0.0f;
          obs[7] = (rel > 0.78539816f && rel <= 2.35619449f) ? 1.0f : 0.0f;
          obs[8] = (metal::abs(rel) > 2.35619449f) ? 1.0f : 0.0f;
          obs[9] = (rel < -0.78539816f && rel >= -2.35619449f) ? 1.0f : 0.0f;
      )") + kMslMlpEvalFn + R"(
          float v = 0.005f + 0.009f * metal::fast::tanh(buf_a[0]);
          float om = 0.14f * metal::fast::tanh(buf_a[1]);
          heading += om;
          if (heading > PI) heading -= 2.0f * PI;
          if (heading < -PI) heading += 2.0f * PI;
          float nx = x + v * metal::fast::cos(heading);
          float ny = y + v * metal::fast::sin(heading);
          for (int iter = 0; iter < 2; ++iter) {
            for (uint w = 0; w < W; ++w) {
              float x1 = walls[w * 4 + 0], y1 = walls[w * 4 + 1];
              float x2 = walls[w * 4 + 2], y2 = walls[w * 4 + 3];
              float sx = x2 - x1, sy = y2 - y1;
              float len2 = sx * sx + sy * sy + 1e-12f;
              float u = metal::clamp(((nx - x1) * sx + (ny - y1) * sy) / len2, 0.0f, 1.0f);
              float cx = x1 + u * sx, cy = y1 + u * sy;
              float px = nx - cx, py = ny - cy;
              float d2 = px * px + py * py;
              if (d2 < rob_r * rob_r) {
                float d = metal::sqrt(d2 + 1e-12f);
                float push = rob_r - d;
                nx += (px / d) * push;
                ny += (py / d) * push;
              }
            }
          }
          x = metal::clamp(nx, rob_r, 1.0f - rob_r);
          y = metal::clamp(ny, rob_r, 1.0f - rob_r);
          float gd = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
          if (gd <= goal_r) {
            reached = true;
            goal_step = t + 1;
            break;
          }
        }
        float final_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
        float fit = 1.0f - final_d / start_d;
        if (reached) {
          fit += 1.0f + 0.5f * (1.0f - float(goal_step) / float(max_steps));
        }
        fitness_out[p] = fit;
        final_xy[p * 2 + 0] = x;
        final_xy[p * 2 + 1] = y;
      )");

  int bucket = pick_mlp_width_bucket(layer_sizes);
  auto lm_vec = pack_layer_meta(layer_sizes);
  auto layer_meta = mx::array(lm_vec.data(), {6}, mx::int32);
  auto meta = mx::array({P, W, stride, max_steps}, mx::int32);
  int tg = kernels::pick_threadgroup_x(P);
  auto outs = kernel(
      {mx::contiguous(mx::astype(params, mx::float32)), walls, layer_meta, meta, fparams},
      {{P}, {P, 2}},
      {mx::float32, mx::float32},
      {P, 1, 1},
      {tg, 1, 1},
      {{"MAX_W", bucket}},
      std::nullopt,
      false,
      mx::default_device());
  return {outs[0], outs[1]};
}

std::pair<mx::array, mx::array> metal_maze_rollout_neat(
    const NeatBatch& batch,
    const mx::array& walls,
    const MazeSpec& maze,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_maze_robot_neat_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight",
       "walls", "meta", "fparams"},
      {"fitness_out", "final_xy"},
      std::string(R"(
        uint p = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint W = uint(meta[1]);
        uint max_n = uint(meta[2]);
        uint max_c = uint(meta[3]);
        int max_steps = meta[4];
        if (p >= P) return;

        uint n_in = 10;
        uint n_out = 2;
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;
        uint out_start = n_total - n_out;

        float x = fparams[0], y = fparams[1], heading = fparams[2];
        float gx = fparams[3], gy = fparams[4];
        float goal_r = fparams[5], rob_r = fparams[6], s_range = fparams[7];

        float start_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y)) + 1e-6f;
        bool reached = false;
        int goal_step = max_steps;
        const float PI = 3.14159265358979323846f;
        const float ray_ang[6] = {-1.57079633f, -0.78539816f, -0.26179939f, 0.26179939f, 0.78539816f, 1.57079633f};

        for (int t = 0; t < max_steps; ++t) {
          float obs[10];
          for (int r = 0; r < 6; ++r) {
            float ang = heading + ray_ang[r];
            float dx = metal::cos(ang), dy = metal::sin(ang);
            float best_t = s_range;
            for (uint w = 0; w < W; ++w) {
              float x1 = walls[w * 4 + 0], y1 = walls[w * 4 + 1];
              float x2 = walls[w * 4 + 2], y2 = walls[w * 4 + 3];
              float sx = x2 - x1, sy = y2 - y1;
              float denom = dx * sy - dy * sx;
              if (metal::abs(denom) > 1e-7f) {
                float qx = x1 - x, qy = y1 - y;
                float tt = (qx * sy - qy * sx) / denom;
                float uu = (qx * dy - qy * dx) / denom;
                if (tt >= 0.0f && uu >= 0.0f && uu <= 1.0f && tt < best_t) best_t = tt;
              }
            }
            obs[r] = best_t / s_range;
          }
          float rel = metal::atan2(gy - y, gx - x) - heading;
          while (rel > PI) rel -= 2.0f * PI;
          while (rel < -PI) rel += 2.0f * PI;
          obs[6] = (metal::abs(rel) <= 0.78539816f) ? 1.0f : 0.0f;
          obs[7] = (rel > 0.78539816f && rel <= 2.35619449f) ? 1.0f : 0.0f;
          obs[8] = (metal::abs(rel) > 2.35619449f) ? 1.0f : 0.0f;
          obs[9] = (rel < -0.78539816f && rel >= -2.35619449f) ? 1.0f : 0.0f;
      )") + kMslNeatEvalFn + R"(
          float v = 0.005f + 0.009f * metal::tanh(nact[out_start]);
          float om = 0.14f * metal::tanh(nact[out_start + 1]);
          heading += om;
          if (heading > PI) heading -= 2.0f * PI;
          if (heading < -PI) heading += 2.0f * PI;
          float nx = x + v * metal::cos(heading);
          float ny = y + v * metal::sin(heading);
          for (int iter = 0; iter < 2; ++iter) {
            for (uint w = 0; w < W; ++w) {
              float x1 = walls[w * 4 + 0], y1 = walls[w * 4 + 1];
              float x2 = walls[w * 4 + 2], y2 = walls[w * 4 + 3];
              float sx = x2 - x1, sy = y2 - y1;
              float len2 = sx * sx + sy * sy + 1e-12f;
              float u = metal::clamp(((nx - x1) * sx + (ny - y1) * sy) / len2, 0.0f, 1.0f);
              float cx = x1 + u * sx, cy = y1 + u * sy;
              float px = nx - cx, py = ny - cy;
              float d2 = px * px + py * py;
              if (d2 < rob_r * rob_r) {
                float d = metal::sqrt(d2 + 1e-12f);
                float push = rob_r - d;
                nx += (px / d) * push;
                ny += (py / d) * push;
              }
            }
          }
          x = metal::clamp(nx, rob_r, 1.0f - rob_r);
          y = metal::clamp(ny, rob_r, 1.0f - rob_r);
          float gd = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
          if (gd <= goal_r) {
            reached = true;
            goal_step = t + 1;
            break;
          }
        }
        float final_d = metal::sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y));
        float fit = 1.0f - final_d / start_d;
        if (reached) {
          fit += 1.0f + 0.5f * (1.0f - float(goal_step) / float(max_steps));
        }
        fitness_out[p] = fit;
        final_xy[p * 2 + 0] = x;
        final_xy[p * 2 + 1] = y;
      )");

  int P = batch.popsize;
  int W = walls.shape(0);
  int bucket = kernels::pick_neat_max_n_bucket(batch.max_nodes);
  auto meta = mx::array({P, W, batch.max_nodes, batch.max_conns, max_steps}, mx::int32);
  auto fparams = mx::array(
      {maze.start_x, maze.start_y, maze.start_heading, maze.goal_x, maze.goal_y,
       maze.goal_radius, maze.robot_radius, maze.sensor_range},
      mx::float32);
  int tg = kernels::pick_threadgroup_x(P);
  auto outs = kernel(
      {batch.node_bias, batch.node_act, batch.node_count, batch.edge_start, batch.edge_end,
       batch.edge_src, batch.edge_weight, walls, meta, fparams},
      {{P}, {P, 2}},
      {mx::float32, mx::float32},
      {P, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device());
  return {outs[0], outs[1]};
}

static const char* kMslWalkerPhysicsStep = R"(
  float u0 = metal::fast::tanh(a0), u1 = metal::fast::tanh(a1), u2 = metal::fast::tanh(a2), u3 = metal::fast::tanh(a3);
  float tau_hip0 = 32.0f * u0, tau_hip1 = 32.0f * u2;
  float tau_knee0 = 24.0f * u1, tau_knee1 = 24.0f * u3;
  float prev_x = wx;
  c0 = 0.0f; c1 = 0.0f;

  const float Lt = 0.50f, L1 = 0.42f, L2 = 0.40f;
  const float M = 4.0f, It = 0.65f, I_hip = 0.20f, I_knee = 0.12f;
  const float G = 9.81f, dt_sub = 0.0025f, HALF_PI = 1.5707963267948966f;
  const float kg = 550.0f, cg = 28.0f, mu = 1.25f, cf = 55.0f, dj = 0.85f;

  for (int sub = 0; sub < 8; ++sub) {
    float ct = metal::fast::cos(wth), st = metal::fast::sin(wth);
    float Fx = -0.25f * wvx;
    float Fy = -M * G - 0.25f * wvy;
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

      float tp_add = 0.0f, ts_add = 0.0f;
      if (fyp < 0.0f) {
        if (l == 0) c0 = 1.0f; else c1 = 1.0f;
        float rx = fxp - wx, ry = fyp - wy;
        float l1x = fxp - hx, l1y = fyp - hy;
        float l2x = fxp - kx, l2y = fyp - ky;
        float vfx = wvx - ry * wom - l1y * dph - l2y * dps;
        float vfy = wvy + rx * wom + l1x * dph + l2x * dps;
        float fn = metal::max(0.0f, -kg * fyp - cg * vfy);
        float ft = metal::clamp(-cf * vfx, -mu * fn, mu * fn);
        Fx += ft; Fy += fn;
        Tau_t += (-ry * ft + rx * fn);
        tp_add += (-l1y * ft + l1x * fn);
        ts_add += (-l2y * ft + l2x * fn);
      }
      if (ph > 1.10f) tp_add -= 180.0f * (ph - 1.10f) + 8.0f * dph;
      if (ph < -1.10f) tp_add -= 180.0f * (ph + 1.10f) + 8.0f * dph;
      if (ps > 0.20f) ts_add -= 180.0f * (ps - 0.20f) + 6.0f * dps;
      if (ps < -1.30f) ts_add -= 180.0f * (ps + 1.30f) + 6.0f * dps;
      if (l == 0) { Tphi0 += tp_add; Tpsi0 += ts_add; }
      else { Tphi1 += tp_add; Tpsi1 += ts_add; }

      if (hy < 0.08f) {
        float pen = 0.08f - hy;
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
    wy = metal::max(0.05f, wy + dt_sub * wvy);
    wth += dt_sub * wom;

    dphi0 = metal::clamp(dphi0 + dt_sub * (Tphi0 / I_hip), -18.0f, 18.0f);
    dphi1 = metal::clamp(dphi1 + dt_sub * (Tphi1 / I_hip), -18.0f, 18.0f);
    dpsi0 = metal::clamp(dpsi0 + dt_sub * (Tpsi0 / I_knee), -20.0f, 20.0f);
    dpsi1 = metal::clamp(dpsi1 + dt_sub * (Tpsi1 / I_knee), -20.0f, 20.0f);
    phi0 += dt_sub * dphi0; phi1 += dt_sub * dphi1;
    psi0 += dt_sub * dpsi0; psi1 += dt_sub * dpsi1;
    if (phi0 > 1.18f) { phi0 = 1.18f; if (dphi0 > 0.0f) dphi0 = 0.0f; }
    if (phi0 < -1.18f) { phi0 = -1.18f; if (dphi0 < 0.0f) dphi0 = 0.0f; }
    if (phi1 > 1.18f) { phi1 = 1.18f; if (dphi1 > 0.0f) dphi1 = 0.0f; }
    if (phi1 < -1.18f) { phi1 = -1.18f; if (dphi1 < 0.0f) dphi1 = 0.0f; }
    if (psi0 > 0.28f) { psi0 = 0.28f; if (dpsi0 > 0.0f) dpsi0 = 0.0f; }
    if (psi0 < -1.38f) { psi0 = -1.38f; if (dpsi0 < 0.0f) dpsi0 = 0.0f; }
    if (psi1 > 0.28f) { psi1 = 0.28f; if (dpsi1 > 0.0f) dpsi1 = 0.0f; }
    if (psi1 < -1.38f) { psi1 = -1.38f; if (dpsi1 < 0.0f) dpsi1 = 0.0f; }
  }
  bool fell = (metal::abs(wth) > 1.35f) || (wy < 0.22f);
  ret += (wx - prev_x) + (fell ? -0.5f : 0.002f) - 0.0015f * (u0*u0 + u1*u1 + u2*u2 + u3*u3);
  if (fell) break;
)";

mx::array metal_walker_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& init_noise,
    int num_episodes,
    int max_steps) {
  int P = params.shape(0);
  int stride = params.shape(1);
  int total = kernels::checked_total_threads(P, num_episodes, 1, "planar_walker_rollout_mlp");

  // Coalesced zero-spill fast path for 2-layer [16, H, 4] MLPs (p = tid % P for 32-lane coalescing!)
  if (layer_sizes.size() == 3) {
    static const auto fast_kernel = mx::fast::metal_kernel(
        "mane_planar_walker_mlp2_coal",
        {"params_t", "init_noise", "meta"},
        {"ep_returns"},
        std::string(R"(
          uint tid = thread_position_in_grid.x;
          uint P = uint(meta[0]), E = uint(meta[1]), H = uint(meta[2]);
          int max_steps = meta[3];
          if (tid >= P * E) return;
          uint p = tid % P;
          uint e = tid / P;

          uint nb = e * 6;
          float wx = 0.0f, wy = 0.78f + init_noise[nb + 0];
          float wth = init_noise[nb + 1];
          float wvx = 0.0f, wvy = 0.0f, wom = 0.0f;
          float phi0 = 0.15f + init_noise[nb + 2], phi1 = -0.15f + init_noise[nb + 3];
          float psi0 = -0.35f + init_noise[nb + 4], psi1 = -0.35f + init_noise[nb + 5];
          float dphi0 = 0.0f, dphi1 = 0.0f, dpsi0 = 0.0f, dpsi1 = 0.0f;
          float c0 = 0.0f, c1 = 0.0f, ret = 0.0f;

          const float b2_0 = params_t[(21 * H + 0) * P + p];
          const float b2_1 = params_t[(21 * H + 1) * P + p];
          const float b2_2 = params_t[(21 * H + 2) * P + p];
          const float b2_3 = params_t[(21 * H + 3) * P + p];

          for (int t = 0; t < max_steps; ++t) {
            float o0 = wy - 0.75f, o1 = metal::fast::sin(wth), o2 = metal::fast::cos(wth);
            float o3 = metal::clamp(wvx * 0.2f, -3.0f, 3.0f);
            float o4 = metal::clamp(wvy * 0.2f, -3.0f, 3.0f);
            float o5 = metal::clamp(wom * 0.2f, -3.0f, 3.0f);
            float o6 = phi0, o7 = metal::clamp(dphi0 * 0.1f, -3.0f, 3.0f);
            float o8 = psi0, o9 = metal::clamp(dpsi0 * 0.1f, -3.0f, 3.0f), o10 = c0;
            float o11 = phi1, o12 = metal::clamp(dphi1 * 0.1f, -3.0f, 3.0f);
            float o13 = psi1, o14 = metal::clamp(dpsi1 * 0.1f, -3.0f, 3.0f), o15 = c1;

            float a0 = b2_0, a1 = b2_1, a2 = b2_2, a3 = b2_3;
            for (uint j = 0; j < H; ++j) {
              float pre = params_t[(16 * H + j) * P + p]
                        + o0 * params_t[(0 * H + j) * P + p]
                        + o1 * params_t[(1 * H + j) * P + p]
                        + o2 * params_t[(2 * H + j) * P + p]
                        + o3 * params_t[(3 * H + j) * P + p]
                        + o4 * params_t[(4 * H + j) * P + p]
                        + o5 * params_t[(5 * H + j) * P + p]
                        + o6 * params_t[(6 * H + j) * P + p]
                        + o7 * params_t[(7 * H + j) * P + p]
                        + o8 * params_t[(8 * H + j) * P + p]
                        + o9 * params_t[(9 * H + j) * P + p]
                        + o10 * params_t[(10 * H + j) * P + p]
                        + o11 * params_t[(11 * H + j) * P + p]
                        + o12 * params_t[(12 * H + j) * P + p]
                        + o13 * params_t[(13 * H + j) * P + p]
                        + o14 * params_t[(14 * H + j) * P + p]
                        + o15 * params_t[(15 * H + j) * P + p];
              float h = metal::fast::tanh(pre);
              uint w2b = 17 * H + 4 * j;
              a0 += h * params_t[(w2b + 0) * P + p];
              a1 += h * params_t[(w2b + 1) * P + p];
              a2 += h * params_t[(w2b + 2) * P + p];
              a3 += h * params_t[(w2b + 3) * P + p];
            }
        )") + kMslWalkerPhysicsStep + R"(
          }
          ep_returns[p * E + e] = ret;
        )");

    int H = layer_sizes[1];
    auto params_t = mx::contiguous(mx::transpose(mx::astype(params, mx::float32)));
    auto meta = mx::array({P, num_episodes, H, max_steps}, mx::int32);
    int tg = kernels::pick_threadgroup_x(total);
    return fast_kernel(
        {params_t, init_noise, meta},
        {{P, num_episodes}},
        {mx::float32},
        {total, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        mx::default_device())[0];
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_planar_walker_mlp_t",
      {"params", "init_noise", "layer_meta", "meta"},
      {"ep_returns"},
      std::string(R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), E = uint(meta[1]), stride = uint(meta[2]);
        int max_steps = meta[3];
        if (tid >= P * E) return;
        uint p = tid / E;
        uint e = tid % E;
        device const float* p_row = params + p * stride;

        uint nb = e * 6;
        float wx = 0.0f, wy = 0.78f + init_noise[nb + 0];
        float wth = init_noise[nb + 1];
        float wvx = 0.0f, wvy = 0.0f, wom = 0.0f;
        float phi0 = 0.15f + init_noise[nb + 2], phi1 = -0.15f + init_noise[nb + 3];
        float psi0 = -0.35f + init_noise[nb + 4], psi1 = -0.35f + init_noise[nb + 5];
        float dphi0 = 0.0f, dphi1 = 0.0f, dpsi0 = 0.0f, dpsi1 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, ret = 0.0f;

        for (int t = 0; t < max_steps; ++t) {
          float obs[16];
          obs[0] = wy - 0.75f; obs[1] = metal::fast::sin(wth); obs[2] = metal::fast::cos(wth);
          obs[3] = metal::clamp(wvx * 0.2f, -3.0f, 3.0f);
          obs[4] = metal::clamp(wvy * 0.2f, -3.0f, 3.0f);
          obs[5] = metal::clamp(wom * 0.2f, -3.0f, 3.0f);
          obs[6] = phi0; obs[7] = metal::clamp(dphi0 * 0.1f, -3.0f, 3.0f);
          obs[8] = psi0; obs[9] = metal::clamp(dpsi0 * 0.1f, -3.0f, 3.0f); obs[10] = c0;
          obs[11] = phi1; obs[12] = metal::clamp(dphi1 * 0.1f, -3.0f, 3.0f);
          obs[13] = psi1; obs[14] = metal::clamp(dpsi1 * 0.1f, -3.0f, 3.0f); obs[15] = c1;
      )") + kMslMlpEvalFn + R"(
          float a0 = buf_a[0], a1 = buf_a[1], a2 = buf_a[2], a3 = buf_a[3];
      )" + kMslWalkerPhysicsStep + R"(
        }
        ep_returns[tid] = ret;
      )");

  int bucket = pick_mlp_width_bucket(layer_sizes);
  auto lm_vec = pack_layer_meta(layer_sizes);
  auto layer_meta = mx::array(lm_vec.data(), {6}, mx::int32);
  auto meta = mx::array({P, num_episodes, stride, max_steps}, mx::int32);
  int tg = kernels::pick_threadgroup_x(total);
  return kernel(
      {mx::contiguous(mx::astype(params, mx::float32)), init_noise, layer_meta, meta},
      {{P, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_W", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

mx::array metal_walker_rollout_neat(
    const NeatBatch& batch,
    const mx::array& init_noise,
    int num_episodes,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_planar_walker_neat_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight",
       "init_noise", "meta"},
      {"ep_returns"},
      std::string(R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), E = uint(meta[1]), max_n = uint(meta[2]), max_c = uint(meta[3]);
        int max_steps = meta[4];
        if (tid >= P * E) return;
        uint p = tid / E;
        uint e = tid % E;
        uint n_in = 16, n_out = 4;
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n, e_base = p * max_c, out_start = n_total - n_out;

        uint nb = e * 6;
        float wx = 0.0f, wy = 0.78f + init_noise[nb + 0];
        float wth = init_noise[nb + 1];
        float wvx = 0.0f, wvy = 0.0f, wom = 0.0f;
        float phi0 = 0.15f + init_noise[nb + 2], phi1 = -0.15f + init_noise[nb + 3];
        float psi0 = -0.35f + init_noise[nb + 4], psi1 = -0.35f + init_noise[nb + 5];
        float dphi0 = 0.0f, dphi1 = 0.0f, dpsi0 = 0.0f, dpsi1 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, ret = 0.0f;

        for (int t = 0; t < max_steps; ++t) {
          float obs[16];
          obs[0] = wy - 0.75f; obs[1] = metal::sin(wth); obs[2] = metal::cos(wth);
          obs[3] = metal::clamp(wvx * 0.2f, -3.0f, 3.0f);
          obs[4] = metal::clamp(wvy * 0.2f, -3.0f, 3.0f);
          obs[5] = metal::clamp(wom * 0.2f, -3.0f, 3.0f);
          obs[6] = phi0; obs[7] = metal::clamp(dphi0 * 0.1f, -3.0f, 3.0f);
          obs[8] = psi0; obs[9] = metal::clamp(dpsi0 * 0.1f, -3.0f, 3.0f); obs[10] = c0;
          obs[11] = phi1; obs[12] = metal::clamp(dphi1 * 0.1f, -3.0f, 3.0f);
          obs[13] = psi1; obs[14] = metal::clamp(dpsi1 * 0.1f, -3.0f, 3.0f); obs[15] = c1;
      )") + kMslNeatEvalFn + R"(
          float a0 = nact[out_start], a1 = nact[out_start + 1];
          float a2 = nact[out_start + 2], a3 = nact[out_start + 3];
      )" + kMslWalkerPhysicsStep + R"(
        }
        ep_returns[tid] = ret;
      )");

  int P = batch.popsize;
  int total = kernels::checked_total_threads(P, num_episodes, 1, "planar_walker_rollout_neat");
  int bucket = kernels::pick_neat_max_n_bucket(batch.max_nodes);
  auto meta = mx::array({P, num_episodes, batch.max_nodes, batch.max_conns, max_steps}, mx::int32);
  int tg = kernels::pick_threadgroup_x(total);
  return kernel(
      {batch.node_bias, batch.node_act, batch.node_count, batch.edge_start, batch.edge_end,
       batch.edge_src, batch.edge_weight, init_noise, meta},
      {{P, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

mx::array metal_octopus_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& targets,
    int num_segments,
    int num_episodes,
    int max_steps) {
  int P = params.shape(0);
  int stride = params.shape(1);
  int total = kernels::checked_total_threads(P, num_episodes, 1, "octopus_arm_rollout_mlp");

  // Coalesced register-unrolled fast path for 2-layer [2*N+4, H, N] MLPs:
  //   - Templated on compile-time SEG_N so q/dq/b2/act_out stay in GPU registers (zero spills!)
  //   - Single forward-kinematics pass per timestep (halves cos/sin calls)
  //   - Hoisted inv_m and dq_scaled outside the H inner loop
  if (layer_sizes.size() == 3) {
    static const auto fast_kernel = mx::fast::metal_kernel(
        "mane_octopus_arm_mlp2_coal_t",
        {"params_t", "targets", "meta"},
        {"ep_returns"},
        R"(
          uint tid = thread_position_in_grid.x;
          uint P = uint(meta[0]), E = uint(meta[1]), H = uint(meta[2]);
          int max_steps = meta[3];
          if (tid >= P * E) return;
          uint p = tid % P;
          uint e = tid / P;

          constexpr uint N = SEG_N;
          float tx = targets[e * 2 + 0];
          float ty = targets[e * 2 + 1];
          float seg_len = 1.0f / float(N);
          uint d_in = 2 * N + 4;
          uint b1_off = d_in * H;
          uint w2_off = b1_off + H;
          uint b2_off = w2_off + H * N;

          float q[SEG_N];
          float dq[SEG_N];
          float b2[SEG_N];
          float inv_m[SEG_N];
          for (uint i = 0; i < N; ++i) {
            q[i] = 0.0f;
            dq[i] = 0.0f;
            b2[i] = params_t[(b2_off + i) * P + p];
            float m_eff = 0.25f + 0.75f * (1.0f - float(i) / float(N));
            inv_m[i] = 1.0f / m_eff;
          }

          // Initial tip pose at q = 0 is exactly (1.0, 0.0)
          float px = 1.0f, py = 0.0f;
          float sum_dist = 0.0f, sum_u2 = 0.0f, hold_steps = 0.0f, final_dist = 0.0f;

          for (int t = 0; t < max_steps; ++t) {
            float act_out[SEG_N];
            float dq_s[SEG_N];
            for (uint i = 0; i < N; ++i) {
              act_out[i] = b2[i];
              dq_s[i] = metal::clamp(dq[i] * 0.2f, -3.0f, 3.0f);
            }

            float dx_t = tx - px, dy_t = ty - py;
            for (uint j = 0; j < H; ++j) {
              float pre = params_t[(b1_off + j) * P + p]
                        + px * params_t[((2 * N + 0) * H + j) * P + p]
                        + py * params_t[((2 * N + 1) * H + j) * P + p]
                        + dx_t * params_t[((2 * N + 2) * H + j) * P + p]
                        + dy_t * params_t[((2 * N + 3) * H + j) * P + p];
              for (uint i = 0; i < N; ++i) {
                pre += q[i] * params_t[(i * H + j) * P + p];
                pre += dq_s[i] * params_t[((N + i) * H + j) * P + p];
              }
              float h = metal::fast::tanh(pre);
              uint w2b = w2_off + j * N;
              for (uint i = 0; i < N; ++i) {
                act_out[i] += h * params_t[(w2b + i) * P + p];
              }
            }

            float step_u2 = 0.0f;
            float nx = 0.0f, ny = 0.0f, nang = 0.0f;
            for (uint i = 0; i < N; ++i) {
              float ui = metal::fast::tanh(act_out[i]);
              step_u2 += ui * ui;
              float torque = 4.5f * ui;
              float im = inv_m[i];
              float qi = q[i];
              float dqi = dq[i];
              for (int sub = 0; sub < 2; ++sub) {
                float ddq = (torque - 2.4f * dqi - 0.35f * qi) * im;
                dqi = metal::clamp(dqi + 0.025f * ddq, -12.0f, 12.0f);
                qi += 0.025f * dqi;
                if (qi > 1.25f) { qi = 1.25f; if (dqi > 0.0f) dqi = 0.0f; }
                if (qi < -1.25f) { qi = -1.25f; if (dqi < 0.0f) dqi = 0.0f; }
              }
              q[i] = qi;
              dq[i] = dqi;
              nang += qi;
              nx += seg_len * metal::fast::cos(nang);
              ny += seg_len * metal::fast::sin(nang);
            }
            px = nx;
            py = ny;
            float d = metal::sqrt((tx - nx) * (tx - nx) + (ty - ny) * (ty - ny));
            sum_dist += d;
            sum_u2 += step_u2 / float(N);
            if (d < 0.07f) hold_steps += 1.0f;
            final_dist = d;
          }
          float inv_T = 1.0f / float(max_steps);
          ep_returns[p * E + e] = -sum_dist * inv_T - 2.0f * final_dist + 2.0f * (hold_steps * inv_T) - 0.005f * (sum_u2 * inv_T);
        )");

    int H = layer_sizes[1];
    auto params_t = mx::contiguous(mx::transpose(mx::astype(params, mx::float32)));
    auto meta = mx::array({P, num_episodes, H, max_steps}, mx::int32);
    int tg = kernels::pick_threadgroup_x(total);
    return fast_kernel(
        {params_t, targets, meta},
        {{P, num_episodes}},
        {mx::float32},
        {total, 1, 1},
        {tg, 1, 1},
        {{"SEG_N", num_segments}},
        std::nullopt,
        false,
        mx::default_device())[0];
  }

  static const auto kernel = mx::fast::metal_kernel(
      "mane_octopus_arm_mlp_t",
      {"params", "targets", "layer_meta", "meta"},
      {"ep_returns"},
      std::string(R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), E = uint(meta[1]), N = uint(meta[2]), stride = uint(meta[3]);
        int max_steps = meta[4];
        if (tid >= P * E) return;
        uint p = tid / E;
        uint e = tid % E;
        device const float* p_row = params + p * stride;

        float tx = targets[e * 2 + 0];
        float ty = targets[e * 2 + 1];
        float seg_len = 1.0f / float(N);

        float q[16];
        float dq[16];
        for (uint i = 0; i < N; ++i) { q[i] = 0.0f; dq[i] = 0.0f; }

        float sum_dist = 0.0f, sum_u2 = 0.0f, hold_steps = 0.0f, final_dist = 0.0f;

        for (int t = 0; t < max_steps; ++t) {
          float px = 0.0f, py = 0.0f, ang = 0.0f;
          for (uint i = 0; i < N; ++i) {
            ang += q[i];
            px += seg_len * metal::fast::cos(ang);
            py += seg_len * metal::fast::sin(ang);
          }
          float obs[36];
          for (uint i = 0; i < N; ++i) obs[i] = q[i];
          for (uint i = 0; i < N; ++i) obs[N + i] = metal::clamp(dq[i] * 0.2f, -3.0f, 3.0f);
          obs[2 * N + 0] = px;
          obs[2 * N + 1] = py;
          obs[2 * N + 2] = tx - px;
          obs[2 * N + 3] = ty - py;
      )") + kMslMlpEvalFn + R"(
          float step_u2 = 0.0f;
          for (uint i = 0; i < N; ++i) {
            float ui = metal::fast::tanh(buf_a[i]);
            step_u2 += ui * ui;
            float m_eff = 0.25f + 0.75f * (1.0f - float(i) / float(N));
            float torque = 4.5f * ui;
            for (int sub = 0; sub < 2; ++sub) {
              float ddq = (torque - 2.4f * dq[i] - 0.35f * q[i]) / m_eff;
              dq[i] = metal::clamp(dq[i] + 0.025f * ddq, -12.0f, 12.0f);
              q[i] += 0.025f * dq[i];
              if (q[i] > 1.25f) { q[i] = 1.25f; if (dq[i] > 0.0f) dq[i] = 0.0f; }
              if (q[i] < -1.25f) { q[i] = -1.25f; if (dq[i] < 0.0f) dq[i] = 0.0f; }
            }
          }
          float nx = 0.0f, ny = 0.0f, nang = 0.0f;
          for (uint i = 0; i < N; ++i) {
            nang += q[i];
            nx += seg_len * metal::fast::cos(nang);
            ny += seg_len * metal::fast::sin(nang);
          }
          float d = metal::sqrt((tx - nx) * (tx - nx) + (ty - ny) * (ty - ny));
          sum_dist += d;
          sum_u2 += step_u2 / float(N);
          if (d < 0.07f) hold_steps += 1.0f;
          final_dist = d;
        }
        float inv_T = 1.0f / float(max_steps);
        ep_returns[tid] = -sum_dist * inv_T - 2.0f * final_dist + 2.0f * (hold_steps * inv_T) - 0.005f * (sum_u2 * inv_T);
      )");

  int bucket = pick_mlp_width_bucket(layer_sizes);
  auto lm_vec = pack_layer_meta(layer_sizes);
  auto layer_meta = mx::array(lm_vec.data(), {6}, mx::int32);
  auto meta = mx::array({P, num_episodes, num_segments, stride, max_steps}, mx::int32);
  int tg = kernels::pick_threadgroup_x(total);
  return kernel(
      {mx::contiguous(mx::astype(params, mx::float32)), targets, layer_meta, meta},
      {{P, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_W", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

mx::array metal_octopus_rollout_neat(
    const NeatBatch& batch,
    const mx::array& targets,
    int num_segments,
    int num_episodes,
    int max_steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_octopus_arm_neat_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight",
       "targets", "meta"},
      {"ep_returns"},
      std::string(R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), E = uint(meta[1]), N = uint(meta[2]);
        uint max_n = uint(meta[3]), max_c = uint(meta[4]);
        int max_steps = meta[5];
        if (tid >= P * E) return;
        uint p = tid / E;
        uint e = tid % E;
        uint n_in = 2 * N + 4, n_out = N;
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n, e_base = p * max_c, out_start = n_total - n_out;

        float tx = targets[e * 2 + 0], ty = targets[e * 2 + 1];
        float seg_len = 1.0f / float(N);
        float q[16]; float dq[16];
        for (uint i = 0; i < N; ++i) { q[i] = 0.0f; dq[i] = 0.0f; }
        float sum_dist = 0.0f, sum_u2 = 0.0f, hold_steps = 0.0f, final_dist = 0.0f;

        for (int t = 0; t < max_steps; ++t) {
          float px = 0.0f, py = 0.0f, ang = 0.0f;
          for (uint i = 0; i < N; ++i) {
            ang += q[i];
            px += seg_len * metal::cos(ang);
            py += seg_len * metal::sin(ang);
          }
          float obs[36];
          for (uint i = 0; i < N; ++i) obs[i] = q[i];
          for (uint i = 0; i < N; ++i) obs[N + i] = metal::clamp(dq[i] * 0.2f, -3.0f, 3.0f);
          obs[2 * N + 0] = px; obs[2 * N + 1] = py;
          obs[2 * N + 2] = tx - px; obs[2 * N + 3] = ty - py;
      )") + kMslNeatEvalFn + R"(
          float step_u2 = 0.0f;
          for (uint i = 0; i < N; ++i) {
            float ui = metal::tanh(nact[out_start + i]);
            step_u2 += ui * ui;
            float m_eff = 0.25f + 0.75f * (1.0f - float(i) / float(N));
            float torque = 4.5f * ui;
            for (int sub = 0; sub < 2; ++sub) {
              float ddq = (torque - 2.4f * dq[i] - 0.35f * q[i]) / m_eff;
              dq[i] = metal::clamp(dq[i] + 0.025f * ddq, -12.0f, 12.0f);
              q[i] += 0.025f * dq[i];
              if (q[i] > 1.25f) { q[i] = 1.25f; if (dq[i] > 0.0f) dq[i] = 0.0f; }
              if (q[i] < -1.25f) { q[i] = -1.25f; if (dq[i] < 0.0f) dq[i] = 0.0f; }
            }
          }
          float nx = 0.0f, ny = 0.0f, nang = 0.0f;
          for (uint i = 0; i < N; ++i) {
            nang += q[i];
            nx += seg_len * metal::cos(nang);
            ny += seg_len * metal::sin(nang);
          }
          float d = metal::sqrt((tx - nx) * (tx - nx) + (ty - ny) * (ty - ny));
          sum_dist += d;
          sum_u2 += step_u2 / float(N);
          if (d < 0.07f) hold_steps += 1.0f;
          final_dist = d;
        }
        float inv_T = 1.0f / float(max_steps);
        ep_returns[tid] = -sum_dist * inv_T - 2.0f * final_dist + 2.0f * (hold_steps * inv_T) - 0.005f * (sum_u2 * inv_T);
      )");

  int P = batch.popsize;
  int total = kernels::checked_total_threads(P, num_episodes, 1, "octopus_arm_rollout_neat");
  int bucket = kernels::pick_neat_max_n_bucket(batch.max_nodes);
  auto meta = mx::array({P, num_episodes, num_segments, batch.max_nodes, batch.max_conns, max_steps}, mx::int32);
  int tg = kernels::pick_threadgroup_x(total);
  return kernel(
      {batch.node_bias, batch.node_act, batch.node_count, batch.edge_start, batch.edge_end,
       batch.edge_src, batch.edge_weight, targets, meta},
      {{P, num_episodes}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];
}

mx::array sample_octopus_targets(int total_envs, const mx::array& rng_key) {
  auto [k1, k2] = mx::random::split(rng_key);
  auto rad = mx::random::uniform(0.35f, 0.88f, {total_envs}, mx::float32, k1);
  auto ang = mx::random::uniform(-2.45f, 2.45f, {total_envs}, mx::float32, k2);
  return mx::contiguous(mx::stack({rad * mx::cos(ang), rad * mx::sin(ang)}, 1));
}

mx::array validate_maze_walls(const MazeSpec& maze) {
  if (maze.walls.ndim() != 2 || maze.walls.shape(0) <= 0 || maze.walls.shape(1) != 4) {
    throw std::invalid_argument("MazeSpec.walls must have shape (num_walls > 0, 4)");
  }
  return mx::contiguous(mx::astype(maze.walls, mx::float32));
}

} // namespace

// ============================================================================
// Public API: 1. MazeRobot
// ============================================================================

MazeSpec maze_preset(const std::string& name) {
  std::vector<float> w = {
      // Outer boundary walls [0, 1]^2
      0.0f, 0.0f, 1.0f, 0.0f,
      1.0f, 0.0f, 1.0f, 1.0f,
      1.0f, 1.0f, 0.0f, 1.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
  };
  MazeSpec spec{mx::zeros({1, 4}, mx::float32)};

  if (name == "open") {
    std::vector<float> inner = {
        0.38f, 0.00f, 0.38f, 0.58f,
        0.66f, 0.42f, 0.66f, 1.00f,
    };
    w.insert(w.end(), inner.begin(), inner.end());
    spec.start_x = 0.12f;
    spec.start_y = 0.14f;
    spec.start_heading = 0.4f;
    spec.goal_x = 0.86f;
    spec.goal_y = 0.86f;
  } else if (name == "medium") {
    // Classic S-corridor + dead-end corner pocket
    std::vector<float> inner = {
        0.00f, 0.34f, 0.68f, 0.34f,
        0.32f, 0.66f, 1.00f, 0.66f,
        0.68f, 0.34f, 0.68f, 0.50f,
    };
    w.insert(w.end(), inner.begin(), inner.end());
    spec.start_x = 0.14f;
    spec.start_y = 0.15f;
    spec.start_heading = 0.0f;
    spec.goal_x = 0.86f;
    spec.goal_y = 0.84f;
  } else if (name == "hard") {
    // Lehman & Stanley (2011) deceptive Hard Maze:
    // Greedy path drives straight north from Start=(0.09, 0.09) into deep cul-de-sacs directly
    // beneath Goal=(0.10, 0.91) (Trap 1 reaches dist=0.11, fit=0.87!), while the true route must
    // ignore Trap 1 & Trap 2, drive AWAY from the goal to the far bottom-right, avoid the outer-right
    // dead-end (Trap 3), traverse 3 switchbacks, and cross the top hall to reach the goal.
    std::vector<float> inner = {
        // Ceiling beneath Goal & deceptive traps (entry to top hall only at x in [0.68, 0.84])
        0.00f, 0.82f, 0.68f, 0.82f,
        // Trap 1 right divider (dead-end directly beneath the goal)
        0.18f, 0.18f, 0.18f, 0.82f,
        // Trap 2 right divider (second deceptive northbound cul-de-sac)
        0.36f, 0.18f, 0.36f, 0.82f,
        // Bottom hall ceiling (forces path away from goal to far right x > 0.84)
        0.36f, 0.18f, 0.84f, 0.18f,
        // Trap 3 outer-right dead-end wall (breaks naive outer-perimeter wall-following)
        0.84f, 0.34f, 0.84f, 1.00f,
        // Three alternating inner switchbacks
        0.52f, 0.34f, 0.84f, 0.34f,
        0.36f, 0.50f, 0.68f, 0.50f,
        0.52f, 0.66f, 0.84f, 0.66f,
    };
    w.insert(w.end(), inner.begin(), inner.end());
    spec.start_x = 0.09f;
    spec.start_y = 0.09f;
    spec.start_heading = 1.57f;  // Facing straight north into Trap 1!
    spec.goal_x = 0.10f;
    spec.goal_y = 0.91f;
    spec.goal_radius = 0.05f;
    spec.sensor_range = 0.30f;
  } else {
    throw std::invalid_argument("Unknown maze preset '" + name + "' (expected 'open', 'medium', or 'hard')");
  }

  int num_walls = static_cast<int>(w.size() / 4);
  spec.walls = mx::array(w.data(), {num_walls, 4}, mx::float32);
  return spec;
}

std::pair<mx::array, mx::array> maze_robot_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const MazeSpec& maze,
    int max_steps) {
  if (max_steps <= 0) throw std::invalid_argument("maze_robot_rollout_mlp: max_steps must be > 0");
  validate_mlp_robot(params, layer_sizes, 10, 2, "maze_robot_rollout_mlp");
  auto walls_c = validate_maze_walls(maze);

  if (kernels::is_gpu_active()) {
    return metal_maze_rollout_mlp(params, layer_sizes, walls_c, maze, max_steps);
  }

  auto p_c = mx::contiguous(mx::astype(params, mx::float32));
  mx::eval({p_c, walls_c});
  int P = p_c.shape(0);
  int stride = p_c.shape(1);
  int W = walls_c.shape(0);
  const float* pp = p_c.data<float>();
  const float* wp = walls_c.data<float>();

  std::vector<float> fits(static_cast<size_t>(P), 0.0f);
  std::vector<float> fxy(static_cast<size_t>(P * 2), 0.0f);
  float start_d = std::sqrt(
                      (maze.goal_x - maze.start_x) * (maze.goal_x - maze.start_x) +
                      (maze.goal_y - maze.start_y) * (maze.goal_y - maze.start_y)) +
                  1e-6f;

  for (int p = 0; p < P; ++p) {
    float x = maze.start_x, y = maze.start_y, heading = maze.start_heading;
    bool reached = false;
    int goal_step = max_steps;
    float obs[10], act[2];
    for (int t = 0; t < max_steps; ++t) {
      maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
      eval_mlp_cpu(pp + p * stride, layer_sizes, obs, act);
      maze_step_cpu(x, y, heading, act[0], act[1], wp, W, maze.robot_radius);
      float gd = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
      if (gd <= maze.goal_radius) {
        reached = true;
        goal_step = t + 1;
        break;
      }
    }
    float final_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
    float fit = 1.0f - final_d / start_d;
    if (reached) fit += 1.0f + 0.5f * (1.0f - static_cast<float>(goal_step) / static_cast<float>(max_steps));
    fits[static_cast<size_t>(p)] = fit;
    fxy[static_cast<size_t>(p * 2 + 0)] = x;
    fxy[static_cast<size_t>(p * 2 + 1)] = y;
  }
  return {mx::array(fits.data(), {P}, mx::float32), mx::array(fxy.data(), {P, 2}, mx::float32)};
}

std::pair<mx::array, mx::array> maze_robot_rollout_neat(
    const NeatBatch& batch,
    const MazeSpec& maze,
    int max_steps) {
  if (max_steps <= 0) throw std::invalid_argument("maze_robot_rollout_neat: max_steps must be > 0");
  validate_neat_robot(batch, 10, 2, "maze_robot_rollout_neat");
  auto walls_c = validate_maze_walls(maze);

  if (kernels::is_gpu_active()) {
    return metal_maze_rollout_neat(batch, walls_c, maze, max_steps);
  }

  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight, walls_c});
  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();
  const float* wp = walls_c.data<float>();
  int P = batch.popsize, W = walls_c.shape(0);

  std::vector<float> fits(static_cast<size_t>(P), 0.0f);
  std::vector<float> fxy(static_cast<size_t>(P * 2), 0.0f);
  float start_d = std::sqrt(
                      (maze.goal_x - maze.start_x) * (maze.goal_x - maze.start_x) +
                      (maze.goal_y - maze.start_y) * (maze.goal_y - maze.start_y)) +
                  1e-6f;

  for (int p = 0; p < P; ++p) {
    float x = maze.start_x, y = maze.start_y, heading = maze.start_heading;
    bool reached = false;
    int goal_step = max_steps;
    float obs[10], act[2];
    for (int t = 0; t < max_steps; ++t) {
      maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
      eval_neat_cpu(bias_p, act_p, ncnt_p, estart_p, eend_p, esrc_p, ew_p,
                    p, 10, 2, batch.max_nodes, batch.max_conns, obs, act);
      maze_step_cpu(x, y, heading, act[0], act[1], wp, W, maze.robot_radius);
      float gd = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
      if (gd <= maze.goal_radius) {
        reached = true;
        goal_step = t + 1;
        break;
      }
    }
    float final_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
    float fit = 1.0f - final_d / start_d;
    if (reached) fit += 1.0f + 0.5f * (1.0f - static_cast<float>(goal_step) / static_cast<float>(max_steps));
    fits[static_cast<size_t>(p)] = fit;
    fxy[static_cast<size_t>(p * 2 + 0)] = x;
    fxy[static_cast<size_t>(p * 2 + 1)] = y;
  }
  return {mx::array(fits.data(), {P}, mx::float32), mx::array(fxy.data(), {P, 2}, mx::float32)};
}

MazeTrajectory maze_robot_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const MazeSpec& maze,
    int max_steps) {
  auto p2 = (params.ndim() == 1) ? mx::expand_dims(params, 0) : params;
  validate_mlp_robot(p2, layer_sizes, 10, 2, "maze_robot_record_mlp");
  auto walls_c = validate_maze_walls(maze);
  auto p_c = mx::contiguous(mx::astype(p2, mx::float32));
  mx::eval({p_c, walls_c});
  const float* pp = p_c.data<float>();
  const float* wp = walls_c.data<float>();
  int W = walls_c.shape(0);

  std::vector<float> poses, rays;
  poses.reserve(static_cast<size_t>((max_steps + 1) * 3));
  rays.reserve(static_cast<size_t>((max_steps + 1) * 6));

  float x = maze.start_x, y = maze.start_y, heading = maze.start_heading;
  float start_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y)) + 1e-6f;
  bool reached = false;
  int goal_step = max_steps;
  float obs[10], act[2];

  for (int t = 0; t < max_steps; ++t) {
    maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
    poses.push_back(x); poses.push_back(y); poses.push_back(heading);
    for (int r = 0; r < 6; ++r) rays.push_back(obs[r]);
    eval_mlp_cpu(pp, layer_sizes, obs, act);
    maze_step_cpu(x, y, heading, act[0], act[1], wp, W, maze.robot_radius);
    float gd = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
    if (gd <= maze.goal_radius) {
      reached = true;
      goal_step = t + 1;
      break;
    }
  }
  maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
  poses.push_back(x); poses.push_back(y); poses.push_back(heading);
  for (int r = 0; r < 6; ++r) rays.push_back(obs[r]);

  int T = static_cast<int>(poses.size() / 3);
  float final_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
  float fit = 1.0f - final_d / start_d + (reached ? (1.0f + 0.5f * (1.0f - static_cast<float>(goal_step) / static_cast<float>(max_steps))) : 0.0f);
  return MazeTrajectory{
      mx::array(poses.data(), {T, 3}, mx::float32),
      mx::array(rays.data(), {T, 6}, mx::float32),
      reached, goal_step, final_d, fit};
}

MazeTrajectory maze_robot_record_neat(
    const NeatBatch& batch,
    const MazeSpec& maze,
    int max_steps) {
  validate_neat_robot(batch, 10, 2, "maze_robot_record_neat");
  auto walls_c = validate_maze_walls(maze);
  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight, walls_c});
  const float* wp = walls_c.data<float>();
  int W = walls_c.shape(0);

  std::vector<float> poses, rays;
  poses.reserve(static_cast<size_t>((max_steps + 1) * 3));
  rays.reserve(static_cast<size_t>((max_steps + 1) * 6));

  float x = maze.start_x, y = maze.start_y, heading = maze.start_heading;
  float start_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y)) + 1e-6f;
  bool reached = false;
  int goal_step = max_steps;
  float obs[10], act[2];

  for (int t = 0; t < max_steps; ++t) {
    maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
    poses.push_back(x); poses.push_back(y); poses.push_back(heading);
    for (int r = 0; r < 6; ++r) rays.push_back(obs[r]);
    eval_neat_cpu(batch.node_bias.data<float>(), batch.node_act.data<int32_t>(),
                  batch.node_count.data<int32_t>(), batch.edge_start.data<int32_t>(),
                  batch.edge_end.data<int32_t>(), batch.edge_src.data<int32_t>(),
                  batch.edge_weight.data<float>(), 0, 10, 2, batch.max_nodes, batch.max_conns, obs, act);
    maze_step_cpu(x, y, heading, act[0], act[1], wp, W, maze.robot_radius);
    float gd = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
    if (gd <= maze.goal_radius) {
      reached = true;
      goal_step = t + 1;
      break;
    }
  }
  maze_sense_cpu(x, y, heading, wp, W, maze.goal_x, maze.goal_y, maze.sensor_range, obs);
  poses.push_back(x); poses.push_back(y); poses.push_back(heading);
  for (int r = 0; r < 6; ++r) rays.push_back(obs[r]);

  int T = static_cast<int>(poses.size() / 3);
  float final_d = std::sqrt((maze.goal_x - x) * (maze.goal_x - x) + (maze.goal_y - y) * (maze.goal_y - y));
  float fit = 1.0f - final_d / start_d + (reached ? (1.0f + 0.5f * (1.0f - static_cast<float>(goal_step) / static_cast<float>(max_steps))) : 0.0f);
  return MazeTrajectory{
      mx::array(poses.data(), {T, 3}, mx::float32),
      mx::array(rays.data(), {T, 6}, mx::float32),
      reached, goal_step, final_d, fit};
}

// ============================================================================
// Public API: 2. PlanarWalker
// ============================================================================

mx::array planar_walker_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("planar_walker_rollout_mlp: num_episodes and max_steps must be > 0");
  }
  validate_mlp_robot(params, layer_sizes, 16, 4, "planar_walker_rollout_mlp");
  int P = params.shape(0);
  (void)kernels::checked_total_threads(P, num_episodes, 1, "planar_walker_rollout_mlp");
  // Common Random Numbers (CRN): all P individuals share the same `num_episodes` initial states
  auto init_noise = mx::contiguous(mx::random::uniform(-0.04f, 0.04f, {num_episodes, 6}, mx::float32, rng_key));

  if (kernels::is_gpu_active()) {
    auto ep_ret = metal_walker_rollout_mlp(params, layer_sizes, init_noise, num_episodes, max_steps);
    return mx::mean(ep_ret, std::vector<int>{1}, false);
  }

  auto p_c = mx::contiguous(mx::astype(params, mx::float32));
  mx::eval({p_c, init_noise});
  int stride = p_c.shape(1);
  const float* pp = p_c.data<float>();
  const float* np = init_noise.data<float>();
  std::vector<float> mean_ret(static_cast<size_t>(P), 0.0f);

  for (int p = 0; p < P; ++p) {
    float sum_r = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      WalkerStateCPU st;
      st.y = 0.78f + np[e * 6 + 0];
      st.th = np[e * 6 + 1];
      st.phi[0] = 0.15f + np[e * 6 + 2];
      st.phi[1] = -0.15f + np[e * 6 + 3];
      st.psi[0] = -0.35f + np[e * 6 + 4];
      st.psi[1] = -0.35f + np[e * 6 + 5];
      float ret = 0.0f, obs[16], act[4], sr = 0.0f;
      for (int t = 0; t < max_steps; ++t) {
        walker_obs_cpu(st, obs);
        eval_mlp_cpu(pp + p * stride, layer_sizes, obs, act);
        bool fell = walker_step_cpu(st, act, sr);
        ret += sr;
        if (fell) break;
      }
      sum_r += ret;
    }
    mean_ret[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(mean_ret.data(), {P}, mx::float32);
}

mx::array planar_walker_rollout_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("planar_walker_rollout_neat: num_episodes and max_steps must be > 0");
  }
  validate_neat_robot(batch, 16, 4, "planar_walker_rollout_neat");
  int P = batch.popsize;
  (void)kernels::checked_total_threads(P, num_episodes, 1, "planar_walker_rollout_neat");
  auto init_noise = mx::contiguous(mx::random::uniform(-0.04f, 0.04f, {num_episodes, 6}, mx::float32, rng_key));

  if (kernels::is_gpu_active()) {
    auto ep_ret = metal_walker_rollout_neat(batch, init_noise, num_episodes, max_steps);
    return mx::mean(ep_ret, std::vector<int>{1}, false);
  }

  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight, init_noise});
  const float* np = init_noise.data<float>();
  std::vector<float> mean_ret(static_cast<size_t>(P), 0.0f);

  for (int p = 0; p < P; ++p) {
    float sum_r = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      WalkerStateCPU st;
      st.y = 0.78f + np[e * 6 + 0];
      st.th = np[e * 6 + 1];
      st.phi[0] = 0.15f + np[e * 6 + 2];
      st.phi[1] = -0.15f + np[e * 6 + 3];
      st.psi[0] = -0.35f + np[e * 6 + 4];
      st.psi[1] = -0.35f + np[e * 6 + 5];
      float ret = 0.0f, obs[16], act[4], sr = 0.0f;
      for (int t = 0; t < max_steps; ++t) {
        walker_obs_cpu(st, obs);
        eval_neat_cpu(batch.node_bias.data<float>(), batch.node_act.data<int32_t>(),
                      batch.node_count.data<int32_t>(), batch.edge_start.data<int32_t>(),
                      batch.edge_end.data<int32_t>(), batch.edge_src.data<int32_t>(),
                      batch.edge_weight.data<float>(), p, 16, 4, batch.max_nodes, batch.max_conns, obs, act);
        bool fell = walker_step_cpu(st, act, sr);
        ret += sr;
        if (fell) break;
      }
      sum_r += ret;
    }
    mean_ret[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(mean_ret.data(), {P}, mx::float32);
}

namespace {

template <typename EvalFn>
PlanarWalkerTrajectory walker_record_impl(EvalFn eval_fn, const mx::array& rng_key, int max_steps) {
  auto init_noise = mx::contiguous(mx::random::uniform(-0.04f, 0.04f, {1, 6}, mx::float32, rng_key));
  mx::eval(init_noise);
  const float* np = init_noise.data<float>();

  WalkerStateCPU st;
  st.y = 0.78f + np[0];
  st.th = np[1];
  st.phi[0] = 0.15f + np[2];
  st.phi[1] = -0.15f + np[3];
  st.psi[0] = -0.35f + np[4];
  st.psi[1] = -0.35f + np[5];

  std::vector<float> torso, joints, kps, contacts;
  torso.reserve(static_cast<size_t>((max_steps + 1) * 3));
  joints.reserve(static_cast<size_t>((max_steps + 1) * 4));
  kps.reserve(static_cast<size_t>((max_steps + 1) * 12));
  contacts.reserve(static_cast<size_t>((max_steps + 1) * 2));

  auto push_frame = [&]() {
    torso.push_back(st.x); torso.push_back(st.y); torso.push_back(st.th);
    joints.push_back(st.phi[0]); joints.push_back(st.psi[0]);
    joints.push_back(st.phi[1]); joints.push_back(st.psi[1]);
    float kp[12];
    walker_kinematics_cpu(st, kp);
    for (int i = 0; i < 12; ++i) kps.push_back(kp[i]);
    contacts.push_back(st.contact[0]); contacts.push_back(st.contact[1]);
  };

  float ret = 0.0f, obs[16], act[4], sr = 0.0f;
  bool fell = false;
  int steps = 0;
  push_frame();
  for (int t = 0; t < max_steps; ++t) {
    walker_obs_cpu(st, obs);
    eval_fn(obs, act);
    fell = walker_step_cpu(st, act, sr);
    ret += sr;
    steps = t + 1;
    push_frame();
    if (fell) break;
  }
  int T = static_cast<int>(torso.size() / 3);
  return PlanarWalkerTrajectory{
      mx::array(torso.data(), {T, 3}, mx::float32),
      mx::array(joints.data(), {T, 4}, mx::float32),
      mx::array(kps.data(), {T, 6, 2}, mx::float32),
      mx::array(contacts.data(), {T, 2}, mx::float32),
      st.x, ret, steps, fell};
}

} // namespace

PlanarWalkerTrajectory planar_walker_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int max_steps) {
  auto p2 = (params.ndim() == 1) ? mx::expand_dims(params, 0) : params;
  validate_mlp_robot(p2, layer_sizes, 16, 4, "planar_walker_record_mlp");
  auto p_c = mx::contiguous(mx::astype(p2, mx::float32));
  mx::eval(p_c);
  const float* pp = p_c.data<float>();
  return walker_record_impl(
      [&](const float* obs, float* act) { eval_mlp_cpu(pp, layer_sizes, obs, act); },
      rng_key,
      max_steps);
}

PlanarWalkerTrajectory planar_walker_record_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int max_steps) {
  validate_neat_robot(batch, 16, 4, "planar_walker_record_neat");
  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight});
  return walker_record_impl(
      [&](const float* obs, float* act) {
        eval_neat_cpu(batch.node_bias.data<float>(), batch.node_act.data<int32_t>(),
                      batch.node_count.data<int32_t>(), batch.edge_start.data<int32_t>(),
                      batch.edge_end.data<int32_t>(), batch.edge_src.data<int32_t>(),
                      batch.edge_weight.data<float>(), 0, 16, 4, batch.max_nodes, batch.max_conns, obs, act);
      },
      rng_key,
      max_steps);
}

// ============================================================================
// Public API: 3. OctopusArm
// ============================================================================

mx::array octopus_arm_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_segments,
    int num_episodes,
    int max_steps) {
  if (num_segments < 2 || num_segments > 16) {
    throw std::invalid_argument("octopus_arm_rollout_mlp: num_segments must be in [2, 16]");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("octopus_arm_rollout_mlp: num_episodes and max_steps must be > 0");
  }
  int obs_dim = 2 * num_segments + 4;
  validate_mlp_robot(params, layer_sizes, obs_dim, num_segments, "octopus_arm_rollout_mlp");
  int P = params.shape(0);
  (void)kernels::checked_total_threads(P, num_episodes, 1, "octopus_arm_rollout_mlp");
  // Common Random Numbers (CRN): all P individuals evaluated on identical target batch
  auto targets = sample_octopus_targets(num_episodes, rng_key);

  if (kernels::is_gpu_active()) {
    auto ep_ret = metal_octopus_rollout_mlp(params, layer_sizes, targets, num_segments, num_episodes, max_steps);
    return mx::mean(ep_ret, std::vector<int>{1}, false);
  }

  auto p_c = mx::contiguous(mx::astype(params, mx::float32));
  mx::eval({p_c, targets});
  int stride = p_c.shape(1);
  const float* pp = p_c.data<float>();
  const float* tp = targets.data<float>();
  float seg_len = 1.0f / static_cast<float>(num_segments);
  std::vector<float> mean_ret(static_cast<size_t>(P), 0.0f);

  for (int p = 0; p < P; ++p) {
    float sum_r = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      float tx = tp[e * 2 + 0], ty = tp[e * 2 + 1];
      float q[16] = {}, dq[16] = {}, obs[36] = {}, act[16] = {};
      float sum_d = 0.0f, sum_u2 = 0.0f, hold = 0.0f, final_d = 0.0f;
      for (int t = 0; t < max_steps; ++t) {
        float px = 0.0f, py = 0.0f, ang = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          ang += q[i];
          px += seg_len * std::cos(ang);
          py += seg_len * std::sin(ang);
        }
        for (int i = 0; i < num_segments; ++i) obs[i] = q[i];
        for (int i = 0; i < num_segments; ++i) obs[num_segments + i] = clampf(dq[i] * 0.2f, -3.0f, 3.0f);
        obs[2 * num_segments + 0] = px; obs[2 * num_segments + 1] = py;
        obs[2 * num_segments + 2] = tx - px; obs[2 * num_segments + 3] = ty - py;
        eval_mlp_cpu(pp + p * stride, layer_sizes, obs, act);
        float step_u2 = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          float ui = std::tanh(act[i]);
          step_u2 += ui * ui;
          float m_eff = 0.25f + 0.75f * (1.0f - static_cast<float>(i) / static_cast<float>(num_segments));
          float torque = 4.5f * ui;
          for (int sub = 0; sub < 2; ++sub) {
            float ddq = (torque - 2.4f * dq[i] - 0.35f * q[i]) / m_eff;
            dq[i] = clampf(dq[i] + 0.025f * ddq, -12.0f, 12.0f);
            q[i] += 0.025f * dq[i];
            if (q[i] > 1.25f) { q[i] = 1.25f; if (dq[i] > 0.0f) dq[i] = 0.0f; }
            if (q[i] < -1.25f) { q[i] = -1.25f; if (dq[i] < 0.0f) dq[i] = 0.0f; }
          }
        }
        float nx = 0.0f, ny = 0.0f, nang = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          nang += q[i];
          nx += seg_len * std::cos(nang);
          ny += seg_len * std::sin(nang);
        }
        float d = std::sqrt((tx - nx) * (tx - nx) + (ty - ny) * (ty - ny));
        sum_d += d;
        sum_u2 += step_u2 / static_cast<float>(num_segments);
        if (d < 0.07f) hold += 1.0f;
        final_d = d;
      }
      float inv_T = 1.0f / static_cast<float>(max_steps);
      sum_r += -sum_d * inv_T - 2.0f * final_d + 2.0f * (hold * inv_T) - 0.005f * (sum_u2 * inv_T);
    }
    mean_ret[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(mean_ret.data(), {P}, mx::float32);
}

mx::array octopus_arm_rollout_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_segments,
    int num_episodes,
    int max_steps) {
  if (num_segments < 2 || num_segments > 16) {
    throw std::invalid_argument("octopus_arm_rollout_neat: num_segments must be in [2, 16]");
  }
  if (num_episodes <= 0 || max_steps <= 0) {
    throw std::invalid_argument("octopus_arm_rollout_neat: num_episodes and max_steps must be > 0");
  }
  int obs_dim = 2 * num_segments + 4;
  validate_neat_robot(batch, obs_dim, num_segments, "octopus_arm_rollout_neat");
  int P = batch.popsize;
  (void)kernels::checked_total_threads(P, num_episodes, 1, "octopus_arm_rollout_neat");
  auto targets = sample_octopus_targets(num_episodes, rng_key);

  if (kernels::is_gpu_active()) {
    auto ep_ret = metal_octopus_rollout_neat(batch, targets, num_segments, num_episodes, max_steps);
    return mx::mean(ep_ret, std::vector<int>{1}, false);
  }

  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight, targets});
  const float* tp = targets.data<float>();
  float seg_len = 1.0f / static_cast<float>(num_segments);
  std::vector<float> mean_ret(static_cast<size_t>(P), 0.0f);

  for (int p = 0; p < P; ++p) {
    float sum_r = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      float tx = tp[e * 2 + 0], ty = tp[e * 2 + 1];
      float q[16] = {}, dq[16] = {}, obs[36] = {}, act[16] = {};
      float sum_d = 0.0f, sum_u2 = 0.0f, hold = 0.0f, final_d = 0.0f;
      for (int t = 0; t < max_steps; ++t) {
        float px = 0.0f, py = 0.0f, ang = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          ang += q[i];
          px += seg_len * std::cos(ang);
          py += seg_len * std::sin(ang);
        }
        for (int i = 0; i < num_segments; ++i) obs[i] = q[i];
        for (int i = 0; i < num_segments; ++i) obs[num_segments + i] = clampf(dq[i] * 0.2f, -3.0f, 3.0f);
        obs[2 * num_segments + 0] = px; obs[2 * num_segments + 1] = py;
        obs[2 * num_segments + 2] = tx - px; obs[2 * num_segments + 3] = ty - py;
        eval_neat_cpu(batch.node_bias.data<float>(), batch.node_act.data<int32_t>(),
                      batch.node_count.data<int32_t>(), batch.edge_start.data<int32_t>(),
                      batch.edge_end.data<int32_t>(), batch.edge_src.data<int32_t>(),
                      batch.edge_weight.data<float>(), p, obs_dim, num_segments,
                      batch.max_nodes, batch.max_conns, obs, act);
        float step_u2 = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          float ui = std::tanh(act[i]);
          step_u2 += ui * ui;
          float m_eff = 0.25f + 0.75f * (1.0f - static_cast<float>(i) / static_cast<float>(num_segments));
          float torque = 4.5f * ui;
          for (int sub = 0; sub < 2; ++sub) {
            float ddq = (torque - 2.4f * dq[i] - 0.35f * q[i]) / m_eff;
            dq[i] = clampf(dq[i] + 0.025f * ddq, -12.0f, 12.0f);
            q[i] += 0.025f * dq[i];
            if (q[i] > 1.25f) { q[i] = 1.25f; if (dq[i] > 0.0f) dq[i] = 0.0f; }
            if (q[i] < -1.25f) { q[i] = -1.25f; if (dq[i] < 0.0f) dq[i] = 0.0f; }
          }
        }
        float nx = 0.0f, ny = 0.0f, nang = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
          nang += q[i];
          nx += seg_len * std::cos(nang);
          ny += seg_len * std::sin(nang);
        }
        float d = std::sqrt((tx - nx) * (tx - nx) + (ty - ny) * (ty - ny));
        sum_d += d;
        sum_u2 += step_u2 / static_cast<float>(num_segments);
        if (d < 0.07f) hold += 1.0f;
        final_d = d;
      }
      float inv_T = 1.0f / static_cast<float>(max_steps);
      sum_r += -sum_d * inv_T - 2.0f * final_d + 2.0f * (hold * inv_T) - 0.005f * (sum_u2 * inv_T);
    }
    mean_ret[static_cast<size_t>(p)] = sum_r / static_cast<float>(num_episodes);
  }
  return mx::array(mean_ret.data(), {P}, mx::float32);
}

namespace {

template <typename EvalFn>
OctopusArmTrajectory octopus_record_impl(
    EvalFn eval_fn,
    const mx::array& rng_key,
    int num_segments,
    int max_steps) {
  auto targets = sample_octopus_targets(1, rng_key);
  mx::eval(targets);
  float tx = targets.data<float>()[0];
  float ty = targets.data<float>()[1];
  float seg_len = 1.0f / static_cast<float>(num_segments);

  float q[16] = {}, dq[16] = {}, obs[36] = {}, act[16] = {};
  std::vector<float> links;
  links.reserve(static_cast<size_t>((max_steps + 1) * (num_segments + 1) * 2));

  auto push_links = [&]() {
    float px = 0.0f, py = 0.0f, ang = 0.0f;
    links.push_back(0.0f); links.push_back(0.0f);
    for (int i = 0; i < num_segments; ++i) {
      ang += q[i];
      px += seg_len * std::cos(ang);
      py += seg_len * std::sin(ang);
      links.push_back(px); links.push_back(py);
    }
    return std::make_pair(px, py);
  };

  auto [px, py] = push_links();
  float min_d = std::sqrt((tx - px) * (tx - px) + (ty - py) * (ty - py));
  float sum_d = 0.0f, sum_u2 = 0.0f, hold = 0.0f, final_d = min_d;

  for (int t = 0; t < max_steps; ++t) {
    for (int i = 0; i < num_segments; ++i) obs[i] = q[i];
    for (int i = 0; i < num_segments; ++i) obs[num_segments + i] = clampf(dq[i] * 0.2f, -3.0f, 3.0f);
    obs[2 * num_segments + 0] = px; obs[2 * num_segments + 1] = py;
    obs[2 * num_segments + 2] = tx - px; obs[2 * num_segments + 3] = ty - py;
    eval_fn(obs, act);

    float step_u2 = 0.0f;
    for (int i = 0; i < num_segments; ++i) {
      float ui = std::tanh(act[i]);
      step_u2 += ui * ui;
      float m_eff = 0.25f + 0.75f * (1.0f - static_cast<float>(i) / static_cast<float>(num_segments));
      float torque = 4.5f * ui;
      for (int sub = 0; sub < 2; ++sub) {
        float ddq = (torque - 2.4f * dq[i] - 0.35f * q[i]) / m_eff;
        dq[i] = clampf(dq[i] + 0.025f * ddq, -12.0f, 12.0f);
        q[i] += 0.025f * dq[i];
        if (q[i] > 1.25f) { q[i] = 1.25f; if (dq[i] > 0.0f) dq[i] = 0.0f; }
        if (q[i] < -1.25f) { q[i] = -1.25f; if (dq[i] < 0.0f) dq[i] = 0.0f; }
      }
    }
    auto tip = push_links();
    px = tip.first; py = tip.second;
    float d = std::sqrt((tx - px) * (tx - px) + (ty - py) * (ty - py));
    if (d < min_d) min_d = d;
    sum_d += d;
    sum_u2 += step_u2 / static_cast<float>(num_segments);
    if (d < 0.07f) hold += 1.0f;
    final_d = d;
  }

  int T = max_steps + 1;
  float inv_T = 1.0f / static_cast<float>(max_steps);
  float total_ret = -sum_d * inv_T - 2.0f * final_d + 2.0f * (hold * inv_T) - 0.005f * (sum_u2 * inv_T);
  float tgt_arr[2] = {tx, ty};
  return OctopusArmTrajectory{
      mx::array(links.data(), {T, num_segments + 1, 2}, mx::float32),
      mx::array(tgt_arr, {2}, mx::float32),
      min_d, final_d, total_ret};
}

} // namespace

OctopusArmTrajectory octopus_arm_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_segments,
    int max_steps) {
  if (num_segments < 2 || num_segments > 16) {
    throw std::invalid_argument("octopus_arm_record_mlp: num_segments must be in [2, 16]");
  }
  auto p2 = (params.ndim() == 1) ? mx::expand_dims(params, 0) : params;
  validate_mlp_robot(p2, layer_sizes, 2 * num_segments + 4, num_segments, "octopus_arm_record_mlp");
  auto p_c = mx::contiguous(mx::astype(p2, mx::float32));
  mx::eval(p_c);
  const float* pp = p_c.data<float>();
  return octopus_record_impl(
      [&](const float* obs, float* act) { eval_mlp_cpu(pp, layer_sizes, obs, act); },
      rng_key,
      num_segments,
      max_steps);
}

OctopusArmTrajectory octopus_arm_record_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_segments,
    int max_steps) {
  if (num_segments < 2 || num_segments > 16) {
    throw std::invalid_argument("octopus_arm_record_neat: num_segments must be in [2, 16]");
  }
  int obs_dim = 2 * num_segments + 4;
  validate_neat_robot(batch, obs_dim, num_segments, "octopus_arm_record_neat");
  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight});
  return octopus_record_impl(
      [&](const float* obs, float* act) {
        eval_neat_cpu(batch.node_bias.data<float>(), batch.node_act.data<int32_t>(),
                      batch.node_count.data<int32_t>(), batch.edge_start.data<int32_t>(),
                      batch.edge_end.data<int32_t>(), batch.edge_src.data<int32_t>(),
                      batch.edge_weight.data<float>(), 0, obs_dim, num_segments,
                      batch.max_nodes, batch.max_conns, obs, act);
      },
      rng_key,
      num_segments,
      max_steps);
}

} // namespace mane
