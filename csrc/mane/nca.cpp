#include "mane/nca.hpp"
#include "mane/benchmarks.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mane {

namespace {

void validate_nca_config(const NcaConfig& cfg) {
  if (cfg.channels <= 0 || cfg.channels > 32) {
    throw std::invalid_argument("NcaConfig: channels must be in [1, 32]");
  }
  if (cfg.hidden_dim <= 0 || cfg.hidden_dim > 256) {
    throw std::invalid_argument("NcaConfig: hidden_dim must be in [1, 256]");
  }
  if (cfg.fire_rate <= 0.0f || cfg.fire_rate > 1.0f) {
    throw std::invalid_argument("NcaConfig: fire_rate must be in (0, 1]");
  }
  if (cfg.state_clamp <= 0.0f) {
    throw std::invalid_argument("NcaConfig: state_clamp must be > 0");
  }
}

void validate_ca_neat_config(const CaNeatConfig& cfg) {
  if (cfg.channels <= 0 || cfg.channels > 16) {
    throw std::invalid_argument("CaNeatConfig: channels must be in [1, 16]");
  }
  if (cfg.fire_rate <= 0.0f || cfg.fire_rate > 1.0f) {
    throw std::invalid_argument("CaNeatConfig: fire_rate must be in (0, 1]");
  }
  if (cfg.state_clamp <= 0.0f) {
    throw std::invalid_argument("CaNeatConfig: state_clamp must be > 0");
  }
}

uint32_t key_to_seed32(const mx::array& rng_key, uint32_t salt) {
  auto k = mx::contiguous(mx::astype(mx::reshape(rng_key, {-1}), mx::uint32));
  mx::eval(k);
  const uint32_t* kp = k.data<uint32_t>();
  uint32_t s = (k.size() > 0) ? kp[0] : 1u;
  if (k.size() > 1) s ^= kp[1] * 0x9e3779b9u;
  s ^= salt * 0x85ebca6bu;
  s ^= s >> 16;
  s *= 0x7feb352du;
  s ^= s >> 15;
  return s;
}

inline float hash_u01_cpu(uint32_t seed, uint32_t idx) {
  uint32_t x = seed ^ (idx * 0x9e3779b9u);
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

inline float apply_neat_act_cpu(float x, int ak) {
  constexpr float kPi = 3.14159265358979323846f;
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

// Differentiable 3x3 max-pool over a single scalar channel (B, H, W, 1) -> (B, H, W, 1)
mx::array maxpool3x3_alive(const mx::array& alpha, bool wrap_boundary) {
  int B = alpha.shape(0), H = alpha.shape(1), W = alpha.shape(2);
  mx::array padded = alpha;
  if (wrap_boundary) {
    auto top = mx::slice(alpha, {0, H - 1, 0, 0}, {B, H, W, 1});
    auto bot = mx::slice(alpha, {0, 0, 0, 0}, {B, 1, W, 1});
    auto vpad = mx::concatenate({top, alpha, bot}, 1);
    auto left = mx::slice(vpad, {0, 0, W - 1, 0}, {B, H + 2, W, 1});
    auto right = mx::slice(vpad, {0, 0, 0, 0}, {B, H + 2, 1, 1});
    padded = mx::concatenate({left, vpad, right}, 2);
  } else {
    padded = mx::pad(alpha, {{0, 0}, {1, 1}, {1, 1}, {0, 0}}, mx::array(0.0f, mx::float32));
  }
  mx::array m = mx::slice(padded, {0, 0, 0, 0}, {B, H, W, 1});
  for (int dy = 0; dy < 3; ++dy) {
    for (int dx = 0; dx < 3; ++dx) {
      if (dy == 0 && dx == 0) continue;
      m = mx::maximum(m, mx::slice(padded, {0, dy, dx, 0}, {B, dy + H, dx + W, 1}));
    }
  }
  return m;
}

// Single-dispatch fused Metal 3x3 post-step alive masking (replaces 11+ MLX slice/max ops!)
mx::array metal_nca_post_alive(
    const mx::array& grid,
    int alpha_ch,
    float alive_th,
    bool wrap_boundary) {
  static const auto alive_kernel = mx::fast::metal_kernel(
      "mane_nca_post_alive",
      {"grid", "meta", "fparams"},
      {"out"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), H = uint(meta[1]), W = uint(meta[2]), C = uint(meta[3]);
        int alpha_ch = meta[4], wrap_b = meta[5];
        uint total = P * H * W;
        if (tid >= total) return;

        uint hw = H * W;
        uint p = tid / hw;
        uint rem = tid - p * hw;
        uint y = rem / W;
        uint x = rem - y * W;
        float alive_th = fparams[0];

        device const float* gbase = grid + p * hw * C;
        float max_a = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
          int ny = int(y) + dy;
          if (wrap_b != 0) ny = (ny + int(H)) % int(H);
          if (ny < 0 || ny >= int(H)) continue;
          for (int dx = -1; dx <= 1; ++dx) {
            int nx = int(x) + dx;
            if (wrap_b != 0) nx = (nx + int(W)) % int(W);
            if (nx < 0 || nx >= int(W)) continue;
            float av = gbase[(uint(ny) * W + uint(nx)) * C + uint(alpha_ch)];
            if (av > max_a) max_a = av;
          }
        }
        device const float* src = gbase + (y * W + x) * C;
        device float* dst = out + tid * C;
        if (max_a > alive_th) {
          for (uint c = 0; c < C; ++c) dst[c] = src[c];
        } else {
          for (uint c = 0; c < C; ++c) dst[c] = 0.0f;
        }
      )");

  int P = grid.shape(0), H = grid.shape(1), W = grid.shape(2), C = grid.shape(3);
  int total = kernels::checked_total_threads(P, H, W, "nca_post_alive");
  auto meta = mx::array({P, H, W, C, alpha_ch, wrap_boundary ? 1 : 0}, mx::int32);
  auto fparams = mx::array({alive_th}, mx::float32);
  int tg = kernels::pick_threadgroup_x(total);
  return alive_kernel(
      {grid, meta, fparams},
      {{P, H, W, C}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];
}

// High-throughput hybrid Metal + hardware-GEMM NCA population step:
//   1. Fused Metal perception + pre-alive + stochastic fire mask -> perc (P, H*W, perc_dim), state_flag (P, H*W)
//   2. Hardware simdgroup_matrix batched mx::matmul for the 2-layer ReLU MLP (zero per-pixel W1/W2 streaming!)
//   3. Fused Metal apply + clamp + 1-dispatch post-alive mask
mx::array metal_nca_step_pop_unpacked(
    const mx::array& grid,
    const mx::array& W1,
    const mx::array& b1,
    const mx::array& W2,
    const mx::array& b2,
    const NcaConfig& cfg,
    uint32_t seed32) {
  static const auto perceive_kernel = mx::fast::metal_kernel(
      "mane_nca_perceive_pop_v2",
      {"grid", "meta", "fparams"},
      {"perc", "flags"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), H = uint(meta[1]), W = uint(meta[2]), C = uint(meta[3]);
        int alpha_ch = meta[4], use_lap = meta[5], wrap_b = meta[6];
        uint seed = uint(meta[7]);
        uint total = P * H * W;
        if (tid >= total) return;

        uint hw = H * W;
        uint p = tid / hw;
        uint rem = tid - p * hw;
        uint y = rem / W;
        uint x = rem - y * W;
        float fire_rate = fparams[0];
        float alive_th = fparams[1];

        uint perc_dim = (use_lap != 0 ? 4u : 3u) * C;
        device const float* gbase = grid + p * hw * C;
        device float* pout = perc + tid * perc_dim;

        bool pre_alive = true;
        if (alpha_ch >= 0 && alive_th > 0.0f) {
          float max_a = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            int ny = int(y) + dy;
            if (wrap_b != 0) ny = (ny + int(H)) % int(H);
            if (ny < 0 || ny >= int(H)) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              int nx = int(x) + dx;
              if (wrap_b != 0) nx = (nx + int(W)) % int(W);
              if (nx < 0 || nx >= int(W)) continue;
              float av = gbase[(uint(ny) * W + uint(nx)) * C + uint(alpha_ch)];
              if (av > max_a) max_a = av;
            }
          }
          pre_alive = (max_a > alive_th);
        }

        if (!pre_alive) {
          flags[tid] = 0;  // dead
          for (uint k = 0; k < perc_dim; ++k) pout[k] = 0.0f;
          return;
        }

        bool fire = true;
        if (fire_rate < 0.999999f) {
          uint h = seed ^ (tid * 0x9e3779b9u);
          h ^= h >> 16; h *= 0x85ebca6bu;
          h ^= h >> 13; h *= 0xc2b2ae35u;
          h ^= h >> 16;
          float u = float(h >> 8) * (1.0f / 16777216.0f);
          fire = (u < fire_rate);
        }
        if (!fire) {
          flags[tid] = 1;  // alive but did not fire -> copy cur
          for (uint k = 0; k < perc_dim; ++k) pout[k] = 0.0f;
          return;
        }

        flags[tid] = 2;  // alive & fired
        device const float* cur = gbase + (y * W + x) * C;
        for (uint c = 0; c < C; ++c) {
          pout[c] = cur[c];
          pout[C + c] = 0.0f;
          pout[2 * C + c] = 0.0f;
          if (use_lap != 0) pout[3 * C + c] = 0.0f;
        }

        const float kx[9] = {-1.0f, 0.0f, 1.0f, -2.0f, 0.0f, 2.0f, -1.0f, 0.0f, 1.0f};
        const float ky[9] = {-1.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 1.0f};
        const float kl[9] = {1.0f, 2.0f, 1.0f, 2.0f, -12.0f, 2.0f, 1.0f, 2.0f, 1.0f};

        int ki = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          int ny = int(y) + dy;
          if (wrap_b != 0) ny = (ny + int(H)) % int(H);
          bool y_ok = (ny >= 0 && ny < int(H));
          for (int dx = -1; dx <= 1; ++dx, ++ki) {
            if (!y_ok) continue;
            int nx = int(x) + dx;
            if (wrap_b != 0) nx = (nx + int(W)) % int(W);
            if (nx < 0 || nx >= int(W)) continue;
            device const float* nb = gbase + (uint(ny) * W + uint(nx)) * C;
            float wx = kx[ki] * 0.125f;
            float wy = ky[ki] * 0.125f;
            float wl = kl[ki] * 0.0625f;
            for (uint c = 0; c < C; ++c) {
              float v = nb[c];
              pout[C + c] += wx * v;
              pout[2 * C + c] += wy * v;
              if (use_lap != 0) pout[3 * C + c] += wl * v;
            }
          }
        }
      )");

  static const auto apply_kernel = mx::fast::metal_kernel(
      "mane_nca_apply_pop_v2",
      {"grid", "dx", "flags", "meta", "fparams"},
      {"grid_mid"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint total = uint(meta[0]);
        uint C = uint(meta[1]);
        if (tid >= total) return;

        float step_sz = fparams[0];
        float clamp_v = fparams[1];
        int fl = flags[tid];
        device const float* cur = grid + tid * C;
        device const float* del = dx + tid * C;
        device float* dst = grid_mid + tid * C;

        if (fl == 0) {
          for (uint c = 0; c < C; ++c) dst[c] = 0.0f;
        } else if (fl == 1) {
          for (uint c = 0; c < C; ++c) dst[c] = cur[c];
        } else {
          for (uint c = 0; c < C; ++c) {
            dst[c] = metal::clamp(cur[c] + step_sz * del[c], -clamp_v, clamp_v);
          }
        }
      )");

  int P = grid.shape(0), H = grid.shape(1), W = grid.shape(2), C = cfg.channels;
  int hw = H * W;
  int perc_dim = (cfg.use_laplacian ? 4 : 3) * C;
  int total = kernels::checked_total_threads(P, H, W, "nca_step");
  int tg = kernels::pick_threadgroup_x(total);

  auto p_meta = mx::array(
      {P, H, W, C, cfg.alpha_channel, cfg.use_laplacian ? 1 : 0,
       cfg.wrap_boundary ? 1 : 0, static_cast<int32_t>(seed32)},
      mx::int32);
  auto p_fparams = mx::array({cfg.fire_rate, cfg.alive_threshold}, mx::float32);
  auto p_outs = perceive_kernel(
      {grid, p_meta, p_fparams},
      {{P, hw, perc_dim}, {total}},
      {mx::float32, mx::int32},
      {total, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device());

  // Hardware simdgroup_matrix batched MLP: (P, H*W, perc_dim) -> (P, H*W, HID) -> (P, H*W, C)
  auto h = mx::maximum(mx::array(0.0f, mx::float32), mx::matmul(p_outs[0], W1) + b1);
  auto dx = mx::matmul(h, W2) + b2;

  auto a_meta = mx::array({total, C}, mx::int32);
  auto a_fparams = mx::array({cfg.step_size, cfg.state_clamp}, mx::float32);
  auto mid = apply_kernel(
      {grid, dx, p_outs[1], a_meta, a_fparams},
      {{P, H, W, C}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {},
      std::nullopt,
      false,
      mx::default_device())[0];

  if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
    return metal_nca_post_alive(mid, cfg.alpha_channel, cfg.alive_threshold, cfg.wrap_boundary);
  }
  return mid;
}

mx::array metal_nca_step_pop(
    const mx::array& grid,
    const mx::array& params,
    const NcaConfig& cfg,
    uint32_t seed32) {
  int P = grid.shape(0), C = cfg.channels, hid = cfg.hidden_dim;
  int perc_dim = (cfg.use_laplacian ? 4 : 3) * C;
  int off = 0;
  auto W1 = mx::reshape(mx::slice(params, {0, off}, {P, off + perc_dim * hid}), {P, perc_dim, hid});
  off += perc_dim * hid;
  auto b1 = mx::reshape(mx::slice(params, {0, off}, {P, off + hid}), {P, 1, hid});
  off += hid;
  auto W2 = mx::reshape(mx::slice(params, {0, off}, {P, off + hid * C}), {P, hid, C});
  off += hid * C;
  auto b2 = mx::reshape(mx::slice(params, {0, off}, {P, off + C}), {P, 1, C});
  return metal_nca_step_pop_unpacked(grid, W1, b1, W2, b2, cfg, seed32);
}

mx::array cpu_nca_step_pop(
    const mx::array& grid,
    const mx::array& params,
    const NcaConfig& cfg,
    uint32_t seed32) {
  auto gc = mx::contiguous(mx::astype(grid, mx::float32));
  auto pc = mx::contiguous(mx::astype(params, mx::float32));
  mx::eval({gc, pc});

  int P = gc.shape(0), H = gc.shape(1), W = gc.shape(2), C = cfg.channels;
  int hid = cfg.hidden_dim;
  int stride = pc.shape(1);
  int perc_dim = nca_perception_dim(cfg);
  const float* gp = gc.data<float>();
  const float* pp = pc.data<float>();

  std::vector<float> mid(static_cast<size_t>(P * H * W * C), 0.0f);
  static constexpr float kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  static constexpr float ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
  static constexpr float kl[9] = {1, 2, 1, 2, -12, 2, 1, 2, 1};

  float p_id[32], p_gx[32], p_gy[32], p_lap[32], dx_out[32];

  for (int p = 0; p < P; ++p) {
    const float* gbase = gp + static_cast<size_t>(p * H * W * C);
    const float* W1 = pp + static_cast<size_t>(p * stride);
    const float* b1 = W1 + perc_dim * hid;
    const float* W2 = b1 + hid;
    const float* b2 = W2 + hid * C;

    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        uint32_t tid = static_cast<uint32_t>((p * H + y) * W + x);
        float* obase = mid.data() + static_cast<size_t>(tid) * C;

        bool pre_alive = true;
        if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
          float max_a = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            int ny = y + dy;
            if (cfg.wrap_boundary) ny = (ny + H) % H;
            if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              int nx = x + dx;
              if (cfg.wrap_boundary) nx = (nx + W) % W;
              if (nx < 0 || nx >= W) continue;
              max_a = std::max(max_a, gbase[(ny * W + nx) * C + cfg.alpha_channel]);
            }
          }
          pre_alive = (max_a > cfg.alive_threshold);
        }
        if (!pre_alive) continue;

        const float* cur = gbase + (y * W + x) * C;
        if (cfg.fire_rate < 0.999999f && hash_u01_cpu(seed32, tid) >= cfg.fire_rate) {
          std::copy_n(cur, C, obase);
          continue;
        }

        for (int c = 0; c < C; ++c) {
          p_id[c] = cur[c];
          p_gx[c] = 0.0f;
          p_gy[c] = 0.0f;
          p_lap[c] = 0.0f;
        }
        int ki = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          int ny = y + dy;
          if (cfg.wrap_boundary) ny = (ny + H) % H;
          bool y_ok = (ny >= 0 && ny < H);
          for (int dx = -1; dx <= 1; ++dx, ++ki) {
            if (!y_ok) continue;
            int nx = x + dx;
            if (cfg.wrap_boundary) nx = (nx + W) % W;
            if (nx < 0 || nx >= W) continue;
            const float* nb = gbase + (ny * W + nx) * C;
            float wx = kx[ki] * 0.125f, wy = ky[ki] * 0.125f, wl = kl[ki] * 0.0625f;
            for (int c = 0; c < C; ++c) {
              float v = nb[c];
              p_gx[c] += wx * v;
              p_gy[c] += wy * v;
              if (cfg.use_laplacian) p_lap[c] += wl * v;
            }
          }
        }

        for (int c = 0; c < C; ++c) dx_out[c] = b2[c];
        for (int h = 0; h < hid; ++h) {
          float acc = b1[h];
          for (int c = 0; c < C; ++c) {
            acc += p_id[c] * W1[c * hid + h];
            acc += p_gx[c] * W1[(C + c) * hid + h];
            acc += p_gy[c] * W1[(2 * C + c) * hid + h];
            if (cfg.use_laplacian) acc += p_lap[c] * W1[(3 * C + c) * hid + h];
          }
          if (acc > 0.0f) {
            const float* w2_row = W2 + h * C;
            for (int c = 0; c < C; ++c) dx_out[c] += acc * w2_row[c];
          }
        }

        for (int c = 0; c < C; ++c) {
          float v = p_id[c] + cfg.step_size * dx_out[c];
          obase[c] = std::max(-cfg.state_clamp, std::min(cfg.state_clamp, v));
        }
      }
    }
  }

  auto out = mx::array(mid.data(), {P, H, W, C}, mx::float32);
  if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
    auto alpha = mx::slice(out, {0, 0, 0, cfg.alpha_channel}, {P, H, W, cfg.alpha_channel + 1});
    auto post_alive = mx::greater(maxpool3x3_alive(alpha, cfg.wrap_boundary), mx::array(cfg.alive_threshold, mx::float32));
    return out * mx::astype(post_alive, mx::float32);
  }
  return out;
}

} // namespace

// ============================================================================
// 1. Growing NCA Public API
// ============================================================================

int nca_perception_dim(const NcaConfig& config) {
  validate_nca_config(config);
  return (config.use_laplacian ? 4 : 3) * config.channels;
}

int nca_num_params(const NcaConfig& config) {
  int p = nca_perception_dim(config);
  int h = config.hidden_dim;
  int c = config.channels;
  return p * h + h + h * c + c;
}

mx::array nca_seed_grid(
    int batch_size,
    int height,
    int width,
    int channels,
    int alpha_channel) {
  if (batch_size <= 0 || height <= 0 || width <= 0 || channels <= 0) {
    throw std::invalid_argument("nca_seed_grid: dimensions must be > 0");
  }
  std::vector<float> buf(static_cast<size_t>(batch_size * height * width * channels), 0.0f);
  int cy = height / 2;
  int cx = width / 2;
  int c0 = (alpha_channel >= 0 && alpha_channel < channels) ? alpha_channel : 0;
  for (int b = 0; b < batch_size; ++b) {
    size_t base = static_cast<size_t>(((b * height + cy) * width + cx) * channels);
    for (int c = c0; c < channels; ++c) {
      buf[base + static_cast<size_t>(c)] = 1.0f;
    }
  }
  return mx::array(buf.data(), {batch_size, height, width, channels}, mx::float32);
}

mx::array nca_apply_damage(const mx::array& grid, float cx, float cy, float radius) {
  if (grid.ndim() != 4) {
    throw std::invalid_argument("nca_apply_damage: grid must have shape (B, H, W, C)");
  }
  int H = grid.shape(1), W = grid.shape(2);
  auto ys = mx::reshape(mx::arange(H, mx::float32), {1, H, 1, 1});
  auto xs = mx::reshape(mx::arange(W, mx::float32), {1, 1, W, 1});
  auto d2 = mx::square(xs - mx::array(cx, mx::float32)) + mx::square(ys - mx::array(cy, mx::float32));
  auto keep = mx::astype(mx::greater(d2, mx::array(radius * radius, mx::float32)), mx::float32);
  return mx::astype(grid, mx::float32) * keep;
}

mx::array nca_perceive(const mx::array& grid, bool use_laplacian, bool wrap_boundary) {
  if (grid.ndim() != 4) {
    throw std::invalid_argument("nca_perceive: grid must have shape (B, H, W, C)");
  }
  auto g = mx::astype(grid, mx::float32);
  int B = g.shape(0), H = g.shape(1), W = g.shape(2), C = g.shape(3);

  mx::array p = g;
  if (wrap_boundary) {
    auto top = mx::slice(g, {0, H - 1, 0, 0}, {B, H, W, C});
    auto bot = mx::slice(g, {0, 0, 0, 0}, {B, 1, W, C});
    auto vp = mx::concatenate({top, g, bot}, 1);
    auto left = mx::slice(vp, {0, 0, W - 1, 0}, {B, H + 2, W, C});
    auto right = mx::slice(vp, {0, 0, 0, 0}, {B, H + 2, 1, C});
    p = mx::concatenate({left, vp, right}, 2);
  } else {
    p = mx::pad(g, {{0, 0}, {1, 1}, {1, 1}, {0, 0}}, mx::array(0.0f, mx::float32));
  }

  auto nw = mx::slice(p, {0, 0, 0, 0}, {B, H, W, C});
  auto n  = mx::slice(p, {0, 0, 1, 0}, {B, H, W + 1, C});
  auto ne = mx::slice(p, {0, 0, 2, 0}, {B, H, W + 2, C});
  auto w  = mx::slice(p, {0, 1, 0, 0}, {B, H + 1, W, C});
  auto e  = mx::slice(p, {0, 1, 2, 0}, {B, H + 1, W + 2, C});
  auto sw = mx::slice(p, {0, 2, 0, 0}, {B, H + 2, W, C});
  auto s  = mx::slice(p, {0, 2, 1, 0}, {B, H + 2, W + 1, C});
  auto se = mx::slice(p, {0, 2, 2, 0}, {B, H + 2, W + 2, C});

  auto gx = mx::array(0.125f, mx::float32) * ((ne + mx::array(2.0f, mx::float32) * e + se) -
                                              (nw + mx::array(2.0f, mx::float32) * w + sw));
  auto gy = mx::array(0.125f, mx::float32) * ((sw + mx::array(2.0f, mx::float32) * s + se) -
                                              (nw + mx::array(2.0f, mx::float32) * n + ne));
  if (!use_laplacian) {
    return mx::concatenate({g, gx, gy}, 3);
  }
  auto lap = mx::array(0.0625f, mx::float32) *
             (nw + ne + sw + se + mx::array(2.0f, mx::float32) * (n + s + e + w) -
              mx::array(12.0f, mx::float32) * g);
  return mx::concatenate({g, gx, gy, lap}, 3);
}

mx::array nca_step(
    const mx::array& grid,
    const mx::array& params,
    const NcaConfig& config,
    const mx::array& rng_key) {
  validate_nca_config(config);
  if (grid.ndim() != 4 || grid.shape(3) != config.channels) {
    throw std::invalid_argument("nca_step: grid must have shape (B, H, W, channels)");
  }
  int expected_p = nca_num_params(config);

  // Path A: 1D shared params (num_params,) -> fully differentiable MLX graph (works with mx.grad!)
  if (params.ndim() == 1) {
    if (params.shape(0) != expected_p) {
      throw std::invalid_argument("nca_step: params length does not match nca_num_params(config)");
    }
    auto g = mx::astype(grid, mx::float32);
    auto p = mx::astype(params, mx::float32);
    int B = g.shape(0), H = g.shape(1), W = g.shape(2), C = config.channels;
    int perc_dim = nca_perception_dim(config);
    int hid = config.hidden_dim;

    bool do_alive = (config.alpha_channel >= 0 && config.alpha_channel < C && config.alive_threshold > 0.0f);
    mx::array pre_mask = mx::ones({B, H, W, 1}, mx::float32);
    if (do_alive) {
      auto a0 = mx::slice(g, {0, 0, 0, config.alpha_channel}, {B, H, W, config.alpha_channel + 1});
      pre_mask = mx::astype(
          mx::greater(maxpool3x3_alive(a0, config.wrap_boundary), mx::array(config.alive_threshold, mx::float32)),
          mx::float32);
    }

    auto perc = nca_perceive(g, config.use_laplacian, config.wrap_boundary);  // (B, H, W, perc_dim)
    int off = 0;
    auto W1 = mx::reshape(mx::slice(p, {off}, {off + perc_dim * hid}), {perc_dim, hid});
    off += perc_dim * hid;
    auto b1 = mx::slice(p, {off}, {off + hid});
    off += hid;
    auto W2 = mx::reshape(mx::slice(p, {off}, {off + hid * C}), {hid, C});
    off += hid * C;
    auto b2 = mx::slice(p, {off}, {off + C});

    auto h = mx::maximum(mx::array(0.0f, mx::float32), mx::matmul(perc, W1) + b1);
    auto dx = mx::matmul(h, W2) + b2;

    if (config.fire_rate < 0.999999f) {
      auto u = mx::random::uniform(0.0f, 1.0f, {B, H, W, 1}, mx::float32, rng_key);
      auto fire = mx::astype(mx::less(u, mx::array(config.fire_rate, mx::float32)), mx::float32);
      dx = dx * fire;
    }

    auto next = mx::clip(
        g + mx::array(config.step_size, mx::float32) * dx,
        mx::array(-config.state_clamp, mx::float32),
        mx::array(config.state_clamp, mx::float32));

    if (do_alive) {
      next = next * pre_mask;
      auto a1 = mx::slice(next, {0, 0, 0, config.alpha_channel}, {B, H, W, config.alpha_channel + 1});
      auto post_mask = mx::astype(
          mx::greater(maxpool3x3_alive(a1, config.wrap_boundary), mx::array(config.alive_threshold, mx::float32)),
          mx::float32);
      next = next * post_mask;
    }
    return next;
  }

  // Path B: 2D population params (P, num_params) -> fused zero-allocation Metal kernel!
  if (params.ndim() != 2 || params.shape(0) != grid.shape(0) || params.shape(1) != expected_p) {
    throw std::invalid_argument("nca_step: 2D params must have shape (P, nca_num_params(config))");
  }
  uint32_t seed32 = key_to_seed32(rng_key, 0x13579bdfu);
  if (kernels::is_gpu_active()) {
    return metal_nca_step_pop(
        mx::contiguous(mx::astype(grid, mx::float32)),
        mx::contiguous(mx::astype(params, mx::float32)),
        config,
        seed32);
  }
  return cpu_nca_step_pop(grid, params, config, seed32);
}

mx::array nca_rollout(
    const mx::array& grid,
    const mx::array& params,
    int steps,
    const NcaConfig& config,
    const mx::array& rng_key) {
  if (steps < 0) {
    throw std::invalid_argument("nca_rollout: steps must be >= 0");
  }
  auto cur = mx::astype(grid, mx::float32);
  if (steps == 0) return cur;

  if (params.ndim() == 1) {
    mx::array k = rng_key;
    for (int t = 0; t < steps; ++t) {
      auto ks = mx::random::split(k);
      k = ks.first;
      cur = nca_step(cur, params, config, ks.second);
    }
    return cur;
  }

  // Population mode: avoid per-step key_to_seed32 host syncs! Extract base seed once!
  validate_nca_config(config);
  int expected_p = nca_num_params(config);
  if (params.ndim() != 2 || params.shape(0) != grid.shape(0) || params.shape(1) != expected_p) {
    throw std::invalid_argument("nca_rollout: 2D params must have shape (P, nca_num_params(config))");
  }
  auto p_cont = mx::contiguous(mx::astype(params, mx::float32));
  uint32_t base_seed = key_to_seed32(rng_key, 0x2468ace0u);
  bool gpu = kernels::is_gpu_active();
  if (gpu) {
    // Unpack W1/b1/W2/b2 ONCE outside the rollout loop!
    int P = cur.shape(0), C = config.channels, hid = config.hidden_dim;
    int perc_dim = (config.use_laplacian ? 4 : 3) * C;
    int off = 0;
    auto W1 = mx::reshape(mx::slice(p_cont, {0, off}, {P, off + perc_dim * hid}), {P, perc_dim, hid});
    off += perc_dim * hid;
    auto b1 = mx::reshape(mx::slice(p_cont, {0, off}, {P, off + hid}), {P, 1, hid});
    off += hid;
    auto W2 = mx::reshape(mx::slice(p_cont, {0, off}, {P, off + hid * C}), {P, hid, C});
    off += hid * C;
    auto b2 = mx::reshape(mx::slice(p_cont, {0, off}, {P, off + C}), {P, 1, C});
    cur = mx::contiguous(cur);
    for (int t = 0; t < steps; ++t) {
      uint32_t step_seed = base_seed ^ (static_cast<uint32_t>(t + 1) * 0x9e3779b9u);
      cur = metal_nca_step_pop_unpacked(cur, W1, b1, W2, b2, config, step_seed);
    }
    return cur;
  }
  for (int t = 0; t < steps; ++t) {
    uint32_t step_seed = base_seed ^ (static_cast<uint32_t>(t + 1) * 0x9e3779b9u);
    cur = cpu_nca_step_pop(cur, p_cont, config, step_seed);
  }
  return cur;
}

// ============================================================================
// 2. CA-NEAT — Evolving Variable-Topology NEAT Rules as Cellular Automata
// ============================================================================

int ca_neat_input_dim(const CaNeatConfig& config) {
  validate_ca_neat_config(config);
  return (config.use_sobel ? 3 : 2) * config.channels;
}

namespace {

mx::array metal_ca_neat_step(
    const mx::array& grid,
    const NeatBatch& batch,
    const CaNeatConfig& cfg,
    uint32_t seed32) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_ca_neat_step_t",
      {"grid", "node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src",
       "edge_weight", "meta", "fparams"},
      {"grid_mid"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]), H = uint(meta[1]), W = uint(meta[2]), C = uint(meta[3]);
        uint n_in = uint(meta[4]), max_n = uint(meta[5]), max_c = uint(meta[6]);
        int use_sobel = meta[7], alpha_ch = meta[8], wrap_b = meta[9];
        uint seed = uint(meta[10]);
        uint total = P * H * W;
        if (tid >= total) return;

        uint hw = H * W;
        uint p = tid / hw;
        uint rem = tid - p * hw;
        uint y = rem / W;
        uint x = rem - y * W;

        float fire_rate = fparams[0];
        float alive_th = fparams[1];
        float step_sz = fparams[2];
        float clamp_v = fparams[3];

        device const float* gbase = grid + p * hw * C;
        device float* obase = grid_mid + tid * C;

        if (alpha_ch >= 0 && alive_th > 0.0f) {
          float max_a = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            int ny = int(y) + dy;
            if (wrap_b != 0) ny = (ny + int(H)) % int(H);
            if (ny < 0 || ny >= int(H)) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              int nx = int(x) + dx;
              if (wrap_b != 0) nx = (nx + int(W)) % int(W);
              if (nx < 0 || nx >= int(W)) continue;
              float av = gbase[(uint(ny) * W + uint(nx)) * C + uint(alpha_ch)];
              if (av > max_a) max_a = av;
            }
          }
          if (max_a <= alive_th) {
            for (uint c = 0; c < C; ++c) obase[c] = 0.0f;
            return;
          }
        }

        device const float* cur = gbase + (y * W + x) * C;
        if (fire_rate < 0.999999f) {
          uint h = seed ^ (tid * 0x9e3779b9u);
          h ^= h >> 16; h *= 0x85ebca6bu;
          h ^= h >> 13; h *= 0xc2b2ae35u;
          h ^= h >> 16;
          float u = float(h >> 8) * (1.0f / 16777216.0f);
          if (u >= fire_rate) {
            for (uint c = 0; c < C; ++c) obase[c] = cur[c];
            return;
          }
        }

        float act[MAX_N];
        for (uint c = 0; c < C; ++c) {
          act[c] = cur[c];
          act[C + c] = 0.0f;
          if (use_sobel != 0) act[2 * C + c] = 0.0f;
        }

        const float kx[9] = {-1.0f, 0.0f, 1.0f, -2.0f, 0.0f, 2.0f, -1.0f, 0.0f, 1.0f};
        const float ky[9] = {-1.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 1.0f};
        int ki = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          int ny = int(y) + dy;
          if (wrap_b != 0) ny = (ny + int(H)) % int(H);
          bool y_ok = (ny >= 0 && ny < int(H));
          for (int dx = -1; dx <= 1; ++dx, ++ki) {
            if (!y_ok) continue;
            int nx = int(x) + dx;
            if (wrap_b != 0) nx = (nx + int(W)) % int(W);
            if (nx < 0 || nx >= int(W)) continue;
            device const float* nb = gbase + (uint(ny) * W + uint(nx)) * C;
            if (use_sobel != 0) {
              float wx = kx[ki] * 0.125f, wy = ky[ki] * 0.125f;
              for (uint c = 0; c < C; ++c) {
                float v = nb[c];
                act[C + c] += wx * v;
                act[2 * C + c] += wy * v;
              }
            } else if (!(dy == 0 && dx == 0)) {
              for (uint c = 0; c < C; ++c) {
                act[C + c] += 0.125f * nb[c];
              }
            }
          }
        }

        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;
        for (uint n = n_in; n < n_total; ++n) {
          float sum = node_bias[n_base + n];
          int e0 = edge_start[n_base + n];
          int e1 = edge_end[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
          }
          int ak = node_act[n_base + n];
          if (ak == 1) act[n] = metal::fast::tanh(sum);
          else if (ak == 2) act[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
          else if (ak == 3) act[n] = sum > 0.0f ? sum : 0.0f;
          else if (ak == 4) act[n] = metal::fast::sin(3.14159265358979323846f * sum);
          else if (ak == 5) act[n] = metal::exp(-sum * sum);
          else if (ak == 6) act[n] = metal::abs(sum);
          else if (ak == 7) act[n] = metal::fast::cos(3.14159265358979323846f * sum);
          else if (ak == 8) { float sq = sum * sum; act[n] = sq > 16.0f ? 16.0f : sq; }
          else if (ak == 9) act[n] = sum > 0.0f ? 1.0f : -1.0f;
          else if (ak == 10) { float hh = 1.0f - metal::abs(sum); act[n] = hh > 0.0f ? hh : 0.0f; }
          else act[n] = sum;
        }

        uint out_start = n_total - C;
        for (uint c = 0; c < C; ++c) {
          obase[c] = metal::clamp(cur[c] + step_sz * act[out_start + c], -clamp_v, clamp_v);
        }
      )");

  int P = grid.shape(0), H = grid.shape(1), W = grid.shape(2), C = cfg.channels;
  int total = kernels::checked_total_threads(P, H, W, "ca_neat_step");
  int bucket = kernels::pick_neat_max_n_bucket(batch.max_nodes);
  auto meta = mx::array(
      {P, H, W, C, batch.num_inputs, batch.max_nodes, batch.max_conns,
       cfg.use_sobel ? 1 : 0, cfg.alpha_channel, cfg.wrap_boundary ? 1 : 0,
       static_cast<int32_t>(seed32)},
      mx::int32);
  auto fparams = mx::array({cfg.fire_rate, cfg.alive_threshold, cfg.step_size, cfg.state_clamp}, mx::float32);
  int tg = kernels::pick_threadgroup_x(total);
  auto mid = kernel(
      {grid, batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
       batch.edge_end, batch.edge_src, batch.edge_weight, meta, fparams},
      {{P, H, W, C}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device())[0];

  if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
    auto alpha = mx::slice(mid, {0, 0, 0, cfg.alpha_channel}, {P, H, W, cfg.alpha_channel + 1});
    auto post_alive = mx::greater(maxpool3x3_alive(alpha, cfg.wrap_boundary), mx::array(cfg.alive_threshold, mx::float32));
    return mid * mx::astype(post_alive, mx::float32);
  }
  return mid;
}

mx::array cpu_ca_neat_step(
    const mx::array& grid,
    const NeatBatch& batch,
    const CaNeatConfig& cfg,
    uint32_t seed32) {
  auto gc = mx::contiguous(mx::astype(grid, mx::float32));
  mx::eval({gc, batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight});

  int P = gc.shape(0), H = gc.shape(1), W = gc.shape(2), C = cfg.channels;
  int n_in = batch.num_inputs, max_n = batch.max_nodes, max_c = batch.max_conns;
  const float* gp = gc.data<float>();
  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();

  std::vector<float> mid(static_cast<size_t>(P * H * W * C), 0.0f);
  static constexpr float kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  static constexpr float ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
  float act[128];

  for (int p = 0; p < P; ++p) {
    const float* gbase = gp + static_cast<size_t>(p * H * W * C);
    int n_total = ncnt_p[p];
    int n_base = p * max_n;
    int e_base = p * max_c;
    int out_start = n_total - C;

    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        uint32_t tid = static_cast<uint32_t>((p * H + y) * W + x);
        float* obase = mid.data() + static_cast<size_t>(tid) * C;

        if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
          float max_a = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            int ny = y + dy;
            if (cfg.wrap_boundary) ny = (ny + H) % H;
            if (ny < 0 || ny >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              int nx = x + dx;
              if (cfg.wrap_boundary) nx = (nx + W) % W;
              if (nx < 0 || nx >= W) continue;
              max_a = std::max(max_a, gbase[(ny * W + nx) * C + cfg.alpha_channel]);
            }
          }
          if (max_a <= cfg.alive_threshold) continue;
        }

        const float* cur = gbase + (y * W + x) * C;
        if (cfg.fire_rate < 0.999999f && hash_u01_cpu(seed32, tid) >= cfg.fire_rate) {
          std::copy_n(cur, C, obase);
          continue;
        }

        for (int c = 0; c < C; ++c) {
          act[c] = cur[c];
          act[C + c] = 0.0f;
          if (cfg.use_sobel) act[2 * C + c] = 0.0f;
        }
        int ki = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          int ny = y + dy;
          if (cfg.wrap_boundary) ny = (ny + H) % H;
          bool y_ok = (ny >= 0 && ny < H);
          for (int dx = -1; dx <= 1; ++dx, ++ki) {
            if (!y_ok) continue;
            int nx = x + dx;
            if (cfg.wrap_boundary) nx = (nx + W) % W;
            if (nx < 0 || nx >= W) continue;
            const float* nb = gbase + (ny * W + nx) * C;
            if (cfg.use_sobel) {
              float wx = kx[ki] * 0.125f, wy = ky[ki] * 0.125f;
              for (int c = 0; c < C; ++c) {
                float v = nb[c];
                act[C + c] += wx * v;
                act[2 * C + c] += wy * v;
              }
            } else if (!(dy == 0 && dx == 0)) {
              for (int c = 0; c < C; ++c) act[C + c] += 0.125f * nb[c];
            }
          }
        }

        for (int n = n_in; n < n_total; ++n) {
          float sum = bias_p[n_base + n];
          int e0 = estart_p[n_base + n], e1 = eend_p[n_base + n];
          for (int e = e0; e < e1; ++e) sum += ew_p[e_base + e] * act[esrc_p[e_base + e]];
          act[n] = apply_neat_act_cpu(sum, act_p[n_base + n]);
        }
        for (int c = 0; c < C; ++c) {
          float v = cur[c] + cfg.step_size * act[out_start + c];
          obase[c] = std::max(-cfg.state_clamp, std::min(cfg.state_clamp, v));
        }
      }
    }
  }

  auto out = mx::array(mid.data(), {P, H, W, C}, mx::float32);
  if (cfg.alpha_channel >= 0 && cfg.alpha_channel < C && cfg.alive_threshold > 0.0f) {
    auto alpha = mx::slice(out, {0, 0, 0, cfg.alpha_channel}, {P, H, W, cfg.alpha_channel + 1});
    auto post_alive = mx::greater(maxpool3x3_alive(alpha, cfg.wrap_boundary), mx::array(cfg.alive_threshold, mx::float32));
    return out * mx::astype(post_alive, mx::float32);
  }
  return out;
}

} // namespace

mx::array ca_neat_step(
    const mx::array& grid,
    const NeatBatch& batch,
    const CaNeatConfig& config,
    const mx::array& rng_key) {
  validate_ca_neat_config(config);
  int expected_in = ca_neat_input_dim(config);
  if (grid.ndim() != 4 || grid.shape(0) != batch.popsize || grid.shape(3) != config.channels) {
    throw std::invalid_argument("ca_neat_step: grid must have shape (batch.popsize, H, W, channels)");
  }
  if (batch.num_inputs != expected_in || batch.num_outputs != config.channels) {
    throw std::invalid_argument(
        "ca_neat_step: NeatBatch must have num_inputs=" + std::to_string(expected_in) +
        " and num_outputs=" + std::to_string(config.channels));
  }
  uint32_t seed32 = key_to_seed32(rng_key, 0x55aa55aau);
  if (kernels::is_gpu_active()) {
    return metal_ca_neat_step(mx::contiguous(mx::astype(grid, mx::float32)), batch, config, seed32);
  }
  return cpu_ca_neat_step(grid, batch, config, seed32);
}

mx::array ca_neat_rollout(
    const mx::array& grid,
    const NeatBatch& batch,
    int steps,
    const CaNeatConfig& config,
    const mx::array& rng_key) {
  validate_ca_neat_config(config);
  if (steps < 0) throw std::invalid_argument("ca_neat_rollout: steps must be >= 0");
  int expected_in = ca_neat_input_dim(config);
  if (grid.ndim() != 4 || grid.shape(0) != batch.popsize || grid.shape(3) != config.channels) {
    throw std::invalid_argument("ca_neat_rollout: grid must have shape (batch.popsize, H, W, channels)");
  }
  if (batch.num_inputs != expected_in || batch.num_outputs != config.channels) {
    throw std::invalid_argument("ca_neat_rollout: NeatBatch input/output dims do not match CaNeatConfig");
  }
  auto cur = mx::contiguous(mx::astype(grid, mx::float32));
  if (steps == 0) return cur;
  uint32_t base_seed = key_to_seed32(rng_key, 0x31415926u);
  bool gpu = kernels::is_gpu_active();
  for (int t = 0; t < steps; ++t) {
    uint32_t s = base_seed ^ (static_cast<uint32_t>(t + 1) * 0x9e3779b9u);
    cur = gpu ? metal_ca_neat_step(mx::contiguous(cur), batch, config, s)
              : cpu_ca_neat_step(cur, batch, config, s);
  }
  return cur;
}

// ============================================================================
// 3. HyperNCA — Growing Developmental Neural Networks (Najarro et al., 2022)
// ============================================================================

namespace {

int hypernca_out_per_cell(const HyperNcaConfig& cfg) {
  if (cfg.grid_height <= 0 || cfg.grid_width <= 0) {
    throw std::invalid_argument("HyperNcaConfig: grid_height and grid_width must be > 0");
  }
  int target_p = mlp_num_params(cfg.target_layer_sizes);
  int cells = cfg.grid_height * cfg.grid_width;
  return (target_p + cells - 1) / cells;
}

} // namespace

int hypernca_num_params(const HyperNcaConfig& config) {
  validate_nca_config(config.nca);
  int opc = hypernca_out_per_cell(config);
  // Shared NCA update rule + shared per-cell developmental-to-synapse linear readout (C -> opc)
  return nca_num_params(config.nca) + config.nca.channels * opc + opc;
}

std::pair<mx::array, mx::array> hypernca_develop_and_decode(
    const mx::array& hyper_params,
    const HyperNcaConfig& config,
    const mx::array& rng_key) {
  validate_nca_config(config.nca);
  int expected = hypernca_num_params(config);
  if (hyper_params.ndim() != 2 || hyper_params.shape(0) <= 0 || hyper_params.shape(1) != expected) {
    throw std::invalid_argument(
        "hypernca_decode: hyper_params must have shape (popsize > 0, " + std::to_string(expected) + ")");
  }
  int P = hyper_params.shape(0);
  int Gh = config.grid_height, Gw = config.grid_width, C = config.nca.channels;
  int nca_p = nca_num_params(config.nca);
  int opc = hypernca_out_per_cell(config);
  int target_p = mlp_num_params(config.target_layer_sizes);

  auto hp = mx::contiguous(mx::astype(hyper_params, mx::float32));
  auto nca_w = mx::slice(hp, {0, 0}, {P, nca_p});
  auto read_w = mx::reshape(mx::slice(hp, {0, nca_p}, {P, nca_p + C * opc}), {P, C, opc});
  auto read_b = mx::reshape(mx::slice(hp, {0, nca_p + C * opc}, {P, expected}), {P, 1, opc});

  // Seed substrate grid (P, Gh, Gw, C) with optional positional morphogen coordinates in channels 0, 1
  std::vector<float> seed_buf(static_cast<size_t>(Gh * Gw * C), 0.0f);
  int cy = Gh / 2, cx = Gw / 2;
  for (int y = 0; y < Gh; ++y) {
    float fy = (Gh > 1) ? (-1.0f + 2.0f * static_cast<float>(y) / static_cast<float>(Gh - 1)) : 0.0f;
    for (int x = 0; x < Gw; ++x) {
      float fx = (Gw > 1) ? (-1.0f + 2.0f * static_cast<float>(x) / static_cast<float>(Gw - 1)) : 0.0f;
      size_t base = static_cast<size_t>((y * Gw + x) * C);
      if (config.coordinate_seed && C >= 2) {
        seed_buf[base + 0] = fx;
        seed_buf[base + 1] = fy;
      }
      if (y == cy && x == cx) {
        int c0 = (config.nca.alpha_channel >= 0 && config.nca.alpha_channel < C) ? config.nca.alpha_channel : 0;
        for (int c = c0; c < C; ++c) seed_buf[base + static_cast<size_t>(c)] = 1.0f;
      }
    }
  }
  auto base_grid = mx::array(seed_buf.data(), {1, Gh, Gw, C}, mx::float32);
  auto init_grid = mx::broadcast_to(base_grid, {P, Gh, Gw, C});

  // Grow developmental substrate on Metal GPU
  auto grown = nca_rollout(init_grid, nca_w, config.dev_steps, config.nca, rng_key);  // (P, Gh, Gw, C)

  // Shared cell-to-weight readout: (P, Gh*Gw, C) @ (P, C, opc) + (P, 1, opc) -> (P, target_p)
  auto flat_cells = mx::reshape(grown, {P, Gh * Gw, C});
  auto raw_w = mx::reshape(mx::matmul(flat_cells, read_w) + read_b, {P, Gh * Gw * opc});
  auto weights = mx::array(config.weight_scale, mx::float32) * mx::slice(raw_w, {0, 0}, {P, target_p});
  return {weights, grown};
}

mx::array hypernca_decode(
    const mx::array& hyper_params,
    const HyperNcaConfig& config,
    const mx::array& rng_key) {
  return hypernca_develop_and_decode(hyper_params, config, rng_key).first;
}

} // namespace mane
