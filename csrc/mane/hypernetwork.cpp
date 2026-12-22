#include "mane/hypernetwork.hpp"
#include "mane/benchmarks.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mane {

namespace {

void validate_hypernet_config(const HyperNetConfig& cfg) {
  (void)mlp_num_params(cfg.target_layer_sizes);
  if (cfg.embed_dim <= 0) {
    throw std::invalid_argument("HyperNetConfig: embed_dim must be > 0");
  }
  if (cfg.chunk_size <= 0) {
    throw std::invalid_argument("HyperNetConfig: chunk_size must be > 0");
  }
  if (cfg.hidden_dim <= 0) {
    throw std::invalid_argument("HyperNetConfig: hidden_dim must be > 0");
  }
  if (cfg.context_dim < 0) {
    throw std::invalid_argument("HyperNetConfig: context_dim must be >= 0");
  }
}

void validate_hyper_rnn_config(const HyperRNNConfig& cfg) {
  if (cfg.input_dim <= 0 || cfg.hidden_dim <= 0 || cfg.output_dim <= 0 ||
      cfg.hyper_hidden_dim <= 0 || cfg.z_dim <= 0) {
    throw std::invalid_argument("HyperRNNConfig: all dimensions must be > 0");
  }
}

void validate_dct_config(const DCTConfig& cfg) {
  (void)mlp_num_params(cfg.target_layer_sizes);
  if (cfg.num_freqs <= 0) {
    throw std::invalid_argument("DCTConfig: num_freqs must be > 0");
  }
}

} // namespace

// ============================================================================
// 1. Chunked / Context-Conditioned HyperNetwork (Ha, Dai & Le, 2016)
// ============================================================================

int hypernet_num_chunks(const HyperNetConfig& config) {
  validate_hypernet_config(config);
  int target_n = mlp_num_params(config.target_layer_sizes);
  return (target_n + config.chunk_size - 1) / config.chunk_size;
}

int hypernet_num_params(const HyperNetConfig& config) {
  int num_chunks = hypernet_num_chunks(config);
  int in_dim = config.embed_dim + config.context_dim;
  int embed_params = num_chunks * config.embed_dim;
  int mlp_params = mlp_num_params({in_dim, config.hidden_dim, config.chunk_size});
  return embed_params + mlp_params;
}

mx::array hypernet_generate_weights(
    const mx::array& hyper_params,
    const HyperNetConfig& config,
    const std::optional<mx::array>& context) {
  validate_hypernet_config(config);
  int expected = hypernet_num_params(config);
  if (hyper_params.ndim() != 2 || hyper_params.shape(0) <= 0 || hyper_params.shape(1) != expected) {
    throw std::invalid_argument(
        "hypernet_generate_weights: hyper_params must have shape (popsize > 0, " +
        std::to_string(expected) + ")");
  }

  int P = hyper_params.shape(0);
  int C = hypernet_num_chunks(config);
  int E = config.embed_dim;
  int ctx_d = config.context_dim;
  int target_n = mlp_num_params(config.target_layer_sizes);
  int embed_params = C * E;

  auto hp = mx::astype(hyper_params, mx::float32);
  auto emb_flat = mx::slice(hp, {0, 0}, {P, embed_params}, {1, 1});
  auto mlp_flat = mx::slice(hp, {0, embed_params}, {P, expected}, {1, 1});
  auto emb = mx::reshape(emb_flat, {P, C, E});

  mx::array hyper_in = emb;
  if (ctx_d > 0) {
    if (!context.has_value()) {
      throw std::invalid_argument(
          "hypernet_generate_weights: context array required when context_dim > 0");
    }
    auto ctx_f = mx::astype(*context, mx::float32);
    mx::array ctx_bc = ctx_f;
    if (ctx_f.ndim() == 1 && ctx_f.shape(0) == ctx_d) {
      ctx_bc = mx::broadcast_to(mx::reshape(ctx_f, {1, 1, ctx_d}), {P, C, ctx_d});
    } else if (ctx_f.ndim() == 2 && ctx_f.shape(0) == P && ctx_f.shape(1) == ctx_d) {
      ctx_bc = mx::broadcast_to(mx::expand_dims(ctx_f, 1), {P, C, ctx_d});
    } else {
      throw std::invalid_argument(
          "hypernet_generate_weights: context must have shape (context_dim,) or (popsize, context_dim)");
    }
    hyper_in = mx::concatenate({emb, ctx_bc}, 2);  // (P, C, E + ctx_d)
  }

  // Batched GPU forward pass across all P hypernetworks and all C chunks simultaneously!
  auto chunks = batched_mlp_forward(
      mlp_flat, hyper_in, {E + ctx_d, config.hidden_dim, config.chunk_size});  // (P, C, chunk_size)
  auto flat_out = mx::reshape(chunks, {P, C * config.chunk_size});
  if (C * config.chunk_size > target_n) {
    flat_out = mx::slice(flat_out, {0, 0}, {P, target_n}, {1, 1});
  }
  if (config.output_scale != 1.0f) {
    flat_out = flat_out * mx::array(config.output_scale, mx::float32);
  }
  return flat_out;
}

// ============================================================================
// 2. Dynamic HyperRNN (Ha, Dai & Le, 2016)
// ============================================================================

int hyper_rnn_num_params(const HyperRNNConfig& config) {
  validate_hyper_rnn_config(config);
  int I = config.input_dim;
  int H = config.hidden_dim;
  int O = config.output_dim;
  int Hh = config.hyper_hidden_dim;
  int Z = config.z_dim;

  // 1. Hyper-cell: W_xh_hat (I + H, Hh) + W_hh_hat (Hh, Hh) + b_hat (Hh)
  int n_hyper = (I + H) * Hh + Hh * Hh + Hh;
  // 2. Bottleneck z projections: W_zh (Hh, Z) + b_zh (Z), W_zx (Hh, Z) + b_zx (Z), W_zb (Hh, Z) + b_zb (Z)
  int n_z = 3 * (Hh * Z + Z);
  // 3. Dynamic scaling heads: W_dh (Z, H), W_dx (Z, H), W_db (Z, H) (no bias; base offset +1.0)
  int n_d = 3 * (Z * H);
  // 4. Main RNN base weights: W_x (I, H), W_h (H, H), b (H), W_out (H, O), b_out (O)
  int n_main = I * H + H * H + H + H * O + O;
  return n_hyper + n_z + n_d + n_main;
}

std::tuple<mx::array, mx::array, mx::array> hyper_rnn_step(
    const mx::array& params,
    const mx::array& x,
    const mx::array& h_main,
    const mx::array& h_hyper,
    const HyperRNNConfig& config) {
  validate_hyper_rnn_config(config);
  int expected = hyper_rnn_num_params(config);
  if (params.ndim() != 2 || params.shape(0) <= 0 || params.shape(1) != expected) {
    throw std::invalid_argument(
        "hyper_rnn_step: params must have shape (popsize > 0, " + std::to_string(expected) + ")");
  }
  int P = params.shape(0);
  int I = config.input_dim;
  int H = config.hidden_dim;
  int O = config.output_dim;
  int Hh = config.hyper_hidden_dim;
  int Z = config.z_dim;

  auto xf = mx::astype(x, mx::float32);
  int B = 0;
  if (xf.ndim() == 2) {
    if (xf.shape(1) != I) {
      throw std::invalid_argument("hyper_rnn_step: 2D x must have shape (B, input_dim)");
    }
    B = xf.shape(0);
    xf = mx::broadcast_to(mx::expand_dims(xf, 0), {P, B, I});
  } else if (xf.ndim() == 3) {
    if (xf.shape(0) != P || xf.shape(2) != I) {
      throw std::invalid_argument("hyper_rnn_step: 3D x must have shape (P, B, input_dim)");
    }
    B = xf.shape(1);
  } else {
    throw std::invalid_argument("hyper_rnn_step: x must be 2D or 3D");
  }

  auto hm = mx::astype(h_main, mx::float32);
  auto hh = mx::astype(h_hyper, mx::float32);
  if (hm.ndim() != 3 || hm.shape(0) != P || hm.shape(1) != B || hm.shape(2) != H) {
    throw std::invalid_argument("hyper_rnn_step: h_main must have shape (P, B, hidden_dim)");
  }
  if (hh.ndim() != 3 || hh.shape(0) != P || hh.shape(1) != B || hh.shape(2) != Hh) {
    throw std::invalid_argument("hyper_rnn_step: h_hyper must have shape (P, B, hyper_hidden_dim)");
  }

  auto p = mx::astype(params, mx::float32);
  int off = 0;
  auto take_mat = [&](int r, int c) {
    int sz = r * c;
    auto sl = mx::slice(p, {0, off}, {P, off + sz}, {1, 1});
    off += sz;
    return mx::reshape(sl, {P, r, c});
  };
  auto take_vec = [&](int c) {
    auto sl = mx::slice(p, {0, off}, {P, off + c}, {1, 1});
    off += c;
    return mx::reshape(sl, {P, 1, c});
  };

  // Unpack hyper-cell
  auto W_xh_hat = take_mat(I + H, Hh);
  auto W_hh_hat = take_mat(Hh, Hh);
  auto b_hat = take_vec(Hh);

  // Unpack z-projections
  auto W_zh = take_mat(Hh, Z);
  auto b_zh = take_vec(Z);
  auto W_zx = take_mat(Hh, Z);
  auto b_zx = take_vec(Z);
  auto W_zb = take_mat(Hh, Z);
  auto b_zb = take_vec(Z);

  // Unpack dynamic weight scaling heads
  auto W_dh = take_mat(Z, H);
  auto W_dx = take_mat(Z, H);
  auto W_db = take_mat(Z, H);

  // Unpack main RNN base weights
  auto W_x = take_mat(I, H);
  auto W_h = take_mat(H, H);
  auto b_main = take_vec(H);
  auto W_out = take_mat(H, O);
  auto b_out = take_vec(O);

  // 1. Update hyper-cell: h_hat_t = tanh([x_t, h_{t-1}] @ W_xh_hat + h_hat_{t-1} @ W_hh_hat + b_hat)
  auto hyper_in = mx::concatenate({xf, hm}, 2);  // (P, B, I + H)
  auto next_hh = mx::tanh(mx::matmul(hyper_in, W_xh_hat) + mx::matmul(hh, W_hh_hat) + b_hat);

  // 2. Generate dynamic per-timestep row-scaling vectors centered around 1.0 (Ha et al. 2016 Eq. 7)
  auto z_h = mx::matmul(next_hh, W_zh) + b_zh;
  auto z_x = mx::matmul(next_hh, W_zx) + b_zx;
  auto z_b = mx::matmul(next_hh, W_zb) + b_zb;

  auto one = mx::array(1.0f, mx::float32);
  auto d_h = one + mx::tanh(mx::matmul(z_h, W_dh));  // (P, B, H) in (0, 2)
  auto d_x = one + mx::tanh(mx::matmul(z_x, W_dx));  // (P, B, H) in (0, 2)
  // Additive dynamic bias shift per Ha, Dai & Le (2016) Eq. (8): b(z_b) = b_0 + delta_b(z_b)
  auto delta_b = mx::tanh(mx::matmul(z_b, W_db));    // (P, B, H) in (-1, 1)

  // 3. Dynamically modulated main RNN step: h_t = tanh(d_h * (h_{t-1} W_h) + d_x * (x_t W_x) + b + delta_b)
  auto next_hm = mx::tanh(
      d_h * mx::matmul(hm, W_h) + d_x * mx::matmul(xf, W_x) + b_main + delta_b);

  // 4. Readout
  auto y = mx::matmul(next_hm, W_out) + b_out;
  return {y, next_hm, next_hh};
}

mx::array hyper_rnn_forward(
    const mx::array& params,
    const mx::array& x_seq,
    const HyperRNNConfig& config) {
  validate_hyper_rnn_config(config);
  if (params.ndim() != 2 || params.shape(0) <= 0) {
    throw std::invalid_argument("hyper_rnn_forward: params must be 2D (popsize > 0, num_params)");
  }
  int P = params.shape(0);
  int I = config.input_dim;
  auto xs = mx::astype(x_seq, mx::float32);

  int T = 0;
  int B = 0;
  bool shared_seq = (xs.ndim() == 3);
  if (shared_seq) {
    if (xs.shape(2) != I) {
      throw std::invalid_argument("hyper_rnn_forward: 3D x_seq must have shape (T, B, input_dim)");
    }
    T = xs.shape(0);
    B = xs.shape(1);
  } else if (xs.ndim() == 4) {
    if (xs.shape(0) != P || xs.shape(3) != I) {
      throw std::invalid_argument("hyper_rnn_forward: 4D x_seq must have shape (P, T, B, input_dim)");
    }
    T = xs.shape(1);
    B = xs.shape(2);
  } else {
    throw std::invalid_argument("hyper_rnn_forward: x_seq must be 3D (T, B, in) or 4D (P, T, B, in)");
  }

  if (T == 0) {
    return mx::zeros({P, 0, B, config.output_dim}, mx::float32);
  }

  auto hm = mx::zeros({P, B, config.hidden_dim}, mx::float32);
  auto hh = mx::zeros({P, B, config.hyper_hidden_dim}, mx::float32);
  std::vector<mx::array> ys;
  ys.reserve(static_cast<size_t>(T));

  for (int t = 0; t < T; ++t) {
    mx::array xt = shared_seq
                       ? mx::squeeze(mx::slice(xs, {t, 0, 0}, {t + 1, B, I}, {1, 1, 1}), 0)
                       : mx::squeeze(mx::slice(xs, {0, t, 0, 0}, {P, t + 1, B, I}, {1, 1, 1, 1}), 1);
    auto [yt, next_hm, next_hh] = hyper_rnn_step(params, xt, hm, hh, config);
    hm = std::move(next_hm);
    hh = std::move(next_hh);
    ys.push_back(std::move(yt));
  }
  return mx::stack(ys, 1);  // (P, T, B, output_dim)
}

// ============================================================================
// 3. Compressed Network Search — 2D DCT Indirect Encoding (Koutnik et al., 2010)
// ============================================================================

namespace {

// Build and cache orthonormal 1D IDCT-II basis matrix of shape (dim, k_freqs):
//   B[n, u] = alpha(u) * cos(pi * (n + 0.5) * u / dim)
// where alpha(0) = sqrt(1/dim), alpha(u>0) = sqrt(2/dim).
const mx::array& cached_idct_basis(int dim, int k_freqs) {
  static std::mutex mtx;
  static std::unordered_map<uint64_t, mx::array> cache;
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dim)) << 32) |
                 static_cast<uint64_t>(static_cast<uint32_t>(k_freqs));
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  constexpr float kPi = 3.14159265358979323846f;
  std::vector<float> buf(static_cast<size_t>(dim * k_freqs), 0.0f);
  float a0 = std::sqrt(1.0f / static_cast<float>(dim));
  float au = std::sqrt(2.0f / static_cast<float>(dim));
  for (int n = 0; n < dim; ++n) {
    for (int u = 0; u < k_freqs; ++u) {
      float alpha = (u == 0) ? a0 : au;
      buf[static_cast<size_t>(n * k_freqs + u)] =
          alpha * std::cos(kPi * (static_cast<float>(n) + 0.5f) * static_cast<float>(u) / static_cast<float>(dim));
    }
  }
  auto [inserted, _] = cache.emplace(key, mx::array(buf.data(), {dim, k_freqs}, mx::float32));
  return inserted->second;
}

} // namespace

int dct_num_params(const DCTConfig& config) {
  validate_dct_config(config);
  int total = 0;
  for (size_t i = 0; i + 1 < config.target_layer_sizes.size(); ++i) {
    int m = config.target_layer_sizes[i];
    int n = config.target_layer_sizes[i + 1];
    int km = std::min(m, config.num_freqs);
    int kn = std::min(n, config.num_freqs);
    total += km * kn;
    total += config.compress_bias ? kn : n;
  }
  return total;
}

mx::array dct_decode_weights(
    const mx::array& coeffs,
    const DCTConfig& config) {
  validate_dct_config(config);
  int expected = dct_num_params(config);
  if (coeffs.ndim() != 2 || coeffs.shape(0) <= 0 || coeffs.shape(1) != expected) {
    throw std::invalid_argument(
        "dct_decode_weights: coeffs must have shape (popsize > 0, " +
        std::to_string(expected) + ")");
  }

  int P = coeffs.shape(0);
  auto cf = mx::astype(coeffs, mx::float32);

  // Fast fused Metal 2D IDCT path OR exact MLX separable matrix-multiply 2D IDCT:
  // Separable W = B_m @ C @ B_n^T runs via Apple Silicon AMX/Metal GEMM with O(M*k_m*k_n + M*N*k_n) ops!
  // For exact single-dispatch Metal comparison and zero intermediate alloc on small/medium layers,
  // we use separable MLX GEMM which runs natively on Metal GPU AND identically on CPU!
  std::vector<mx::array> parts;
  parts.reserve((config.target_layer_sizes.size() - 1) * 2);

  int off = 0;
  for (size_t i = 0; i + 1 < config.target_layer_sizes.size(); ++i) {
    int m = config.target_layer_sizes[i];
    int n = config.target_layer_sizes[i + 1];
    int km = std::min(m, config.num_freqs);
    int kn = std::min(n, config.num_freqs);

    // 2D IDCT for W_l (P, m, n) = B_m (m, km) @ C_l (P, km, kn) @ B_n^T (kn, n)
    int w_c_sz = km * kn;
    auto c_mat = mx::reshape(mx::slice(cf, {0, off}, {P, off + w_c_sz}, {1, 1}), {P, km, kn});
    off += w_c_sz;

    const auto& bm = cached_idct_basis(m, km);  // (m, km)
    const auto& bn = cached_idct_basis(n, kn);  // (n, kn)

    // (P, km, kn) @ (kn, n) -> (P, km, n), then bm (m, km) @ (P, km, n) -> (P, m, n)
    auto tmp = mx::matmul(c_mat, mx::transpose(bn));       // (P, km, n)
    auto w_mat = mx::matmul(bm, tmp);                      // (P, m, n)
    parts.push_back(mx::reshape(w_mat, {P, m * n}));

    // 1D IDCT (or uncompressed) for b_l (P, n)
    int b_c_sz = config.compress_bias ? kn : n;
    auto b_coeff = mx::slice(cf, {0, off}, {P, off + b_c_sz}, {1, 1});
    off += b_c_sz;
    if (config.compress_bias) {
      auto b_vec = mx::matmul(b_coeff, mx::transpose(bn));  // (P, n)
      parts.push_back(b_vec);
    } else {
      parts.push_back(b_coeff);
    }
  }

  auto out = mx::concatenate(parts, 1);
  if (config.weight_scale != 1.0f) {
    out = out * mx::array(config.weight_scale, mx::float32);
  }
  return out;
}

} // namespace mane
