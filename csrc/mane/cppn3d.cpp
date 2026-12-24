#include "mane/cppn3d.hpp"
#include "mane/metal_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <vector>

namespace mane {

namespace {

inline float apply_cppn_act_cpu(float x, int ak) {
  switch (ak) {
    case 1: return std::tanh(x);
    case 2: return 1.0f / (1.0f + std::exp(-4.9f * x));
    case 3: return x > 0.0f ? x : 0.0f;
    case 4: return std::sin(3.14159265358979323846f * x);
    case 5: return std::exp(-x * x);
    case 6: return std::abs(x);
    case 7: return std::cos(3.14159265358979323846f * x);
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

mx::array metal_cppn_render_3d(
    const NeatBatch& batch,
    int D,
    int H,
    int W,
    bool include_radius,
    bool mirror_x,
    float scale) {
  static const auto kernel = mx::fast::metal_kernel(
      "mane_fused_cppn_render_3d_t",
      {"node_bias", "node_act", "node_count", "edge_start", "edge_end", "edge_src", "edge_weight", "meta", "fparams"},
      {"out"},
      R"(
        uint tid = thread_position_in_grid.x;
        uint P = uint(meta[0]);
        uint D = uint(meta[1]);
        uint H = uint(meta[2]);
        uint W = uint(meta[3]);
        uint n_in = uint(meta[4]);
        uint n_out = uint(meta[5]);
        uint max_n = uint(meta[6]);
        uint max_c = uint(meta[7]);
        int inc_r = meta[8];
        int mir_x = meta[9];

        uint vox_per_p = D * H * W;
        uint total = P * vox_per_p;
        if (tid >= total) return;

        uint p = tid / vox_per_p;
        uint rem = tid % vox_per_p;
        uint iz = rem / (H * W);
        uint rem2 = rem % (H * W);
        uint iy = rem2 / W;
        uint ix = rem2 % W;

        float sc = fparams[0];
        float x = (W > 1) ? (sc * (-1.0f + 2.0f * float(ix) / float(W - 1))) : 0.0f;
        float y = (H > 1) ? (sc * (-1.0f + 2.0f * float(iy) / float(H - 1))) : 0.0f;
        float z = (D > 1) ? (sc * (-1.0f + 2.0f * float(iz) / float(D - 1))) : 0.0f;
        float x_in = (mir_x != 0) ? metal::abs(x) : x;

        float act[MAX_N];
        uint n_total = uint(node_count[p]);
        uint n_base = p * max_n;
        uint e_base = p * max_c;

        act[0] = x_in;
        act[1] = y;
        act[2] = z;
        if (inc_r != 0 && n_in >= 4) {
          act[3] = metal::sqrt(x * x + y * y + z * z);
        }

        for (uint n = n_in; n < n_total; ++n) {
          float sum = node_bias[n_base + n];
          int e0 = edge_start[n_base + n];
          int e1 = edge_end[n_base + n];
          for (int e = e0; e < e1; ++e) {
            sum += edge_weight[e_base + e] * act[edge_src[e_base + e]];
          }
          int ak = node_act[n_base + n];
          if (ak == 1) act[n] = metal::tanh(sum);
          else if (ak == 2) act[n] = 1.0f / (1.0f + metal::exp(-4.9f * sum));
          else if (ak == 3) act[n] = sum > 0.0f ? sum : 0.0f;
          else if (ak == 4) act[n] = metal::sin(3.14159265358979323846f * sum);
          else if (ak == 5) act[n] = metal::exp(-sum * sum);
          else if (ak == 6) act[n] = metal::abs(sum);
          else if (ak == 7) act[n] = metal::cos(3.14159265358979323846f * sum);
          else if (ak == 8) { float sq = sum * sum; act[n] = sq > 16.0f ? 16.0f : sq; }
          else if (ak == 9) act[n] = sum > 0.0f ? 1.0f : -1.0f;
          else if (ak == 10) { float h = 1.0f - metal::abs(sum); act[n] = h > 0.0f ? h : 0.0f; }
          else act[n] = sum;
        }

        uint out_start = n_total - n_out;
        uint out_base = tid * n_out;
        for (uint o = 0; o < n_out; ++o) {
          out[out_base + o] = act[out_start + o];
        }
      )");

  int P = batch.popsize;
  int total = kernels::checked_total_threads(P * D, H, W, "cppn_render_3d");
  int bucket = kernels::pick_neat_max_n_bucket(batch.max_nodes);
  auto meta = mx::array(
      {P, D, H, W, batch.num_inputs, batch.num_outputs, batch.max_nodes, batch.max_conns,
       include_radius ? 1 : 0, mirror_x ? 1 : 0},
      mx::int32);
  auto fparams = mx::array({scale}, mx::float32);
  int tg = kernels::pick_threadgroup_x(total);

  auto outs = kernel(
      {batch.node_bias, batch.node_act, batch.node_count, batch.edge_start, batch.edge_end,
       batch.edge_src, batch.edge_weight, meta, fparams},
      {{P, D, H, W, batch.num_outputs}},
      {mx::float32},
      {total, 1, 1},
      {tg, 1, 1},
      {{"MAX_N", bucket}},
      std::nullopt,
      false,
      mx::default_device());
  return outs[0];
}

} // namespace

mx::array cppn_render_3d(
    const NeatBatch& batch,
    int depth,
    int height,
    int width,
    bool include_radius,
    bool mirror_x,
    float scale) {
  if (depth <= 0 || height <= 0 || width <= 0) {
    throw std::invalid_argument("cppn_render_3d: depth, height, width must be > 0");
  }
  if (batch.popsize <= 0) {
    throw std::invalid_argument("cppn_render_3d: batch.popsize must be > 0");
  }
  int expected_in = 3 + (include_radius ? 1 : 0);
  if (batch.num_inputs != expected_in) {
    throw std::invalid_argument(
        "cppn_render_3d: batch.num_inputs (" + std::to_string(batch.num_inputs) +
        ") does not match expected 3D coordinate dim (" + std::to_string(expected_in) + ")");
  }

  if (kernels::is_gpu_active()) {
    return metal_cppn_render_3d(batch, depth, height, width, include_radius, mirror_x, scale);
  }

  // Exact CPU fallback
  mx::eval({batch.node_bias, batch.node_act, batch.node_count, batch.edge_start,
            batch.edge_end, batch.edge_src, batch.edge_weight});
  int P = batch.popsize;
  int n_in = batch.num_inputs;
  int n_out = batch.num_outputs;
  int max_n = batch.max_nodes;
  int max_c = batch.max_conns;
  const float* bias_p = batch.node_bias.data<float>();
  const int32_t* act_p = batch.node_act.data<int32_t>();
  const int32_t* ncnt_p = batch.node_count.data<int32_t>();
  const int32_t* estart_p = batch.edge_start.data<int32_t>();
  const int32_t* eend_p = batch.edge_end.data<int32_t>();
  const int32_t* esrc_p = batch.edge_src.data<int32_t>();
  const float* ew_p = batch.edge_weight.data<float>();

  size_t vox_per_p = static_cast<size_t>(depth) * static_cast<size_t>(height) * static_cast<size_t>(width);
  std::vector<float> out(static_cast<size_t>(P) * vox_per_p * static_cast<size_t>(n_out), 0.0f);
  float act[128];

  for (int p = 0; p < P; ++p) {
    int n_total = ncnt_p[p];
    int n_base = p * max_n;
    int e_base = p * max_c;
    int out_start = n_total - n_out;
    for (int iz = 0; iz < depth; ++iz) {
      float z = (depth > 1) ? (scale * (-1.0f + 2.0f * static_cast<float>(iz) / static_cast<float>(depth - 1))) : 0.0f;
      for (int iy = 0; iy < height; ++iy) {
        float y = (height > 1) ? (scale * (-1.0f + 2.0f * static_cast<float>(iy) / static_cast<float>(height - 1))) : 0.0f;
        for (int ix = 0; ix < width; ++ix) {
          float x = (width > 1) ? (scale * (-1.0f + 2.0f * static_cast<float>(ix) / static_cast<float>(width - 1))) : 0.0f;
          act[0] = mirror_x ? std::abs(x) : x;
          act[1] = y;
          act[2] = z;
          if (include_radius && n_in >= 4) {
            act[3] = std::sqrt(x * x + y * y + z * z);
          }
          for (int n = n_in; n < n_total; ++n) {
            float sum = bias_p[n_base + n];
            int e0 = estart_p[n_base + n];
            int e1 = eend_p[n_base + n];
            for (int e = e0; e < e1; ++e) {
              sum += ew_p[e_base + e] * act[esrc_p[e_base + e]];
            }
            act[n] = apply_cppn_act_cpu(sum, act_p[n_base + n]);
          }
          size_t tid = static_cast<size_t>(p) * vox_per_p +
                       static_cast<size_t>(iz * height * width + iy * width + ix);
          for (int o = 0; o < n_out; ++o) {
            out[tid * static_cast<size_t>(n_out) + static_cast<size_t>(o)] = act[out_start + o];
          }
        }
      }
    }
  }
  return mx::array(out.data(), {P, depth, height, width, n_out}, mx::float32);
}

// ============================================================================
// Pure C++20 Watertight Marching Tetrahedra Isosurface Mesh Extraction
// ============================================================================

Mesh3D cppn_extract_mesh(const mx::array& volume, float iso_level, float scale) {
  if (volume.ndim() != 4 || volume.shape(0) < 2 || volume.shape(1) < 2 ||
      volume.shape(2) < 2 || volume.shape(3) < 1) {
    throw std::invalid_argument("cppn_extract_mesh: volume must have shape (D>=2, H>=2, W>=2, C>=1)");
  }
  auto vol_c = mx::contiguous(mx::astype(volume, mx::float32));
  mx::eval(vol_c);
  int D = vol_c.shape(0);
  int H = vol_c.shape(1);
  int W = vol_c.shape(2);
  int C = vol_c.shape(3);
  const float* vp = vol_c.data<float>();

  // Pad by 1 voxel shell on all 6 sides with density = iso_level - 1.0f so the extracted
  // 3D artifact is ALWAYS watertight & cleanly capped even when touching the bounding box!
  int PD = D + 2, PH = H + 2, PW = W + 2;
  auto pidx = [&](int z, int y, int x) -> size_t {
    return static_cast<size_t>((z * PH + y) * PW + x);
  };
  std::vector<float> dens(static_cast<size_t>(PD * PH * PW), iso_level - 1.0f);
  std::vector<float> col_r(static_cast<size_t>(PD * PH * PW), 0.35f);
  std::vector<float> col_g(static_cast<size_t>(PD * PH * PW), 0.75f);
  std::vector<float> col_b(static_cast<size_t>(PD * PH * PW), 0.95f);

  int inside_cnt = 0;
  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        size_t s = static_cast<size_t>(((z * H + y) * W + x) * C);
        float dval = vp[s];
        if (dval > iso_level) ++inside_cnt;
        size_t p = pidx(z + 1, y + 1, x + 1);
        dens[p] = dval;
        if (C >= 4) {
          // Map arbitrary CPPN outputs smoothly into vibrant [0, 1] RGB
          col_r[p] = 0.5f + 0.5f * std::tanh(vp[s + 1]);
          col_g[p] = 0.5f + 0.5f * std::tanh(vp[s + 2]);
          col_b[p] = 0.5f + 0.5f * std::tanh(vp[s + 3]);
        }
      }
    }
  }
  float fill_ratio = static_cast<float>(inside_cnt) / static_cast<float>(D * H * W);

  // O(1) flat Kuhn-edge lookup table (7 positive edge directions per padded grid vertex):
  //   Every edge in the Kuhn 6-tetrahedra cube decomposition has delta in {1, PW, PW+1, PWP, PWP+1, PWP+PW, PWP+PW+1}.
  //   Eliminates all std::map heap allocations & O(log N) tree traversals!
  int32_t plane_stride = PH * PW;
  std::vector<int32_t> edge_lut(static_cast<size_t>(PD * PH * PW) * 7, -1);
  std::vector<float> verts;
  std::vector<float> vcols;
  std::vector<int32_t> faces;
  verts.reserve(static_cast<size_t>(D * H * W));
  vcols.reserve(static_cast<size_t>(D * H * W));
  faces.reserve(static_cast<size_t>(D * H * W * 2));

  auto grid_pos = [&](int z, int y, int x) -> std::array<float, 3> {
    // Map padded indices [1..W] -> [-scale, +scale]
    float fx = scale * (-1.0f + 2.0f * static_cast<float>(x - 1) / static_cast<float>(std::max(1, W - 1)));
    float fy = scale * (-1.0f + 2.0f * static_cast<float>(y - 1) / static_cast<float>(std::max(1, H - 1)));
    float fz = scale * (-1.0f + 2.0f * static_cast<float>(z - 1) / static_cast<float>(std::max(1, D - 1)));
    return {fx, fy, fz};
  };

  auto get_edge_vertex = [&](int32_t id_a, const std::array<float, 3>& pa,
                             int32_t id_b, const std::array<float, 3>& pb) -> int32_t {
    int32_t lo = (id_a < id_b) ? id_a : id_b;
    int32_t diff = (id_a < id_b) ? (id_b - id_a) : (id_a - id_b);
    int slot = 0;
    if (diff == 1) slot = 0;
    else if (diff == PW) slot = 1;
    else if (diff == PW + 1) slot = 2;
    else if (diff == plane_stride) slot = 3;
    else if (diff == plane_stride + 1) slot = 4;
    else if (diff == plane_stride + PW) slot = 5;
    else slot = 6;

    int32_t& cached = edge_lut[static_cast<size_t>(lo) * 7 + static_cast<size_t>(slot)];
    if (cached >= 0) return cached;

    float da = dens[static_cast<size_t>(id_a)] - iso_level;
    float db = dens[static_cast<size_t>(id_b)] - iso_level;
    float denom = da - db;
    float t = (std::abs(denom) > 1e-8f) ? std::max(0.0f, std::min(1.0f, da / denom)) : 0.5f;

    int32_t vid = static_cast<int32_t>(verts.size() / 3);
    verts.push_back(pa[0] + t * (pb[0] - pa[0]));
    verts.push_back(pa[1] + t * (pb[1] - pa[1]));
    verts.push_back(pa[2] + t * (pb[2] - pa[2]));
    vcols.push_back(col_r[static_cast<size_t>(id_a)] + t * (col_r[static_cast<size_t>(id_b)] - col_r[static_cast<size_t>(id_a)]));
    vcols.push_back(col_g[static_cast<size_t>(id_a)] + t * (col_g[static_cast<size_t>(id_b)] - col_g[static_cast<size_t>(id_a)]));
    vcols.push_back(col_b[static_cast<size_t>(id_a)] + t * (col_b[static_cast<size_t>(id_b)] - col_b[static_cast<size_t>(id_a)]));
    cached = vid;
    return vid;
  };

  // Emit oriented triangle whose normal points from inside (high density) toward outside (low density)
  auto emit_tri = [&](int32_t v0, int32_t v1, int32_t v2,
                      const std::array<float, 3>& out_hint) {
    if (v0 == v1 || v1 == v2 || v0 == v2) return;
    float ax = verts[v0 * 3 + 0], ay = verts[v0 * 3 + 1], az = verts[v0 * 3 + 2];
    float bx = verts[v1 * 3 + 0], by = verts[v1 * 3 + 1], bz = verts[v1 * 3 + 2];
    float cx = verts[v2 * 3 + 0], cy = verts[v2 * 3 + 1], cz = verts[v2 * 3 + 2];
    float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    float dot = nx * out_hint[0] + ny * out_hint[1] + nz * out_hint[2];
    if (dot < 0.0f) std::swap(v1, v2);
    faces.push_back(v0);
    faces.push_back(v1);
    faces.push_back(v2);
  };

  // Kuhn triangulation: 6 consistent tetrahedra decomposing every unit cube without diagonal ambiguity
  static constexpr int kTets[6][4] = {
      {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
      {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}};
  static constexpr int kCornerOff[8][3] = {
      {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
      {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

  for (int z = 0; z < PD - 1; ++z) {
    for (int y = 0; y < PH - 1; ++y) {
      for (int x = 0; x < PW - 1; ++x) {
        int32_t cid[8];
        float cd[8];
        std::array<float, 3> cp[8];
        int mask_cube = 0;
        for (int c = 0; c < 8; ++c) {
          int cx = x + kCornerOff[c][0];
          int cy = y + kCornerOff[c][1];
          int cz = z + kCornerOff[c][2];
          cid[c] = static_cast<int32_t>(pidx(cz, cy, cx));
          cd[c] = dens[static_cast<size_t>(cid[c])];
          cp[c] = grid_pos(cz, cy, cx);
          if (cd[c] > iso_level) mask_cube |= (1 << c);
        }
        if (mask_cube == 0 || mask_cube == 255) continue;

        for (int t = 0; t < 6; ++t) {
          int in_v[4], out_v[4];
          int nin = 0, nout = 0;
          for (int k = 0; k < 4; ++k) {
            int c = kTets[t][k];
            if (cd[c] > iso_level) in_v[nin++] = c;
            else out_v[nout++] = c;
          }
          if (nin == 0 || nout == 0) continue;

          // Compute outward direction vector from mean(inside) -> mean(outside)
          std::array<float, 3> cen_in = {0, 0, 0}, cen_out = {0, 0, 0};
          for (int k = 0; k < nin; ++k) {
            for (int a = 0; a < 3; ++a) cen_in[a] += cp[in_v[k]][a] / static_cast<float>(nin);
          }
          for (int k = 0; k < nout; ++k) {
            for (int a = 0; a < 3; ++a) cen_out[a] += cp[out_v[k]][a] / static_cast<float>(nout);
          }
          std::array<float, 3> hint = {cen_out[0] - cen_in[0], cen_out[1] - cen_in[1], cen_out[2] - cen_in[2]};

          if (nin == 1) {
            int i0 = in_v[0];
            int32_t e0 = get_edge_vertex(cid[i0], cp[i0], cid[out_v[0]], cp[out_v[0]]);
            int32_t e1 = get_edge_vertex(cid[i0], cp[i0], cid[out_v[1]], cp[out_v[1]]);
            int32_t e2 = get_edge_vertex(cid[i0], cp[i0], cid[out_v[2]], cp[out_v[2]]);
            emit_tri(e0, e1, e2, hint);
          } else if (nin == 3) {
            int o0 = out_v[0];
            int32_t e0 = get_edge_vertex(cid[in_v[0]], cp[in_v[0]], cid[o0], cp[o0]);
            int32_t e1 = get_edge_vertex(cid[in_v[1]], cp[in_v[1]], cid[o0], cp[o0]);
            int32_t e2 = get_edge_vertex(cid[in_v[2]], cp[in_v[2]], cid[o0], cp[o0]);
            emit_tri(e0, e1, e2, hint);
          } else {  // nin == 2, nout == 2 -> quad split into 2 consistent triangles
            int i0 = in_v[0], i1 = in_v[1], o0 = out_v[0], o1 = out_v[1];
            int32_t e00 = get_edge_vertex(cid[i0], cp[i0], cid[o0], cp[o0]);
            int32_t e01 = get_edge_vertex(cid[i0], cp[i0], cid[o1], cp[o1]);
            int32_t e10 = get_edge_vertex(cid[i1], cp[i1], cid[o0], cp[o0]);
            int32_t e11 = get_edge_vertex(cid[i1], cp[i1], cid[o1], cp[o1]);
            emit_tri(e00, e01, e11, hint);
            emit_tri(e00, e11, e10, hint);
          }
        }
      }
    }
  }

  int V = static_cast<int>(verts.size() / 3);
  int F = static_cast<int>(faces.size() / 3);
  std::vector<float> norms(static_cast<size_t>(V * 3), 0.0f);
  for (int f = 0; f < F; ++f) {
    int32_t i0 = faces[static_cast<size_t>(f * 3 + 0)];
    int32_t i1 = faces[static_cast<size_t>(f * 3 + 1)];
    int32_t i2 = faces[static_cast<size_t>(f * 3 + 2)];
    float ax = verts[i0 * 3 + 0], ay = verts[i0 * 3 + 1], az = verts[i0 * 3 + 2];
    float bx = verts[i1 * 3 + 0], by = verts[i1 * 3 + 1], bz = verts[i1 * 3 + 2];
    float cx = verts[i2 * 3 + 0], cy = verts[i2 * 3 + 1], cz = verts[i2 * 3 + 2];
    float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    for (int32_t vi : {i0, i1, i2}) {
      norms[vi * 3 + 0] += nx;
      norms[vi * 3 + 1] += ny;
      norms[vi * 3 + 2] += nz;
    }
  }
  for (int v = 0; v < V; ++v) {
    float nx = norms[v * 3 + 0], ny = norms[v * 3 + 1], nz = norms[v * 3 + 2];
    float n2 = nx * nx + ny * ny + nz * nz;
    if (n2 > 1e-16f) {
      float inv = 1.0f / std::sqrt(n2);
      norms[v * 3 + 0] = nx * inv;
      norms[v * 3 + 1] = ny * inv;
      norms[v * 3 + 2] = nz * inv;
    } else {
      norms[v * 3 + 0] = 0.0f;
      norms[v * 3 + 1] = 1.0f;
      norms[v * 3 + 2] = 0.0f;
    }
  }

  return Mesh3D{
      V > 0 ? mx::array(verts.data(), {V, 3}, mx::float32) : mx::zeros({0, 3}, mx::float32),
      V > 0 ? mx::array(norms.data(), {V, 3}, mx::float32) : mx::zeros({0, 3}, mx::float32),
      V > 0 ? mx::array(vcols.data(), {V, 3}, mx::float32) : mx::zeros({0, 3}, mx::float32),
      F > 0 ? mx::array(faces.data(), {F, 3}, mx::int32) : mx::zeros({0, 3}, mx::int32),
      V,
      F,
      fill_ratio};
}

void export_mesh_obj(const Mesh3D& mesh, const std::string& path) {
  auto v_c = mx::contiguous(mesh.vertices);
  auto n_c = mx::contiguous(mesh.normals);
  auto c_c = mx::contiguous(mesh.colors);
  auto f_c = mx::contiguous(mesh.faces);
  mx::eval({v_c, n_c, c_c, f_c});

  std::ofstream out(path);
  if (!out) throw std::runtime_error("export_mesh_obj: cannot open output file " + path);
  out << "# MANE 3D CPPN Evolved Artifact (Wavefront OBJ with vertex colors & normals)\n";
  out << std::fixed << std::setprecision(5);

  const float* vp = v_c.data<float>();
  const float* np = n_c.data<float>();
  const float* cp = c_c.data<float>();
  const int32_t* fp = f_c.data<int32_t>();

  for (int i = 0; i < mesh.num_vertices; ++i) {
    out << "v " << vp[i * 3 + 0] << ' ' << vp[i * 3 + 1] << ' ' << vp[i * 3 + 2] << ' '
        << cp[i * 3 + 0] << ' ' << cp[i * 3 + 1] << ' ' << cp[i * 3 + 2] << '\n';
  }
  for (int i = 0; i < mesh.num_vertices; ++i) {
    out << "vn " << np[i * 3 + 0] << ' ' << np[i * 3 + 1] << ' ' << np[i * 3 + 2] << '\n';
  }
  for (int f = 0; f < mesh.num_faces; ++f) {
    int i0 = fp[f * 3 + 0] + 1;
    int i1 = fp[f * 3 + 1] + 1;
    int i2 = fp[f * 3 + 2] + 1;
    out << "f " << i0 << "//" << i0 << ' ' << i1 << "//" << i1 << ' ' << i2 << "//" << i2 << '\n';
  }
}

void export_mesh_stl(const Mesh3D& mesh, const std::string& path) {
  auto v_c = mx::contiguous(mesh.vertices);
  auto f_c = mx::contiguous(mesh.faces);
  mx::eval({v_c, f_c});

  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("export_mesh_stl: cannot open output file " + path);

  char header[80] = {};
  const char* msg = "MANE 3D CPPN Evolved Artifact (Binary STL)";
  std::copy(msg, msg + 42, header);
  out.write(header, 80);
  uint32_t n_tris = static_cast<uint32_t>(mesh.num_faces);
  out.write(reinterpret_cast<const char*>(&n_tris), 4);

  const float* vp = v_c.data<float>();
  const int32_t* fp = f_c.data<int32_t>();
  uint16_t attr = 0;

  for (int f = 0; f < mesh.num_faces; ++f) {
    int32_t i0 = fp[f * 3 + 0], i1 = fp[f * 3 + 1], i2 = fp[f * 3 + 2];
    float a[3] = {vp[i0 * 3 + 0], vp[i0 * 3 + 1], vp[i0 * 3 + 2]};
    float b[3] = {vp[i1 * 3 + 0], vp[i1 * 3 + 1], vp[i1 * 3 + 2]};
    float c[3] = {vp[i2 * 3 + 0], vp[i2 * 3 + 1], vp[i2 * 3 + 2]};
    float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    float e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    float inv = 1.0f / std::sqrt(std::max(1e-12f, n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
    n[0] *= inv; n[1] *= inv; n[2] *= inv;
    out.write(reinterpret_cast<const char*>(n), 12);
    out.write(reinterpret_cast<const char*>(a), 12);
    out.write(reinterpret_cast<const char*>(b), 12);
    out.write(reinterpret_cast<const char*>(c), 12);
    out.write(reinterpret_cast<const char*>(&attr), 2);
  }
}

} // namespace mane
