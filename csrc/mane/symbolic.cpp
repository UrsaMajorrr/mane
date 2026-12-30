#include "mane/symbolic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mane {

namespace {

constexpr int kMaxGridDim = 30;
constexpr int kNumUnaryOps = 30;
constexpr int kNumTotalOps = 36;

struct Grid {
  int h = 0;
  int w = 0;
  std::vector<int32_t> data;

  Grid() = default;
  Grid(int hh, int ww, int32_t fill = 0) : h(hh), w(ww), data(static_cast<size_t>(hh) * ww, fill) {}

  inline int32_t at(int r, int c) const { return data[static_cast<size_t>(r) * w + c]; }
  inline int32_t& at(int r, int c) { return data[static_cast<size_t>(r) * w + c]; }
  inline bool empty() const { return h <= 0 || w <= 0 || data.empty(); }
};

Grid array_to_grid(const mx::array& arr) {
  mx::array g = mx::astype(arr, mx::int32);
  mx::eval(g);
  if (g.ndim() != 2) {
    throw std::invalid_argument("symbolic DSL expects a 2D (H, W) int32 grid");
  }
  int H = g.shape(0), W = g.shape(1);
  Grid out(H, W, 0);
  const int32_t* ptr = g.data<int32_t>();
  std::copy(ptr, ptr + static_cast<size_t>(H) * W, out.data.begin());
  return out;
}

mx::array grid_to_array(const Grid& g) {
  return mx::array(g.data.data(), {g.h, g.w}, mx::int32);
}

struct Component {
  int color = 0;
  int rmin = 999, rmax = -1, cmin = 999, cmax = -1;
  std::vector<std::pair<int, int>> cells;
};

std::vector<Component> find_components(const Grid& g) {
  std::vector<Component> comps;
  if (g.empty()) return comps;
  std::vector<uint8_t> vis(static_cast<size_t>(g.h) * g.w, 0);
  static constexpr int dr[4] = {-1, 1, 0, 0};
  static constexpr int dc[4] = {0, 0, -1, 1};
  std::queue<std::pair<int, int>> q;

  for (int r = 0; r < g.h; ++r) {
    for (int c = 0; c < g.w; ++c) {
      int32_t col = g.at(r, c);
      if (col == 0 || vis[static_cast<size_t>(r) * g.w + c]) continue;
      Component comp;
      comp.color = col;
      vis[static_cast<size_t>(r) * g.w + c] = 1;
      q.emplace(r, c);
      while (!q.empty()) {
        auto [cr, cc] = q.front();
        q.pop();
        comp.cells.emplace_back(cr, cc);
        comp.rmin = std::min(comp.rmin, cr);
        comp.rmax = std::max(comp.rmax, cr);
        comp.cmin = std::min(comp.cmin, cc);
        comp.cmax = std::max(comp.cmax, cc);
        for (int k = 0; k < 4; ++k) {
          int nr = cr + dr[k], nc = cc + dc[k];
          if (nr >= 0 && nr < g.h && nc >= 0 && nc < g.w) {
            size_t idx = static_cast<size_t>(nr) * g.w + nc;
            if (!vis[idx] && g.at(nr, nc) == col) {
              vis[idx] = 1;
              q.emplace(nr, nc);
            }
          }
        }
      }
      comps.push_back(std::move(comp));
    }
  }
  return comps;
}

std::array<int, 10> color_counts(const Grid& g) {
  std::array<int, 10> cnt{};
  for (int32_t v : g.data) {
    if (v >= 0 && v < 10) cnt[v]++;
  }
  return cnt;
}

int dominant_fg_color(const Grid& g) {
  auto cnt = color_counts(g);
  int best_c = 1, best_n = -1;
  for (int c = 1; c < 10; ++c) {
    if (cnt[c] > best_n) {
      best_n = cnt[c];
      best_c = c;
    }
  }
  return (best_n > 0) ? best_c : 1;
}

Grid apply_unary_op(const Grid& g, int op_id) {
  if (g.empty()) return g;
  const int H = g.h, W = g.w;

  switch (op_id) {
    case 0: {  // rot90
      Grid out(W, H);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(c, H - 1 - r) = g.at(r, c);
      return out;
    }
    case 1: {  // rot180
      Grid out(H, W);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(H - 1 - r, W - 1 - c) = g.at(r, c);
      return out;
    }
    case 2: {  // rot270
      Grid out(W, H);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(W - 1 - c, r) = g.at(r, c);
      return out;
    }
    case 3: {  // flip_h
      Grid out(H, W);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(r, W - 1 - c) = g.at(r, c);
      return out;
    }
    case 4: {  // flip_v
      Grid out(H, W);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(H - 1 - r, c) = g.at(r, c);
      return out;
    }
    case 5: {  // transpose
      Grid out(W, H);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          out.at(c, r) = g.at(r, c);
      return out;
    }
    case 6: {  // crop_nonbg
      int r0 = H, r1 = -1, c0 = W, c1 = -1;
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          if (g.at(r, c) != 0) {
            r0 = std::min(r0, r); r1 = std::max(r1, r);
            c0 = std::min(c0, c); c1 = std::max(c1, c);
          }
      if (r1 < r0) return g;
      Grid out(r1 - r0 + 1, c1 - c0 + 1);
      for (int r = r0; r <= r1; ++r)
        for (int c = c0; c <= c1; ++c)
          out.at(r - r0, c - c0) = g.at(r, c);
      return out;
    }
    case 7: {  // crop_largest_obj
      auto comps = find_components(g);
      if (comps.empty()) return g;
      auto it = std::max_element(comps.begin(), comps.end(), [](const Component& a, const Component& b) {
        return a.cells.size() < b.cells.size();
      });
      Grid out(it->rmax - it->rmin + 1, it->cmax - it->cmin + 1, 0);
      for (auto [r, c] : it->cells) out.at(r - it->rmin, c - it->cmin) = it->color;
      return out;
    }
    case 8: {  // crop_smallest_obj
      auto comps = find_components(g);
      if (comps.empty()) return g;
      auto it = std::min_element(comps.begin(), comps.end(), [](const Component& a, const Component& b) {
        return a.cells.size() < b.cells.size();
      });
      Grid out(it->rmax - it->rmin + 1, it->cmax - it->cmin + 1, 0);
      for (auto [r, c] : it->cells) out.at(r - it->rmin, c - it->cmin) = it->color;
      return out;
    }
    case 9: {  // keep_largest_obj
      auto comps = find_components(g);
      if (comps.empty()) return g;
      auto it = std::max_element(comps.begin(), comps.end(), [](const Component& a, const Component& b) {
        return a.cells.size() < b.cells.size();
      });
      Grid out(H, W, 0);
      for (auto [r, c] : it->cells) out.at(r, c) = it->color;
      return out;
    }
    case 10: {  // keep_smallest_obj
      auto comps = find_components(g);
      if (comps.empty()) return g;
      auto it = std::min_element(comps.begin(), comps.end(), [](const Component& a, const Component& b) {
        return a.cells.size() < b.cells.size();
      });
      Grid out(H, W, 0);
      for (auto [r, c] : it->cells) out.at(r, c) = it->color;
      return out;
    }
    case 11: {  // mirror_h_concat
      if (W * 2 > kMaxGridDim) return g;
      Grid out(H, W * 2);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
          out.at(r, c) = g.at(r, c);
          out.at(r, 2 * W - 1 - c) = g.at(r, c);
        }
      return out;
    }
    case 12: {  // mirror_v_concat
      if (H * 2 > kMaxGridDim) return g;
      Grid out(H * 2, W);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
          out.at(r, c) = g.at(r, c);
          out.at(2 * H - 1 - r, c) = g.at(r, c);
        }
      return out;
    }
    case 13: {  // tile_2x2
      if (H * 2 > kMaxGridDim || W * 2 > kMaxGridDim) return g;
      Grid out(H * 2, W * 2);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
          int32_t v = g.at(r, c);
          out.at(r, c) = v; out.at(r, c + W) = v;
          out.at(r + H, c) = v; out.at(r + H, c + W) = v;
        }
      return out;
    }
    case 14: {  // upscale_2x
      if (H * 2 > kMaxGridDim || W * 2 > kMaxGridDim) return g;
      Grid out(H * 2, W * 2);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
          int32_t v = g.at(r, c);
          out.at(2 * r, 2 * c) = v; out.at(2 * r, 2 * c + 1) = v;
          out.at(2 * r + 1, 2 * c) = v; out.at(2 * r + 1, 2 * c + 1) = v;
        }
      return out;
    }
    case 15: {  // symmetrize_h
      Grid out = g;
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          if (out.at(r, c) == 0) out.at(r, c) = g.at(r, W - 1 - c);
      return out;
    }
    case 16: {  // symmetrize_v
      Grid out = g;
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          if (out.at(r, c) == 0) out.at(r, c) = g.at(H - 1 - r, c);
      return out;
    }
    case 17: {  // symmetrize_rot
      Grid out = g;
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          if (out.at(r, c) == 0) out.at(r, c) = g.at(H - 1 - r, W - 1 - c);
      return out;
    }
    case 18: {  // gravity_down
      Grid out(H, W, 0);
      for (int c = 0; c < W; ++c) {
        int dst = H - 1;
        for (int r = H - 1; r >= 0; --r)
          if (g.at(r, c) != 0) out.at(dst--, c) = g.at(r, c);
      }
      return out;
    }
    case 19: {  // gravity_up
      Grid out(H, W, 0);
      for (int c = 0; c < W; ++c) {
        int dst = 0;
        for (int r = 0; r < H; ++r)
          if (g.at(r, c) != 0) out.at(dst++, c) = g.at(r, c);
      }
      return out;
    }
    case 20: {  // gravity_left
      Grid out(H, W, 0);
      for (int r = 0; r < H; ++r) {
        int dst = 0;
        for (int c = 0; c < W; ++c)
          if (g.at(r, c) != 0) out.at(r, dst++) = g.at(r, c);
      }
      return out;
    }
    case 21: {  // gravity_right
      Grid out(H, W, 0);
      for (int r = 0; r < H; ++r) {
        int dst = W - 1;
        for (int c = W - 1; c >= 0; --c)
          if (g.at(r, c) != 0) out.at(r, dst--) = g.at(r, c);
      }
      return out;
    }
    case 22: {  // outline_objs
      Grid out = g;
      for (int r = 1; r < H - 1; ++r)
        for (int c = 1; c < W - 1; ++c)
          if (g.at(r, c) != 0 && g.at(r - 1, c) != 0 && g.at(r + 1, c) != 0 &&
              g.at(r, c - 1) != 0 && g.at(r, c + 1) != 0)
            out.at(r, c) = 0;
      return out;
    }
    case 23: {  // fill_enclosed (yellow 4)
      Grid out = g;
      std::vector<uint8_t> reach(static_cast<size_t>(H) * W, 0);
      std::queue<std::pair<int, int>> q;
      auto push_bg = [&](int r, int c) {
        if (g.at(r, c) == 0 && !reach[static_cast<size_t>(r) * W + c]) {
          reach[static_cast<size_t>(r) * W + c] = 1;
          q.emplace(r, c);
        }
      };
      for (int r = 0; r < H; ++r) { push_bg(r, 0); push_bg(r, W - 1); }
      for (int c = 0; c < W; ++c) { push_bg(0, c); push_bg(H - 1, c); }
      static constexpr int dr[4] = {-1, 1, 0, 0};
      static constexpr int dc[4] = {0, 0, -1, 1};
      while (!q.empty()) {
        auto [cr, cc] = q.front(); q.pop();
        for (int k = 0; k < 4; ++k) {
          int nr = cr + dr[k], nc = cc + dc[k];
          if (nr >= 0 && nr < H && nc >= 0 && nc < W) push_bg(nr, nc);
        }
      }
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
          if (g.at(r, c) == 0 && !reach[static_cast<size_t>(r) * W + c]) out.at(r, c) = 4;
      return out;
    }
    case 24: {  // fill_bbox
      Grid out = g;
      for (const auto& comp : find_components(g))
        for (int r = comp.rmin; r <= comp.rmax; ++r)
          for (int c = comp.cmin; c <= comp.cmax; ++c)
            out.at(r, c) = comp.color;
      return out;
    }
    case 25: {  // invert_bg
      int dom = dominant_fg_color(g);
      Grid out(H, W);
      for (int i = 0; i < H * W; ++i) {
        if (g.data[i] == 0) out.data[i] = dom;
        else if (g.data[i] == dom) out.data[i] = 0;
        else out.data[i] = g.data[i];
      }
      return out;
    }
    case 26: {  // swap_top2_colors
      auto cnt = color_counts(g);
      int c1 = -1, n1 = 0, c2 = -1, n2 = 0;
      for (int c = 1; c < 10; ++c) {
        if (cnt[c] > n1) { c2 = c1; n2 = n1; c1 = c; n1 = cnt[c]; }
        else if (cnt[c] > n2) { c2 = c; n2 = cnt[c]; }
      }
      if (c1 < 0 || c2 < 0) return g;
      Grid out = g;
      for (int32_t& v : out.data) {
        if (v == c1) v = c2;
        else if (v == c2) v = c1;
      }
      return out;
    }
    case 27: {  // recolor_by_size_rank
      auto comps = find_components(g);
      if (comps.empty()) return g;
      std::sort(comps.begin(), comps.end(), [](const Component& a, const Component& b) {
        if (a.cells.size() != b.cells.size()) return a.cells.size() > b.cells.size();
        return (a.rmin * 31 + a.cmin) < (b.rmin * 31 + b.cmin);
      });
      static constexpr int kPalette[4] = {2, 3, 4, 1};
      Grid out(H, W, 0);
      for (size_t i = 0; i < comps.size(); ++i) {
        int col = kPalette[std::min<size_t>(i, 3)];
        for (auto [r, c] : comps[i].cells) out.at(r, c) = col;
      }
      return out;
    }
    case 28: {  // extract_rarest_color
      auto cnt = color_counts(g);
      int best_c = -1, best_n = std::numeric_limits<int>::max();
      for (int c = 1; c < 10; ++c)
        if (cnt[c] > 0 && cnt[c] < best_n) { best_n = cnt[c]; best_c = c; }
      if (best_c < 0) return g;
      Grid out(H, W, 0);
      for (int i = 0; i < H * W; ++i)
        if (g.data[i] == best_c) out.data[i] = best_c;
      return out;
    }
    case 29: {  // connect_same_color
      Grid out = g;
      for (int r = 0; r < H; ++r) {
        for (int c1 = 0; c1 < W; ++c1) {
          int col = g.at(r, c1);
          if (col == 0) continue;
          for (int c2 = c1 + 1; c2 < W; ++c2) {
            if (g.at(r, c2) == col) {
              for (int cc = c1 + 1; cc < c2; ++cc)
                if (out.at(r, cc) == 0) out.at(r, cc) = col;
              break;
            }
          }
        }
      }
      for (int c = 0; c < W; ++c) {
        for (int r1 = 0; r1 < H; ++r1) {
          int col = g.at(r1, c);
          if (col == 0) continue;
          for (int r2 = r1 + 1; r2 < H; ++r2) {
            if (g.at(r2, c) == col) {
              for (int rr = r1 + 1; rr < r2; ++rr)
                if (out.at(rr, c) == 0) out.at(rr, c) = col;
              break;
            }
          }
        }
      }
      return out;
    }
    default:
      return g;
  }
}

// Binary grid recombination ops (IDs 30..35)
Grid apply_binary_op(const Grid& a, const Grid& b, int op_id) {
  if (a.empty()) return b;
  if (b.empty()) return a;

  switch (op_id) {
    case 30: {  // overlay(a, b): place non-zero cells of `a` over `b` (shape = max(a, b))
      int H = std::max(a.h, b.h), W = std::max(a.w, b.w);
      Grid out(H, W, 0);
      for (int r = 0; r < b.h; ++r)
        for (int c = 0; c < b.w; ++c)
          out.at(r, c) = b.at(r, c);
      for (int r = 0; r < a.h; ++r)
        for (int c = 0; c < a.w; ++c)
          if (a.at(r, c) != 0) out.at(r, c) = a.at(r, c);
      return out;
    }
    case 31: {  // diff(a, b): keep cells of `a` where `a != b`, else 0
      Grid out(a.h, a.w, 0);
      for (int r = 0; r < a.h; ++r) {
        for (int c = 0; c < a.w; ++c) {
          int32_t bv = (r < b.h && c < b.w) ? b.at(r, c) : 0;
          if (a.at(r, c) != bv) out.at(r, c) = a.at(r, c);
        }
      }
      return out;
    }
    case 32: {  // mask_intersect(a, b): keep `a` only where `b != 0`
      Grid out(a.h, a.w, 0);
      for (int r = 0; r < a.h; ++r)
        for (int c = 0; c < a.w; ++c)
          if (r < b.h && c < b.w && b.at(r, c) != 0) out.at(r, c) = a.at(r, c);
      return out;
    }
    case 33: {  // hconcat(a, b): horizontal concat if same height and width <= 30
      if (a.h != b.h || a.w + b.w > kMaxGridDim) return a;
      Grid out(a.h, a.w + b.w, 0);
      for (int r = 0; r < a.h; ++r) {
        for (int c = 0; c < a.w; ++c) out.at(r, c) = a.at(r, c);
        for (int c = 0; c < b.w; ++c) out.at(r, a.w + c) = b.at(r, c);
      }
      return out;
    }
    case 34: {  // vconcat(a, b): vertical concat if same width and height <= 30
      if (a.w != b.w || a.h + b.h > kMaxGridDim) return a;
      Grid out(a.h + b.h, a.w, 0);
      for (int r = 0; r < a.h; ++r)
        for (int c = 0; c < a.w; ++c) out.at(r, c) = a.at(r, c);
      for (int r = 0; r < b.h; ++r)
        for (int c = 0; c < b.w; ++c) out.at(a.h + r, c) = b.at(r, c);
      return out;
    }
    case 35: {  // recolor_with_dom(a, b): recolor all non-zero cells of `a` with dominant fg color of `b`
      int col = dominant_fg_color(b);
      Grid out(a.h, a.w, 0);
      for (int i = 0; i < a.h * a.w; ++i)
        if (a.data[i] != 0) out.data[i] = col;
      return out;
    }
    default:
      return a;
  }
}

std::vector<Grid> exec_dag_grids(const Grid& input, const std::vector<DagNode>& nodes) {
  std::vector<Grid> vals;
  vals.reserve(nodes.size() + 1);
  vals.push_back(input);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto& nd = nodes[i];
    int max_arg = static_cast<int>(vals.size()) - 1;
    int a0 = std::clamp(nd.arg0, 0, max_arg);
    if (nd.op_id >= kNumUnaryOps && nd.op_id < kNumTotalOps) {
      int a1 = std::clamp(nd.arg1, 0, max_arg);
      vals.push_back(apply_binary_op(vals[a0], vals[a1], nd.op_id));
    } else {
      vals.push_back(apply_unary_op(vals[a0], nd.op_id));
    }
  }
  return vals;
}

inline void fnv1a_mix(uint64_t& h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
}

struct GridStats {
  float density = 0.0f;
  float area_norm = 0.0f;
  float sym_h = 0.0f;
  float sym_v = 0.0f;
  int active_colors = 0;
  int num_comps = 0;
  std::array<int, 10> counts{};
};

GridStats compute_stats(const Grid& g) {
  GridStats st;
  if (g.empty()) return st;
  int area = g.h * g.w;
  int nonbg = 0, sh = 0, sv = 0;
  for (int r = 0; r < g.h; ++r) {
    for (int c = 0; c < g.w; ++c) {
      int32_t v = g.at(r, c);
      if (v != 0) ++nonbg;
      if (v >= 0 && v < 10) st.counts[v]++;
      if (v == g.at(r, g.w - 1 - c)) ++sh;
      if (v == g.at(g.h - 1 - r, c)) ++sv;
    }
  }
  for (int c = 1; c < 10; ++c)
    if (st.counts[c] > 0) ++st.active_colors;
  st.density = static_cast<float>(nonbg) / static_cast<float>(std::max(1, area));
  st.area_norm = std::min(1.0f, std::sqrt(static_cast<float>(area)) / 18.0f);
  st.sym_h = static_cast<float>(sh) / static_cast<float>(std::max(1, area));
  st.sym_v = static_cast<float>(sv) / static_cast<float>(std::max(1, area));
  st.num_comps = static_cast<int>(find_components(g).size());
  return st;
}

float grid_similarity(
    const Grid& pred,
    const GridStats& sp,
    const Grid& target,
    const GridStats& st,
    bool& exact,
    float& cell_acc_out) {
  exact = (pred.h == target.h && pred.w == target.w && pred.data == target.data);
  if (exact) {
    cell_acc_out = 1.0f;
    return 1.0f;
  }
  float sh_h = static_cast<float>(std::min(pred.h, target.h)) / static_cast<float>(std::max(1, std::max(pred.h, target.h)));
  float sh_w = static_cast<float>(std::min(pred.w, target.w)) / static_cast<float>(std::max(1, std::max(pred.w, target.w)));
  float shape_score = 0.5f * (sh_h + sh_w);

  int oh = std::min(pred.h, target.h);
  int ow = std::min(pred.w, target.w);
  int matches = 0;
  for (int r = 0; r < oh; ++r)
    for (int c = 0; c < ow; ++c)
      if (pred.at(r, c) == target.at(r, c)) ++matches;
  int denom = std::max(1, std::max(pred.h * pred.w, target.h * target.w));
  cell_acc_out = static_cast<float>(matches) / static_cast<float>(denom);

  float pn = static_cast<float>(std::max(1, pred.h * pred.w));
  float tn = static_cast<float>(std::max(1, target.h * target.w));
  float l1 = 0.0f;
  for (int c = 0; c < 10; ++c) l1 += std::fabs(sp.counts[c] / pn - st.counts[c] / tn);
  float hist_sim = std::max(0.0f, 1.0f - 0.5f * l1);

  return 0.65f * cell_acc_out + 0.20f * shape_score + 0.15f * hist_sim;
}

} // namespace

std::vector<std::string> symbolic_primitive_names() {
  return {
      // 0..5: Geometry
      "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose",
      // 6..10: Crop/Extract (plus 28)
      "crop_nonbg", "crop_largest_obj", "crop_smallest_obj", "keep_largest_obj", "keep_smallest_obj",
      // 11..14: Tile/Scale/Mirror
      "mirror_h_concat", "mirror_v_concat", "tile_2x2", "upscale_2x",
      // 15..17: Symmetry
      "symmetrize_h", "symmetrize_v", "symmetrize_rot",
      // 18..21: Gravity
      "gravity_down", "gravity_up", "gravity_left", "gravity_right",
      // 22..24: Fill/Outline (plus 29)
      "outline_objs", "fill_enclosed", "fill_bbox",
      // 25..27: Color/Rank
      "invert_bg", "swap_top2_colors", "recolor_by_size_rank",
      // 28..29: Additional Extract/Connect
      "extract_rarest_color", "connect_same_color",
      // 30..35: Binary Recombination
      "overlay", "diff", "mask_intersect", "hconcat", "vconcat", "recolor_with_dom",
  };
}

std::vector<std::vector<int>> symbolic_op_families() {
  return {
      {0, 1, 2, 3, 4, 5},         // 0: Geometry
      {6, 7, 8, 9, 10, 28},       // 1: Crop/Extract
      {11, 12, 13, 14},           // 2: Tile/Scale/Mirror
      {15, 16, 17},               // 3: Symmetry
      {18, 19, 20, 21},           // 4: Gravity
      {22, 23, 24, 29},           // 5: Fill/Outline/Connect
      {25, 26, 27},               // 6: Color/Rank
      {30, 31, 32, 33, 34, 35},   // 7: Binary-Recombine
  };
}

std::vector<std::string> symbolic_family_names() {
  return {
      "Geometry",
      "Crop/Extract",
      "Tile/Scale",
      "Symmetry",
      "Gravity",
      "Fill/Outline",
      "Color/Rank",
      "Binary-DAG",
  };
}

mx::array symbolic_dag_exec(
    const mx::array& grid,
    const std::vector<DagNode>& nodes) {
  Grid in = array_to_grid(grid);
  auto vals = exec_dag_grids(in, nodes);
  return grid_to_array(vals.back());
}

std::vector<mx::array> symbolic_dag_trace(
    const mx::array& grid,
    const std::vector<DagNode>& nodes) {
  Grid in = array_to_grid(grid);
  auto vals = exec_dag_grids(in, nodes);
  std::vector<mx::array> out;
  out.reserve(vals.size());
  for (const auto& g : vals) out.push_back(grid_to_array(g));
  return out;
}

std::string symbolic_dag_to_string(const std::vector<DagNode>& nodes) {
  auto names = symbolic_primitive_names();
  std::vector<std::string> exprs;
  exprs.reserve(nodes.size() + 1);
  exprs.push_back("x");
  for (const auto& nd : nodes) {
    int max_arg = static_cast<int>(exprs.size()) - 1;
    int a0 = std::clamp(nd.arg0, 0, max_arg);
    std::string nm = (nd.op_id >= 0 && nd.op_id < static_cast<int>(names.size())) ? names[nd.op_id] : "id";
    if (nd.op_id >= kNumUnaryOps && nd.op_id < kNumTotalOps) {
      int a1 = std::clamp(nd.arg1, 0, max_arg);
      exprs.push_back(nm + "(" + exprs[a0] + ", " + exprs[a1] + ")");
    } else {
      exprs.push_back(nm + "(" + exprs[a0] + ")");
    }
  }
  return exprs.back();
}

std::vector<DagEvalResult> symbolic_dag_eval_batch(
    const std::vector<mx::array>& train_inputs,
    const std::vector<mx::array>& train_outputs,
    const std::vector<std::vector<DagNode>>& programs) {
  if (train_inputs.size() != train_outputs.size() || train_inputs.empty()) {
    throw std::invalid_argument("symbolic_dag_eval_batch: mismatched or empty train_inputs/train_outputs");
  }
  const size_t K = train_inputs.size();
  std::vector<Grid> ins(K), outs(K);
  std::vector<GridStats> out_stats(K);
  for (size_t k = 0; k < K; ++k) {
    ins[k] = array_to_grid(train_inputs[k]);
    outs[k] = array_to_grid(train_outputs[k]);
    out_stats[k] = compute_stats(outs[k]);
  }

  std::vector<DagEvalResult> results(programs.size());
  const float invK = 1.0f / static_cast<float>(K);

  for (size_t p = 0; p < programs.size(); ++p) {
    const auto& prog = programs[p];
    bool all_exact = true;
    float fit_sum = 0.0f;
    float bd0_sum = 0.0f, bd1_sum = 0.0f;
    std::array<float, 16> feat_sum{};
    uint64_t shash = 14695981039346656037ULL;

    for (size_t k = 0; k < K; ++k) {
      auto vals = exec_dag_grids(ins[k], prog);
      const Grid& cur = vals.back();
      GridStats sc = compute_stats(cur);
      const GridStats& st = out_stats[k];

      bool ex = false;
      float cell_acc = 0.0f;
      fit_sum += grid_similarity(cur, sc, outs[k], st, ex, cell_acc);
      all_exact = all_exact && ex;

      // 2D structural MAP-Elites BD
      float sym_avg = 0.5f * (sc.sym_h + sc.sym_v);
      float col_norm = std::min(1.0f, static_cast<float>(sc.active_colors) / 5.0f);
      bd0_sum += std::clamp(0.55f * sc.density + 0.45f * sc.area_norm, 0.0f, 0.9999f);
      bd1_sum += std::clamp(0.60f * sym_avg + 0.40f * col_norm, 0.0f, 0.9999f);

      // 16D size-invariant relational features phi(cur, tgt) for NEAT / MLP pruners!
      float h_rat = std::clamp(std::log2(static_cast<float>(std::max(1, cur.h)) / static_cast<float>(std::max(1, outs[k].h))), -2.0f, 2.0f);
      float w_rat = std::clamp(std::log2(static_cast<float>(std::max(1, cur.w)) / static_cast<float>(std::max(1, outs[k].w))), -2.0f, 2.0f);
      float same_sh = (cur.h == outs[k].h && cur.w == outs[k].w) ? 1.0f : -1.0f;

      feat_sum[0] += h_rat;
      feat_sum[1] += w_rat;
      feat_sum[2] += same_sh;
      feat_sum[3] += sc.density;
      feat_sum[4] += st.density;
      feat_sum[5] += st.density - sc.density;
      feat_sum[6] += std::min(1.5f, static_cast<float>(sc.active_colors) / 5.0f);
      feat_sum[7] += std::min(1.5f, static_cast<float>(st.active_colors) / 5.0f);
      feat_sum[8] += std::clamp(static_cast<float>(st.active_colors - sc.active_colors) / 5.0f, -1.5f, 1.5f);
      feat_sum[9] += cell_acc;
      feat_sum[10] += sc.sym_h;
      feat_sum[11] += st.sym_h;
      feat_sum[12] += sc.sym_v;
      feat_sum[13] += st.sym_v;
      feat_sum[14] += std::clamp(static_cast<float>(st.num_comps - sc.num_comps) / 5.0f, -1.5f, 1.5f);
      feat_sum[15] += std::min(1.5f, static_cast<float>(prog.size()) / 6.0f);

      fnv1a_mix(shash, static_cast<uint64_t>(cur.h));
      fnv1a_mix(shash, static_cast<uint64_t>(cur.w));
      for (int32_t v : cur.data) fnv1a_mix(shash, static_cast<uint64_t>(v + 17));
    }

    DagEvalResult r;
    r.exact_match = all_exact;
    r.cell_fitness = fit_sum * invK;
    r.semantic_hash = shash;
    r.bd0 = bd0_sum * invK;
    r.bd1 = bd1_sum * invK;
    r.length = static_cast<int>(prog.size());
    for (int f = 0; f < 16; ++f) r.features[f] = feat_sum[f] * invK;
    results[p] = r;
  }
  return results;
}

} // namespace mane
