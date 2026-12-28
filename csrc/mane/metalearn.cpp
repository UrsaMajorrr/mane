#include "mane/metalearn.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mane {

namespace {

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline float rand_uniform(uint64_t& rng) {
  return static_cast<float>((splitmix64(rng) >> 40) & 0xFFFFFF) / 16777216.0f;
}

inline int rand_int(uint64_t& rng, int lo, int hi_exclusive) {
  if (hi_exclusive <= lo) return lo;
  return lo + static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(hi_exclusive - lo));
}

inline float rand_normal(uint64_t& rng) {
  float u1 = std::max(1e-7f, rand_uniform(rng));
  float u2 = rand_uniform(rng);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

inline float clampf(float x, float lo, float hi) {
  return std::max(lo, std::min(hi, x));
}

inline float log_uniform(uint64_t& rng, float lo, float hi) {
  float log_lo = std::log(std::max(1e-7f, lo));
  float log_hi = std::log(std::max(lo + 1e-7f, hi));
  return std::exp(log_lo + rand_uniform(rng) * (log_hi - log_lo));
}

inline std::string fmt_float(float v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", v);
  return std::string(buf);
}

} // namespace

// ============================================================================
// 1. GLO — Genetic Loss-Function Optimization (GP Expression Trees)
// ============================================================================

namespace {

inline bool glo_is_terminal(GloOp op) {
  return op == GloOp::TargetY || op == GloOp::PredP || op == GloOp::Const;
}

inline bool glo_is_unary(GloOp op) {
  int v = static_cast<int>(op);
  return v >= static_cast<int>(GloOp::Neg) && v <= static_cast<int>(GloOp::Tanh);
}

GloOp rand_glo_terminal(uint64_t& rng) {
  int r = rand_int(rng, 0, 5);
  if (r < 2) return GloOp::TargetY;
  if (r < 4) return GloOp::PredP;
  return GloOp::Const;
}

GloOp rand_glo_unary(uint64_t& rng) {
  return static_cast<GloOp>(rand_int(rng, static_cast<int>(GloOp::Neg), static_cast<int>(GloOp::Tanh) + 1));
}

GloOp rand_glo_binary(uint64_t& rng) {
  return static_cast<GloOp>(rand_int(rng, static_cast<int>(GloOp::Add), static_cast<int>(GloOp::Min) + 1));
}

int glo_build_random_subtree(std::vector<GloNode>& nodes, int depth, int max_depth, uint64_t& rng) {
  int idx = static_cast<int>(nodes.size());
  nodes.push_back(GloNode{});
  if (depth >= max_depth || (depth > 0 && rand_uniform(rng) < 0.32f)) {
    nodes[idx].op = rand_glo_terminal(rng);
    nodes[idx].const_val = clampf(rand_normal(rng) * 0.8f + 0.5f, -3.0f, 3.0f);
    return idx;
  }
  if (rand_uniform(rng) < 0.40f) {
    nodes[idx].op = rand_glo_unary(rng);
    int c = glo_build_random_subtree(nodes, depth + 1, max_depth, rng);
    nodes[idx].left = c;
  } else {
    nodes[idx].op = rand_glo_binary(rng);
    int l = glo_build_random_subtree(nodes, depth + 1, max_depth, rng);
    int r = glo_build_random_subtree(nodes, depth + 1, max_depth, rng);
    nodes[idx].left = l;
    nodes[idx].right = r;
  }
  return idx;
}

int glo_copy_subtree(
    const std::vector<GloNode>& src,
    int src_idx,
    std::vector<GloNode>& dst,
    int depth,
    int max_depth,
    uint64_t& rng) {
  if (src_idx < 0 || src_idx >= static_cast<int>(src.size())) {
    return glo_build_random_subtree(dst, depth, max_depth, rng);
  }
  const GloNode& n = src[src_idx];
  int idx = static_cast<int>(dst.size());
  dst.push_back(n);
  dst[idx].left = -1;
  dst[idx].right = -1;
  if (depth >= max_depth && !glo_is_terminal(n.op)) {
    dst[idx].op = rand_glo_terminal(rng);
    dst[idx].const_val = 1.0f;
    return idx;
  }
  if (glo_is_unary(n.op)) {
    int l = glo_copy_subtree(src, n.left, dst, depth + 1, max_depth, rng);
    dst[idx].left = l;
  } else if (!glo_is_terminal(n.op)) {
    int l = glo_copy_subtree(src, n.left, dst, depth + 1, max_depth, rng);
    int r = glo_copy_subtree(src, n.right, dst, depth + 1, max_depth, rng);
    dst[idx].left = l;
    dst[idx].right = r;
  }
  return idx;
}

void glo_compact(GloGenome& g, int max_depth, uint64_t& rng) {
  std::vector<GloNode> fresh;
  fresh.reserve(g.nodes.size());
  glo_copy_subtree(g.nodes, 0, fresh, 0, max_depth, rng);
  g.nodes = std::move(fresh);
  // Ensure both y and p appear so loss depends on both targets and predictions
  bool has_y = false, has_p = false;
  for (const auto& n : g.nodes) {
    if (n.op == GloOp::TargetY) has_y = true;
    if (n.op == GloOp::PredP) has_p = true;
  }
  if (!has_p || !has_y) {
    // Replace a terminal or wrap root gently
    std::vector<int> terms;
    for (int i = 0; i < static_cast<int>(g.nodes.size()); ++i) {
      if (glo_is_terminal(g.nodes[i].op)) terms.push_back(i);
    }
    if (!has_p && !terms.empty()) {
      g.nodes[terms[0]].op = GloOp::PredP;
      if (terms.size() > 1 && !has_y) g.nodes[terms[1]].op = GloOp::TargetY;
    } else if (!has_y && !terms.empty()) {
      g.nodes[terms.back()].op = GloOp::TargetY;
    }
  }
  g.expr_str = glo_format_expr(g);
}

std::string glo_fmt_rec(const std::vector<GloNode>& nodes, int idx) {
  if (idx < 0 || idx >= static_cast<int>(nodes.size())) return "0";
  const auto& n = nodes[idx];
  switch (n.op) {
    case GloOp::TargetY: return "y";
    case GloOp::PredP: return "p";
    case GloOp::Const: return fmt_float(n.const_val);
    case GloOp::Neg: return "(-" + glo_fmt_rec(nodes, n.left) + ")";
    case GloOp::Abs: return "|" + glo_fmt_rec(nodes, n.left) + "|";
    case GloOp::Log: return "log(" + glo_fmt_rec(nodes, n.left) + ")";
    case GloOp::Exp: return "exp(" + glo_fmt_rec(nodes, n.left) + ")";
    case GloOp::Square: return "(" + glo_fmt_rec(nodes, n.left) + ")^2";
    case GloOp::Sqrt: return "sqrt(" + glo_fmt_rec(nodes, n.left) + ")";
    case GloOp::Tanh: return "tanh(" + glo_fmt_rec(nodes, n.left) + ")";
    case GloOp::Add: return "(" + glo_fmt_rec(nodes, n.left) + " + " + glo_fmt_rec(nodes, n.right) + ")";
    case GloOp::Sub: return "(" + glo_fmt_rec(nodes, n.left) + " - " + glo_fmt_rec(nodes, n.right) + ")";
    case GloOp::Mul: return "(" + glo_fmt_rec(nodes, n.left) + " * " + glo_fmt_rec(nodes, n.right) + ")";
    case GloOp::Div: return "(" + glo_fmt_rec(nodes, n.left) + " / " + glo_fmt_rec(nodes, n.right) + ")";
    case GloOp::Max: return "max(" + glo_fmt_rec(nodes, n.left) + ", " + glo_fmt_rec(nodes, n.right) + ")";
    case GloOp::Min: return "min(" + glo_fmt_rec(nodes, n.left) + ", " + glo_fmt_rec(nodes, n.right) + ")";
  }
  return "p";
}

void glo_mutate(GloGenome& g, const GloConfig& cfg, uint64_t& rng) {
  if (g.nodes.empty()) return;
  int pick = rand_int(rng, 0, static_cast<int>(g.nodes.size()));
  float r = rand_uniform(rng);
  if (r < 0.45f) {
    // Point mutation preserving arity
    auto& n = g.nodes[pick];
    if (glo_is_terminal(n.op)) {
      if (n.op == GloOp::Const && rand_uniform(rng) < 0.65f) {
        n.const_val = clampf(n.const_val + 0.35f * rand_normal(rng), -3.0f, 3.0f);
      } else {
        n.op = rand_glo_terminal(rng);
        n.const_val = clampf(rand_normal(rng) * 0.8f + 0.5f, -3.0f, 3.0f);
      }
    } else if (glo_is_unary(n.op)) {
      n.op = rand_glo_unary(rng);
    } else {
      n.op = rand_glo_binary(rng);
    }
  } else if (r < 0.80f) {
    // Subtree replacement at `pick`
    std::vector<GloNode> sub;
    glo_build_random_subtree(sub, 0, std::max(1, cfg.max_depth - 2), rng);
    int offset = static_cast<int>(g.nodes.size());
    for (auto sn : sub) {
      if (sn.left >= 0) sn.left += offset;
      if (sn.right >= 0) sn.right += offset;
      g.nodes.push_back(sn);
    }
    g.nodes[pick] = g.nodes[offset];
  } else {
    // Wrap root with a unary or binary operator
    std::vector<GloNode> wrapped;
    GloNode root;
    if (rand_uniform(rng) < 0.5f) {
      root.op = rand_glo_unary(rng);
      wrapped.push_back(root);
      int l = glo_copy_subtree(g.nodes, 0, wrapped, 1, cfg.max_depth, rng);
      wrapped[0].left = l;
    } else {
      root.op = rand_glo_binary(rng);
      wrapped.push_back(root);
      int l = glo_copy_subtree(g.nodes, 0, wrapped, 1, cfg.max_depth, rng);
      int rr = glo_build_random_subtree(wrapped, 1, std::max(2, cfg.max_depth - 1), rng);
      wrapped[0].left = l;
      wrapped[0].right = rr;
    }
    g.nodes = std::move(wrapped);
  }
  glo_compact(g, cfg.max_depth, rng);
}

} // namespace

GloGenome glo_ce_seed() {
  GloGenome g;
  // -(y * log(p))
  g.nodes = {
      {GloOp::Neg, 1, -1, 0.0f},
      {GloOp::Mul, 2, 3, 0.0f},
      {GloOp::TargetY, -1, -1, 0.0f},
      {GloOp::Log, 4, -1, 0.0f},
      {GloOp::PredP, -1, -1, 0.0f},
  };
  g.expr_str = glo_format_expr(g);
  return g;
}

GloGenome glo_mse_seed() {
  GloGenome g;
  // (y - p)^2
  g.nodes = {
      {GloOp::Square, 1, -1, 0.0f},
      {GloOp::Sub, 2, 3, 0.0f},
      {GloOp::TargetY, -1, -1, 0.0f},
      {GloOp::PredP, -1, -1, 0.0f},
  };
  g.expr_str = glo_format_expr(g);
  return g;
}

GloGenome glo_baikal_seed() {
  GloGenome g;
  // Baikal-inspired GLO loss: -(log(p) - y / p)
  g.nodes = {
      {GloOp::Neg, 1, -1, 0.0f},
      {GloOp::Sub, 2, 4, 0.0f},
      {GloOp::Log, 3, -1, 0.0f},
      {GloOp::PredP, -1, -1, 0.0f},
      {GloOp::Div, 5, 6, 0.0f},
      {GloOp::TargetY, -1, -1, 0.0f},
      {GloOp::PredP, -1, -1, 0.0f},
  };
  g.expr_str = glo_format_expr(g);
  return g;
}

std::string glo_format_expr(const GloGenome& genome) {
  if (genome.nodes.empty()) return "0";
  return glo_fmt_rec(genome.nodes, 0);
}

GloState glo_init(const GloConfig& config, uint64_t seed) {
  GloState st;
  st.rng_state = seed ^ 0x3141592653589793ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.population.reserve(config.popsize);
  for (int i = 0; i < config.popsize; ++i) {
    GloGenome g;
    if (i == 0) g = glo_ce_seed();
    else if (i == 1) g = glo_mse_seed();
    else if (i == 2) g = glo_baikal_seed();
    else {
      g = (i % 3 == 0) ? glo_ce_seed() : ((i % 3 == 1) ? glo_mse_seed() : glo_baikal_seed());
      glo_mutate(g, config, st.rng_state);
      if (i % 2 == 0) glo_mutate(g, config, st.rng_state);
    }
    g.id = st.next_id++;
    g.expr_str = glo_format_expr(g);
    st.population.push_back(std::move(g));
  }
  return st;
}

std::vector<GloGenome> glo_ask(const GloState& state) {
  return state.population;
}

GloState glo_tell(
    const GloState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const GloConfig& config) {
  if (fitness.size() != state.population.size()) {
    throw std::invalid_argument("glo_tell: fitness size mismatch");
  }
  GloState next = state;
  const int P = static_cast<int>(next.population.size());
  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(fitness[i]) ? fitness[i] : -1e9f;
    next.population[i].fitness = f;
    next.population[i].val_accuracy = (i < static_cast<int>(val_accuracy.size())) ? val_accuracy[i] : 0.0f;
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

  std::vector<GloGenome> children;
  children.reserve(P);
  for (int e = 0; e < std::min(config.elitism, P); ++e) {
    children.push_back(next.population[idx[e]]);
  }

  auto tournament = [&]() -> const GloGenome& {
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.tournament_size; ++k) {
      int c = rand_int(next.rng_state, 0, P);
      if (next.population[c].fitness > next.population[best_i].fitness) best_i = c;
    }
    return next.population[best_i];
  };

  while (static_cast<int>(children.size()) < P) {
    const auto& p1 = tournament();
    GloGenome child = p1;
    child.parent_id = p1.id;
    child.id = next.next_id++;
    child.fitness = -std::numeric_limits<float>::infinity();

    if (rand_uniform(next.rng_state) < config.crossover_rate && !child.nodes.empty()) {
      const auto& p2 = tournament();
      if (!p2.nodes.empty()) {
        int dst_pt = rand_int(next.rng_state, 0, static_cast<int>(child.nodes.size()));
        int src_pt = rand_int(next.rng_state, 0, static_cast<int>(p2.nodes.size()));
        int off = static_cast<int>(child.nodes.size());
        std::vector<GloNode> sub;
        glo_copy_subtree(p2.nodes, src_pt, sub, 0, std::max(1, config.max_depth - 1), next.rng_state);
        for (auto sn : sub) {
          if (sn.left >= 0) sn.left += off;
          if (sn.right >= 0) sn.right += off;
          child.nodes.push_back(sn);
        }
        child.nodes[dst_pt] = child.nodes[off];
        glo_compact(child, config.max_depth, next.rng_state);
      }
    }
    if (rand_uniform(next.rng_state) < config.mutate_rate) {
      glo_mutate(child, config, next.rng_state);
    }
    children.push_back(std::move(child));
  }

  next.population = std::move(children);
  next.generation += 1;
  return next;
}

// ============================================================================
// 2. PANGAEA — Evolved Parametric Activation Functions
// ============================================================================

namespace {

inline bool pg_is_terminal(PangaeaOp op) { return op == PangaeaOp::InputX; }
inline bool pg_is_unary(PangaeaOp op) {
  int v = static_cast<int>(op);
  return v >= static_cast<int>(PangaeaOp::Neg) && v <= static_cast<int>(PangaeaOp::Erf);
}

PangaeaOp rand_pg_unary(uint64_t& rng) {
  return static_cast<PangaeaOp>(
      rand_int(rng, static_cast<int>(PangaeaOp::Neg), static_cast<int>(PangaeaOp::Erf) + 1));
}

PangaeaOp rand_pg_binary(uint64_t& rng) {
  return static_cast<PangaeaOp>(
      rand_int(rng, static_cast<int>(PangaeaOp::Add), static_cast<int>(PangaeaOp::Min) + 1));
}

int pg_build_random(std::vector<PangaeaNode>& nodes, int depth, int max_depth, uint64_t& rng) {
  int idx = static_cast<int>(nodes.size());
  nodes.push_back(PangaeaNode{});
  nodes[idx].param = clampf(1.0f + 0.35f * rand_normal(rng), 0.15f, 3.0f);
  if (depth >= max_depth || (depth > 0 && rand_uniform(rng) < 0.35f)) {
    nodes[idx].op = PangaeaOp::InputX;
    return idx;
  }
  if (rand_uniform(rng) < 0.60f) {
    nodes[idx].op = rand_pg_unary(rng);
    int c = pg_build_random(nodes, depth + 1, max_depth, rng);
    nodes[idx].left = c;
  } else {
    nodes[idx].op = rand_pg_binary(rng);
    int l = pg_build_random(nodes, depth + 1, max_depth, rng);
    int r = pg_build_random(nodes, depth + 1, max_depth, rng);
    nodes[idx].left = l;
    nodes[idx].right = r;
  }
  return idx;
}

int pg_copy_subtree(
    const std::vector<PangaeaNode>& src,
    int src_idx,
    std::vector<PangaeaNode>& dst,
    int depth,
    int max_depth) {
  if (src_idx < 0 || src_idx >= static_cast<int>(src.size())) {
    int idx = static_cast<int>(dst.size());
    dst.push_back({PangaeaOp::InputX, -1, -1, 1.0f});
    return idx;
  }
  const auto& n = src[src_idx];
  int idx = static_cast<int>(dst.size());
  dst.push_back(n);
  dst[idx].left = -1;
  dst[idx].right = -1;
  if (depth >= max_depth && !pg_is_terminal(n.op)) {
    dst[idx].op = PangaeaOp::InputX;
    return idx;
  }
  if (pg_is_unary(n.op)) {
    int l = pg_copy_subtree(src, n.left, dst, depth + 1, max_depth);
    dst[idx].left = l;
  } else if (!pg_is_terminal(n.op)) {
    int l = pg_copy_subtree(src, n.left, dst, depth + 1, max_depth);
    int r = pg_copy_subtree(src, n.right, dst, depth + 1, max_depth);
    dst[idx].left = l;
    dst[idx].right = r;
  }
  return idx;
}

std::string pg_fmt_rec(const std::vector<PangaeaNode>& nodes, int idx) {
  if (idx < 0 || idx >= static_cast<int>(nodes.size())) return "x";
  const auto& n = nodes[idx];
  switch (n.op) {
    case PangaeaOp::InputX: return "x";
    case PangaeaOp::Neg: return "(-" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Abs: return "|" + pg_fmt_rec(nodes, n.left) + "|";
    case PangaeaOp::Square: return "(" + pg_fmt_rec(nodes, n.left) + ")^2";
    case PangaeaOp::ReLU: return "relu(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Sigmoid: return "σ(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Tanh: return "tanh(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Sin: return "sin(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Softplus: return "sp(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Swish: return "swish(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::ELU: return "elu(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Erf: return "erf(" + pg_fmt_rec(nodes, n.left) + ")";
    case PangaeaOp::Add: return "(" + pg_fmt_rec(nodes, n.left) + " + " + pg_fmt_rec(nodes, n.right) + ")";
    case PangaeaOp::Sub: return "(" + pg_fmt_rec(nodes, n.left) + " - " + pg_fmt_rec(nodes, n.right) + ")";
    case PangaeaOp::Mul: return "(" + pg_fmt_rec(nodes, n.left) + " * " + pg_fmt_rec(nodes, n.right) + ")";
    case PangaeaOp::Max: return "max(" + pg_fmt_rec(nodes, n.left) + ", " + pg_fmt_rec(nodes, n.right) + ")";
    case PangaeaOp::Min: return "min(" + pg_fmt_rec(nodes, n.left) + ", " + pg_fmt_rec(nodes, n.right) + ")";
  }
  return "x";
}

void pg_compact(PangaeaGenome& g, int max_depth) {
  std::vector<PangaeaNode> fresh;
  pg_copy_subtree(g.nodes, 0, fresh, 0, max_depth);
  g.nodes = std::move(fresh);
  g.expr_str = pangaea_format_expr(g);
}

void pg_mutate(PangaeaGenome& g, const PangaeaConfig& cfg, uint64_t& rng) {
  if (g.nodes.empty()) return;
  float r = rand_uniform(rng);
  if (r < 0.45f) {
    int pick = rand_int(rng, 0, static_cast<int>(g.nodes.size()));
    auto& n = g.nodes[pick];
    if (pg_is_unary(n.op)) n.op = rand_pg_unary(rng);
    else if (!pg_is_terminal(n.op)) n.op = rand_pg_binary(rng);
    n.param = clampf(n.param + 0.30f * rand_normal(rng), 0.10f, 3.0f);
  } else if (r < 0.78f) {
    // Wrap root with unary or binary op (classic PANGAEA growth mutation!)
    std::vector<PangaeaNode> wrapped;
    PangaeaNode root;
    root.param = clampf(1.0f + 0.25f * rand_normal(rng), 0.2f, 2.5f);
    if (rand_uniform(rng) < 0.55f) {
      root.op = rand_pg_unary(rng);
      wrapped.push_back(root);
      int l = pg_copy_subtree(g.nodes, 0, wrapped, 1, cfg.max_depth);
      wrapped[0].left = l;
    } else {
      root.op = rand_pg_binary(rng);
      wrapped.push_back(root);
      int l = pg_copy_subtree(g.nodes, 0, wrapped, 1, cfg.max_depth);
      int rr = pg_build_random(wrapped, 1, std::max(1, cfg.max_depth - 1), rng);
      wrapped[0].left = l;
      wrapped[0].right = rr;
    }
    g.nodes = std::move(wrapped);
  } else {
    // Replace a random non-root node with a new subtree
    int pick = rand_int(rng, 0, static_cast<int>(g.nodes.size()));
    std::vector<PangaeaNode> sub;
    pg_build_random(sub, 0, std::max(1, cfg.max_depth - 1), rng);
    int off = static_cast<int>(g.nodes.size());
    for (auto sn : sub) {
      if (sn.left >= 0) sn.left += off;
      if (sn.right >= 0) sn.right += off;
      g.nodes.push_back(sn);
    }
    g.nodes[pick] = g.nodes[off];
  }
  pg_compact(g, cfg.max_depth);
}

} // namespace

PangaeaGenome pangaea_relu_seed() {
  PangaeaGenome g;
  g.nodes = {{PangaeaOp::ReLU, 1, -1, 1.0f}, {PangaeaOp::InputX, -1, -1, 1.0f}};
  g.expr_str = pangaea_format_expr(g);
  return g;
}

PangaeaGenome pangaea_swish_seed() {
  PangaeaGenome g;
  g.nodes = {{PangaeaOp::Swish, 1, -1, 1.0f}, {PangaeaOp::InputX, -1, -1, 1.0f}};
  g.expr_str = pangaea_format_expr(g);
  return g;
}

PangaeaGenome pangaea_mish_seed() {
  PangaeaGenome g;
  // x * tanh(softplus(x))
  g.nodes = {
      {PangaeaOp::Mul, 1, 2, 1.0f},
      {PangaeaOp::InputX, -1, -1, 1.0f},
      {PangaeaOp::Tanh, 3, -1, 1.0f},
      {PangaeaOp::Softplus, 4, -1, 1.0f},
      {PangaeaOp::InputX, -1, -1, 1.0f},
  };
  g.expr_str = pangaea_format_expr(g);
  return g;
}

std::string pangaea_format_expr(const PangaeaGenome& genome) {
  if (genome.nodes.empty()) return "x";
  return pg_fmt_rec(genome.nodes, 0);
}

PangaeaState pangaea_init(const PangaeaConfig& config, uint64_t seed) {
  PangaeaState st;
  st.rng_state = seed ^ 0x2718281828459045ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.population.reserve(config.popsize);
  for (int i = 0; i < config.popsize; ++i) {
    PangaeaGenome g;
    if (i == 0) g = pangaea_relu_seed();
    else if (i == 1) g = pangaea_swish_seed();
    else if (i == 2) g = pangaea_mish_seed();
    else {
      g = (i % 3 == 0) ? pangaea_relu_seed() : ((i % 3 == 1) ? pangaea_swish_seed() : pangaea_mish_seed());
      pg_mutate(g, config, st.rng_state);
    }
    g.id = st.next_id++;
    g.expr_str = pangaea_format_expr(g);
    st.population.push_back(std::move(g));
  }
  return st;
}

std::vector<PangaeaGenome> pangaea_ask(const PangaeaState& state) {
  return state.population;
}

PangaeaState pangaea_tell(
    const PangaeaState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const PangaeaConfig& config) {
  if (fitness.size() != state.population.size()) {
    throw std::invalid_argument("pangaea_tell: fitness size mismatch");
  }
  PangaeaState next = state;
  const int P = static_cast<int>(next.population.size());
  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(fitness[i]) ? fitness[i] : -1e9f;
    next.population[i].fitness = f;
    next.population[i].val_accuracy = (i < static_cast<int>(val_accuracy.size())) ? val_accuracy[i] : 0.0f;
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

  std::vector<PangaeaGenome> children;
  children.reserve(P);
  for (int e = 0; e < std::min(config.elitism, P); ++e) {
    children.push_back(next.population[idx[e]]);
  }

  auto tournament = [&]() -> const PangaeaGenome& {
    int best_i = rand_int(next.rng_state, 0, P);
    for (int k = 1; k < config.tournament_size; ++k) {
      int c = rand_int(next.rng_state, 0, P);
      if (next.population[c].fitness > next.population[best_i].fitness) best_i = c;
    }
    return next.population[best_i];
  };

  while (static_cast<int>(children.size()) < P) {
    const auto& p1 = tournament();
    PangaeaGenome child = p1;
    child.parent_id = p1.id;
    child.id = next.next_id++;
    child.fitness = -std::numeric_limits<float>::infinity();
    if (rand_uniform(next.rng_state) < config.mutate_rate) {
      pg_mutate(child, config, next.rng_state);
    }
    children.push_back(std::move(child));
  }

  next.population = std::move(children);
  next.generation += 1;
  return next;
}

// ============================================================================
// 3. Population-Based Training (PBT) + Evolved Data Augmentation Schedules
// ============================================================================

namespace {

PbtHyperparams rand_pbt_hparams(const PbtConfig& cfg, uint64_t& rng) {
  PbtHyperparams hp;
  hp.learning_rate = log_uniform(rng, cfg.lr_min, cfg.lr_max);
  hp.weight_decay = log_uniform(rng, cfg.wd_min, cfg.wd_max);
  hp.dropout = rand_uniform(rng) * cfg.max_dropout;
  hp.aug_noise_std = rand_uniform(rng) * cfg.max_noise_std;
  hp.aug_cutout_prob = rand_uniform(rng) * cfg.max_cutout_prob;
  hp.aug_shift_frac = rand_uniform(rng) * cfg.max_shift_frac;
  hp.aug_mixup_alpha = rand_uniform(rng) * cfg.max_mixup_alpha;
  return hp;
}

float pbt_perturb_factor(uint64_t& rng) {
  return (rand_uniform(rng) < 0.5f) ? 0.8f : 1.2f;
}

void pbt_explore_hparams(PbtHyperparams& hp, const PbtConfig& cfg, uint64_t& rng) {
  if (rand_uniform(rng) < cfg.resample_prob) {
    hp = rand_pbt_hparams(cfg, rng);
    return;
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.learning_rate = clampf(hp.learning_rate * pbt_perturb_factor(rng), cfg.lr_min, cfg.lr_max);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.weight_decay = clampf(hp.weight_decay * pbt_perturb_factor(rng), cfg.wd_min, cfg.wd_max);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.dropout = clampf(hp.dropout + 0.05f * rand_normal(rng), 0.0f, cfg.max_dropout);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.aug_noise_std = clampf(hp.aug_noise_std + 0.05f * rand_normal(rng), 0.0f, cfg.max_noise_std);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.aug_cutout_prob = clampf(hp.aug_cutout_prob + 0.08f * rand_normal(rng), 0.0f, cfg.max_cutout_prob);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.aug_shift_frac = clampf(hp.aug_shift_frac + 0.04f * rand_normal(rng), 0.0f, cfg.max_shift_frac);
  }
  if (rand_uniform(rng) < cfg.perturb_prob) {
    hp.aug_mixup_alpha = clampf(hp.aug_mixup_alpha + 0.08f * rand_normal(rng), 0.0f, cfg.max_mixup_alpha);
  }
}

} // namespace

PbtState pbt_init(const PbtConfig& config, uint64_t seed) {
  PbtState st;
  st.rng_state = seed ^ 0xDEADBEEFCAFE1234ULL;
  if (st.rng_state == 0) st.rng_state = 1;
  st.members.resize(config.popsize);
  for (int i = 0; i < config.popsize; ++i) {
    st.members[i].id = i;
    st.members[i].donor_id = i;
    st.members[i].hparams = rand_pbt_hparams(config, st.rng_state);
  }
  return st;
}

std::pair<PbtStepResult, PbtState> pbt_exploit_and_explore(
    const PbtState& state,
    const std::vector<float>& fitness,
    const std::vector<float>& val_accuracy,
    const PbtConfig& config) {
  const int P = static_cast<int>(state.members.size());
  if (static_cast<int>(fitness.size()) != P) {
    throw std::invalid_argument("pbt_exploit_and_explore: fitness size mismatch");
  }
  PbtState next = state;
  PbtStepResult res;
  res.donor_indices.resize(P);
  res.exploited.assign(P, false);
  std::iota(res.donor_indices.begin(), res.donor_indices.end(), 0);

  for (int i = 0; i < P; ++i) {
    float f = std::isfinite(fitness[i]) ? fitness[i] : -1e9f;
    next.members[i].fitness = f;
    next.members[i].val_accuracy = (i < static_cast<int>(val_accuracy.size())) ? val_accuracy[i] : 0.0f;
    next.members[i].step += 1;
    next.members[i].exploited = false;
    next.members[i].donor_id = i;
    if (f > next.best_fitness) {
      next.best_fitness = f;
      next.best_idx = i;
    }
  }

  std::vector<int> order(P);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return next.members[a].fitness > next.members[b].fitness;
  });

  int k_quant = std::max(1, static_cast<int>(std::floor(config.exploit_fraction * P)));
  if (2 * k_quant > P) k_quant = std::max(1, P / 2);

  // Bottom k_quant exploit top k_quant (truncation selection, Jaderberg et al. 2017)
  for (int r = 0; r < k_quant; ++r) {
    int victim = order[P - 1 - r];
    int donor = order[rand_int(next.rng_state, 0, k_quant)];
    res.donor_indices[victim] = donor;
    res.exploited[victim] = true;
    next.members[victim].donor_id = donor;
    next.members[victim].exploited = true;
    next.members[victim].hparams = next.members[donor].hparams;
    pbt_explore_hparams(next.members[victim].hparams, config, next.rng_state);
  }

  next.round += 1;
  return {std::move(res), std::move(next)};
}

// ============================================================================
// 4. Meta-Learned Hebbian Plasticity (Najarro & Risi, 2020 NeurIPS)
//    Fused Metal GPU CartPole Rollout from Pure Random Birth Weights!
// ============================================================================

int hebbian_mlp_num_params(int in_dim, int hidden_dim, int out_dim) {
  return 5 * (in_dim * hidden_dim + hidden_dim * out_dim);
}

namespace {

inline uint32_t hebb_pcg_next(uint32_t& s) {
  s = s * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

inline float hebb_rand_u(uint32_t& s) {
  return static_cast<float>(hebb_pcg_next(s) & 0x00FFFFFFu) / 16777216.0f;
}

static constexpr const char* kHebbianCartPoleMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint E = uint(meta[1]);
  uint H = uint(meta[2]);
  uint max_steps = uint(meta[3]);
  uint flip_step = uint(meta[4]);
  uint D = uint(meta[5]);
  float init_scale = fmeta[0];
  float w_clamp = fmeta[1];

  if (tid >= P * E) return;
  uint p_idx = tid / E;
  uint e_idx = tid % E;

  // Deterministic per-(candidate, episode) PRNG seeded from rng_key
  uint s = rng_key[0] ^ (rng_key[1] * 2654435761u) ^ (e_idx * 2246822519u) ^ (p_idx * 3266489917u) ^ 0x9e3779b9u;
  float _ru = 0.0f;
  #define H_NEXT_U(dst) do { \
    s = s * 747796405u + 2891336453u; \
    uint _w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; \
    dst = float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f; \
  } while (0)

  // Random initial CartPole state in [-0.05, +0.05]
  H_NEXT_U(_ru); float x = (_ru - 0.5f) * 0.1f;
  H_NEXT_U(_ru); float x_dot = (_ru - 0.5f) * 0.1f;
  H_NEXT_U(_ru); float theta = (_ru - 0.5f) * 0.1f;
  H_NEXT_U(_ru); float theta_dot = (_ru - 0.5f) * 0.1f;

  // Thread-private plastic synaptic weights initialized COMPLETELY RANDOMLY at birth!
  // Max supported H = 32 -> W1: 4*32=128, W2: 32*2=64
  float W1[128];
  float W2[64];
  float h_act[32];

  uint n_w1 = 4u * H;
  uint n_w2 = H * 2u;
  for (uint i = 0; i < n_w1; ++i) {
    H_NEXT_U(_ru);
    W1[i] = (_ru * 2.0f - 1.0f) * init_scale;
  }
  for (uint i = 0; i < n_w2; ++i) {
    H_NEXT_U(_ru);
    W2[i] = (_ru * 2.0f - 1.0f) * init_scale;
  }

  // Offset into candidate's ABCD-eta plasticity coefficients: 5 floats per synapse
  uint base = p_idx * D;
  const float gravity = 9.8f;
  const float masscart = 1.0f;
  const float masspole = 0.1f;
  const float total_mass = masspole + masscart;
  const float length = 0.5f;
  const float polemass_length = masspole * length;
  const float force_mag = 10.0f;
  const float tau = 0.02f;
  const float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f;
  const float x_thresh = 2.4f;

  float total_ret = 0.0f;
  float post_ret = 0.0f;

  for (uint step = 0; step < max_steps; ++step) {
    float inp[4] = { x * 0.5f, x_dot * 0.5f, theta * 4.0f, theta_dot * 0.5f };

    // Layer 1 forward: h = tanh(inp @ W1)
    for (uint j = 0; j < H; ++j) {
      float acc = 0.0f;
      for (uint i = 0; i < 4u; ++i) {
        acc += inp[i] * W1[i * H + j];
      }
      h_act[j] = tanh(acc);
    }

    // Layer 2 forward: o = tanh(h @ W2)
    float out0 = 0.0f, out1 = 0.0f;
    for (uint j = 0; j < H; ++j) {
      out0 += h_act[j] * W2[j * 2u + 0u];
      out1 += h_act[j] * W2[j * 2u + 1u];
    }
    float o_act[2] = { tanh(out0), tanh(out1) };

    // Generalized ABCD Hebbian plasticity update (Najarro & Risi, 2020) on EVERY synapse!
    for (uint i = 0; i < 4u; ++i) {
      float pre = inp[i];
      for (uint j = 0; j < H; ++j) {
        uint idx = i * H + j;
        uint off = base + idx * 5u;
        float post = h_act[j];
        float A = hebb[off + 0u];
        float B = hebb[off + 1u];
        float C = hebb[off + 2u];
        float Dc = hebb[off + 3u];
        float eta = hebb[off + 4u] * 0.1f;
        float dw = eta * (A * pre * post + B * pre + C * post + Dc);
        W1[idx] = clamp(W1[idx] + dw, -w_clamp, w_clamp);
      }
    }
    for (uint j = 0; j < H; ++j) {
      float pre = h_act[j];
      for (uint k = 0; k < 2u; ++k) {
        uint idx = j * 2u + k;
        uint off = base + (n_w1 + idx) * 5u;
        float post = o_act[k];
        float A = hebb[off + 0u];
        float B = hebb[off + 1u];
        float C = hebb[off + 2u];
        float Dc = hebb[off + 3u];
        float eta = hebb[off + 4u] * 0.1f;
        float dw = eta * (A * pre * post + B * pre + C * post + Dc);
        W2[idx] = clamp(W2[idx] + dw, -w_clamp, w_clamp);
      }
    }

    // CartPole physics step (with optional mid-episode motor sign flip!)
    float action_sign = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
    if (flip_step > 0u && step >= flip_step) {
      action_sign = -action_sign;
    }
    float force = action_sign * force_mag;
    float costheta = cos(theta);
    float sintheta = sin(theta);
    float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    float thetaacc = (gravity * sintheta - costheta * temp) /
        (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
    float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

    x += tau * x_dot;
    x_dot += tau * xacc;
    theta += tau * theta_dot;
    theta_dot += tau * thetaacc;

    total_ret += 1.0f;
    if (flip_step > 0u && step >= flip_step) post_ret += 1.0f;

    if (fabs(x) > x_thresh || fabs(theta) > theta_thresh) {
      break;
    }
  }
  #undef H_NEXT_U

  ep_returns[tid] = total_ret;
  ep_post[tid] = post_ret;
)";

mx::fast::CustomKernelFunction& get_hebbian_cartpole_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_hebbian_cartpole",
      {"hebb", "rng_key", "meta", "fmeta"},
      {"ep_returns", "ep_post"},
      kHebbianCartPoleMetalSource);
  return kernel;
}

} // namespace

std::pair<mx::array, mx::array> hebbian_cartpole_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps,
    int flip_step,
    float init_weight_scale,
    float weight_clamp) {
  if (hidden_dim < 1 || hidden_dim > 32) {
    throw std::invalid_argument("hebbian_cartpole_rollout: hidden_dim must be in [1, 32]");
  }
  mx::array hp = mx::astype(hebb_params, mx::float32);
  bool was_1d = (hp.ndim() == 1);
  if (was_1d) hp = mx::expand_dims(hp, 0);
  const int P = hp.shape(0);
  const int D = hp.shape(1);
  const int expected_D = hebbian_mlp_num_params(4, hidden_dim, 2);
  if (D != expected_D) {
    throw std::invalid_argument(
        "hebbian_cartpole_rollout: expected D=" + std::to_string(expected_D) +
        ", got " + std::to_string(D));
  }

  mx::array key = mx::reshape(mx::astype(rng_key, mx::uint32), {2});
  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {P, num_episodes, hidden_dim, max_steps, flip_step, D};
    std::vector<float> fmeta_v = {init_weight_scale, weight_clamp};
    mx::array meta(meta_v.data(), {6}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {2}, mx::float32);
    const int total_threads = P * num_episodes;
    auto& kernel = get_hebbian_cartpole_kernel();
    auto outs = kernel(
        {hp, key, meta, fmeta},
        {{total_threads}, {total_threads}},
        {mx::float32, mx::float32},
        {total_threads, 1, 1},
        {std::min(256, total_threads), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array ep_ret = mx::reshape(outs[0], {P, num_episodes});
    mx::array ep_post = mx::reshape(outs[1], {P, num_episodes});
    mx::array mean_ret = mx::mean(ep_ret, 1);
    mx::array mean_post = mx::mean(ep_post, 1);
    if (was_1d) return {mx::squeeze(mean_ret, 0), mx::squeeze(mean_post, 0)};
    return {mean_ret, mean_post};
  }

  // Exact CPU fallback matching Metal kernel step-for-step
  mx::eval(hp, key);
  const float* hptr = hp.data<float>();
  const uint32_t* kptr = key.data<uint32_t>();
  std::vector<float> mean_rets(P, 0.0f);
  std::vector<float> mean_posts(P, 0.0f);

  const int H = hidden_dim;
  const int n_w1 = 4 * H;
  const int n_w2 = H * 2;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);

  constexpr float gravity = 9.8f, masscart = 1.0f, masspole = 0.1f;
  constexpr float total_mass = masspole + masscart, length = 0.5f;
  constexpr float polemass_length = masspole * length, force_mag = 10.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;

  for (int p = 0; p < P; ++p) {
    const float* base = hptr + static_cast<size_t>(p) * D;
    float sum_r = 0.0f, sum_post = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      uint32_t s = kptr[0] ^ (kptr[1] * 2654435761u) ^ (static_cast<uint32_t>(e) * 2246822519u) ^
                   (static_cast<uint32_t>(p) * 3266489917u) ^ 0x9e3779b9u;
      float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;

      for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
      for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;

      float ep_r = 0.0f, ep_p = 0.0f;
      for (int step = 0; step < max_steps; ++step) {
        float inp[4] = {x * 0.5f, x_dot * 0.5f, theta * 4.0f, theta_dot * 0.5f};
        for (int j = 0; j < H; ++j) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) acc += inp[i] * W1[i * H + j];
          h_act[j] = std::tanh(acc);
        }
        float out0 = 0.0f, out1 = 0.0f;
        for (int j = 0; j < H; ++j) {
          out0 += h_act[j] * W2[j * 2 + 0];
          out1 += h_act[j] * W2[j * 2 + 1];
        }
        float o_act[2] = {std::tanh(out0), std::tanh(out1)};

        for (int i = 0; i < 4; ++i) {
          float pre = inp[i];
          for (int j = 0; j < H; ++j) {
            int idx = i * H + j;
            const float* c = base + idx * 5;
            float dw = (c[4] * 0.1f) * (c[0] * pre * h_act[j] + c[1] * pre + c[2] * h_act[j] + c[3]);
            W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
          }
        }
        for (int j = 0; j < H; ++j) {
          float pre = h_act[j];
          for (int k = 0; k < 2; ++k) {
            int idx = j * 2 + k;
            const float* c = base + (n_w1 + idx) * 5;
            float dw = (c[4] * 0.1f) * (c[0] * pre * o_act[k] + c[1] * pre + c[2] * o_act[k] + c[3]);
            W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
          }
        }

        float action_sign = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
        if (flip_step > 0 && step >= flip_step) action_sign = -action_sign;
        float force = action_sign * force_mag;
        float costheta = std::cos(theta);
        float sintheta = std::sin(theta);
        float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
        float thetaacc = (gravity * sintheta - costheta * temp) /
                         (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
        float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        x += tau * x_dot;
        x_dot += tau * xacc;
        theta += tau * theta_dot;
        theta_dot += tau * thetaacc;

        ep_r += 1.0f;
        if (flip_step > 0 && step >= flip_step) ep_p += 1.0f;
        if (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh) break;
      }
      sum_r += ep_r;
      sum_post += ep_p;
    }
    mean_rets[p] = sum_r / static_cast<float>(num_episodes);
    mean_posts[p] = sum_post / static_cast<float>(num_episodes);
  }

  mx::array mr(mean_rets.data(), {P}, mx::float32);
  mx::array mp(mean_posts.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(mr, 0), mx::squeeze(mp, 0)};
  return {mr, mp};
}

HebbianEpisodeTrace hebbian_cartpole_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    uint64_t seed,
    int max_steps,
    int flip_step,
    float init_weight_scale,
    float weight_clamp) {
  mx::array hp = mx::reshape(mx::astype(hebb_params_1d, mx::float32), {-1});
  mx::eval(hp);
  const int expected_D = hebbian_mlp_num_params(4, hidden_dim, 2);
  if (hp.shape(0) != expected_D) {
    throw std::invalid_argument("hebbian_cartpole_record: parameter dimension mismatch");
  }
  const float* base = hp.data<float>();
  const int H = hidden_dim;
  const int n_w1 = 4 * H;
  const int n_w2 = H * 2;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);

  uint32_t s = static_cast<uint32_t>(seed ^ 0x9e3779b97f4a7c15ULL);
  if (s == 0) s = 1;
  float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;

  for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
  for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;

  std::vector<float> states_buf;
  std::vector<float> norms_buf;
  std::vector<float> w1_snaps;
  int snap_stride = std::max(1, max_steps / 25);

  constexpr float gravity = 9.8f, masscart = 1.0f, masspole = 0.1f;
  constexpr float total_mass = masspole + masscart, length = 0.5f;
  constexpr float polemass_length = masspole * length, force_mag = 10.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;

  int steps = 0;
  for (int step = 0; step < max_steps; ++step) {
    states_buf.push_back(x);
    states_buf.push_back(x_dot);
    states_buf.push_back(theta);
    states_buf.push_back(theta_dot);

    float n1 = 0.0f, n2 = 0.0f;
    for (float w : W1) n1 += w * w;
    for (float w : W2) n2 += w * w;
    norms_buf.push_back(std::sqrt(n1));
    norms_buf.push_back(std::sqrt(n2));

    if (step % snap_stride == 0) {
      w1_snaps.insert(w1_snaps.end(), W1.begin(), W1.end());
    }

    float inp[4] = {x * 0.5f, x_dot * 0.5f, theta * 4.0f, theta_dot * 0.5f};
    for (int j = 0; j < H; ++j) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) acc += inp[i] * W1[i * H + j];
      h_act[j] = std::tanh(acc);
    }
    float out0 = 0.0f, out1 = 0.0f;
    for (int j = 0; j < H; ++j) {
      out0 += h_act[j] * W2[j * 2 + 0];
      out1 += h_act[j] * W2[j * 2 + 1];
    }
    float o_act[2] = {std::tanh(out0), std::tanh(out1)};

    for (int i = 0; i < 4; ++i) {
      float pre = inp[i];
      for (int j = 0; j < H; ++j) {
        int idx = i * H + j;
        const float* c = base + idx * 5;
        float dw = (c[4] * 0.1f) * (c[0] * pre * h_act[j] + c[1] * pre + c[2] * h_act[j] + c[3]);
        W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
      }
    }
    for (int j = 0; j < H; ++j) {
      float pre = h_act[j];
      for (int k = 0; k < 2; ++k) {
        int idx = j * 2 + k;
        const float* c = base + (n_w1 + idx) * 5;
        float dw = (c[4] * 0.1f) * (c[0] * pre * o_act[k] + c[1] * pre + c[2] * o_act[k] + c[3]);
        W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
      }
    }

    float action_sign = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
    if (flip_step > 0 && step >= flip_step) action_sign = -action_sign;
    float force = action_sign * force_mag;
    float costheta = std::cos(theta);
    float sintheta = std::sin(theta);
    float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    float thetaacc = (gravity * sintheta - costheta * temp) /
                     (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
    float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    x += tau * x_dot;
    x_dot += tau * xacc;
    theta += tau * theta_dot;
    theta_dot += tau * thetaacc;
    ++steps;
    if (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh) break;
  }

  int n_snaps = static_cast<int>(w1_snaps.size()) / n_w1;
  HebbianEpisodeTrace tr{
      mx::array(states_buf.data(), {steps, 4}, mx::float32),
      mx::array(norms_buf.data(), {steps, 2}, mx::float32),
      mx::array(w1_snaps.data(), {std::max(1, n_snaps), 4, H}, mx::float32),
      static_cast<float>(steps),
      steps,
  };
  return tr;
}

// ============================================================================
// 5. OOD CartPole Physics & Apples-to-Apples Static vs. Hebbian Metal Kernels
// ============================================================================

int static_cartpole_mlp_num_params(int hidden_dim) {
  return 4 * hidden_dim + hidden_dim * 2;
}

namespace {

static constexpr const char* kCartPoleOodUnifiedMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint E = uint(meta[1]);
  uint H = uint(meta[2]);
  uint max_steps = uint(meta[3]);
  uint perturb_step = uint(meta[4]);
  uint flip_step = uint(meta[5]);
  uint D = uint(meta[6]);
  uint is_plastic = uint(meta[7]);
  uint start_flipped = uint(meta[8]);
  uint random_polarity = uint(meta[9]);

  float ood_gravity = fmeta[0];
  float ood_length = fmeta[1];
  float ood_masspole = fmeta[2];
  float ood_f_left = fmeta[3];
  float ood_f_right = fmeta[4];
  float ood_wind = fmeta[5];
  float ood_noise = fmeta[6];
  float ood_theta_bias = fmeta[7];
  float init_scale = fmeta[8];
  float w_clamp = fmeta[9];

  if (tid >= P * E) return;
  uint p_idx = tid / E;
  uint e_idx = tid % E;

  // Deterministic PRNG: identical initial state across static & plastic for identical seed!
  uint s = rng_key[0] ^ (rng_key[1] * 2654435761u) ^ (e_idx * 2246822519u) ^ (p_idx * 3266489917u) ^ 0x9e3779b9u;
  float _ru = 0.0f;
  #define OOD_NEXT_U(dst) do { \
    s = s * 747796405u + 2891336453u; \
    uint _w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; \
    dst = float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f; \
  } while (0)

  OOD_NEXT_U(_ru); float x = (_ru - 0.5f) * 0.1f;
  OOD_NEXT_U(_ru); float x_dot = (_ru - 0.5f) * 0.1f;
  OOD_NEXT_U(_ru); float theta = (_ru - 0.5f) * 0.1f;
  OOD_NEXT_U(_ru); float theta_dot = (_ru - 0.5f) * 0.1f;

  float polarity = (start_flipped != 0u) ? -1.0f : 1.0f;
  if (random_polarity != 0u) {
    // Alternate polarity deterministically across episodes (half +1, half -1)
    polarity = ((e_idx & 1u) == 0u) ? 1.0f : -1.0f;
  }

  float W1[128];
  float W2[64];
  float h_act[32];

  uint n_w1 = 4u * H;
  uint n_w2 = H * 2u;
  uint base = p_idx * D;

  if (is_plastic != 0u) {
    for (uint i = 0; i < n_w1; ++i) {
      OOD_NEXT_U(_ru);
      W1[i] = (_ru * 2.0f - 1.0f) * init_scale;
    }
    for (uint i = 0; i < n_w2; ++i) {
      OOD_NEXT_U(_ru);
      W2[i] = (_ru * 2.0f - 1.0f) * init_scale;
    }
  } else {
    for (uint i = 0; i < n_w1; ++i) W1[i] = params[base + i];
    for (uint i = 0; i < n_w2; ++i) W2[i] = params[base + n_w1 + i];
  }

  const float masscart = 1.0f;
  const float tau = 0.02f;
  const float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f;
  const float x_thresh = 2.4f;

  float total_ret = 0.0f;
  float post_ret = 0.0f;
  uint shock_step = (perturb_step > 0u) ? perturb_step : flip_step;

  for (uint step = 0; step < max_steps; ++step) {
    bool ood_active = (perturb_step == 0u) || (step >= perturb_step);
    float gravity = ood_active ? ood_gravity : 9.8f;
    float length = ood_active ? ood_length : 0.5f;
    float masspole = ood_active ? ood_masspole : 0.1f;
    float f_left = ood_active ? ood_f_left : 10.0f;
    float f_right = ood_active ? ood_f_right : 10.0f;
    float wind = ood_active ? ood_wind : 0.0f;
    float noise = ood_active ? ood_noise : 0.0f;
    float th_bias = ood_active ? ood_theta_bias : 0.0f;

    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
    if (noise > 0.0f) {
      float u1, u2, u3, u4;
      OOD_NEXT_U(u1); OOD_NEXT_U(u2); OOD_NEXT_U(u3); OOD_NEXT_U(u4);
      n0 = (u1 + u2 - 1.0f) * 1.73205f * noise;
      n1 = (u3 + u4 - 1.0f) * 1.73205f * noise;
      OOD_NEXT_U(u1); OOD_NEXT_U(u2); OOD_NEXT_U(u3); OOD_NEXT_U(u4);
      n2 = (u1 + u2 - 1.0f) * 1.73205f * noise;
      n3 = (u3 + u4 - 1.0f) * 1.73205f * noise;
    }

    float inp[4] = {
      x * 0.5f + n0,
      x_dot * 0.5f + n1,
      (theta + th_bias) * 4.0f + n2,
      theta_dot * 0.5f + n3
    };

    for (uint j = 0; j < H; ++j) {
      float acc = 0.0f;
      for (uint i = 0; i < 4u; ++i) acc += inp[i] * W1[i * H + j];
      h_act[j] = tanh(acc);
    }

    float out0 = 0.0f, out1 = 0.0f;
    for (uint j = 0; j < H; ++j) {
      out0 += h_act[j] * W2[j * 2u + 0u];
      out1 += h_act[j] * W2[j * 2u + 1u];
    }
    float o_act[2] = { tanh(out0), tanh(out1) };

    if (is_plastic != 0u) {
      for (uint i = 0; i < 4u; ++i) {
        float pre = inp[i];
        for (uint j = 0; j < H; ++j) {
          uint idx = i * H + j;
          uint off = base + idx * 5u;
          float post = h_act[j];
          float dw = (params[off + 4u] * 0.1f) * (
              params[off + 0u] * pre * post +
              params[off + 1u] * pre +
              params[off + 2u] * post +
              params[off + 3u]);
          W1[idx] = clamp(W1[idx] + dw, -w_clamp, w_clamp);
        }
      }
      for (uint j = 0; j < H; ++j) {
        float pre = h_act[j];
        for (uint k = 0; k < 2u; ++k) {
          uint idx = j * 2u + k;
          uint off = base + (n_w1 + idx) * 5u;
          float post = o_act[k];
          float dw = (params[off + 4u] * 0.1f) * (
              params[off + 0u] * pre * post +
              params[off + 1u] * pre +
              params[off + 2u] * post +
              params[off + 3u]);
          W2[idx] = clamp(W2[idx] + dw, -w_clamp, w_clamp);
        }
      }
    }

    float eff_pol = polarity;
    if (flip_step > 0u && step >= flip_step) eff_pol = -eff_pol;
    float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
    float dir = cmd * eff_pol;
    float force = ((dir > 0.0f) ? f_right : -f_left) + wind;

    float total_mass = masspole + masscart;
    float polemass_length = masspole * length;
    float costheta = cos(theta);
    float sintheta = sin(theta);
    float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    float thetaacc = (gravity * sintheta - costheta * temp) /
        (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
    float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

    x += tau * x_dot;
    x_dot += tau * xacc;
    theta += tau * theta_dot;
    theta_dot += tau * thetaacc;

    total_ret += 1.0f;
    if (shock_step > 0u && step >= shock_step) post_ret += 1.0f;

    if (fabs(x) > x_thresh || fabs(theta) > theta_thresh) break;
  }
  #undef OOD_NEXT_U

  ep_returns[tid] = total_ret;
  ep_post[tid] = post_ret;
)";

mx::fast::CustomKernelFunction& get_cartpole_ood_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_cartpole_ood_unified",
      {"params", "rng_key", "meta", "fmeta"},
      {"ep_returns", "ep_post"},
      kCartPoleOodUnifiedMetalSource);
  return kernel;
}

std::pair<mx::array, mx::array> cartpole_ood_rollout_impl(
    const mx::array& params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps,
    bool is_plastic,
    float init_weight_scale,
    float weight_clamp) {
  if (hidden_dim < 1 || hidden_dim > 32) {
    throw std::invalid_argument("cartpole_ood_rollout: hidden_dim must be in [1, 32]");
  }
  mx::array prm = mx::astype(params, mx::float32);
  bool was_1d = (prm.ndim() == 1);
  if (was_1d) prm = mx::expand_dims(prm, 0);
  const int P = prm.shape(0);
  const int D = prm.shape(1);
  const int expected_D = is_plastic ? hebbian_mlp_num_params(4, hidden_dim, 2)
                                    : static_cartpole_mlp_num_params(hidden_dim);
  if (D != expected_D) {
    throw std::invalid_argument(
        "cartpole_ood_rollout: expected D=" + std::to_string(expected_D) +
        ", got " + std::to_string(D));
  }

  mx::array key = mx::reshape(mx::astype(rng_key, mx::uint32), {2});
  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {
        P, num_episodes, hidden_dim, max_steps, ood.perturb_step, ood.flip_step,
        D, is_plastic ? 1 : 0, ood.start_flipped ? 1 : 0, ood.random_polarity ? 1 : 0};
    std::vector<float> fmeta_v = {
        ood.gravity, ood.pole_length, ood.mass_pole, ood.force_left, ood.force_right,
        ood.wind_force, ood.obs_noise_std, ood.obs_theta_bias, init_weight_scale, weight_clamp};
    mx::array meta(meta_v.data(), {10}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {10}, mx::float32);
    const int total_threads = P * num_episodes;
    auto& kernel = get_cartpole_ood_kernel();
    auto outs = kernel(
        {prm, key, meta, fmeta},
        {{total_threads}, {total_threads}},
        {mx::float32, mx::float32},
        {total_threads, 1, 1},
        {std::min(256, total_threads), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array ep_ret = mx::reshape(outs[0], {P, num_episodes});
    mx::array ep_post = mx::reshape(outs[1], {P, num_episodes});
    mx::array mean_ret = mx::mean(ep_ret, 1);
    mx::array mean_post = mx::mean(ep_post, 1);
    if (was_1d) return {mx::squeeze(mean_ret, 0), mx::squeeze(mean_post, 0)};
    return {mean_ret, mean_post};
  }

  // Exact CPU fallback matching Metal kernel step-for-step
  mx::eval(prm, key);
  const float* pptr = prm.data<float>();
  const uint32_t* kptr = key.data<uint32_t>();
  std::vector<float> mean_rets(P, 0.0f), mean_posts(P, 0.0f);

  const int H = hidden_dim;
  const int n_w1 = 4 * H, n_w2 = H * 2;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);
  constexpr float masscart = 1.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;
  const int shock_step = (ood.perturb_step > 0) ? ood.perturb_step : ood.flip_step;

  for (int p = 0; p < P; ++p) {
    const float* base = pptr + static_cast<size_t>(p) * D;
    float sum_r = 0.0f, sum_post = 0.0f;
    for (int e = 0; e < num_episodes; ++e) {
      uint32_t s = kptr[0] ^ (kptr[1] * 2654435761u) ^ (static_cast<uint32_t>(e) * 2246822519u) ^
                   (static_cast<uint32_t>(p) * 3266489917u) ^ 0x9e3779b9u;
      float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
      float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;

      float polarity = ood.start_flipped ? -1.0f : 1.0f;
      if (ood.random_polarity) polarity = ((e & 1) == 0) ? 1.0f : -1.0f;

      if (is_plastic) {
        for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
        for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
      } else {
        for (int i = 0; i < n_w1; ++i) W1[i] = base[i];
        for (int i = 0; i < n_w2; ++i) W2[i] = base[n_w1 + i];
      }

      float ep_r = 0.0f, ep_p = 0.0f;
      for (int step = 0; step < max_steps; ++step) {
        bool ood_active = (ood.perturb_step == 0) || (step >= ood.perturb_step);
        float gravity = ood_active ? ood.gravity : 9.8f;
        float length = ood_active ? ood.pole_length : 0.5f;
        float masspole = ood_active ? ood.mass_pole : 0.1f;
        float f_left = ood_active ? ood.force_left : 10.0f;
        float f_right = ood_active ? ood.force_right : 10.0f;
        float wind = ood_active ? ood.wind_force : 0.0f;
        float noise = ood_active ? ood.obs_noise_std : 0.0f;
        float th_bias = ood_active ? ood.obs_theta_bias : 0.0f;

        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        if (noise > 0.0f) {
          float u1 = hebb_rand_u(s), u2 = hebb_rand_u(s), u3 = hebb_rand_u(s), u4 = hebb_rand_u(s);
          n0 = (u1 + u2 - 1.0f) * 1.73205f * noise;
          n1 = (u3 + u4 - 1.0f) * 1.73205f * noise;
          u1 = hebb_rand_u(s); u2 = hebb_rand_u(s); u3 = hebb_rand_u(s); u4 = hebb_rand_u(s);
          n2 = (u1 + u2 - 1.0f) * 1.73205f * noise;
          n3 = (u3 + u4 - 1.0f) * 1.73205f * noise;
        }
        float inp[4] = {x * 0.5f + n0, x_dot * 0.5f + n1, (theta + th_bias) * 4.0f + n2, theta_dot * 0.5f + n3};

        for (int j = 0; j < H; ++j) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) acc += inp[i] * W1[i * H + j];
          h_act[j] = std::tanh(acc);
        }
        float out0 = 0.0f, out1 = 0.0f;
        for (int j = 0; j < H; ++j) {
          out0 += h_act[j] * W2[j * 2 + 0];
          out1 += h_act[j] * W2[j * 2 + 1];
        }
        float o_act[2] = {std::tanh(out0), std::tanh(out1)};

        if (is_plastic) {
          for (int i = 0; i < 4; ++i) {
            float pre = inp[i];
            for (int j = 0; j < H; ++j) {
              int idx = i * H + j;
              const float* c = base + idx * 5;
              float dw = (c[4] * 0.1f) * (c[0] * pre * h_act[j] + c[1] * pre + c[2] * h_act[j] + c[3]);
              W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
            }
          }
          for (int j = 0; j < H; ++j) {
            float pre = h_act[j];
            for (int k = 0; k < 2; ++k) {
              int idx = j * 2 + k;
              const float* c = base + (n_w1 + idx) * 5;
              float dw = (c[4] * 0.1f) * (c[0] * pre * o_act[k] + c[1] * pre + c[2] * o_act[k] + c[3]);
              W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
            }
          }
        }

        float eff_pol = polarity;
        if (ood.flip_step > 0 && step >= ood.flip_step) eff_pol = -eff_pol;
        float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
        float dir = cmd * eff_pol;
        float force = ((dir > 0.0f) ? f_right : -f_left) + wind;

        float total_mass = masspole + masscart;
        float polemass_length = masspole * length;
        float costheta = std::cos(theta), sintheta = std::sin(theta);
        float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
        float thetaacc = (gravity * sintheta - costheta * temp) /
                         (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
        float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        x += tau * x_dot; x_dot += tau * xacc;
        theta += tau * theta_dot; theta_dot += tau * thetaacc;

        ep_r += 1.0f;
        if (shock_step > 0 && step >= shock_step) ep_p += 1.0f;
        if (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh) break;
      }
      sum_r += ep_r;
      sum_post += ep_p;
    }
    mean_rets[p] = sum_r / static_cast<float>(num_episodes);
    mean_posts[p] = sum_post / static_cast<float>(num_episodes);
  }
  mx::array mr(mean_rets.data(), {P}, mx::float32);
  mx::array mp(mean_posts.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(mr, 0), mx::squeeze(mp, 0)};
  return {mr, mp};
}

HebbianEpisodeTrace cartpole_ood_record_impl(
    const mx::array& params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int max_steps,
    bool is_plastic,
    float init_weight_scale,
    float weight_clamp) {
  mx::array prm = mx::reshape(mx::astype(params_1d, mx::float32), {-1});
  mx::eval(prm);
  const int expected_D = is_plastic ? hebbian_mlp_num_params(4, hidden_dim, 2)
                                    : static_cartpole_mlp_num_params(hidden_dim);
  if (prm.shape(0) != expected_D) {
    throw std::invalid_argument("cartpole_ood_record: parameter dimension mismatch");
  }
  const float* base = prm.data<float>();
  const int H = hidden_dim;
  const int n_w1 = 4 * H, n_w2 = H * 2;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);

  uint32_t s = static_cast<uint32_t>(seed ^ 0x9e3779b97f4a7c15ULL);
  if (s == 0) s = 1;
  float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
  float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;

  float polarity = ood.start_flipped ? -1.0f : 1.0f;

  if (is_plastic) {
    for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
    for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
  } else {
    for (int i = 0; i < n_w1; ++i) W1[i] = base[i];
    for (int i = 0; i < n_w2; ++i) W2[i] = base[n_w1 + i];
  }

  std::vector<float> states_buf, norms_buf, w1_snaps;
  int snap_stride = std::max(1, max_steps / 50);
  constexpr float masscart = 1.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;

  int steps = 0;
  for (int step = 0; step < max_steps; ++step) {
    states_buf.push_back(x); states_buf.push_back(x_dot);
    states_buf.push_back(theta); states_buf.push_back(theta_dot);
    float n1 = 0.0f, n2 = 0.0f;
    for (float w : W1) n1 += w * w;
    for (float w : W2) n2 += w * w;
    norms_buf.push_back(std::sqrt(n1));
    norms_buf.push_back(std::sqrt(n2));
    if (step % snap_stride == 0) w1_snaps.insert(w1_snaps.end(), W1.begin(), W1.end());

    bool ood_active = (ood.perturb_step == 0) || (step >= ood.perturb_step);
    float gravity = ood_active ? ood.gravity : 9.8f;
    float length = ood_active ? ood.pole_length : 0.5f;
    float masspole = ood_active ? ood.mass_pole : 0.1f;
    float f_left = ood_active ? ood.force_left : 10.0f;
    float f_right = ood_active ? ood.force_right : 10.0f;
    float wind = ood_active ? ood.wind_force : 0.0f;
    float noise = ood_active ? ood.obs_noise_std : 0.0f;
    float th_bias = ood_active ? ood.obs_theta_bias : 0.0f;

    float n0 = 0.0f, n1n = 0.0f, n2n = 0.0f, n3 = 0.0f;
    if (noise > 0.0f) {
      float u1 = hebb_rand_u(s), u2 = hebb_rand_u(s), u3 = hebb_rand_u(s), u4 = hebb_rand_u(s);
      n0 = (u1 + u2 - 1.0f) * 1.73205f * noise;
      n1n = (u3 + u4 - 1.0f) * 1.73205f * noise;
      u1 = hebb_rand_u(s); u2 = hebb_rand_u(s); u3 = hebb_rand_u(s); u4 = hebb_rand_u(s);
      n2n = (u1 + u2 - 1.0f) * 1.73205f * noise;
      n3 = (u3 + u4 - 1.0f) * 1.73205f * noise;
    }
    float inp[4] = {x * 0.5f + n0, x_dot * 0.5f + n1n, (theta + th_bias) * 4.0f + n2n, theta_dot * 0.5f + n3};

    for (int j = 0; j < H; ++j) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) acc += inp[i] * W1[i * H + j];
      h_act[j] = std::tanh(acc);
    }
    float out0 = 0.0f, out1 = 0.0f;
    for (int j = 0; j < H; ++j) {
      out0 += h_act[j] * W2[j * 2 + 0];
      out1 += h_act[j] * W2[j * 2 + 1];
    }
    float o_act[2] = {std::tanh(out0), std::tanh(out1)};

    if (is_plastic) {
      for (int i = 0; i < 4; ++i) {
        float pre = inp[i];
        for (int j = 0; j < H; ++j) {
          int idx = i * H + j;
          const float* c = base + idx * 5;
          float dw = (c[4] * 0.1f) * (c[0] * pre * h_act[j] + c[1] * pre + c[2] * h_act[j] + c[3]);
          W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
        }
      }
      for (int j = 0; j < H; ++j) {
        float pre = h_act[j];
        for (int k = 0; k < 2; ++k) {
          int idx = j * 2 + k;
          const float* c = base + (n_w1 + idx) * 5;
          float dw = (c[4] * 0.1f) * (c[0] * pre * o_act[k] + c[1] * pre + c[2] * o_act[k] + c[3]);
          W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
        }
      }
    }

    float eff_pol = polarity;
    if (ood.flip_step > 0 && step >= ood.flip_step) eff_pol = -eff_pol;
    float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
    float dir = cmd * eff_pol;
    float force = ((dir > 0.0f) ? f_right : -f_left) + wind;

    float total_mass = masspole + masscart;
    float polemass_length = masspole * length;
    float costheta = std::cos(theta), sintheta = std::sin(theta);
    float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
    float thetaacc = (gravity * sintheta - costheta * temp) /
                     (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
    float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    x += tau * x_dot; x_dot += tau * xacc;
    theta += tau * theta_dot; theta_dot += tau * thetaacc;
    ++steps;
    if (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh) break;
  }

  int n_snaps = static_cast<int>(w1_snaps.size()) / n_w1;
  return HebbianEpisodeTrace{
      mx::array(states_buf.data(), {steps, 4}, mx::float32),
      mx::array(norms_buf.data(), {steps, 2}, mx::float32),
      mx::array(w1_snaps.data(), {std::max(1, n_snaps), 4, H}, mx::float32),
      static_cast<float>(steps),
      steps,
  };
}

} // namespace

std::pair<mx::array, mx::array> hebbian_cartpole_ood_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps,
    float init_weight_scale,
    float weight_clamp) {
  return cartpole_ood_rollout_impl(
      hebb_params, hidden_dim, ood, rng_key, num_episodes, max_steps, true, init_weight_scale, weight_clamp);
}

HebbianEpisodeTrace hebbian_cartpole_ood_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int max_steps,
    float init_weight_scale,
    float weight_clamp) {
  return cartpole_ood_record_impl(
      hebb_params_1d, hidden_dim, ood, seed, max_steps, true, init_weight_scale, weight_clamp);
}

std::pair<mx::array, mx::array> static_cartpole_ood_rollout(
    const mx::array& static_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_episodes,
    int max_steps) {
  return cartpole_ood_rollout_impl(
      static_params, hidden_dim, ood, rng_key, num_episodes, max_steps, false, 0.0f, 4.0f);
}

HebbianEpisodeTrace static_cartpole_ood_record(
    const mx::array& static_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int max_steps) {
  return cartpole_ood_record_impl(
      static_params_1d, hidden_dim, ood, seed, max_steps, false, 0.0f, 4.0f);
}

// ============================================================================
// 6. Neuromodulated Lifetime Hebbian Plasticity (Multi-Trial OOD Adaptation)
// ============================================================================

int lifetime_hebbian_num_params(int hidden_dim) {
  return 5 * (6 * hidden_dim + hidden_dim * 3);
}

int lifetime_static_num_params(int hidden_dim) {
  return 6 * hidden_dim + hidden_dim * 2;
}

namespace {

static constexpr const char* kLifetimeCartPoleMetalSource = R"(
  uint tid = thread_position_in_grid.x;
  uint P = uint(meta[0]);
  uint L = uint(meta[1]);
  uint K = uint(meta[2]);
  uint H = uint(meta[3]);
  uint max_steps = uint(meta[4]);
  uint flip_trial = uint(meta[5]);
  uint D = uint(meta[6]);
  uint is_plastic = uint(meta[7]);
  uint start_flipped = uint(meta[8]);
  uint random_polarity = uint(meta[9]);

  float gravity = fmeta[0];
  float length = fmeta[1];
  float masspole = fmeta[2];
  float f_left = fmeta[3];
  float f_right = fmeta[4];
  float wind = fmeta[5];
  float noise = fmeta[6];
  float th_bias = fmeta[7];
  float init_scale = fmeta[8];
  float w_clamp = fmeta[9];

  if (tid >= P * L) return;
  uint p_idx = tid / L;
  uint l_idx = tid % L;

  uint s = rng_key[0] ^ (rng_key[1] * 2654435761u) ^ (l_idx * 2246822519u) ^ (p_idx * 3266489917u) ^ 0x517cc1b7u;
  float _ru = 0.0f;
  #define LT_NEXT_U(dst) do { \
    s = s * 747796405u + 2891336453u; \
    uint _w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; \
    dst = float(((_w >> 22u) ^ _w) & 0x00FFFFFFu) / 16777216.0f; \
  } while (0)

  // Max H = 20 -> W1: 6*20=120, W2: 20*3=60
  float W1[120];
  float W2[60];
  float h_act[20];
  uint n_w1 = 6u * H;
  uint n_out = (is_plastic != 0u) ? 3u : 2u;
  uint n_w2 = H * n_out;
  uint base = p_idx * D;

  if (is_plastic != 0u) {
    for (uint i = 0; i < n_w1; ++i) { LT_NEXT_U(_ru); W1[i] = (_ru * 2.0f - 1.0f) * init_scale; }
    for (uint i = 0; i < n_w2; ++i) { LT_NEXT_U(_ru); W2[i] = (_ru * 2.0f - 1.0f) * init_scale; }
  } else {
    for (uint i = 0; i < n_w1; ++i) W1[i] = params[base + i];
    for (uint i = 0; i < n_w2; ++i) W2[i] = params[base + n_w1 + i];
  }

  float base_pol = (start_flipped != 0u) ? -1.0f : 1.0f;
  if (random_polarity != 0u) {
    base_pol = ((l_idx & 1u) == 0u) ? 1.0f : -1.0f;
  }

  const float masscart = 1.0f;
  const float total_mass = masspole + masscart;
  const float polemass_length = masspole * length;
  const float tau = 0.02f;
  const float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f;
  const float x_thresh = 2.4f;

  float total_ret = 0.0f;
  float post_ret = 0.0f;
  float post_trials = 0.0f;
  float prev_fail = 0.0f;

  for (uint tr = 0; tr < K; ++tr) {
    LT_NEXT_U(_ru); float x = (_ru - 0.5f) * 0.1f;
    LT_NEXT_U(_ru); float x_dot = (_ru - 0.5f) * 0.1f;
    LT_NEXT_U(_ru); float theta = (_ru - 0.5f) * 0.1f;
    LT_NEXT_U(_ru); float theta_dot = (_ru - 0.5f) * 0.1f;
    float prev_act = 0.0f;

    float eff_pol = base_pol;
    if (flip_trial > 0u && tr >= flip_trial) eff_pol = -eff_pol;

    float tr_ret = 0.0f;
    bool fell = false;

    for (uint step = 0; step < max_steps; ++step) {
      float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
      if (noise > 0.0f) {
        float u1, u2, u3, u4;
        LT_NEXT_U(u1); LT_NEXT_U(u2); LT_NEXT_U(u3); LT_NEXT_U(u4);
        n0 = (u1 + u2 - 1.0f) * 1.73205f * noise;
        n1 = (u3 + u4 - 1.0f) * 1.73205f * noise;
        LT_NEXT_U(u1); LT_NEXT_U(u2); LT_NEXT_U(u3); LT_NEXT_U(u4);
        n2 = (u1 + u2 - 1.0f) * 1.73205f * noise;
        n3 = (u3 + u4 - 1.0f) * 1.73205f * noise;
      }

      float inp[6] = {
        x * 0.5f + n0,
        x_dot * 0.5f + n1,
        (theta + th_bias) * 4.0f + n2,
        theta_dot * 0.5f + n3,
        prev_act,
        (step == 0u) ? prev_fail : 0.0f
      };

      for (uint j = 0; j < H; ++j) {
        float acc = 0.0f;
        for (uint i = 0; i < 6u; ++i) acc += inp[i] * W1[i * H + j];
        h_act[j] = tanh(acc);
      }

      float o_act[3] = {0.0f, 0.0f, 0.0f};
      for (uint k = 0; k < n_out; ++k) {
        float acc = 0.0f;
        for (uint j = 0; j < H; ++j) acc += h_act[j] * W2[j * n_out + k];
        o_act[k] = tanh(acc);
      }

      float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
      float dir = cmd * eff_pol;
      float force = ((dir > 0.0f) ? f_right : -f_left) + wind;

      float costheta = cos(theta);
      float sintheta = sin(theta);
      float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
      float thetaacc = (gravity * sintheta - costheta * temp) /
          (length * (4.0f / 3.0f - masspole * costheta * costheta / total_mass));
      float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

      x += tau * x_dot;
      x_dot += tau * xacc;
      theta += tau * theta_dot;
      theta_dot += tau * thetaacc;
      prev_act = cmd;
      tr_ret += 1.0f;

      bool term = (fabs(x) > x_thresh || fabs(theta) > theta_thresh);

      if (is_plastic != 0u) {
        // Endogenous neuromodulator m_t (boosted by terminal failure pulse so failure drives rewiring!)
        float m_t = o_act[2];
        if (term) m_t = clamp(m_t + 1.5f * ((m_t >= 0.0f) ? 1.0f : -1.0f), -2.5f, 2.5f);
        for (uint i = 0; i < 6u; ++i) {
          float pre = inp[i];
          for (uint j = 0; j < H; ++j) {
            uint idx = i * H + j;
            uint off = base + idx * 5u;
            float post = h_act[j];
            float dw = (params[off + 4u] * 0.15f) * m_t * (
                params[off + 0u] * pre * post +
                params[off + 1u] * pre +
                params[off + 2u] * post +
                params[off + 3u]);
            W1[idx] = clamp(W1[idx] + dw, -w_clamp, w_clamp);
          }
        }
        for (uint j = 0; j < H; ++j) {
          float pre = h_act[j];
          for (uint k = 0; k < 3u; ++k) {
            uint idx = j * 3u + k;
            uint off = base + (n_w1 + idx) * 5u;
            float post = o_act[k];
            float dw = (params[off + 4u] * 0.15f) * m_t * (
                params[off + 0u] * pre * post +
                params[off + 1u] * pre +
                params[off + 2u] * post +
                params[off + 3u]);
            W2[idx] = clamp(W2[idx] + dw, -w_clamp, w_clamp);
          }
        }
      }

      if (term) {
        fell = true;
        break;
      }
    }

    prev_fail = fell ? 1.0f : 0.0f;
    total_ret += tr_ret;
    if (flip_trial > 0u && tr >= flip_trial) {
      post_ret += tr_ret;
      post_trials += 1.0f;
    } else if (flip_trial == 0u && tr >= K / 2u) {
      // Late-lifetime adaptation score (second half of trials)
      post_ret += tr_ret;
      post_trials += 1.0f;
    }
  }
  #undef LT_NEXT_U

  lt_mean_ret[tid] = total_ret / float(K);
  lt_post_ret[tid] = (post_trials > 0.0f) ? (post_ret / post_trials) : 0.0f;
)";

mx::fast::CustomKernelFunction& get_lifetime_cartpole_kernel() {
  static auto kernel = mx::fast::metal_kernel(
      "mane_lifetime_cartpole_ood",
      {"params", "rng_key", "meta", "fmeta"},
      {"lt_mean_ret", "lt_post_ret"},
      kLifetimeCartPoleMetalSource);
  return kernel;
}

std::pair<mx::array, mx::array> lifetime_cartpole_rollout_impl(
    const mx::array& params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_lifetimes,
    int num_trials,
    int max_steps,
    int flip_trial,
    bool is_plastic,
    float init_weight_scale,
    float weight_clamp) {
  if (hidden_dim < 1 || hidden_dim > 20) {
    throw std::invalid_argument("lifetime_cartpole_rollout: hidden_dim must be in [1, 20]");
  }
  mx::array prm = mx::astype(params, mx::float32);
  bool was_1d = (prm.ndim() == 1);
  if (was_1d) prm = mx::expand_dims(prm, 0);
  const int P = prm.shape(0);
  const int D = prm.shape(1);
  const int expected_D = is_plastic ? lifetime_hebbian_num_params(hidden_dim)
                                    : lifetime_static_num_params(hidden_dim);
  if (D != expected_D) {
    throw std::invalid_argument(
        "lifetime_cartpole_rollout: expected D=" + std::to_string(expected_D) +
        ", got " + std::to_string(D));
  }

  mx::array key = mx::reshape(mx::astype(rng_key, mx::uint32), {2});
  if (mx::default_device() == mx::Device::gpu) {
    std::vector<int32_t> meta_v = {
        P, num_lifetimes, num_trials, hidden_dim, max_steps, flip_trial,
        D, is_plastic ? 1 : 0, ood.start_flipped ? 1 : 0, ood.random_polarity ? 1 : 0};
    std::vector<float> fmeta_v = {
        ood.gravity, ood.pole_length, ood.mass_pole, ood.force_left, ood.force_right,
        ood.wind_force, ood.obs_noise_std, ood.obs_theta_bias, init_weight_scale, weight_clamp};
    mx::array meta(meta_v.data(), {10}, mx::int32);
    mx::array fmeta(fmeta_v.data(), {10}, mx::float32);
    const int total_threads = P * num_lifetimes;
    auto& kernel = get_lifetime_cartpole_kernel();
    auto outs = kernel(
        {prm, key, meta, fmeta},
        {{total_threads}, {total_threads}},
        {mx::float32, mx::float32},
        {total_threads, 1, 1},
        {std::min(256, total_threads), 1, 1},
        {},
        std::nullopt,
        false,
        {});
    mx::array mr = mx::mean(mx::reshape(outs[0], {P, num_lifetimes}), 1);
    mx::array mp = mx::mean(mx::reshape(outs[1], {P, num_lifetimes}), 1);
    if (was_1d) return {mx::squeeze(mr, 0), mx::squeeze(mp, 0)};
    return {mr, mp};
  }

  // Exact CPU fallback matching Metal kernel step-for-step
  mx::eval(prm, key);
  const float* pptr = prm.data<float>();
  const uint32_t* kptr = key.data<uint32_t>();
  std::vector<float> mean_rets(P, 0.0f), mean_posts(P, 0.0f);

  const int H = hidden_dim;
  const int n_w1 = 6 * H;
  const int n_out = is_plastic ? 3 : 2;
  const int n_w2 = H * n_out;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);
  constexpr float masscart = 1.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;
  const float total_mass = ood.mass_pole + masscart;
  const float polemass_length = ood.mass_pole * ood.pole_length;

  for (int p = 0; p < P; ++p) {
    const float* base = pptr + static_cast<size_t>(p) * D;
    float sum_r = 0.0f, sum_post = 0.0f;
    for (int l = 0; l < num_lifetimes; ++l) {
      uint32_t s = kptr[0] ^ (kptr[1] * 2654435761u) ^ (static_cast<uint32_t>(l) * 2246822519u) ^
                   (static_cast<uint32_t>(p) * 3266489917u) ^ 0x517cc1b7u;
      if (is_plastic) {
        for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
        for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
      } else {
        for (int i = 0; i < n_w1; ++i) W1[i] = base[i];
        for (int i = 0; i < n_w2; ++i) W2[i] = base[n_w1 + i];
      }
      float base_pol = ood.start_flipped ? -1.0f : 1.0f;
      if (ood.random_polarity) base_pol = ((l & 1) == 0) ? 1.0f : -1.0f;

      float lt_ret = 0.0f, lt_post = 0.0f, lt_post_n = 0.0f, prev_fail = 0.0f;
      for (int tr = 0; tr < num_trials; ++tr) {
        float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
        float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
        float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
        float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
        float prev_act = 0.0f;
        float eff_pol = (flip_trial > 0 && tr >= flip_trial) ? -base_pol : base_pol;

        float tr_ret = 0.0f;
        bool fell = false;
        for (int step = 0; step < max_steps; ++step) {
          float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
          if (ood.obs_noise_std > 0.0f) {
            float u1 = hebb_rand_u(s), u2 = hebb_rand_u(s), u3 = hebb_rand_u(s), u4 = hebb_rand_u(s);
            n0 = (u1 + u2 - 1.0f) * 1.73205f * ood.obs_noise_std;
            n1 = (u3 + u4 - 1.0f) * 1.73205f * ood.obs_noise_std;
            u1 = hebb_rand_u(s); u2 = hebb_rand_u(s); u3 = hebb_rand_u(s); u4 = hebb_rand_u(s);
            n2 = (u1 + u2 - 1.0f) * 1.73205f * ood.obs_noise_std;
            n3 = (u3 + u4 - 1.0f) * 1.73205f * ood.obs_noise_std;
          }
          float inp[6] = {
              x * 0.5f + n0, x_dot * 0.5f + n1, (theta + ood.obs_theta_bias) * 4.0f + n2,
              theta_dot * 0.5f + n3, prev_act, (step == 0) ? prev_fail : 0.0f};
          for (int j = 0; j < H; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < 6; ++i) acc += inp[i] * W1[i * H + j];
            h_act[j] = std::tanh(acc);
          }
          float o_act[3] = {0.0f, 0.0f, 0.0f};
          for (int k = 0; k < n_out; ++k) {
            float acc = 0.0f;
            for (int j = 0; j < H; ++j) acc += h_act[j] * W2[j * n_out + k];
            o_act[k] = std::tanh(acc);
          }
          float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
          float force = ((cmd * eff_pol > 0.0f) ? ood.force_right : -ood.force_left) + ood.wind_force;
          float costheta = std::cos(theta), sintheta = std::sin(theta);
          float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
          float thetaacc = (ood.gravity * sintheta - costheta * temp) /
                           (ood.pole_length * (4.0f / 3.0f - ood.mass_pole * costheta * costheta / total_mass));
          float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
          x += tau * x_dot; x_dot += tau * xacc;
          theta += tau * theta_dot; theta_dot += tau * thetaacc;
          prev_act = cmd;
          tr_ret += 1.0f;
          bool term = (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh);

          if (is_plastic) {
            float m_t = o_act[2];
            if (term) m_t = clampf(m_t + 1.5f * ((m_t >= 0.0f) ? 1.0f : -1.0f), -2.5f, 2.5f);
            for (int i = 0; i < 6; ++i) {
              for (int j = 0; j < H; ++j) {
                int idx = i * H + j;
                const float* c = base + idx * 5;
                float dw = (c[4] * 0.15f) * m_t * (c[0] * inp[i] * h_act[j] + c[1] * inp[i] + c[2] * h_act[j] + c[3]);
                W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
              }
            }
            for (int j = 0; j < H; ++j) {
              for (int k = 0; k < 3; ++k) {
                int idx = j * 3 + k;
                const float* c = base + (n_w1 + idx) * 5;
                float dw = (c[4] * 0.15f) * m_t * (c[0] * h_act[j] * o_act[k] + c[1] * h_act[j] + c[2] * o_act[k] + c[3]);
                W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
              }
            }
          }
          if (term) { fell = true; break; }
        }
        prev_fail = fell ? 1.0f : 0.0f;
        lt_ret += tr_ret;
        if ((flip_trial > 0 && tr >= flip_trial) || (flip_trial == 0 && tr >= num_trials / 2)) {
          lt_post += tr_ret;
          lt_post_n += 1.0f;
        }
      }
      sum_r += lt_ret / static_cast<float>(num_trials);
      sum_post += (lt_post_n > 0.0f) ? (lt_post / lt_post_n) : 0.0f;
    }
    mean_rets[p] = sum_r / static_cast<float>(num_lifetimes);
    mean_posts[p] = sum_post / static_cast<float>(num_lifetimes);
  }
  mx::array mr(mean_rets.data(), {P}, mx::float32);
  mx::array mp(mean_posts.data(), {P}, mx::float32);
  if (was_1d) return {mx::squeeze(mr, 0), mx::squeeze(mp, 0)};
  return {mr, mp};
}

LifetimeEpisodeTrace lifetime_cartpole_record_impl(
    const mx::array& params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int num_trials,
    int max_steps,
    int flip_trial,
    bool is_plastic,
    float init_weight_scale,
    float weight_clamp) {
  mx::array prm = mx::reshape(mx::astype(params_1d, mx::float32), {-1});
  mx::eval(prm);
  const int expected_D = is_plastic ? lifetime_hebbian_num_params(hidden_dim)
                                    : lifetime_static_num_params(hidden_dim);
  if (prm.shape(0) != expected_D) {
    throw std::invalid_argument("lifetime_cartpole_record: parameter dimension mismatch");
  }
  const float* base = prm.data<float>();
  const int H = hidden_dim;
  const int n_w1 = 6 * H;
  const int n_out = is_plastic ? 3 : 2;
  const int n_w2 = H * n_out;
  std::vector<float> W1(n_w1), W2(n_w2), h_act(H);

  uint32_t s = static_cast<uint32_t>(seed ^ 0x517cc1b727220a95ULL);
  if (s == 0) s = 1;
  if (is_plastic) {
    for (int i = 0; i < n_w1; ++i) W1[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
    for (int i = 0; i < n_w2; ++i) W2[i] = (hebb_rand_u(s) * 2.0f - 1.0f) * init_weight_scale;
  } else {
    for (int i = 0; i < n_w1; ++i) W1[i] = base[i];
    for (int i = 0; i < n_w2; ++i) W2[i] = base[n_w1 + i];
  }
  float base_pol = ood.start_flipped ? -1.0f : 1.0f;

  std::vector<float> tr_rets(num_trials, 0.0f);
  std::vector<float> states_buf, neuromod_buf, norms_buf, w1_end_buf;
  std::vector<int32_t> tids_buf;
  constexpr float masscart = 1.0f, tau = 0.02f;
  constexpr float theta_thresh = 12.0f * 2.0f * 3.14159265359f / 360.0f, x_thresh = 2.4f;
  const float total_mass = ood.mass_pole + masscart;
  const float polemass_length = ood.mass_pole * ood.pole_length;
  float prev_fail = 0.0f;
  int total_steps = 0;

  for (int tr = 0; tr < num_trials; ++tr) {
    float x = (hebb_rand_u(s) - 0.5f) * 0.1f;
    float x_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
    float theta = (hebb_rand_u(s) - 0.5f) * 0.1f;
    float theta_dot = (hebb_rand_u(s) - 0.5f) * 0.1f;
    float prev_act = 0.0f;
    float eff_pol = (flip_trial > 0 && tr >= flip_trial) ? -base_pol : base_pol;

    bool fell = false;
    int t_steps = 0;
    for (int step = 0; step < max_steps; ++step) {
      states_buf.push_back(x); states_buf.push_back(x_dot);
      states_buf.push_back(theta); states_buf.push_back(theta_dot);
      tids_buf.push_back(tr);
      float n1 = 0.0f, n2 = 0.0f;
      for (float w : W1) n1 += w * w;
      for (float w : W2) n2 += w * w;
      norms_buf.push_back(std::sqrt(n1));
      norms_buf.push_back(std::sqrt(n2));

      float n0 = 0.0f, n1n = 0.0f, n2n = 0.0f, n3 = 0.0f;
      if (ood.obs_noise_std > 0.0f) {
        float u1 = hebb_rand_u(s), u2 = hebb_rand_u(s), u3 = hebb_rand_u(s), u4 = hebb_rand_u(s);
        n0 = (u1 + u2 - 1.0f) * 1.73205f * ood.obs_noise_std;
        n1n = (u3 + u4 - 1.0f) * 1.73205f * ood.obs_noise_std;
        u1 = hebb_rand_u(s); u2 = hebb_rand_u(s); u3 = hebb_rand_u(s); u4 = hebb_rand_u(s);
        n2n = (u1 + u2 - 1.0f) * 1.73205f * ood.obs_noise_std;
        n3 = (u3 + u4 - 1.0f) * 1.73205f * ood.obs_noise_std;
      }
      float inp[6] = {
          x * 0.5f + n0, x_dot * 0.5f + n1n, (theta + ood.obs_theta_bias) * 4.0f + n2n,
          theta_dot * 0.5f + n3, prev_act, (step == 0) ? prev_fail : 0.0f};
      for (int j = 0; j < H; ++j) {
        float acc = 0.0f;
        for (int i = 0; i < 6; ++i) acc += inp[i] * W1[i * H + j];
        h_act[j] = std::tanh(acc);
      }
      float o_act[3] = {0.0f, 0.0f, 0.0f};
      for (int k = 0; k < n_out; ++k) {
        float acc = 0.0f;
        for (int j = 0; j < H; ++j) acc += h_act[j] * W2[j * n_out + k];
        o_act[k] = std::tanh(acc);
      }
      neuromod_buf.push_back(is_plastic ? o_act[2] : 0.0f);

      float cmd = (o_act[1] > o_act[0]) ? 1.0f : -1.0f;
      float force = ((cmd * eff_pol > 0.0f) ? ood.force_right : -ood.force_left) + ood.wind_force;
      float costheta = std::cos(theta), sintheta = std::sin(theta);
      float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
      float thetaacc = (ood.gravity * sintheta - costheta * temp) /
                       (ood.pole_length * (4.0f / 3.0f - ood.mass_pole * costheta * costheta / total_mass));
      float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
      x += tau * x_dot; x_dot += tau * xacc;
      theta += tau * theta_dot; theta_dot += tau * thetaacc;
      prev_act = cmd;
      ++t_steps;
      ++total_steps;
      bool term = (std::fabs(x) > x_thresh || std::fabs(theta) > theta_thresh);

      if (is_plastic) {
        float m_t = o_act[2];
        if (term) m_t = clampf(m_t + 1.5f * ((m_t >= 0.0f) ? 1.0f : -1.0f), -2.5f, 2.5f);
        for (int i = 0; i < 6; ++i) {
          for (int j = 0; j < H; ++j) {
            int idx = i * H + j;
            const float* c = base + idx * 5;
            float dw = (c[4] * 0.15f) * m_t * (c[0] * inp[i] * h_act[j] + c[1] * inp[i] + c[2] * h_act[j] + c[3]);
            W1[idx] = clampf(W1[idx] + dw, -weight_clamp, weight_clamp);
          }
        }
        for (int j = 0; j < H; ++j) {
          for (int k = 0; k < 3; ++k) {
            int idx = j * 3 + k;
            const float* c = base + (n_w1 + idx) * 5;
            float dw = (c[4] * 0.15f) * m_t * (c[0] * h_act[j] * o_act[k] + c[1] * h_act[j] + c[2] * o_act[k] + c[3]);
            W2[idx] = clampf(W2[idx] + dw, -weight_clamp, weight_clamp);
          }
        }
      }
      if (term) { fell = true; break; }
    }
    tr_rets[tr] = static_cast<float>(t_steps);
    prev_fail = fell ? 1.0f : 0.0f;
    w1_end_buf.insert(w1_end_buf.end(), W1.begin(), W1.end());
  }

  return LifetimeEpisodeTrace{
      mx::array(tr_rets.data(), {num_trials}, mx::float32),
      mx::array(states_buf.data(), {total_steps, 4}, mx::float32),
      mx::array(tids_buf.data(), {total_steps}, mx::int32),
      mx::array(neuromod_buf.data(), {total_steps}, mx::float32),
      mx::array(norms_buf.data(), {total_steps, 2}, mx::float32),
      mx::array(w1_end_buf.data(), {num_trials, 6, H}, mx::float32),
      total_steps,
  };
}

} // namespace

std::pair<mx::array, mx::array> lifetime_hebbian_cartpole_rollout(
    const mx::array& hebb_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_lifetimes,
    int num_trials,
    int max_steps,
    int flip_trial,
    float init_weight_scale,
    float weight_clamp) {
  return lifetime_cartpole_rollout_impl(
      hebb_params, hidden_dim, ood, rng_key, num_lifetimes, num_trials, max_steps, flip_trial,
      true, init_weight_scale, weight_clamp);
}

std::pair<mx::array, mx::array> lifetime_static_cartpole_rollout(
    const mx::array& static_params,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    const mx::array& rng_key,
    int num_lifetimes,
    int num_trials,
    int max_steps,
    int flip_trial) {
  return lifetime_cartpole_rollout_impl(
      static_params, hidden_dim, ood, rng_key, num_lifetimes, num_trials, max_steps, flip_trial,
      false, 0.0f, 4.0f);
}

LifetimeEpisodeTrace lifetime_hebbian_cartpole_record(
    const mx::array& hebb_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int num_trials,
    int max_steps,
    int flip_trial,
    float init_weight_scale,
    float weight_clamp) {
  return lifetime_cartpole_record_impl(
      hebb_params_1d, hidden_dim, ood, seed, num_trials, max_steps, flip_trial,
      true, init_weight_scale, weight_clamp);
}

LifetimeEpisodeTrace lifetime_static_cartpole_record(
    const mx::array& static_params_1d,
    int hidden_dim,
    const CartPoleOodConfig& ood,
    uint64_t seed,
    int num_trials,
    int max_steps,
    int flip_trial) {
  return lifetime_cartpole_record_impl(
      static_params_1d, hidden_dim, ood, seed, num_trials, max_steps, flip_trial,
      false, 0.0f, 4.0f);
}

} // namespace mane
