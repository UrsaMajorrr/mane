#include "mane/hyperneat.hpp"
#include "mane/benchmarks.hpp"
#include "mane/metal_kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace mane {

HyperNeatSubstrate hyperneat_make_substrate(
    const std::vector<mx::array>& layer_coords,
    bool include_distance,
    bool query_bias,
    bool use_leo,
    float weight_threshold,
    float weight_scale,
    float bias_scale) {
  if (layer_coords.size() < 2) {
    throw std::invalid_argument("HyperNEAT substrate requires at least 2 layers (input & output)");
  }
  if (weight_threshold < 0.0f || weight_threshold >= 1.0f) {
    throw std::invalid_argument("weight_threshold must be in [0, 1)");
  }

  std::vector<int> layer_sizes;
  layer_sizes.reserve(layer_coords.size());
  int coord_dim = -1;

  std::vector<mx::array> coords_f32;
  coords_f32.reserve(layer_coords.size());
  for (const auto& lc : layer_coords) {
    if (lc.ndim() != 2 || lc.shape(0) <= 0 || lc.shape(1) <= 0) {
      throw std::invalid_argument("Each layer_coords entry must have shape (num_neurons, coord_dim)");
    }
    if (coord_dim < 0) {
      coord_dim = lc.shape(1);
    } else if (lc.shape(1) != coord_dim) {
      throw std::invalid_argument("All layer_coords must share the same coord_dim");
    }
    layer_sizes.push_back(lc.shape(0));
    coords_f32.push_back(mx::contiguous(mx::astype(lc, mx::float32)));
  }
  mx::eval(coords_f32);

  int num_params = mlp_num_params(layer_sizes);
  int q_dim = 2 * coord_dim + (include_distance ? 1 : 0);

  std::vector<float> h_queries(static_cast<size_t>(num_params) * static_cast<size_t>(q_dim), 0.0f);
  std::vector<int32_t> h_is_bias(static_cast<size_t>(num_params), 0);

  size_t cursor = 0;
  for (size_t l = 0; l + 1 < coords_f32.size(); ++l) {
    const float* src_p = coords_f32[l].data<float>();
    const float* dst_p = coords_f32[l + 1].data<float>();
    int n_in = layer_sizes[l];
    int n_out = layer_sizes[l + 1];

    // Weight slots W_l in row-major (n_in, n_out) order matching batched_mlp_forward
    for (int i = 0; i < n_in; ++i) {
      const float* ci = src_p + static_cast<size_t>(i * coord_dim);
      for (int j = 0; j < n_out; ++j) {
        const float* cj = dst_p + static_cast<size_t>(j * coord_dim);
        float* q = h_queries.data() + cursor * static_cast<size_t>(q_dim);
        float dist2 = 0.0f;
        for (int c = 0; c < coord_dim; ++c) {
          q[c] = ci[c];
          q[coord_dim + c] = cj[c];
          float diff = ci[c] - cj[c];
          dist2 += diff * diff;
        }
        if (include_distance) {
          q[2 * coord_dim] = std::sqrt(dist2);
        }
        h_is_bias[cursor] = 0;
        ++cursor;
      }
    }

    // Bias slots b_l of length n_out: query (0..0, dst_coord, ||dst_coord||)
    for (int j = 0; j < n_out; ++j) {
      const float* cj = dst_p + static_cast<size_t>(j * coord_dim);
      float* q = h_queries.data() + cursor * static_cast<size_t>(q_dim);
      float dist2 = 0.0f;
      for (int c = 0; c < coord_dim; ++c) {
        q[c] = 0.0f;
        q[coord_dim + c] = cj[c];
        dist2 += cj[c] * cj[c];
      }
      if (include_distance) {
        q[2 * coord_dim] = std::sqrt(dist2);
      }
      h_is_bias[cursor] = 1;
      ++cursor;
    }
  }

  return HyperNeatSubstrate{
      std::move(layer_sizes),
      coord_dim,
      q_dim,
      num_params,
      include_distance,
      query_bias,
      use_leo,
      weight_threshold,
      weight_scale,
      bias_scale,
      mx::array(h_queries.data(), {num_params, q_dim}, mx::float32),
      mx::array(h_is_bias.data(), {num_params}, mx::int32)};
}

mx::array hyperneat_decode(
    const NeatBatch& cppn_batch,
    const HyperNeatSubstrate& substrate) {
  if (cppn_batch.popsize <= 0 || substrate.num_params <= 0) {
    throw std::invalid_argument("hyperneat_decode: popsize and substrate.num_params must be > 0");
  }
  if (cppn_batch.num_inputs != substrate.cppn_input_dim) {
    throw std::invalid_argument(
        "CPPN num_inputs (" + std::to_string(cppn_batch.num_inputs) +
        ") does not match substrate cppn_input_dim (" +
        std::to_string(substrate.cppn_input_dim) + ")");
  }
  int min_outputs = substrate.use_leo ? 2 : 1;
  if (cppn_batch.num_outputs < min_outputs) {
    throw std::invalid_argument(
        "CPPN num_outputs must be >= " + std::to_string(min_outputs));
  }

  if (kernels::is_gpu_active()) {
    return kernels::fused_hyperneat_decode(
        cppn_batch.node_bias,
        cppn_batch.node_act,
        cppn_batch.node_count,
        cppn_batch.edge_start,
        cppn_batch.edge_end,
        cppn_batch.edge_src,
        cppn_batch.edge_weight,
        substrate.queries,
        substrate.is_bias,
        cppn_batch.popsize,
        substrate.num_params,
        cppn_batch.num_inputs,
        cppn_batch.num_outputs,
        cppn_batch.max_nodes,
        cppn_batch.max_conns,
        substrate.weight_threshold,
        substrate.weight_scale,
        substrate.bias_scale,
        substrate.query_bias,
        substrate.use_leo);
  }

  // Exact CPU fallback using neat_forward + identical expression formula
  auto raw_all = neat_forward(cppn_batch, substrate.queries);  // (P, Q, out)
  auto raw = mx::take(raw_all, 0, 2);                          // (P, Q)
  auto bias_mask = mx::expand_dims(substrate.is_bias != mx::array(0, mx::int32), 0);

  mx::array w_expr = raw;
  if (substrate.use_leo) {
    auto gate = mx::take(raw_all, 1, 2);
    w_expr = mx::where(
        gate > mx::array(0.0f, mx::float32),
        raw * mx::array(substrate.weight_scale, mx::float32),
        mx::array(0.0f, mx::float32));
  } else {
    float tau = substrate.weight_threshold;
    float denom = (tau < 0.9999f) ? (1.0f - tau) : 1.0f;
    auto mag = mx::abs(raw);
    auto rescaled = (mag - mx::array(tau, mx::float32)) / mx::array(denom, mx::float32);
    auto signed_val = mx::where(raw >= mx::array(0.0f, mx::float32), rescaled, -rescaled);
    w_expr = mx::where(
        mag < mx::array(tau, mx::float32),
        mx::array(0.0f, mx::float32),
        signed_val * mx::array(substrate.weight_scale, mx::float32));
  }

  auto b_expr = substrate.query_bias
                    ? (raw * mx::array(substrate.bias_scale, mx::float32))
                    : mx::zeros_like(raw);
  return mx::where(bias_mask, b_expr, w_expr);
}

namespace {

mx::array apply_substrate_activation(const mx::array& logits, NeatActivation output_activation) {
  switch (output_activation) {
    case NeatActivation::Identity:
      return logits;
    case NeatActivation::Tanh:
      return mx::tanh(logits);
    case NeatActivation::Sigmoid:
      return mx::array(1.0f, mx::float32) /
             (mx::array(1.0f, mx::float32) + mx::exp(mx::array(-4.9f, mx::float32) * logits));
    case NeatActivation::ReLU:
      return mx::maximum(logits, mx::array(0.0f, mx::float32));
    case NeatActivation::Sin:
      return mx::sin(mx::array(3.14159265358979323846f, mx::float32) * logits);
    case NeatActivation::Gaussian:
      return mx::exp(-mx::square(logits));
    case NeatActivation::Abs:
      return mx::abs(logits);
    case NeatActivation::Cos:
      return mx::cos(mx::array(3.14159265358979323846f, mx::float32) * logits);
    case NeatActivation::Square:
      return mx::minimum(mx::square(logits), mx::array(16.0f, mx::float32));
    case NeatActivation::Step:
      return mx::where(
          logits > mx::array(0.0f, mx::float32),
          mx::array(1.0f, mx::float32),
          mx::array(-1.0f, mx::float32));
    case NeatActivation::Hat:
      return mx::maximum(
          mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32) - mx::abs(logits));
  }
  return logits;
}

} // namespace

mx::array hyperneat_substrate_forward(
    const mx::array& params,
    const mx::array& x,
    const std::vector<int>& layer_sizes,
    NeatActivation output_activation) {
  if (params.ndim() != 2) {
    throw std::invalid_argument("hyperneat_substrate_forward: params must be 2D (popsize, num_params)");
  }
  auto xf = mx::astype(x, mx::float32);
  if (xf.ndim() != 2 && xf.ndim() != 3) {
    throw std::invalid_argument("hyperneat_substrate_forward: x must be 2D (B, in_dim) or 3D (P, B, in_dim)");
  }
  int popsize = params.shape(0);
  mx::array x3 = (xf.ndim() == 2)
                     ? mx::broadcast_to(mx::expand_dims(xf, 0), {popsize, xf.shape(0), xf.shape(1)})
                     : xf;
  auto logits = batched_mlp_forward(params, x3, layer_sizes);
  return apply_substrate_activation(logits, output_activation);
}

// ============================================================================
// Multiagent HyperNEAT (D'Ambrosio & Stanley, 2008 / 2013)
// ============================================================================

MultiAgentSubstrate hyperneat_make_multiagent_substrate(
    const std::vector<mx::array>& layer_coords,
    const mx::array& agent_coords,
    bool include_distance,
    bool query_bias,
    bool use_leo,
    float weight_threshold,
    float weight_scale,
    float bias_scale) {
  if (agent_coords.ndim() != 2 || agent_coords.shape(0) <= 0 || agent_coords.shape(1) < 0) {
    throw std::invalid_argument(
        "MultiAgentSubstrate: agent_coords must have shape (num_agents > 0, agent_coord_dim >= 0)");
  }

  // Build single-agent base substrate first (reusing all validation & layout alignment)
  HyperNeatSubstrate base = hyperneat_make_substrate(
      layer_coords,
      include_distance,
      query_bias,
      use_leo,
      weight_threshold,
      weight_scale,
      bias_scale);

  int num_agents = agent_coords.shape(0);
  int agent_dim = agent_coords.shape(1);
  int base_q_dim = base.cppn_input_dim;
  int full_q_dim = base_q_dim + agent_dim;
  int params_per_agent = base.num_params;
  int total_params = kernels::checked_total_threads(
      num_agents, params_per_agent, 1, "hyperneat_make_multiagent_substrate");

  auto ac_f32 = mx::contiguous(mx::astype(agent_coords, mx::float32));
  auto base_q = mx::contiguous(base.queries);
  auto base_ib = mx::contiguous(base.is_bias);
  mx::eval({ac_f32, base_q, base_ib});

  const float* base_q_p = base_q.data<float>();
  const int32_t* base_ib_p = base_ib.data<int32_t>();
  const float* ac_p = (agent_dim > 0) ? ac_f32.data<float>() : nullptr;

  std::vector<float> h_queries(static_cast<size_t>(total_params) * static_cast<size_t>(full_q_dim), 0.0f);
  std::vector<int32_t> h_is_bias(static_cast<size_t>(total_params), 0);

  for (int k = 0; k < num_agents; ++k) {
    const float* ak = (agent_dim > 0) ? (ac_p + static_cast<size_t>(k) * static_cast<size_t>(agent_dim)) : nullptr;
    size_t agent_off = static_cast<size_t>(k) * static_cast<size_t>(params_per_agent);
    for (int q = 0; q < params_per_agent; ++q) {
      const float* src_q = base_q_p + static_cast<size_t>(q) * static_cast<size_t>(base_q_dim);
      float* dst_q = h_queries.data() + (agent_off + static_cast<size_t>(q)) * static_cast<size_t>(full_q_dim);
      for (int c = 0; c < base_q_dim; ++c) {
        dst_q[c] = src_q[c];
      }
      for (int c = 0; c < agent_dim; ++c) {
        dst_q[base_q_dim + c] = ak[c];
      }
      h_is_bias[agent_off + static_cast<size_t>(q)] = base_ib_p[q];
    }
  }

  return MultiAgentSubstrate{
      std::move(base.layer_sizes),
      num_agents,
      base.coord_dim,
      agent_dim,
      full_q_dim,
      params_per_agent,
      total_params,
      include_distance,
      query_bias,
      use_leo,
      weight_threshold,
      weight_scale,
      bias_scale,
      ac_f32,
      mx::array(h_queries.data(), {total_params, full_q_dim}, mx::float32),
      mx::array(h_is_bias.data(), {total_params}, mx::int32)};
}

mx::array hyperneat_decode_multiagent(
    const NeatBatch& cppn_batch,
    const MultiAgentSubstrate& substrate) {
  if (cppn_batch.popsize <= 0 || substrate.total_params <= 0) {
    throw std::invalid_argument(
        "hyperneat_decode_multiagent: popsize and substrate.total_params must be > 0");
  }
  if (cppn_batch.num_inputs != substrate.cppn_input_dim) {
    throw std::invalid_argument(
        "CPPN num_inputs (" + std::to_string(cppn_batch.num_inputs) +
        ") does not match MultiAgentSubstrate cppn_input_dim (" +
        std::to_string(substrate.cppn_input_dim) + ")");
  }
  int min_outputs = substrate.use_leo ? 2 : 1;
  if (cppn_batch.num_outputs < min_outputs) {
    throw std::invalid_argument(
        "CPPN num_outputs must be >= " + std::to_string(min_outputs));
  }

  // Reuse single-dispatch fused Metal HyperNEAT decoder over all (P, K * params_per_agent) queries!
  HyperNeatSubstrate flat_view{
      substrate.layer_sizes,
      substrate.coord_dim,
      substrate.cppn_input_dim,
      substrate.total_params,
      substrate.include_distance,
      substrate.query_bias,
      substrate.use_leo,
      substrate.weight_threshold,
      substrate.weight_scale,
      substrate.bias_scale,
      substrate.queries,
      substrate.is_bias};
  auto flat_params = hyperneat_decode(cppn_batch, flat_view);  // (P, K * params_per_agent)
  return mx::reshape(flat_params, {cppn_batch.popsize, substrate.num_agents, substrate.params_per_agent});
}

mx::array hyperneat_multiagent_forward(
    const mx::array& team_params,
    const mx::array& x,
    const std::vector<int>& layer_sizes,
    NeatActivation output_activation) {
  if (team_params.ndim() != 3) {
    throw std::invalid_argument(
        "hyperneat_multiagent_forward: team_params must be 3D (popsize, num_agents, params_per_agent)");
  }
  if (layer_sizes.size() < 2) {
    throw std::invalid_argument("hyperneat_multiagent_forward: layer_sizes must have at least 2 layers");
  }
  int P = team_params.shape(0);
  int K = team_params.shape(1);
  int D = team_params.shape(2);
  int in_dim = layer_sizes.front();
  int out_dim = layer_sizes.back();

  auto xf = mx::astype(x, mx::float32);
  auto flat_params = mx::reshape(mx::astype(team_params, mx::float32), {P * K, D});

  if (xf.ndim() == 2) {
    // Shared (K, in_dim) across all P teams
    if (xf.shape(0) != K || xf.shape(1) != in_dim) {
      throw std::invalid_argument(
          "hyperneat_multiagent_forward: 2D x must have shape (num_agents, in_dim)");
    }
    auto x_bc = mx::broadcast_to(mx::expand_dims(xf, 0), {P, K, in_dim});
    auto flat_x = mx::reshape(x_bc, {P * K, in_dim});
    auto logits = batched_mlp_forward(flat_params, flat_x, layer_sizes);  // (P*K, out_dim)
    return apply_substrate_activation(mx::reshape(logits, {P, K, out_dim}), output_activation);
  }
  if (xf.ndim() == 3) {
    // (P, K, in_dim)
    if (xf.shape(0) != P || xf.shape(1) != K || xf.shape(2) != in_dim) {
      throw std::invalid_argument(
          "hyperneat_multiagent_forward: 3D x must have shape (popsize, num_agents, in_dim)");
    }
    auto flat_x = mx::reshape(xf, {P * K, in_dim});
    auto logits = batched_mlp_forward(flat_params, flat_x, layer_sizes);  // (P*K, out_dim)
    return apply_substrate_activation(mx::reshape(logits, {P, K, out_dim}), output_activation);
  }
  if (xf.ndim() == 4) {
    // (P, K, B, in_dim)
    int B = xf.shape(2);
    if (xf.shape(0) != P || xf.shape(1) != K || xf.shape(3) != in_dim) {
      throw std::invalid_argument(
          "hyperneat_multiagent_forward: 4D x must have shape (popsize, num_agents, batch, in_dim)");
    }
    auto flat_x = mx::reshape(xf, {P * K, B, in_dim});
    auto logits = batched_mlp_forward(flat_params, flat_x, layer_sizes);  // (P*K, B, out_dim)
    return apply_substrate_activation(mx::reshape(logits, {P, K, B, out_dim}), output_activation);
  }
  throw std::invalid_argument(
      "hyperneat_multiagent_forward: x must have 2, 3, or 4 dimensions");
}

} // namespace mane
