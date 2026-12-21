#include "mane/cppn.hpp"
#include "mane/metal_kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace mane {

mx::array cppn_make_grid_2d(
    int height,
    int width,
    bool include_radius,
    bool include_time,
    float scale,
    float center_x,
    float center_y,
    float time_val) {
  if (height <= 0 || width <= 0) {
    throw std::invalid_argument("cppn_make_grid_2d: height and width must be > 0");
  }
  int dim = 2 + (include_radius ? 1 : 0) + (include_time ? 1 : 0);
  int hw = kernels::checked_total_threads(height, width, 1, "cppn_make_grid_2d");
  std::vector<float> buf(static_cast<size_t>(hw) * static_cast<size_t>(dim), 0.0f);

  for (int row = 0; row < height; ++row) {
    float y = (height > 1)
                  ? (center_y + scale * (-1.0f + 2.0f * static_cast<float>(row) /
                                                     static_cast<float>(height - 1)))
                  : center_y;
    for (int col = 0; col < width; ++col) {
      float x = (width > 1)
                    ? (center_x + scale * (-1.0f + 2.0f * static_cast<float>(col) /
                                                       static_cast<float>(width - 1)))
                    : center_x;
      float* dst = buf.data() + static_cast<size_t>(row * width + col) * static_cast<size_t>(dim);
      int idx = 0;
      dst[idx++] = x;
      dst[idx++] = y;
      if (include_radius) {
        dst[idx++] = std::sqrt(x * x + y * y);
      }
      if (include_time) {
        dst[idx++] = time_val;
      }
    }
  }
  return mx::array(buf.data(), {hw, dim}, mx::float32);
}

mx::array cppn_render_2d(
    const NeatBatch& batch,
    int height,
    int width,
    bool include_radius,
    bool include_time,
    float scale,
    float center_x,
    float center_y,
    float time_val) {
  if (height <= 0 || width <= 0) {
    throw std::invalid_argument("cppn_render_2d: height and width must be > 0");
  }
  if (batch.popsize <= 0) {
    throw std::invalid_argument("cppn_render_2d: batch.popsize must be > 0");
  }
  int expected_in = 2 + (include_radius ? 1 : 0) + (include_time ? 1 : 0);
  if (batch.num_inputs != expected_in) {
    throw std::invalid_argument(
        "cppn_render_2d: batch.num_inputs (" + std::to_string(batch.num_inputs) +
        ") does not match expected coordinate dim (" + std::to_string(expected_in) + ")");
  }

  if (kernels::is_gpu_active()) {
    return kernels::fused_cppn_render_2d(
        batch.node_bias,
        batch.node_act,
        batch.node_count,
        batch.edge_start,
        batch.edge_end,
        batch.edge_src,
        batch.edge_weight,
        batch.popsize,
        height,
        width,
        batch.num_inputs,
        batch.num_outputs,
        batch.max_nodes,
        batch.max_conns,
        include_radius,
        include_time,
        scale,
        center_x,
        center_y,
        time_val);
  }

  auto grid = cppn_make_grid_2d(
      height, width, include_radius, include_time, scale, center_x, center_y, time_val);
  auto flat = neat_forward(batch, grid);  // (P, H*W, C)
  return mx::reshape(flat, {batch.popsize, height, width, batch.num_outputs});
}

} // namespace mane
