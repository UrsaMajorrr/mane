#pragma once

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

/// Build a 2D coordinate grid of shape (height * width, dim) float32 with columns
/// `[x, y, (r), (t)]` over `[center_x - scale, center_x + scale] x [center_y - scale, center_y + scale]`.
mx::array cppn_make_grid_2d(
    int height,
    int width,
    bool include_radius = true,
    bool include_time = false,
    float scale = 1.0f,
    float center_x = 0.0f,
    float center_y = 0.0f,
    float time_val = 0.0f);

/// Render an entire population of CPPN genomes (`NeatBatch`) onto an `(H, W)` 2D canvas.
/// Uses a zero-coordinate-buffer single-dispatch Metal kernel on GPU (with exact CPU fallback).
/// Output shape: `(popsize, height, width, num_outputs)` float32.
mx::array cppn_render_2d(
    const NeatBatch& batch,
    int height,
    int width,
    bool include_radius = true,
    bool include_time = false,
    float scale = 1.0f,
    float center_x = 0.0f,
    float center_y = 0.0f,
    float time_val = 0.0f);

} // namespace mane
