#pragma once

#include <string>

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// 3D CPPN Volumetric Renderer & Watertight Mesh Extraction (EndlessForms)
//   Clune & Lipson (2011), "Evolving 3D Objects with a Generative Encoding
//   Inspired by Developmental Biology", ECAL / ACM SIGGRAPH.
//
// Features:
//   - Zero-coordinate-buffer single-dispatch Metal 3D CPPN kernel evaluating
//     a population of P CPPN genomes over a (D, H, W) voxel field (exact CPU parity!)
//   - Pure C++20 watertight Marching Tetrahedra isosurface mesh extraction with
//     smooth area-weighted vertex normals & CPPN-interpolated RGB vertex colors
//   - Wavefront .obj (colored) & binary .stl (3D-printable) artifact exporters!
// ============================================================================

struct Mesh3D {
  mx::array vertices;  // (V, 3) float32 in [-scale, +scale]^3
  mx::array normals;   // (V, 3) float32 unit vertex normals
  mx::array colors;    // (V, 3) float32 RGB in [0, 1]
  mx::array faces;     // (F, 3) int32 triangle vertex indices
  int num_vertices = 0;
  int num_faces = 0;
  float fill_ratio = 0.0f;  // Fraction of voxels > iso_level
};

/// Render an entire population of 3D CPPN genomes (`NeatBatch`) onto a `(D, H, W)`
/// 3D volumetric grid over `[-scale, +scale]^3`.
/// Input channels expected by `batch`:
///   `[x, y, z]` (+ `r = sqrt(x^2+y^2+z^2)` if `include_radius`) (+ `|x|` if `sym_x`)
///   where `x` is symmetric-mirrored if `mirror_x` is true (classic EndlessForms bilateral symmetry!).
/// Output shape: `(popsize, depth, height, width, num_outputs)` float32.
mx::array cppn_render_3d(
    const NeatBatch& batch,
    int depth,
    int height,
    int width,
    bool include_radius = true,
    bool mirror_x = true,
    float scale = 1.0f);

/// Extract a watertight, smooth-shaded triangle mesh (`Mesh3D`) from a single 3D CPPN
/// voxel volume of shape `(D, H, W, C)` where channel 0 is occupancy/density (isosurface at
/// `iso_level`) and channels `1..3` (if `C >= 4`) provide RGB surface colors.
Mesh3D cppn_extract_mesh(
    const mx::array& volume,
    float iso_level = 0.0f,
    float scale = 1.0f);

/// Export a `Mesh3D` to a Wavefront `.obj` file with per-vertex RGB colors & smooth normals.
void export_mesh_obj(const Mesh3D& mesh, const std::string& path);

/// Export a `Mesh3D` to a 3D-printable binary `.stl` file.
void export_mesh_stl(const Mesh3D& mesh, const std::string& path);

} // namespace mane
