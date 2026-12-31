#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "mane/poet.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// Sodarace — Faithful Classic SodaConstructor / Sodarace 2D Physics Engine
//   (Soda Creative Ltd. & Queen Mary University of London: Burton, McOwan,
//    Yee-King et al.)
//
//   Models 2D mass-spring-muscle creatures driven by a global sinusoidal wave:
//     L_target(t) = L_0 * (1 + wave_amplitude * A_j * sin(theta(t) + phi_j))
//     F_j         = k_j * (|p_b - p_a| - L_target(t)) + c_damping * v_rel
//
//   Supports:
//     - Free and fixed (pinned) point masses with per-node mass
//     - Passive springs & active wave-driven muscles with per-spring stiffness
//     - Exact piecewise-linear terrain collision with surface normal, Coulomb
//       friction, restitution ("surface reflectance"), pits, and optional
//       SodaConstructor box walls / ceiling
//     - Direct compatibility with MANE's POET & Enhanced POET CPPN terrains
//     - Single-dispatch fused Metal GPU batched rollout across variable-topology
//       creatures (up to 64 masses & 192 springs per creature) + exact CPU fallback
// ============================================================================

inline constexpr int kSodaraceMaxMasses = 64;
inline constexpr int kSodaraceMaxSprings = 192;

enum class SodaraceFitnessMode : int32_t {
  Distance = 0,      // Net horizontal CoM displacement (classic Sodarace)
  Sprint = 1,        // Distance + early-finish time bonus upon crossing finish_x
  Height = 2,        // Peak CoM height above terrain (classic High Jump)
  MaxDistance = 3,   // Maximum forward CoM excursion reached at any step
  AirborneJump = 4,  // Peak full-body airborne clearance (lowest mass above ground)
};

struct SodaraceConfig {
  float gravity = 9.8f;              // Downward gravitational acceleration (m/s^2)
  float air_damping = 0.35f;         // SodaConstructor "Friction" viscous air drag (1/s)
  float spring_k = 140.0f;           // SodaConstructor "Springiness" Hooke stiffness
  float spring_damping = 3.2f;       // Internal spring velocity damping
  float wave_speed = 5.0f;           // Global muscle wave angular frequency (rad/s, <0 reverses)
  float wave_amplitude = 1.0f;       // Global muscle amplitude multiplier
  float wave_phase = 0.0f;           // Initial global wave phase offset (rad)
  float surface_friction = 0.85f;    // Ground Coulomb friction coefficient mu
  float surface_restitution = 0.15f; // Ground bounce / "Surface Reflectance" in [0, 1]
  float dt = 1.0f / 60.0f;           // Outer simulation step duration (s)
  int substeps = 4;                  // Symplectic Euler physics substeps per outer step
  int max_steps = 600;               // Total outer simulation steps (default 10s at 60Hz)
  float max_spring_force = 2000.0f;  // Numerical stability clamp on spring force
  bool auto_place = true;            // Rest creature cleanly on terrain if no fixed masses
  float start_clearance = 0.02f;     // Vertical clearance above terrain when auto-placing
  SodaraceFitnessMode fitness_mode = SodaraceFitnessMode::Distance;
};

struct SodaraceTerrain {
  mx::array heights;             // (N,) float32 terrain elevation h(x)
  mx::array pit_mask;            // (N,) float32 1.0 where bottomless pit exists, else 0.0
  float x_start = -4.0f;         // World x coordinate of sample 0
  float dx = 0.25f;              // Horizontal spacing between terrain samples
  float finish_x = 20.0f;        // Race finish line x-coordinate
  bool use_walls = false;        // Enable left/right bounding walls (SodaConstructor box mode)
  float wall_x_min = -3.0f;
  float wall_x_max = 15.0f;
  bool use_ceiling = false;
  float ceiling_y = 8.0f;
  std::string name = "flat";
};

struct SodaraceCreature {
  std::string name = "sodaracer";
  std::vector<float> mass_x;         // (M,) initial x coordinates
  std::vector<float> mass_y;         // (M,) initial y coordinates
  std::vector<float> mass_weight;    // (M,) mass values (> 0), defaults to 1.0 if empty
  std::vector<uint8_t> mass_fixed;   // (M,) 1 if pinned/fixed mass, else 0

  std::vector<int32_t> spring_a;          // (S,) index of endpoint A
  std::vector<int32_t> spring_b;          // (S,) index of endpoint B
  std::vector<float> spring_rest;         // (S,) rest length L0 (> 0; auto-computed if <= 0)
  std::vector<uint8_t> spring_is_muscle;  // (S,) 1 if active muscle, 0 if passive spring
  std::vector<float> spring_amplitude;    // (S,) fractional oscillation amplitude
  std::vector<float> spring_phase;        // (S,) phase offset in radians
  std::vector<float> spring_k_scale;      // (S,) per-spring stiffness multiplier (default 1.0)
};

// Packed zero-copy GPU batch for simulating P variable-topology Sodaracers in parallel.
struct SodaraceBatch {
  int popsize = 0;
  int max_masses = 0;
  int max_springs = 0;
  mx::array mass_count;        // (P,) int32
  mx::array spring_count;      // (P,) int32
  mx::array mass_init_xy;      // (P, M, 2) float32
  mx::array mass_props;        // (P, M, 2) float32: [mass, fixed_flag]
  mx::array spring_nodes;      // (P, S, 2) int32: [node_a, node_b]
  mx::array spring_params;     // (P, S, 4) float32: [rest_length, is_muscle, amplitude, phase]
  mx::array spring_stiffness;  // (P, S) float32: per-spring k_scale
};

struct SodaraceRolloutResult {
  mx::array fitness;      // (P,) float32 race fitness score
  mx::array descriptors;  // (P, 4) float32 QD descriptors: [mean_height, bounce_std, contact_duty, mean_vx]
  mx::array metrics;      // (P, 4) float32: [start_com_x, final_com_x, max_com_x, finish_step]
  mx::array kinematics;   // (P, 4) float32: [max_airborne_clear, total_revolutions, peak_accel_g, efficiency]
};

struct SodaraceTrajectory {
  mx::array mass_xy;        // (T, M, 2) float32 node trajectories
  mx::array contacts;       // (T, M) float32 per-node ground contact flag
  mx::array muscle_strain;  // (T, S) float32 instantaneous normalized stretch (L - L0)/L0
  mx::array com_xy;         // (T, 2) float32 center-of-mass trajectory
  mx::array wave_theta;     // (T,) float32 global wave angle theta(t)
  mx::array descriptors;    // (4,) float32 [mean_height, bounce_std, contact_duty, mean_vx]
  mx::array kinematics;     // (4,) float32 [max_airborne_clear, total_revolutions, peak_accel_g, efficiency]
  float start_com_x = 0.0f;
  float final_com_x = 0.0f;
  float max_com_x = 0.0f;
  float max_height = 0.0f;
  float max_airborne = 0.0f;
  float total_revolutions = 0.0f;
  float distance = 0.0f;
  float fitness = 0.0f;
  int finish_step = -1;
};

/// Build a canonical Sodarace racing or hardware-invention track preset:
///   "flat", "hills", "bumpy", "stairs", "hurdles", "agility", "bowl",
///   "chasm", "cliff", "tunnel", "ice"
SodaraceTerrain sodarace_terrain_preset(
    const std::string& name,
    float course_len = 30.0f,
    float dx = 0.25f,
    uint32_t seed = 0);

/// Convert any MANE POET or Enhanced POET (1D-CPPN) terrain into a Sodarace race track.
SodaraceTerrain sodarace_terrain_from_poet(
    const PoetTerrainField& poet_terrain,
    const std::string& name = "poet");

/// Compile a Python/C++ list of variable-topology `SodaraceCreature` objects into a
/// contiguous MLX `SodaraceBatch` suitable for single-dispatch Metal GPU rollouts.
SodaraceBatch sodarace_compile_batch(const std::vector<SodaraceCreature>& creatures);

/// Single-dispatch Metal GPU batched simulation of `SodaraceBatch` on `SodaraceTerrain`
/// (with bit-matching C++20 CPU fallback when CPU device is active).
SodaraceRolloutResult sodarace_rollout_batch(
    const SodaraceBatch& batch,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config = SodaraceConfig{});

/// Record a full frame-by-frame trajectory for a single `SodaraceCreature`.
SodaraceTrajectory sodarace_record(
    const SodaraceCreature& creature,
    const SodaraceTerrain& terrain,
    const SodaraceConfig& config = SodaraceConfig{});

} // namespace mane
