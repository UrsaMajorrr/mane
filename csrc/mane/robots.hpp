#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "mane/neat.hpp"
#include "mlx/mlx.h"

namespace mane {

namespace mx = mlx::core;

// ============================================================================
// 1. MazeRobot — Wheeled Rangefinder Robot + Deceptive Mazes
//    (Lehman & Stanley, 2008 / 2011; Risi & Stanley, 2012 ES-HyperNEAT)
//
//    Obs (10D):  6 laser rangefinders at [-90, -45, -15, +15, +45, +90] deg
//                + 4 pie-slice goal radar sensors [front, left, back, right]
//    Act (2D):   [throttle, steer] via tanh -> differential drive
// ============================================================================

struct MazeSpec {
  mx::array walls;        // (W, 4) float32: [x1, y1, x2, y2] in [0, 1]^2
  float start_x = 0.12f;
  float start_y = 0.12f;
  float start_heading = 0.0f;
  float goal_x = 0.88f;
  float goal_y = 0.88f;
  float goal_radius = 0.065f;
  float robot_radius = 0.025f;
  float sensor_range = 0.55f;
};

struct MazeTrajectory {
  mx::array poses;          // (T, 3) float32: [x, y, heading]
  mx::array rangefinders;   // (T, 6) float32: normalized ray distances in [0, 1]
  bool reached_goal = false;
  int goal_step = 0;
  float final_dist = 0.0f;
  float fitness = 0.0f;
};

/// Built-in canonical mazes: "open", "medium", "hard" (Lehman & Stanley deceptive cul-de-sac).
MazeSpec maze_preset(const std::string& name);

/// Single-dispatch Metal rollout for flat MLP population `(P, num_params)` on MazeRobot.
/// Returns `(fitness (P,), final_xy (P, 2))` — `final_xy` doubles as a Novelty/QD descriptor.
std::pair<mx::array, mx::array> maze_robot_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const MazeSpec& maze,
    int max_steps = 400);

/// Single-dispatch Metal rollout for variable-topology NEAT / ES-HyperNEAT `NeatBatch`.
/// Returns `(fitness (P,), final_xy (P, 2))`.
std::pair<mx::array, mx::array> maze_robot_rollout_neat(
    const NeatBatch& batch,
    const MazeSpec& maze,
    int max_steps = 400);

/// Record a full single-episode MazeRobot trajectory for an MLP or NEAT genome.
MazeTrajectory maze_robot_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const MazeSpec& maze,
    int max_steps = 400);

MazeTrajectory maze_robot_record_neat(
    const NeatBatch& batch,
    const MazeSpec& maze,
    int max_steps = 400);

// ============================================================================
// 2. PlanarWalker — Articulated 2D Quadruped / HalfCheetah Locomotion
//    (Clune, Stanley, Pennock & Ofria, 2009 / 2011; Salimans et al., 2017)
//
//    2D rigid-body torso + rear & front 2-link articulated legs (hip + knee)
//    with exact analytical Jacobian transpose J^T F ground contact & Coulomb
//    friction (4 substeps/step, semi-implicit Euler).
//
//    Obs (16D):  [y, sin(th), cos(th), vx/5, vy/5, omega/5,
//                 phi0, dphi0/10, psi0, dpsi0/10, contact0,
//                 phi1, dphi1/10, psi1, dpsi1/10, contact1]
//    Act (4D):   [rear_hip, rear_knee, front_hip, front_knee] joint torques
// ============================================================================

struct PlanarWalkerTrajectory {
  mx::array torso;      // (T, 3) float32: [x, y, theta]
  mx::array joints;     // (T, 4) float32: [phi0, psi0, phi1, psi1]
  mx::array keypoints;  // (T, 6, 2) float32: [hip0, knee0, foot0, hip1, knee1, foot1]
  mx::array contacts;   // (T, 2) float32: [foot0_contact, foot1_contact]
  float distance = 0.0f;
  float total_return = 0.0f;
  int steps = 0;
  bool fell = false;
};

/// Single-dispatch Metal rollout for flat MLP population `(P, num_params)` on PlanarWalker.
/// Returns mean episode return `(P,)` float32.
mx::array planar_walker_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_episodes = 2,
    int max_steps = 400);

/// Single-dispatch Metal rollout for variable-topology NEAT / ES-HyperNEAT `NeatBatch`.
mx::array planar_walker_rollout_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_episodes = 2,
    int max_steps = 400);

PlanarWalkerTrajectory planar_walker_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int max_steps = 400);

PlanarWalkerTrajectory planar_walker_record_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int max_steps = 400);

// ============================================================================
// 3. OctopusArm — Multi-Segment Articulated Robotic Arm / Continuum Reaching
//    (Koutnik, Gomez & Schmidhuber, 2010 DCT Compressed Network Search)
//
//    N-segment (2 <= N <= 16) planar tentacle anchored at (0, 0) with tapering
//    segment inertia and viscous fluid damping reaching target (tx, ty).
//
//    Obs (2*N + 4): [q_0..q_{N-1}, dq_0..dq_{N-1} * 0.2,
//                    tip_x, tip_y, target_x - tip_x, target_y - tip_y]
//    Act (N):       joint muscle torques via tanh
// ============================================================================

struct OctopusArmTrajectory {
  mx::array links;      // (T, N + 1, 2) float32: joint positions from base (0,0) to tip
  mx::array target;     // (2,) float32: [tx, ty]
  float min_dist = 0.0f;
  float final_dist = 0.0f;
  float total_return = 0.0f;
};

/// Single-dispatch Metal rollout for flat MLP population `(P, num_params)` on N-segment OctopusArm.
/// Returns mean episode return `(P,)` float32.
mx::array octopus_arm_rollout_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_segments = 8,
    int num_episodes = 4,
    int max_steps = 200);

/// Single-dispatch Metal rollout for variable-topology NEAT / ES-HyperNEAT `NeatBatch`.
mx::array octopus_arm_rollout_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_segments = 8,
    int num_episodes = 4,
    int max_steps = 200);

OctopusArmTrajectory octopus_arm_record_mlp(
    const mx::array& params,
    const std::vector<int>& layer_sizes,
    const mx::array& rng_key,
    int num_segments = 8,
    int max_steps = 200);

OctopusArmTrajectory octopus_arm_record_neat(
    const NeatBatch& batch,
    const mx::array& rng_key,
    int num_segments = 8,
    int max_steps = 200);

} // namespace mane
