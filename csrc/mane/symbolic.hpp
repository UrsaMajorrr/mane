#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace mane {

// A single node in a Typed Expression DAG over 2D ARC grids.
// Node 0 is always the input grid `x`. Node i (1-indexed in execution) references
// arg0 (and arg1 for binary ops with op_id >= 30) in [0, i - 1].
struct DagNode {
  int op_id = 0;
  int arg0 = 0;
  int arg1 = 0;
};

struct DagEvalResult {
  bool exact_match = false;
  float cell_fitness = 0.0f;
  uint64_t semantic_hash = 0;
  float bd0 = 0.0f;
  float bd1 = 0.0f;
  int length = 0;
  std::array<float, 16> features{};  // Size-invariant relational features phi(cur, tgt)
};

// Canonical names of all 36 ARC DAG primitives:
//   0..29 = Unary grid transforms
//  30..35 = Binary grid recombinations (overlay, diff, mask_intersect, hconcat, vconcat, recolor_with_dom)
std::vector<std::string> symbolic_primitive_names();

// Semantic op-family grouping (8 families -> list of primitive IDs) for NEAT pruning gates.
std::vector<std::vector<int>> symbolic_op_families();

// Human-readable names of the 8 semantic op families.
std::vector<std::string> symbolic_family_names();

// Execute a Typed Expression DAG on a single 2D int32 grid, returning the final node's grid.
mx::array symbolic_dag_exec(
    const mx::array& grid,
    const std::vector<DagNode>& nodes);

// Execute a Typed Expression DAG and return all intermediate grids [x, n1, n2, ..., nL].
std::vector<mx::array> symbolic_dag_trace(
    const mx::array& grid,
    const std::vector<DagNode>& nodes);

// Format a Typed Expression DAG into a concise, human-readable symbolic expression string.
std::string symbolic_dag_to_string(const std::vector<DagNode>& nodes);

// High-throughput C++20 batch evaluator for discrete Typed Expression DAGs across all training pairs.
std::vector<DagEvalResult> symbolic_dag_eval_batch(
    const std::vector<mx::array>& train_inputs,
    const std::vector<mx::array>& train_outputs,
    const std::vector<std::vector<DagNode>>& programs);

} // namespace mane
