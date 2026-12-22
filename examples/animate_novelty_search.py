"""Lehman & Stanley (2011) Hard Maze: Objective-Based NEAT vs. Pure Novelty Search.

Trains both Objective-Based NEAT and Pure Novelty Search (zero goal fitness!) head-to-head
on the deceptive Hard Maze using MANE's fused Metal maze rollout and single-dispatch Metal
k-NN novelty kernels, then renders a side-by-side evolution + champion-replay animation to
``assets/novelty_search_maze.gif``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def _update_coverage(visited: set[tuple[int, int]], xy: np.ndarray, bins: int = 16) -> float:
    gx = np.clip((xy[:, 0] * bins).astype(np.int32), 0, bins - 1)
    gy = np.clip((xy[:, 1] * bins).astype(np.int32), 0, bins - 1)
    for x_i, y_i in zip(gx.tolist(), gy.tolist()):
        visited.add((x_i, y_i))
    return 100.0 * len(visited) / float(bins * bins)


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate Novelty Search vs Objective NEAT on Hard Maze.")
    parser.add_argument("--out", type=Path, default=Path("assets/novelty_search_maze.gif"))
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--max-gens", type=int, default=65)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    maze = mane.MazeRobot(preset="hard", max_steps=400)
    gx, gy = float(maze.spec.goal_x), float(maze.spec.goal_y)

    neat_obj = mane.NEAT(
        num_inputs=10,
        num_outputs=2,
        popsize=128,
        weight_mutate_power=0.8,
        bias_mutate_power=0.8,
        add_node_rate=0.05,
        add_conn_rate=0.08,
        target_species=8,
        seed=args.seed,
    )
    neat_nov = mane.NEAT(
        num_inputs=10,
        num_outputs=2,
        popsize=128,
        weight_mutate_power=0.8,
        bias_mutate_power=0.8,
        add_node_rate=0.05,
        add_conn_rate=0.08,
        target_species=8,
        seed=args.seed,
    )
    ns = mane.NoveltySearch(
        neat_nov,
        descriptor_dim=2,
        mode="novelty",
        k=15,
        threshold_init=0.03,
        max_add_per_gen=6,
        seed=args.seed,
    )

    obj_hist: list[dict] = []
    nov_hist: list[dict] = []
    obj_visited: set[tuple[int, int]] = set()
    nov_visited: set[tuple[int, int]] = set()
    obj_best_d = 1.0
    nov_best_d = 1.0
    nov_solved_gen: int | None = None

    for gen in range(1, args.max_gens + 1):
        # 1. Objective-Based NEAT step
        o_fit, o_xy = maze.evaluate_neat(neat_obj.ask(), return_final_xy=True)
        neat_obj.tell(o_fit)
        o_xy_np = np.asarray(o_xy, dtype=np.float32)
        o_min_d = float(np.min(np.hypot(o_xy_np[:, 0] - gx, o_xy_np[:, 1] - gy)))
        obj_best_d = min(obj_best_d, o_min_d)
        o_cov = _update_coverage(obj_visited, o_xy_np)
        obj_hist.append(
            {
                "gen": gen,
                "pop_xy": o_xy_np,
                "archive_xy": np.zeros((0, 2), dtype=np.float32),
                "best_dist": obj_best_d,
                "coverage": o_cov,
                "solved": neat_obj.best_fitness > 1.8,
            }
        )

        # 2. Pure Novelty Search step (uses ONLY final_xy novelty for selection!)
        n_fit, n_xy = maze.evaluate_neat(ns.ask(), return_final_xy=True)
        ns.tell(n_xy, objective=n_fit)
        n_xy_np = np.asarray(n_xy, dtype=np.float32)
        n_arc_np = np.asarray(ns.archive.descriptors, dtype=np.float32)
        n_min_d = float(np.min(np.hypot(n_xy_np[:, 0] - gx, n_xy_np[:, 1] - gy)))
        nov_best_d = min(nov_best_d, n_min_d)
        n_cov = _update_coverage(nov_visited, n_xy_np)
        n_solved = ns.best_objective > 1.8
        nov_hist.append(
            {
                "gen": gen,
                "pop_xy": n_xy_np,
                "archive_xy": n_arc_np,
                "best_dist": nov_best_d,
                "coverage": n_cov,
                "solved": n_solved,
            }
        )
        if n_solved and nov_solved_gen is None:
            nov_solved_gen = gen
            # Run 3 more generations past discovery so viewers see the victory settle
        if nov_solved_gen is not None and gen >= nov_solved_gen + 3 and gen >= 24:
            break

    obj_best_traj = maze.record_neat(neat_obj.compile_genome(neat_obj.best_genome))
    nov_best_traj = maze.record_neat(neat_nov.compile_genome(ns.best_solution))

    print(
        f"Evolution finished in {time.perf_counter() - t0:.2f}s ({len(nov_hist)} gens):\n"
        f"  Objective NEAT : reached={obj_best_traj.reached_goal}, best_dist={obj_best_d:.3f}, cov={obj_hist[-1]['coverage']:.1f}%\n"
        f"  Pure Novelty   : reached={nov_best_traj.reached_goal} (gen {nov_solved_gen}, step {nov_best_traj.goal_step}), "
        f"archive={ns.archive.size}, cov={nov_hist[-1]['coverage']:.1f}%"
    )

    out = viz.animate_novelty_search_maze(
        maze.spec,
        obj_hist,
        nov_hist,
        obj_best_traj,
        nov_best_traj,
        args.out,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
