"""Train & animate all 3 Metal-accelerated paper robot environments side-by-side:
  1. MazeRobot (Lehman & Stanley 2011 / Risi & Stanley 2012) — ES-HyperNEAT
  2. PlanarWalker (Clune & Stanley 2009 / Salimans 2017) — OpenAI-ES
  3. OctopusArm 8-DOF (Koutnik et al. 2010) — OpenAI-ES / DCT
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import mane
from mane import functional as F
from mane import viz


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and animate MANE robot environments.")
    parser.add_argument("--out", type=Path, default=Path("assets/robots_showcase.gif"))
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    # 1. MazeRobot (Medium Maze) — ES-HyperNEAT discovering hidden nodes + sparse wiring
    maze = mane.MazeRobot(preset="medium", max_steps=320)
    in_c, out_c = maze.sensor_coords()
    es_hn = mane.ESHyperNEAT(in_c, out_c, popsize=96, allow_direct_connections=True, seed=7)
    for g in range(1, 51):
        es_hn.tell(maze.evaluate_neat(es_hn.ask()))
        if es_hn.best_fitness > 2.05:
            break
    best_mb = F.es_hyperneat_develop_batch([es_hn.best_genome], in_c, out_c, es_hn.es_config)
    maze_traj = maze.record_neat(best_mb)
    print(f"  [MazeRobot]    ES-HyperNEAT {g}g | reached={maze_traj.reached_goal} (step {maze_traj.goal_step})")

    # 2. PlanarWalker — OpenAI-ES evolving a fast galloping quadruped
    walker = mane.PlanarWalker(max_steps=260)
    w_layers = [16, 24, 4]
    es_w = mane.OpenAIES(F.mlp_num_params(w_layers), popsize=64, sigma=0.2, lr=0.06, seed=4)
    key = mx.random.key(0)
    for _ in range(120):
        key, sk = mx.random.split(key)
        sol = es_w.ask()
        es_w.tell(sol, walker.evaluate_mlp(sol, w_layers, sk, num_episodes=2))
    walker_traj = walker.record_mlp(es_w.mean, w_layers, mx.random.key(99))
    print(f"  [PlanarWalker] OpenAI-ES 120g | dist={walker_traj.distance:.2f}m (fell={walker_traj.fell})")

    # 3. OctopusArm 8-DOF — OpenAI-ES evolving precision tentacle reaching
    arm = mane.OctopusArm(num_segments=8, max_steps=140)
    a_layers = [arm.obs_dim, 32, arm.action_dim]
    es_a = mane.OpenAIES(F.mlp_num_params(a_layers), popsize=64, sigma=0.15, lr=0.05, seed=3)
    key = mx.random.key(11)
    for _ in range(180):
        key, sk = mx.random.split(key)
        sol = es_a.ask()
        es_a.tell(sol, arm.evaluate_mlp(sol, a_layers, sk, num_episodes=8))
    # Pick a clear non-trivial reaching target where the arm locks tightly onto the target
    best_arm_traj = min(
        (arm.record_mlp(es_a.mean, a_layers, mx.random.key(200 + s)) for s in range(10)),
        key=lambda tr: tr.final_dist,
    )
    print(f"  [OctopusArm]   OpenAI-ES 180g | min_dist={best_arm_traj.min_dist:.3f}, final_dist={best_arm_traj.final_dist:.3f}")
    print(f"All 3 robots trained on Metal GPU in {time.perf_counter() - t0:.2f}s!")

    out = viz.animate_robots_showcase(
        maze.spec,
        maze_traj,
        walker_traj,
        best_arm_traj,
        args.out,
        maze_label="ES-HyperNEAT",
        walker_label="OpenAI-ES",
        arm_label="OpenAI-ES",
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
