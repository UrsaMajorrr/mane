"""Evolve CartPole-v1 on Apple Silicon GPU and animate milestone generations side-by-side."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx

import mane
from mane import functional as F
from mane import viz


def main():
    parser = argparse.ArgumentParser(description="Animate CartPole-v1 neuroevolution milestones.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("animations/cartpole_evolution.gif"),
        help="Output GIF or MP4 path",
    )
    args = parser.parse_args()

    layer_sizes = [4, 32, 2]
    num_params = F.mlp_num_params(layer_sizes)
    es = mane.OpenAIES(
        num_dims=num_params,
        popsize=128,
        sigma=0.2,
        sigma_decay=0.99,
        lr=0.1,
        seed=42,
    )
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)
    eval_episode_key = mx.random.key(1234)

    milestones = {1, 5, 12, 21}
    trajectories = []

    for gen in range(1, 22):
        rng, key = mx.random.split(rng)
        pop = es.ask()
        fit = env.evaluate_mlp(pop, layer_sizes, key, num_episodes=4)
        es.tell(pop, fit)
        mx.eval(es.state, fit)

        if gen in milestones:
            # Record current population mean policy (or best policy at gen 21) on the same seed
            genome = es.best_params if gen == 21 else es.mean
            traj = viz.record_cartpole_episode(
                genome,
                layer_sizes,
                eval_episode_key,
                max_steps=500,
                label=f"Gen {gen}",
            )
            print(f"Captured Gen {gen:2d} trajectory: return={traj.total_reward:.0f}")
            trajectories.append(traj)

    out_path = viz.animate_cartpole_evolution(
        trajectories,
        args.out,
        title="MANE — CartPole-v1 Neuroevolution (OpenAI-ES on Metal GPU)",
        fps=30,
        step_stride=2,
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
