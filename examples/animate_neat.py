"""Evolve a NEAT network on a 2D nonlinear classification task and animate its growth."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def make_concentric_circles(n_per_class: int = 40, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    # Inner ring (class 1) and outer ring (class 0) — impossible for a linear network!
    theta_in = rng.uniform(0, 2 * np.pi, size=n_per_class)
    r_in = rng.normal(0.32, 0.08, size=n_per_class).clip(0.05, 0.55)
    x_in = np.stack([r_in * np.cos(theta_in), r_in * np.sin(theta_in)], axis=-1)

    theta_out = rng.uniform(0, 2 * np.pi, size=n_per_class)
    r_out = rng.normal(1.02, 0.09, size=n_per_class).clip(0.78, 1.25)
    x_out = np.stack([r_out * np.cos(theta_out), r_out * np.sin(theta_out)], axis=-1)

    x = np.concatenate([x_in, x_out], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n_per_class), np.zeros(n_per_class)], axis=0).astype(np.float32)
    return mx.array(x), mx.array(y[:, None])


def main():
    parser = argparse.ArgumentParser(description="Animate NEAT topology & decision-boundary evolution.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/neat_evolution.gif"),
        help="Output animation path (.gif or .mp4)",
    )
    parser.add_argument("--max-gens", type=int, default=110, help="Maximum generations to evolve")
    args = parser.parse_args()

    x, y = make_concentric_circles(n_per_class=40, seed=42)

    neat = mane.NEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=180,
        hidden_activation="tanh",
        output_activation="sigmoid",
        add_node_rate=0.06,
        add_conn_rate=0.10,
        weight_mutate_power=0.45,
        compat_threshold=2.4,
        target_species=8,
        seed=11,
    )

    genomes = []
    fitnesses = []
    species_counts = []

    for gen in range(1, args.max_gens + 1):
        batch = neat.ask()
        preds = neat.forward(batch, x)  # (P, N, 1)
        # Binary accuracy + smooth Brier score reward in [0, 1]
        mse = mx.mean(mx.square(preds - y), axis=(1, 2))
        fitness = 1.0 - mse
        neat.tell(fitness)

        best = neat.best_genome
        genomes.append(best)
        fitnesses.append(neat.best_fitness)
        species_counts.append(neat.num_species)

        if gen == 1 or gen % 10 == 0 or neat.best_fitness >= 0.992:
            print(
                f"Gen {gen:3d} | best={neat.best_fitness:.4f} | species={neat.num_species:2d} | "
                f"hidden={best.num_hidden} | conns={best.num_enabled_connections}"
            )
        if neat.best_fitness >= 0.992 and best.num_hidden >= 3:
            break

    out = viz.animate_neat_decision_evolution(
        genomes,
        fitnesses,
        species_counts,
        neat.config,
        x,
        y,
        args.out,
        xlim=(-1.4, 1.4),
        ylim=(-1.4, 1.4),
        input_labels=("x1", "x2"),
        output_labels=("cls",),
        title="MANE — NEAT Structural & Decision-Boundary Evolution (Concentric Circles)",
        fps=9,
        dpi=105,
        grid_resolution=68,
        hold_end_frames=14,
    )
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
