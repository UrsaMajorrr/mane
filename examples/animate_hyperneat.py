"""Stanley (2009) HyperNEAT Big-Box vs Small-Box Visual Discrimination & Zero-Shot 16x16 Animation."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def make_big_vs_small_dataset(grid_size: int, num_samples: int, seed: int = 0):
    """Place one BIG target box (3x3 at 11x11, 5x5 at 16x16) and one SMALL distractor box (1x1 / 2x2)."""
    rng = np.random.default_rng(seed)
    big_r = max(1, grid_size // 7)     # 11x11 -> radius 1 (3x3), 16x16 -> radius 2 (5x5)
    small_r = 0 if grid_size <= 11 else 0  # 1x1 bright distractor pixel!
    imgs, centers = [], []
    coords = np.asarray(
        [[x, y] for y in np.linspace(-1, 1, grid_size) for x in np.linspace(-1, 1, grid_size)],
        dtype=np.float32,
    )
    soft_targets = []

    for _ in range(num_samples):
        by = int(rng.integers(big_r, grid_size - big_r))
        bx = int(rng.integers(big_r, grid_size - big_r))
        # Pick distractor well separated from big box
        while True:
            sy = int(rng.integers(small_r, grid_size - small_r))
            sx = int(rng.integers(small_r, grid_size - small_r))
            if abs(sy - by) > big_r + 2 or abs(sx - bx) > big_r + 2:
                break

        img = np.zeros((grid_size, grid_size), dtype=np.float32)
        img[by - big_r : by + big_r + 1, bx - big_r : bx + big_r + 1] = 1.0
        img[sy - small_r : sy + small_r + 1, sx - small_r : sx + small_r + 1] = 1.0
        imgs.append(img.ravel())
        c_idx = by * grid_size + bx
        centers.append(c_idx)

        d2 = np.sum((coords - coords[c_idx][None, :]) ** 2, axis=-1)
        soft_targets.append(np.exp(-d2 / 0.08).astype(np.float32))

    return (
        mx.array(np.stack(imgs, axis=0)),
        mx.array(np.array(centers, dtype=np.int32)),
        mx.array(np.stack(soft_targets, axis=0)),
    )


def main():
    parser = argparse.ArgumentParser(description="Animate HyperNEAT Big-vs-Small visual discrimination.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/hyperneat_evolution.gif"),
        help="Output animation path (.gif or .mp4)",
    )
    parser.add_argument("--gens", type=int, default=45, help="Number of generations")
    args = parser.parse_args()

    # Evolve on 11x11 retina -> 11x11 output (14,762 substrate weights!)
    sub_11 = mane.Substrate.grid_2d([(11, 11), (11, 11)], weight_threshold=0.2, weight_scale=3.0)
    x11, t11, y11_soft = make_big_vs_small_dataset(11, num_samples=28, seed=0)

    hn = mane.HyperNEAT(
        sub_11,
        popsize=128,
        add_node_rate=0.08,
        add_conn_rate=0.12,
        activation_mutate_rate=0.20,
        target_species=8,
        seed=17,
    )

    genomes = []
    fitnesses = []
    for gen in range(1, args.gens + 1):
        params = hn.ask()  # (128, 14762) decoded in ONE Metal launch!
        logits = hn.forward(params, x11, output_activation="tanh")
        preds = mx.argmax(logits, axis=-1)
        acc = mx.mean((preds == t11[None, :]).astype(mx.float32), axis=1)
        mse = mx.mean(mx.square(logits - y11_soft[None, :, :]), axis=(1, 2))
        fit = acc - 0.6 * mse
        mx.eval(acc, fit)
        hn.tell(fit)

        b = hn.best_genome
        genomes.append(b)
        fitnesses.append(hn.best_fitness)
        if gen == 1 or gen % 10 == 0 or gen == args.gens:
            print(
                f"Gen {gen:2d} | max_acc={float(mx.max(acc).item()) * 100:5.1f}% | "
                f"best_fit={hn.best_fitness:+.4f} | CPPN(H={b.num_hidden}, E={b.num_enabled_connections})"
            )

    # Render live ZERO-SHOT 16x16 (65,792-weight!) probe showing Big Box vs Small Distractor!
    sub_16 = mane.Substrate.grid_2d(
        [(16, 16), (16, 16)], weight_threshold=0.2, weight_scale=3.0 * (121.0 / 256.0)
    )
    probe = np.zeros((16, 16), dtype=np.float32)
    ty, tx, tr = 5, 11, 2   # Big 5x5 target box
    dy, dx, dr = 12, 4, 0   # Small 1x1 distractor box
    probe[ty - tr : ty + tr + 1, tx - tr : tx + tr + 1] = 1.0
    probe[dy - dr : dy + dr + 1, dx - dr : dx + dr + 1] = 1.0

    out = viz.animate_hyperneat_evolution(
        genomes,
        fitnesses,
        hn.cppn.config,
        sub_16,
        mx.array(probe.ravel()),
        (16, 16),
        args.out,
        target_box=(ty, tx, tr),
        distractor_box=(dy, dx, dr),
        title="MANE — HyperNEAT: Big-Box vs Small-Box (Trained 11×11 → Zero-Shot 16×16)",
        fps=7,
        dpi=108,
        hold_end_frames=14,
    )
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
