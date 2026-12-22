"""5-Way MAP-Elites Lineage Benchmark & Illumination Animation on Metal GPU:
  1. MAP-Elites (Mouret & Clune, 2015)          — Iso+LineDD
  2. ME-ES      (Colas et al., 2020)            — Fitness + Explore OpenAI-ES emitters
  3. CMA-ME     (Fontaine et al., 2020)         — Improvement / Optimizing / RandomDir CMA-ES
  4. CMA-MAE    (Fontaine & Nikolaidis, 2023)   — Soft-Threshold MAP-Annealing
  5. CMA-MEGA   (Fontaine & Nikolaidis, 2021)   — Differentiable QD Gradient Arborescence

Evaluated head-to-head on the canonical 40-D Shifted Linear Projection Sphere with
non-linear boundary distortion (Fontaine et al. 2020 / 2021 / 2023), then rendered to
``assets/map_elites_lineage.gif``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate the 5-way MAP-Elites lineage.")
    parser.add_argument("--out", type=Path, default=Path("assets/map_elites_lineage.gif"))
    parser.add_argument("--dims", type=int, default=40)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    N = args.dims
    HALF = N // 2
    BOUND = 5.12
    SHIFT = 0.4 * BOUND
    GRID = (30, 30)
    BD_MIN = (-BOUND * 0.88, -BOUND * 0.88)
    BD_MAX = (BOUND * 0.88, BOUND * 0.88)
    BATCH = 96

    def clip_bd(x: mx.array) -> mx.array:
        return mx.where(mx.abs(x) <= BOUND, x, BOUND / (x + mx.where(x >= 0, 1e-6, -1e-6)))

    def eval_single(x: mx.array) -> tuple[mx.array, mx.array]:
        xc = clip_bd(x)
        xs = xc - SHIFT
        fit = mx.maximum(0.0, 100.0 * (1.0 - mx.mean(xs * xs) / (BOUND * BOUND * 2.0)))
        bd = mx.stack([mx.mean(xc[:HALF]), mx.mean(xc[HALF:])])
        return fit, bd

    def eval_batch(X: mx.array) -> tuple[mx.array, mx.array]:
        Xc = clip_bd(X)
        Xs = Xc - SHIFT
        fit = mx.maximum(0.0, 100.0 * (1.0 - mx.mean(Xs * Xs, axis=1) / (BOUND * BOUND * 2.0)))
        bd = mx.stack([mx.mean(Xc[:, :HALF], axis=1), mx.mean(Xc[:, HALF:], axis=1)], axis=1)
        return fit, bd

    algos = [
        (
            "MAP-Elites (2015)",
            "#94a3b8",
            mane.MAPElites(
                N, 2, batch_size=BATCH, grid_shape=GRID, bd_min=BD_MIN, bd_max=BD_MAX,
                init_sigma=0.35, iso_sigma=0.30, line_sigma=0.30, init_batches=2, seed=args.seed,
            ),
        ),
        (
            "ME-ES (2020)",
            "#fb7185",
            mane.MEES(
                N, 2, emitter_types=("fitness", "explore", "explore"), batch_size=BATCH // 3,
                sigma=0.32, lr=0.32, steps_per_restart=18, grid_shape=GRID, bd_min=BD_MIN, bd_max=BD_MAX,
                init_sigma=0.35, novelty_k=15, seed=args.seed,
            ),
        ),
        (
            "CMA-ME (2020)",
            "#fbbf24",
            mane.CMAME(
                N, 2, emitter_types=("improvement", "random_direction", "optimizing"), batch_size=BATCH // 3,
                sigma0=0.75, eig_interval=3, grid_shape=GRID, bd_min=BD_MIN, bd_max=BD_MAX,
                init_sigma=0.35, seed=args.seed,
            ),
        ),
        (
            "CMA-MAE (2023)",
            "#38bdf8",
            mane.CMAMAE(
                N, 2, archive_lr=0.18, threshold_min=0.0,
                emitter_types=("improvement", "improvement", "improvement"), batch_size=BATCH // 3,
                sigma0=0.80, eig_interval=3, grid_shape=GRID, bd_min=BD_MIN, bd_max=BD_MAX,
                init_sigma=0.35, seed=args.seed,
            ),
        ),
        (
            "CMA-MEGA (2021)",
            "#34d399",
            mane.CMAMEGA(
                N, 2, num_emitters=3, batch_size=BATCH // 3, sigma_g=2.4, lr=0.75,
                archive_lr=1.0, grid_shape=GRID, bd_min=BD_MIN, bd_max=BD_MAX,
                init_sigma=0.35, seed=args.seed,
            ),
        ),
    ]

    snap_gens = set(range(1, 16)) | set(range(16, args.iters + 1, 5)) | {args.iters}
    methods_payload = [{"name": name, "color": col, "history": []} for name, col, _ in algos]

    for g in range(1, args.iters + 1):
        for i, (_, _, algo) in enumerate(algos):
            if isinstance(algo, mane.CMAMEGA):
                algo.step(eval_single, batch_eval_fn=eval_batch)
            else:
                s = algo.ask()
                f, bd = eval_batch(s)
                algo.tell(s, bd, f)
            if g in snap_gens:
                methods_payload[i]["history"].append(
                    {
                        "gen": g,
                        "evals": g * BATCH,
                        "fitness_grid": algo.fitness_grid.copy(),
                        "coverage": algo.coverage,
                        "qd_score": algo.qd_score,
                        "best": algo.best_fitness,
                    }
                )

    print(f"All 5 MAP-Elites lineage runs ({args.iters}g × {BATCH} = {args.iters*BATCH:,} evals each) finished in {time.perf_counter()-t0:.2f}s:")
    for (name, _, algo) in algos:
        print(f"  {name:18s} | Cov: {algo.coverage*100:5.1f}% | Filled: {algo.num_filled:3d}/900 | QD: {algo.qd_score:8.1f} | Best: {algo.best_fitness:5.1f}")

    out = viz.animate_map_elites_lineage(
        methods_payload,
        args.out,
        subtitle_prefix=f"{N}-D Shifted Linear Projection Sphere (Fontaine et al. 2020 / 2021 / 2023)",
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
