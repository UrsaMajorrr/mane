"""Generate 2D landscape optimization animations with MANE (single-strategy & 4-way race)."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx

import mane
from mane import viz


def main():
    parser = argparse.ArgumentParser(description="Animate MANE 2D black-box optimizations.")
    parser.add_argument("--out-dir", type=Path, default=Path("animations"), help="Output directory")
    parser.add_argument("--format", choices=["gif", "mp4"], default="gif", help="Output animation format")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    ext = args.format
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CMA-ES solo deep-dive on 2D Rosenbrock banana valley (shows rotating covariance ellipse!)
    print("Rendering CMA-ES on 2D Rosenbrock...")
    cma = mane.CMAES(num_dims=2, popsize=32, sigma=0.6, seed=4, init_mean=mx.array([-1.6, 1.8]))
    hist_cma = viz.record_2d_optimization(cma, mane.rosenbrock, generations=80, name="CMA-ES")
    p1 = viz.animate_2d_landscape(
        hist_cma,
        mane.rosenbrock,
        out_dir / f"cmaes_rosenbrock.{ext}",
        xlim=(-2.4, 2.4),
        ylim=(-1.2, 3.2),
        optimum=(1.0, 1.0),
        title="MANE — CMA-ES on 2D Rosenbrock Valley",
        fps=16,
    )
    print(f"  Saved {p1}")

    # 2. 4-way race on 2D Rosenbrock
    print("Rendering 4-way strategy race on 2D Rosenbrock...")
    start = mx.array([-1.6, 1.8])
    race_rb = [
        viz.record_2d_optimization(
            mane.SimpleGA(2, popsize=32, sigma=0.22, sigma_decay=0.985, elite_ratio=0.25, seed=4, init_mean=start),
            mane.rosenbrock,
            generations=90,
            name="SimpleGA",
        ),
        viz.record_2d_optimization(
            mane.OpenAIES(2, popsize=32, sigma=0.2, sigma_decay=0.99, lr=0.12, seed=4, init_mean=start),
            mane.rosenbrock,
            generations=90,
            name="OpenAI-ES",
        ),
        viz.record_2d_optimization(
            mane.SNES(2, popsize=32, sigma=0.5, seed=4, init_mean=start),
            mane.rosenbrock,
            generations=90,
            name="SNES",
        ),
        viz.record_2d_optimization(
            mane.CMAES(2, popsize=32, sigma=0.6, seed=4, init_mean=start),
            mane.rosenbrock,
            generations=90,
            name="CMA-ES",
        ),
    ]
    p2 = viz.animate_2d_comparison(
        race_rb,
        mane.rosenbrock,
        out_dir / f"race_rosenbrock.{ext}",
        xlim=(-2.4, 2.4),
        ylim=(-1.2, 3.2),
        optimum=(1.0, 1.0),
        title="MANE — 2D Rosenbrock Strategy Race",
        fps=16,
    )
    print(f"  Saved {p2}")

    # 3. 4-way race on multimodal 2D Rastrigin
    print("Rendering 4-way strategy race on 2D Rastrigin...")
    start_ra = mx.array([2.4, -2.3])
    race_ra = [
        viz.record_2d_optimization(
            mane.SimpleGA(2, popsize=48, sigma=0.45, sigma_decay=0.975, elite_ratio=0.25, seed=2, init_mean=start_ra),
            mane.rastrigin,
            generations=80,
            name="SimpleGA",
        ),
        viz.record_2d_optimization(
            mane.OpenAIES(2, popsize=48, sigma=0.45, sigma_decay=0.985, lr=0.18, seed=2, init_mean=start_ra),
            mane.rastrigin,
            generations=80,
            name="OpenAI-ES",
        ),
        viz.record_2d_optimization(
            mane.SNES(2, popsize=48, sigma=0.8, seed=2, init_mean=start_ra),
            mane.rastrigin,
            generations=80,
            name="SNES",
        ),
        viz.record_2d_optimization(
            mane.CMAES(2, popsize=48, sigma=0.9, seed=2, init_mean=start_ra),
            mane.rastrigin,
            generations=80,
            name="CMA-ES",
        ),
    ]
    p3 = viz.animate_2d_comparison(
        race_ra,
        mane.rastrigin,
        out_dir / f"race_rastrigin.{ext}",
        xlim=(-3.5, 3.5),
        ylim=(-3.5, 3.5),
        optimum=(0.0, 0.0),
        title="MANE — 2D Rastrigin Strategy Race",
        fps=16,
    )
    print(f"  Saved {p3}")


if __name__ == "__main__":
    main()
