"""Evolve a standalone RGB CPPN to recreate a geometric emblem & benchmark 1024x1024 Metal rendering."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def make_geometric_emblem(size: int) -> mx.array:
    """Create a rich, bilaterally symmetric Picbreeder-style RGB emblem target in [0, 1]."""
    xs = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    r = np.sqrt(xx * xx + yy * yy)

    # Golden glowing sun core + cyan petal/ring wave + deep indigo vignette
    sun = np.exp(-((r / 0.34) ** 2))
    ring = np.exp(-(((r - 0.68) / 0.10) ** 2))
    wings = np.exp(-(((np.abs(xx) - 0.48) / 0.22) ** 2 + ((yy + 0.15 * np.cos(3.0 * xx)) / 0.38) ** 2))
    ripple = 0.5 + 0.5 * np.sin(np.pi * (2.0 * r - 0.4 * np.abs(xx)))

    red = np.clip(0.98 * sun + 0.85 * wings * (0.4 + 0.6 * ripple) + 0.08, 0.0, 1.0)
    green = np.clip(0.82 * sun + 0.78 * ring + 0.22 * wings + 0.06, 0.0, 1.0)
    blue = np.clip(0.18 * sun + 0.96 * ring + 0.55 * wings * (1.0 - sun) + 0.16, 0.0, 1.0)
    return mx.array(np.stack([red, green, blue], axis=-1).astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description="Evolve and animate a standalone RGB CPPN on Metal GPU.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/cppn_evolution.gif"),
        help="Output animation path (.gif or .mp4)",
    )
    parser.add_argument("--gens", type=int, default=3500, help="Number of generations")
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    train_size = 40
    target_train = make_geometric_emblem(train_size)
    target_hires = make_geometric_emblem(192)

    base_power = 0.35
    cppn = mane.CPPN(
        channels=3,
        popsize=384,
        include_radius=True,
        output_activation="sigmoid",
        allowed_activations=("sin", "cos", "gaussian", "abs", "tanh", "square", "hat", "identity"),
        max_nodes=80,
        max_conns=384,
        add_node_rate=0.07,
        add_conn_rate=0.14,
        weight_mutate_rate=0.40,
        weight_perturb_rate=0.97,
        bias_mutate_rate=0.40,
        weight_mutate_power=base_power,
        bias_mutate_power=base_power,
        weight_clamp=16.0,
        bias_clamp=16.0,
        activation_mutate_rate=0.12,
        crossover_rate=0.45,
        target_species=12,
        compat_threshold=1.5,
        compat_step=0.1,
        max_stagnation=80,
        seed=13,
    )

    # Warmup
    mx.eval(cppn.render(cppn.ask(), train_size, train_size))

    genomes = []
    fitnesses = []
    gen_numbers = []
    # Logarithmic + uniform frame sampling so early structural breakthroughs and late polish are both clear
    sample_gens = sorted(
        {1, 2, 4, 8, 15, 25, 40, 60, 90, 130, 180, 250}
        | set(range(350, args.gens + 1, max(1, (args.gens - 350) // 36)))
        | {args.gens}
    )
    sample_set = {g for g in sample_gens if 1 <= g <= args.gens}
    t0 = time.perf_counter()

    for gen in range(1, args.gens + 1):
        # Pure NEAT cosine annealing of mutation power & late structural rate for fine convergence
        frac = gen / args.gens
        p_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        cppn.config.weight_mutate_power = base_power * p_scale
        cppn.config.bias_mutate_power = base_power * p_scale
        if frac > 0.75:
            cppn.config.add_node_rate = 0.02
            cppn.config.add_conn_rate = 0.06
            cppn.config.activation_mutate_rate = 0.03

        batch = cppn.ask()
        imgs = cppn.render(batch, train_size, train_size)  # (384, 40, 40, 3) on Metal GPU
        mse = mx.mean(mx.square(imgs - target_train[None, :, :, :]), axis=(1, 2, 3))
        # Inverse-MSE fitness gives sharp selection pressure as error shrinks!
        fit = 1.0 / (mse + 1e-4)
        cppn.tell(fit)

        b = cppn.best_genome
        best_mse = max(1e-7, (1.0 / cppn.best_fitness) - 1e-4)
        best_psnr = -10.0 * math.log10(best_mse)
        if gen in sample_set:
            genomes.append(b)
            fitnesses.append(best_psnr)
            gen_numbers.append(gen)
        if gen == 1 or gen % 500 == 0 or gen == args.gens:
            print(
                f"  Gen {gen:4d} | PSNR={best_psnr:5.2f} dB (MSE={best_mse:.5f}) | "
                f"species={cppn.num_species:2d} | CPPN(H={b.num_hidden:2d}, E={b.num_enabled_connections:3d})"
            )

    dt = time.perf_counter() - t0
    px_per_sec = (args.gens * 384 * train_size * train_size) / dt
    print(f"Evolved {args.gens} gens in {dt:.2f}s ({px_per_sec / 1e6:.1f}M pixels/sec)")

    # Benchmark infinite-resolution 1024x1024 (1.05M pixel) render of the evolved CPPN!
    best = cppn.best_genome
    mx.eval(cppn.render_genome(best, 1024, 1024))
    t_hr = time.perf_counter()
    for _ in range(10):
        hi = cppn.render_genome(best, 1024, 1024)
        mx.eval(hi)
    hr_ms = (time.perf_counter() - t_hr) / 10 * 1e3
    print(f"1024×1024 RGB render: {hr_ms:.2f} ms ({(1024 * 1024) / (hr_ms / 1e3) / 1e6:.1f}M px/sec)")

    out = viz.animate_cppn_evolution(
        genomes,
        fitnesses,
        cppn.config,
        args.out,
        target_image=target_hires,
        gen_numbers=gen_numbers,
        metric_fmt="PSNR={:.2f} dB",
        render_size=(192, 192),
        title="MANE — Standalone RGB CPPN Evolution (Trained 40×40 → Rendered 192×192)",
        fps=10,
        dpi=96,
        hold_end_frames=14,
    )
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
