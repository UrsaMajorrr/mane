"""Evolve ES-HyperNEAT on nonlinear concentric-rings classification & animate quadtree discovery."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def make_concentric_rings(n_per_class: int = 56, seed: int = 7) -> tuple[mx.array, mx.array]:
    """Generate a nonlinear concentric-circles classification dataset in [-1.15, 1.15]^2."""
    rng = np.random.default_rng(seed)
    theta_in = np.linspace(0.0, 2.0 * np.pi, n_per_class, endpoint=False) + rng.normal(0.0, 0.08, n_per_class)
    r_in = rng.uniform(0.08, 0.42, n_per_class)
    x_in = np.stack([r_in * np.cos(theta_in), r_in * np.sin(theta_in)], axis=-1)

    theta_out = np.linspace(0.0, 2.0 * np.pi, n_per_class, endpoint=False) + rng.normal(0.0, 0.08, n_per_class)
    r_out = rng.uniform(0.76, 1.04, n_per_class)
    x_out = np.stack([r_out * np.cos(theta_out), r_out * np.sin(theta_out)], axis=-1)

    x = np.concatenate([x_out, x_in], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n_per_class), np.ones(n_per_class)], axis=0).astype(np.float32)[:, None]
    return mx.array(x), mx.array(y)


def main():
    parser = argparse.ArgumentParser(description="Evolve and animate ES-HyperNEAT quadtree discovery.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/es_hyperneat_evolution.gif"),
        help="Output animation path (.gif or .mp4)",
    )
    parser.add_argument("--gens", type=int, default=140, help="Maximum generations")
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    x_data, y_data = make_concentric_rings(n_per_class=56, seed=7)

    # User specifies ONLY the 2 input coords (y=-1) and 1 output coord (y=+1);
    # ES-HyperNEAT discovers all hidden neurons & sparse wiring via its adaptive quadtree!
    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=2,
        num_outputs=1,
        popsize=160,
        initial_depth=2,
        max_depth=4,
        division_threshold=0.025,
        variance_threshold=0.025,
        band_threshold=0.06,
        iteration_level=2,
        max_hidden_nodes=24,
        allow_direct_connections=False,
        weight_scale=4.5,
        bias_scale=4.5,
        substrate_hidden_activation="tanh",
        substrate_output_activation="sigmoid",
        add_node_rate=0.08,
        add_conn_rate=0.14,
        activation_mutate_rate=0.20,
        target_species=10,
        max_stagnation=60,
        seed=13,
    )

    # Warmup Metal kernel
    mx.eval(es_hn.forward(es_hn.ask(), x_data))

    genomes = []
    accuracies = []
    gen_numbers = []
    t0 = time.perf_counter()

    # Record initial untrained CPPN (Gen 0) for clear before->after contrast
    g0 = es_hn.cppn.population[0]
    p0 = es_hn.forward(es_hn.compile_genome(g0), x_data)
    mx.eval(p0)
    acc0 = 100.0 * float(mx.mean((p0[0] >= 0.5) == (y_data >= 0.5)).item())
    genomes.append(g0)
    accuracies.append(acc0)
    gen_numbers.append(0)

    best_acc = acc0
    for gen in range(1, args.gens + 1):
        batch = es_hn.ask()
        preds = es_hn.forward(batch, x_data)  # (160, 112, 1) on Metal GPU
        mse = mx.mean(mx.square(preds - y_data[None, :, :]), axis=(1, 2))
        fit = 1.0 / (mse + 1e-3)
        es_hn.tell(fit)

        b = es_hn.best_genome
        pb = es_hn.forward(es_hn.compile_genome(b), x_data)
        mx.eval(pb)
        acc = 100.0 * float(mx.mean((pb[0] >= 0.5) == (y_data >= 0.5)).item())
        best_acc = max(best_acc, acc)

        if gen <= 12 or gen % 2 == 0 or acc >= 100.0 or gen == args.gens:
            genomes.append(b)
            accuracies.append(acc)
            gen_numbers.append(gen)

        if gen == 1 or gen % 20 == 0 or acc >= 100.0 or gen == args.gens:
            ph = es_hn.develop_genome(b, record_quadtree=True)
            print(
                f"  Gen {gen:3d} | acc={acc:5.1f}% | fit={es_hn.best_fitness:5.2f} | "
                f"CPPN(H={b.num_hidden:2d}, E={b.num_enabled_connections:2d}) | "
                f"Quadtree Substrate(H={ph.num_hidden:2d}, E={ph.num_connections:3d}, quads={len(ph.quad_rects):3d})"
            )
        if acc >= 100.0 and gen >= 30:
            break

    dt = time.perf_counter() - t0
    print(f"Evolved {gen_numbers[-1]} gens in {dt:.2f}s (best acc={best_acc:.1f}%)")

    # Downsample gracefully if needed to keep GIF crisp & compact (~45 frames)
    if len(genomes) > 48:
        idxs = np.linspace(0, len(genomes) - 1, 48, dtype=int)
        genomes = [genomes[i] for i in idxs]
        accuracies = [accuracies[i] for i in idxs]
        gen_numbers = [gen_numbers[i] for i in idxs]

    out = viz.animate_es_hyperneat_evolution(
        genomes,
        accuracies,
        es_hn.input_coords,
        es_hn.output_coords,
        es_hn.es_config,
        x_data,
        y_data,
        args.out,
        gen_numbers=gen_numbers,
        title="MANE — ES-HyperNEAT: Adaptive Quadtree Hidden-Neuron Discovery",
        fps=8,
        dpi=98,
        hold_end_frames=14,
    )
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
