"""Benchmark & animate MANE NEAT on XOR (structural emergence) and CartPole-v1 (Metal GPU)."""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx

import mane
from mane import viz


def run_xor(animate: bool = True):
    print("=== NEAT on XOR (Structural Topology Emergence) ===")
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y = mx.array([[0.0], [1.0], [1.0], [0.0]], dtype=mx.float32)

    neat = mane.NEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=150,
        hidden_activation="sigmoid",
        output_activation="sigmoid",
        add_node_rate=0.05,
        add_conn_rate=0.08,
        compat_threshold=2.5,
        target_species=6,
        seed=42,
    )

    genomes = []
    fits = []
    t0 = time.perf_counter()

    for gen in range(1, 151):
        batch = neat.ask()
        preds = neat.forward(batch, x)
        err = mx.sum(mx.abs(preds - y), axis=(1, 2))
        fitness = mx.square(mx.maximum(0.0, 4.0 - err))
        neat.tell(fitness)
        genomes.append(neat.best_genome)
        fits.append(neat.best_fitness)

        if gen == 1 or gen % 15 == 0 or neat.best_fitness >= 15.5:
            b = neat.best_genome
            print(
                f"  Gen {gen:3d} | best={neat.best_fitness:6.3f}/16 | species={neat.num_species:2d} | "
                f"hidden={b.num_hidden} | conns={b.num_enabled_connections}"
            )
        if neat.best_fitness >= 15.5:
            break

    dt = time.perf_counter() - t0
    best_preds = neat.forward(neat.compile_genome(neat.best_genome), x)[0, :, 0]
    mx.eval(best_preds)
    print(f"  Solved in {dt * 1000:.1f} ms | preds={[round(float(v), 3) for v in best_preds.tolist()]}")

    if animate:
        out = viz.animate_neat_evolution(
            genomes,
            fits,
            Path("animations/neat_xor.gif"),
            input_labels=["x1", "x2"],
            output_labels=["XOR"],
            title="MANE — NEAT Topology Emergence on XOR",
            fps=10,
        )
        print(f"  Saved topology animation: {out}")


def run_cartpole():
    print("\n=== NEAT on CartPole-v1 (Single-Dispatch Metal CSR Rollout) ===")
    popsize = 256
    num_episodes = 4
    neat = mane.NEAT(
        num_inputs=4,
        num_outputs=2,
        popsize=popsize,
        hidden_activation="tanh",
        output_activation="identity",
        add_node_rate=0.05,
        add_conn_rate=0.08,
        target_species=8,
        seed=7,
    )
    rng = mx.random.key(0)
    total_env_steps = 0
    t0 = time.perf_counter()

    for gen in range(1, 26):
        rng, key = mx.random.split(rng)
        batch = neat.ask()
        fitness = neat.cartpole_rollout(batch, key, num_episodes=num_episodes, max_steps=500)
        mx.eval(fitness)
        mean_fit = float(mx.mean(fitness).item())
        total_env_steps += int(mx.sum(fitness).item() * num_episodes)
        neat.tell(fitness)

        if gen == 1 or gen % 5 == 0 or neat.best_fitness >= 500.0:
            b = neat.best_genome
            print(
                f"  Gen {gen:2d} | mean={mean_fit:6.1f} | best={neat.best_fitness:5.1f} | "
                f"species={neat.num_species:2d} | hidden={b.num_hidden} | conns={b.num_enabled_connections}"
            )
        if mean_fit >= 480.0:
            break

    dt = time.perf_counter() - t0
    print(f"  Done in {dt:.3f}s ({total_env_steps / dt / 1e6:.2f}M env steps/sec)")


if __name__ == "__main__":
    print(f"Device: {mx.default_device()}\n")
    run_xor(animate=True)
    run_cartpole()
