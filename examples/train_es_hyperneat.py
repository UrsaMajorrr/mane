"""Train ES-HyperNEAT (Risi & Stanley, 2010/2012) on non-linear 2D classification & CartPole-v1."""

from __future__ import annotations

import time
import mlx.core as mx
import mane


def run_xor_demo():
    print("=== 1. ES-HyperNEAT on XOR (Direct I/O Disabled — Must Discover Hidden Neurons) ===")
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y = mx.array([[0.0], [1.0], [1.0], [0.0]], dtype=mx.float32)

    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=2,
        num_outputs=1,
        popsize=128,
        initial_depth=2,
        max_depth=3,
        division_threshold=0.03,
        band_threshold=0.15,
        max_hidden_nodes=16,
        allow_direct_connections=False,
        substrate_hidden_activation="tanh",
        substrate_output_activation="sigmoid",
        add_node_rate=0.06,
        add_conn_rate=0.10,
        seed=42,
    )

    t0 = time.perf_counter()
    for gen in range(1, 81):
        batch = es_hn.ask()
        preds = es_hn.forward(batch, x)
        err = mx.sum(mx.abs(preds - y), axis=(1, 2))
        fit = mx.square(mx.maximum(0.0, 4.0 - err))
        es_hn.tell(fit)
        if gen == 1 or gen % 20 == 0 or es_hn.best_fitness >= 15.5:
            p = es_hn.develop_genome(es_hn.best_genome, record_quadtree=True)
            print(
                f"  Gen {gen:3d} | fit={es_hn.best_fitness:5.2f}/16.0 | "
                f"CPPN(H={es_hn.best_genome.num_hidden}, E={es_hn.best_genome.num_enabled_connections}) | "
                f"Discovered Substrate(H={p.num_hidden}, E={p.num_connections}, quads={len(p.quad_rects)})"
            )
            if es_hn.best_fitness >= 15.5:
                break
    print(f"  Completed in {time.perf_counter() - t0:.2f}s\n")


def run_cartpole_demo():
    print("=== 2. ES-HyperNEAT on CartPole-v1 (Single-Dispatch Metal CSR Rollout) ===")
    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=4,
        num_outputs=2,
        popsize=128,
        initial_depth=2,
        max_depth=3,
        division_threshold=0.03,
        band_threshold=0.15,
        max_hidden_nodes=32,
        seed=7,
    )
    rng = mx.random.key(0)
    # Warmup
    mx.eval(es_hn.cartpole_rollout(es_hn.ask(), rng, num_episodes=4, max_steps=500))

    t0 = time.perf_counter()
    solved_gen = None
    for gen in range(1, 31):
        rng, key = mx.random.split(rng)
        batch = es_hn.ask()
        returns = es_hn.cartpole_rollout(batch, key, num_episodes=4, max_steps=500)
        es_hn.tell(returns)
        if gen == 1 or gen % 5 == 0 or es_hn.best_fitness >= 500.0:
            p = es_hn.develop_genome(es_hn.best_genome, record_quadtree=True)
            print(
                f"  Gen {gen:2d} | best={es_hn.best_fitness:5.1f}/500 | species={es_hn.num_species:2d} | "
                f"CPPN(H={es_hn.best_genome.num_hidden}, E={es_hn.best_genome.num_enabled_connections}) | "
                f"Substrate(H={p.num_hidden}, E={p.num_connections}, quads={len(p.quad_rects)})"
            )
            if es_hn.best_fitness >= 500.0:
                solved_gen = gen
                break

    dt = time.perf_counter() - t0
    gens_run = solved_gen or 30
    print(f"  Solved in {gens_run} gens ({dt:.2f}s on {mx.default_device()})")


if __name__ == "__main__":
    print(f"Device: {mx.default_device()}\n")
    run_xor_demo()
    run_cartpole_demo()
