"""Benchmark MANE HyperNEAT: 8x8 -> 16x16 zero-shot visual target scaling & CartPole-v1."""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

import mane


def make_visual_target(grid_size: int, num_samples: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    rad = max(1, grid_size // 8)
    imgs, centers = [], []
    for _ in range(num_samples):
        cy = int(rng.integers(rad, grid_size - rad))
        cx = int(rng.integers(rad, grid_size - rad))
        img = np.zeros((grid_size, grid_size), dtype=np.float32)
        img[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = 1.0
        imgs.append(img.ravel())
        centers.append(cy * grid_size + cx)
    return mx.array(np.stack(imgs, axis=0)), mx.array(np.array(centers, dtype=np.int32))


def run_visual_target_scaling():
    print("=== HyperNEAT Visual Target (8x8 = 4,160 weights -> Zero-Shot 16x16 = 65,792 weights) ===")
    sub_8 = mane.Substrate.grid_2d([(8, 8), (8, 8)], weight_threshold=0.2, weight_scale=3.0)
    x8, t8 = make_visual_target(8, num_samples=24, seed=0)

    coords_8 = np.asarray(
        [[x, y] for y in np.linspace(-1, 1, 8) for x in np.linspace(-1, 1, 8)], dtype=np.float32
    )
    target_coords = coords_8[np.asarray(t8)]
    dists2 = np.sum((coords_8[None, :, :] - target_coords[:, None, :]) ** 2, axis=-1)
    y8_soft = mx.array(np.exp(-dists2 / 0.12).astype(np.float32))

    popsize = 128
    hn = mane.HyperNEAT(sub_8, popsize=popsize, target_species=8, seed=42)

    # Warmup
    p0 = hn.ask()
    mx.eval(p0)

    t0 = time.perf_counter()
    gens_run = 0
    for gen in range(1, 31):
        gens_run = gen
        params = hn.ask()
        logits = hn.forward(params, x8, output_activation="tanh")
        preds_idx = mx.argmax(logits, axis=-1)
        acc = mx.mean((preds_idx == t8[None, :]).astype(mx.float32), axis=1)
        mse = mx.mean(mx.square(logits - y8_soft[None, :, :]), axis=(1, 2))
        fitness = acc - 0.5 * mse
        mx.eval(acc, fitness)
        max_acc = float(mx.max(acc).item())
        hn.tell(fitness)

        if gen == 1 or gen % 5 == 0 or max_acc >= 0.99:
            b = hn.best_genome
            print(
                f"  Gen {gen:2d} | max_acc={max_acc * 100:5.1f}% | best_fit={hn.best_fitness:+.4f} | "
                f"CPPN(H={b.num_hidden}, E={b.num_enabled_connections})"
            )
        if max_acc >= 0.99:
            break

    dt = time.perf_counter() - t0
    queries_per_sec = (gens_run * popsize * sub_8.num_params) / dt
    print(f"  Solved 8x8 (4,160 weights) in {dt * 1000:.1f} ms ({queries_per_sec / 1e6:.1f}M CPPN queries/sec)")

    # Zero-shot scale to 16x16 (65,792 parameters!) with density-normalized weight_scale & ZERO retraining
    sub_16 = mane.Substrate.grid_2d(
        [(16, 16), (16, 16)], weight_threshold=0.2, weight_scale=3.0 * (64.0 / 256.0)
    )
    t_dec0 = time.perf_counter()
    params_16 = hn.decode_genome(hn.best_genome, substrate=sub_16)
    mx.eval(params_16)
    dec_ms = (time.perf_counter() - t_dec0) * 1e3

    x16, t16 = make_visual_target(16, num_samples=64, seed=99)
    preds_16 = np.asarray(
        mx.argmax(hn.forward(params_16, x16, substrate=sub_16, output_activation="identity")[0], axis=-1)
    )
    t16_np = np.asarray(t16)
    acc_16 = float(np.mean(preds_16 == t16_np))
    coords_16 = np.asarray(
        [[x, y] for y in np.linspace(-1, 1, 16) for x in np.linspace(-1, 1, 16)], dtype=np.float32
    )
    mean_err = float(np.mean(np.linalg.norm(coords_16[preds_16] - coords_16[t16_np], axis=-1)))
    print(
        f"  Zero-shot 16x16 ({sub_16.num_params:,} weights) decoded in {dec_ms:.2f} ms -> "
        f"exact_acc={acc_16 * 100:.1f}%, mean_dist={mean_err:.4f} (0 retraining!)"
    )


def run_cartpole():
    print("\n=== HyperNEAT on CartPole-v1 (Substrate [4, 32, 2] = 226 weights) ===")
    sub = mane.Substrate.layered_1d([4, 32, 2], weight_threshold=0.15, weight_scale=2.5)
    popsize = 256
    num_episodes = 4
    hn = mane.HyperNEAT(sub, popsize=popsize, target_species=8, seed=7)
    rng = mx.random.key(0)

    # Warmup
    mx.eval(hn.cartpole_rollout(hn.ask(), rng, num_episodes=num_episodes, max_steps=500))

    total_steps = 0
    t0 = time.perf_counter()
    for gen in range(1, 21):
        rng, key = mx.random.split(rng)
        params = hn.ask()
        fit = hn.cartpole_rollout(params, key, num_episodes=num_episodes, max_steps=500)
        mx.eval(fit)
        mean_fit = float(mx.mean(fit).item())
        total_steps += int(mx.sum(fit).item() * num_episodes)
        hn.tell(fit)
        if gen == 1 or gen % 5 == 0 or mean_fit >= 480.0:
            b = hn.best_genome
            print(
                f"  Gen {gen:2d} | mean={mean_fit:6.1f} | best={hn.best_fitness:5.1f} | "
                f"CPPN(H={b.num_hidden}, E={b.num_enabled_connections})"
            )
    dt = time.perf_counter() - t0
    print(f"  Done in {dt:.3f}s ({total_steps / dt / 1e6:.2f}M env steps/sec)")


if __name__ == "__main__":
    print(f"Device: {mx.default_device()}\n")
    run_visual_target_scaling()
    run_cartpole()
