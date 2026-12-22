"""Showcase MANE's indirect encodings on Metal GPU:
  1. Chunked HyperNetwork (Ha, Dai & Le, 2016) + CMA-ES on CartPole-v1
  2. Compressed Network Search via 2D DCT (Koutnik et al., 2010) + CMA-ES on CartPole-v1
  3. Differentiable Pattern Producing Network (DPPN — Fernando et al., 2016) via MLX autodiff
  4. Dynamic HyperRNN (Ha, Dai & Le, 2016) + CMA-ES on delayed temporal memory
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane


def demo_hypernetwork_cartpole():
    print("=== 1. Static Chunked HyperNetwork (Ha et al., 2016) + CMA-ES on CartPole-v1 ===")
    target_layers = [4, 64, 64, 2]  # 4,610 weights!
    hnet = mane.HyperNetwork(target_layers, embed_dim=6, chunk_size=64, hidden_dim=8)
    print(
        f"  Target MLP {target_layers}: {hnet.target_num_params:,} weights -> "
        f"{hnet.num_params:,} HyperNet params ({hnet.compression_ratio:.2f}x compression)"
    )

    es = mane.CMAES(num_dims=hnet.num_params, popsize=32, sigma=0.4, seed=7)
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)

    t0 = time.perf_counter()
    for gen in range(1, 31):
        rng, key = mx.random.split(rng)
        pop = es.ask()
        w = hnet.generate(pop)
        ret = env.evaluate_mlp(w, hnet.target_layer_sizes, key, num_episodes=4)
        es.tell(pop, ret)
        mx.eval(es.state)
        best = float(es.best_fitness.item())
        if gen == 1 or gen % 10 == 0 or best >= 500.0:
            print(f"  Gen {gen:2d} | best={best:5.1f}/500")
        if best >= 500.0:
            break
    print(f"  Done in {time.perf_counter() - t0:.2f}s\n")


def demo_dct_compressed_search():
    print("=== 2. Compressed Network Search — 2D DCT (Koutnik et al., 2010) + CMA-ES ===")
    target_layers = [4, 64, 64, 2]  # 4,610 weights!
    dct = mane.DCTEncoder(target_layers, num_freqs=3, compress_bias=True, weight_scale=1.5)
    print(
        f"  Target MLP {target_layers}: {dct.target_num_params:,} weights -> "
        f"{dct.num_params:,} DCT coefficients ({dct.compression_ratio:.1f}x compression!)"
    )

    es = mane.CMAES(num_dims=dct.num_params, popsize=24, sigma=0.6, seed=7)
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)

    t0 = time.perf_counter()
    for gen in range(1, 31):
        rng, key = mx.random.split(rng)
        pop = es.ask()
        w = dct.decode(pop)
        ret = env.evaluate_mlp(w, dct.target_layer_sizes, key, num_episodes=4)
        es.tell(pop, ret)
        mx.eval(es.state)
        best = float(es.best_fitness.item())
        if gen == 1 or gen % 10 == 0 or best >= 500.0:
            print(f"  Gen {gen:2d} | best={best:5.1f}/500")
        if best >= 500.0:
            break
    print(f"  Done in {time.perf_counter() - t0:.2f}s\n")


def demo_dppn_emblem():
    print("=== 3. Differentiable Pattern Producing Network (DPPN — Fernando et al., 2016) ===")
    xs = np.linspace(-1.0, 1.0, 48, dtype=np.float32)
    xx, yy = np.meshgrid(xs, xs)
    r = np.sqrt(xx * xx + yy * yy)
    sun = np.exp(-((r / 0.34) ** 2))
    ring = np.exp(-(((r - 0.68) / 0.10) ** 2))
    wings = np.exp(-(((np.abs(xx) - 0.48) / 0.22) ** 2 + ((yy + 0.15 * np.cos(3.0 * xx)) / 0.38) ** 2))
    ripple = 0.5 + 0.5 * np.sin(np.pi * (2.0 * r - 0.4 * np.abs(xx)))
    target = mx.array(
        np.stack(
            [
                np.clip(0.98 * sun + 0.85 * wings * (0.4 + 0.6 * ripple) + 0.08, 0.0, 1.0),
                np.clip(0.82 * sun + 0.78 * ring + 0.22 * wings + 0.06, 0.0, 1.0),
                np.clip(0.18 * sun + 0.96 * ring + 0.55 * wings * (1.0 - sun) + 0.16, 0.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
    )

    mx.random.seed(42)
    dppn = mane.DPPN(in_dim=3, out_dim=3, hidden_dims=(36, 36), output_activation="sigmoid")
    opt = optim.Adam(learning_rate=0.015)

    def loss_fn(model):
        pred = model.render_2d(48, 48, include_radius=True)
        return mx.mean(mx.square(pred - target))

    vg = nn.value_and_grad(dppn, loss_fn)
    t0 = time.perf_counter()
    for step in range(1, 401):
        loss, grads = vg(dppn)
        opt.update(dppn, grads)
        mx.eval(dppn.parameters(), opt.state, loss)
        if step in (1, 100, 250, 400):
            mse = float(loss.item())
            psnr = -10.0 * math.log10(max(1e-9, mse))
            print(f"  Step {step:3d} | PSNR={psnr:5.2f} dB (MSE={mse:.6f})")
    print(f"  Done in {time.perf_counter() - t0:.2f}s\n")


def demo_dynamic_hyper_rnn():
    print("=== 4. Dynamic HyperRNN (Ha et al., 2016) + CMA-ES on 6-Step Delayed Recall ===")
    seq = mx.array(
        [[[1.0], [-1.0]]] + [[[0.0], [0.0]]] * 5,
        dtype=mx.float32,
    )  # (T=6, B=2, 1)
    target = mx.array([1.0, -1.0], dtype=mx.float32)

    hrnn = mane.HyperRNN(input_dim=1, hidden_dim=6, output_dim=1, hyper_hidden_dim=4, z_dim=3)
    es = mane.CMAES(num_dims=hrnn.num_params, popsize=28, sigma=0.4, seed=11)

    t0 = time.perf_counter()
    for gen in range(1, 61):
        pop = es.ask()
        out = hrnn.forward(pop, seq)
        mse = mx.mean(mx.square(out[:, -1, :, 0] - target[None, :]), axis=1)
        es.tell(pop, -mse)
        mx.eval(es.state)
        best = float(es.best_fitness.item())
        if gen == 1 or gen % 20 == 0 or best > -1e-4:
            print(f"  Gen {gen:2d} | recall MSE={-best:.6f}")
        if best > -1e-4:
            break
    print(f"  Done in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    print(f"Device: {mx.default_device()}\n")
    demo_hypernetwork_cartpole()
    demo_dct_compressed_search()
    demo_dppn_emblem()
    demo_dynamic_hyper_rnn()
