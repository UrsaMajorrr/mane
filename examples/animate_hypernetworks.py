"""Render a 2x2 showcase animation comparing all 4 MANE indirect-encoding & HyperNetwork paradigms."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane
from mane import viz


def extract_w1(flat_params: mx.array, layer_sizes: list[int]) -> np.ndarray:
    """Extract the 2D hidden->hidden weight matrix W_1 of shape (H1, H2) from a flat MLP genome."""
    in_d, h1, h2 = layer_sizes[0], layer_sizes[1], layer_sizes[2]
    off = in_d * h1 + h1
    w1 = flat_params[off : off + h1 * h2].reshape(h1, h2)
    mx.eval(w1)
    return np.asarray(w1, dtype=np.float32)


def extract_dct_w1_spectrum(flat_coeffs: mx.array, layer_sizes: list[int], num_freqs: int) -> np.ndarray:
    """Extract the (k, k) 2D DCT coefficient block for W_1."""
    m0, n0 = layer_sizes[0], layer_sizes[1]
    km0, kn0 = min(m0, num_freqs), min(n0, num_freqs)
    off = km0 * kn0 + kn0  # skip W_0 coeffs and b_0 coeffs
    km1, kn1 = min(layer_sizes[1], num_freqs), min(layer_sizes[2], num_freqs)
    c1 = flat_coeffs[off : off + km1 * kn1].reshape(km1, kn1)
    mx.eval(c1)
    return np.asarray(c1, dtype=np.float32)


def compute_hyper_rnn_modulations(params_1d: mx.array, hrnn: mane.HyperRNN, seq: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-timestep fast-weight scaling matrix d_h(t) (H, T) and output trajectory (T, 2)."""
    cfg = hrnn.config
    I, H, O, Hh, Z = cfg.input_dim, cfg.hidden_dim, cfg.output_dim, cfg.hyper_hidden_dim, cfg.z_dim
    p = params_1d.astype(mx.float32)
    off = 0

    def take_mat(r, c):
        nonlocal off
        out = mx.reshape(p[off : off + r * c], (r, c))
        off += r * c
        return out

    def take_vec(c):
        nonlocal off
        out = p[off : off + c]
        off += c
        return out

    W_xh_hat = take_mat(I + H, Hh)
    W_hh_hat = take_mat(Hh, Hh)
    b_hat = take_vec(Hh)
    W_zh = take_mat(Hh, Z)
    b_zh = take_vec(Z)
    W_zx = take_mat(Hh, Z)
    b_zx = take_vec(Z)
    W_zb = take_mat(Hh, Z)
    b_zb = take_vec(Z)
    W_dh = take_mat(Z, H)
    W_dx = take_mat(Z, H)
    W_db = take_mat(Z, H)
    W_x = take_mat(I, H)
    W_h = take_mat(H, H)
    b_main = take_vec(H)
    W_out = take_mat(H, O)
    b_out = take_vec(O)

    T, B, _ = seq.shape
    hm = mx.zeros((B, H), dtype=mx.float32)
    hh = mx.zeros((B, Hh), dtype=mx.float32)
    dhs = []
    ys = []
    for t in range(T):
        xt = seq[t]  # (B, I)
        hh = mx.tanh(mx.concatenate([xt, hm], axis=1) @ W_xh_hat + hh @ W_hh_hat + b_hat)
        d_h = 1.0 + mx.tanh((hh @ W_zh + b_zh) @ W_dh)
        d_x = 1.0 + mx.tanh((hh @ W_zx + b_zx) @ W_dx)
        delta_b = mx.tanh((hh @ W_zb + b_zb) @ W_db)
        hm = mx.tanh(d_h * (hm @ W_h) + d_x * (xt @ W_x) + b_main + delta_b)
        yt = hm @ W_out + b_out
        dhs.append(d_h[0])  # record cue +1 modulation
        ys.append(yt[:, 0])
    dh_mat = mx.stack(dhs, axis=1)  # (H, T)
    y_mat = mx.stack(ys, axis=0)    # (T, B)
    mx.eval(dh_mat, y_mat)
    return np.asarray(dh_mat, dtype=np.float32), np.asarray(y_mat, dtype=np.float32)


def make_emblem(size: int) -> mx.array:
    xs = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, xs)
    r = np.sqrt(xx * xx + yy * yy)
    sun = np.exp(-((r / 0.34) ** 2))
    ring = np.exp(-(((r - 0.68) / 0.10) ** 2))
    wings = np.exp(-(((np.abs(xx) - 0.48) / 0.22) ** 2 + ((yy + 0.15 * np.cos(3.0 * xx)) / 0.38) ** 2))
    ripple = 0.5 + 0.5 * np.sin(np.pi * (2.0 * r - 0.4 * np.abs(xx)))
    return mx.array(
        np.stack(
            [
                np.clip(0.98 * sun + 0.85 * wings * (0.4 + 0.6 * ripple) + 0.08, 0.0, 1.0),
                np.clip(0.82 * sun + 0.78 * ring + 0.22 * wings + 0.06, 0.0, 1.0),
                np.clip(0.18 * sun + 0.96 * ring + 0.55 * wings * (1.0 - sun) + 0.16, 0.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
    )


def main():
    parser = argparse.ArgumentParser(description="Render 2x2 HyperNetworks & Indirect Encodings showcase GIF.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/hypernetworks_showcase.gif"),
        help="Output animation path (.gif or .mp4)",
    )
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    # 1. Static Chunked HyperNetwork (Ha et al., 2016) on CartPole-v1 [4, 64, 64, 2]
    target_layers = [4, 64, 64, 2]
    hnet = mane.HyperNetwork(target_layers, embed_dim=6, chunk_size=64, hidden_dim=8)
    es_hn = mane.CMAES(num_dims=hnet.num_params, popsize=32, sigma=0.4, seed=7)
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)

    hn_mats, hn_rets = [], []
    for gen in range(1, 15):
        rng, key = mx.random.split(rng)
        pop = es_hn.ask()
        w = hnet.generate(pop)
        ret = env.evaluate_mlp(w, hnet.target_layer_sizes, key, num_episodes=4)
        es_hn.tell(pop, ret)
        mx.eval(es_hn.state)
        best_w = hnet.generate(es_hn.best_params[None, :])[0]
        hn_mats.append(extract_w1(best_w, target_layers))
        hn_rets.append(float(es_hn.best_fitness.item()))
        if hn_rets[-1] >= 500.0 and gen >= 8:
            break
    print(f"  [HyperNetwork] {len(hn_mats)} gens | best={hn_rets[-1]:.1f}/500 ({hnet.compression_ratio:.1f}x)")

    # 2. DCT Compressed Network Search (Koutnik et al., 2010) on CartPole-v1 [4, 64, 64, 2]
    dct = mane.DCTEncoder(target_layers, num_freqs=3, compress_bias=True, weight_scale=1.5)
    es_dct = mane.CMAES(num_dims=dct.num_params, popsize=24, sigma=0.6, seed=7)
    rng = mx.random.key(0)

    dct_mats, dct_specs, dct_rets = [], [], []
    for gen in range(1, 18):
        rng, key = mx.random.split(rng)
        pop = es_dct.ask()
        w = dct.decode(pop)
        ret = env.evaluate_mlp(w, dct.target_layer_sizes, key, num_episodes=4)
        es_dct.tell(pop, ret)
        mx.eval(es_dct.state)
        best_w = dct.decode(es_dct.best_params[None, :])[0]
        dct_mats.append(extract_w1(best_w, target_layers))
        dct_specs.append(extract_dct_w1_spectrum(es_dct.best_params, target_layers, 3))
        dct_rets.append(float(es_dct.best_fitness.item()))
        if dct_rets[-1] >= 500.0 and gen >= 10:
            break
    print(f"  [DCTEncoder]   {len(dct_mats)} gens | best={dct_rets[-1]:.1f}/500 ({dct.compression_ratio:.1f}x)")

    # 3. Differentiable Pattern Producing Network (DPPN — Fernando et al., 2016)
    target_train = make_emblem(48)
    target_hires = make_emblem(160)
    mx.random.seed(42)
    dppn = mane.DPPN(in_dim=3, out_dim=3, hidden_dims=(36, 36), output_activation="sigmoid")
    opt = optim.Adam(learning_rate=0.015)

    def loss_fn(model):
        pred = model.render_2d(48, 48, include_radius=True)
        return mx.mean(mx.square(pred - target_train))

    vg = nn.value_and_grad(dppn, loss_fn)
    sample_steps = sorted(
        {1, 2, 4, 7, 11, 16, 22, 30, 40, 52, 66, 82, 100}
        | set(range(120, 401, 14))
        | {400}
    )
    sample_set = set(sample_steps)
    dppn_imgs, dppn_psnrs, dppn_step_list = [], [], []
    for step in range(1, 401):
        loss, grads = vg(dppn)
        opt.update(dppn, grads)
        mx.eval(dppn.parameters(), opt.state, loss)
        if step in sample_set:
            hi = dppn.render_2d(160, 160, include_radius=True)
            mx.eval(hi)
            mse = float(loss.item())
            psnr = -10.0 * math.log10(max(1e-9, mse))
            dppn_imgs.append(np.asarray(hi, dtype=np.float32))
            dppn_psnrs.append(psnr)
            dppn_step_list.append(step)
    print(f"  [DPPN]         400 steps | PSNR={dppn_psnrs[-1]:.2f} dB")

    # 4. Dynamic HyperRNN (Ha et al., 2016) on 6-step delayed recall
    seq = mx.array([[[1.0], [-1.0]]] + [[[0.0], [0.0]]] * 5, dtype=mx.float32)
    tgt = mx.array([1.0, -1.0], dtype=mx.float32)
    hrnn = mane.HyperRNN(input_dim=1, hidden_dim=6, output_dim=1, hyper_hidden_dim=4, z_dim=3)
    es_hr = mane.CMAES(num_dims=hrnn.num_params, popsize=28, sigma=0.4, seed=11)

    hr_mods, hr_outs, hr_mses = [], [], []
    for gen in range(1, 41):
        pop = es_hr.ask()
        out = hrnn.forward(pop, seq)
        mse = mx.mean(mx.square(out[:, -1, :, 0] - tgt[None, :]), axis=1)
        es_hr.tell(pop, -mse)
        mx.eval(es_hr.state)
        mod_m, out_m = compute_hyper_rnn_modulations(es_hr.best_params, hrnn, seq)
        hr_mods.append(mod_m)
        hr_outs.append(out_m)
        hr_mses.append(max(0.0, -float(es_hr.best_fitness.item())))
        if hr_mses[-1] < 1e-4 and gen >= 25:
            break
    print(f"  [HyperRNN]     {len(hr_mods)} gens | recall MSE={hr_mses[-1]:.6f}")
    print(f"All 4 paradigms trained on Metal GPU in {time.perf_counter() - t0:.2f}s!")

    out_path = viz.animate_hypernetworks_showcase(
        hn_mats,
        hn_rets,
        f"4,610 w ← {hnet.num_params:,} ({hnet.compression_ratio:.1f}×)",
        dct_mats,
        dct_specs,
        dct_rets,
        f"4,610 w ← {dct.num_params} ({dct.compression_ratio:.0f}×)",
        dppn_imgs,
        dppn_psnrs,
        dppn_step_list,
        target_hires,
        hr_mods,
        hr_outs,
        hr_mses,
        args.out,
        fps=10,
        dpi=92,
        hold_end_frames=16,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
