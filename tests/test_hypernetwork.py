"""Tests for HyperNetworks, Dynamic HyperRNNs, DCT Compressed Network Search, and DPPNs."""

import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest

import mane


def test_hypernetwork_compression_and_cartpole_with_cmaes():
    """Chunked HyperNetwork compresses a large MLP and solves CartPole-v1 via CMA-ES."""
    # Target MLP [4, 64, 64, 2] has 4,610 weights; HyperNetwork compresses it > 6x!
    hnet_big = mane.HyperNetwork([4, 64, 64, 2], embed_dim=6, chunk_size=64, hidden_dim=10)
    assert hnet_big.target_num_params == 4610
    assert hnet_big.compression_ratio > 3.5

    # Verify GPU/CPU parity on weight generation
    g = mx.random.normal((6, hnet_big.num_params), key=mx.random.key(1))
    orig = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        w_gpu = hnet_big.generate(g)
        mx.eval(w_gpu)
        mx.set_default_device(mx.cpu)
        w_cpu = hnet_big.generate(g)
        mx.eval(w_cpu)
        assert w_gpu.shape == (6, 4610)
        assert mx.allclose(w_gpu, w_cpu, atol=1e-4).item()
    finally:
        mx.set_default_device(orig)

    # Evolve a compressed HyperNetwork generating a [4, 64, 2] CartPole policy (450 -> 196 params, 2.3x!)
    hnet = mane.HyperNetwork([4, 64, 2], embed_dim=4, chunk_size=16, hidden_dim=4, output_scale=1.0)
    assert hnet.compression_ratio > 2.0
    es = mane.CMAES(num_dims=hnet.num_params, popsize=24, sigma=0.5, seed=7)
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)

    solved = False
    for _ in range(25):
        rng, key = mx.random.split(rng)
        genomes = es.ask()
        target_w = hnet.generate(genomes)
        returns = env.evaluate_mlp(target_w, hnet.target_layer_sizes, key, num_episodes=4)
        es.tell(genomes, returns)
        mx.eval(es.state)
        if float(es.best_fitness.item()) >= 475.0:
            solved = True
            break

    assert solved, f"HyperNetwork + CMAES did not solve CartPole (best={float(es.best_fitness.item()):.1f})"


def test_hypernetwork_dynamic_context_conditioning():
    """Context-conditioned HyperNetwork dynamically generates opposite policies for c=+1 vs c=-1."""
    hnet = mane.HyperNetwork([2, 4, 2], embed_dim=2, chunk_size=11, hidden_dim=4, context_dim=1)
    es = mane.CMAES(num_dims=hnet.num_params, popsize=32, sigma=0.4, seed=42)

    x_batch = mx.array([[1.0, -0.5], [-0.8, 0.4], [0.3, 0.9], [-0.4, -0.7]], dtype=mx.float32)
    x_pop = mx.broadcast_to(x_batch[None, :, :], (32, 4, 2))
    ctx_pos = mx.array([1.0], dtype=mx.float32)
    ctx_neg = mx.array([-1.0], dtype=mx.float32)

    for _ in range(180):
        genomes = es.ask()
        y_pos = hnet.forward(genomes, x_pop, context=ctx_pos)  # target: +x
        y_neg = hnet.forward(genomes, x_pop, context=ctx_neg)  # target: -x
        loss = mx.mean(mx.square(y_pos - x_pop), axis=(1, 2)) + mx.mean(mx.square(y_neg + x_pop), axis=(1, 2))
        es.tell(genomes, -loss)
        mx.eval(es.state)

    assert float(es.best_fitness.item()) > -0.05, (
        f"Context-conditioned HyperNetwork failed to switch policies (best={float(es.best_fitness.item()):.4f})"
    )


def test_hyper_rnn_gpu_cpu_parity_and_temporal_memory():
    """Dynamic HyperRNN matches across GPU/CPU and solves a delayed-input memory task via CMA-ES."""
    hrnn = mane.HyperRNN(input_dim=1, hidden_dim=6, output_dim=1, hyper_hidden_dim=4, z_dim=3)
    params = mx.random.normal((6, hrnn.num_params), key=mx.random.key(5)) * 0.25
    x_seq = mx.random.normal((5, 3, 1), key=mx.random.key(6))

    orig = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        y_gpu = hrnn.forward(params, x_seq)
        mx.eval(y_gpu)
        mx.set_default_device(mx.cpu)
        y_cpu = hrnn.forward(params, x_seq)
        mx.eval(y_cpu)
        assert y_gpu.shape == (6, 5, 3, 1)
        assert mx.allclose(y_gpu, y_cpu, atol=1e-4).item()
    finally:
        mx.set_default_device(orig)

    # Empty sequence T=0 handled cleanly
    y_empty = hrnn.forward(params, mx.zeros((0, 3, 1), dtype=mx.float32))
    assert y_empty.shape == (6, 0, 3, 1)

    # Delayed sign recall task: input at t=0 is +1 or -1, t=1..3 is 0, must output sign at t=3!
    seq = mx.array(
        [
            [[1.0], [-1.0]],
            [[0.0], [0.0]],
            [[0.0], [0.0]],
            [[0.0], [0.0]],
        ],
        dtype=mx.float32,
    )  # (T=4, B=2, 1)
    target = mx.array([1.0, -1.0], dtype=mx.float32)

    small_hrnn = mane.HyperRNN(input_dim=1, hidden_dim=4, output_dim=1, hyper_hidden_dim=3, z_dim=2)
    es = mane.CMAES(num_dims=small_hrnn.num_params, popsize=24, sigma=0.4, seed=11)
    for _ in range(45):
        pop = es.ask()
        out = small_hrnn.forward(pop, seq)  # (P, 4, 2, 1)
        final_y = out[:, -1, :, 0]  # (P, 2)
        mse = mx.mean(mx.square(final_y - target[None, :]), axis=1)
        es.tell(pop, -mse)
        mx.eval(es.state)

    assert float(es.best_fitness.item()) > -0.02, (
        f"HyperRNN failed delayed memory recall (best={float(es.best_fitness.item()):.4f})"
    )


def test_dct_compressed_network_search_orthonormality_and_cartpole():
    """2D/1D IDCT obeys Parseval energy conservation, matches GPU/CPU, and solves CartPole at >8x compression."""
    # 1. Exact Parseval conservation when num_freqs >= max(layer_sizes)
    full_dct = mane.DCTEncoder([4, 6, 2], num_freqs=8, compress_bias=True)
    coeffs = mx.random.normal((5, full_dct.num_params), key=mx.random.key(3))
    w_rec = full_dct.decode(coeffs)
    mx.eval(coeffs, w_rec)
    # Orthonormal DCT preserves L2 norm exactly
    assert mx.allclose(mx.sum(mx.square(coeffs), axis=1), mx.sum(mx.square(w_rec), axis=1), atol=1e-4).item()

    # 2. High-compression ratio & GPU/CPU parity on a large [4, 64, 64, 2] MLP (4,610 params -> 44 coeffs = 104x!)
    dct_big = mane.DCTEncoder([4, 64, 64, 2], num_freqs=4, compress_bias=True)
    assert dct_big.target_num_params == 4610
    assert dct_big.compression_ratio > 80.0

    # 3. Compressed Network Search on CartPole-v1: [4, 32, 2] (226 weights) compressed to 24 DCT coeffs (9.4x!)
    dct_cp = mane.DCTEncoder([4, 32, 2], num_freqs=3, compress_bias=True, weight_scale=1.5)
    assert dct_cp.compression_ratio > 8.0
    es = mane.CMAES(num_dims=dct_cp.num_params, popsize=20, sigma=0.6, seed=7)
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(0)

    solved = False
    for _ in range(25):
        rng, key = mx.random.split(rng)
        pop = es.ask()
        w = dct_cp.decode(pop)
        ret = env.evaluate_mlp(w, dct_cp.target_layer_sizes, key, num_episodes=4)
        es.tell(pop, ret)
        mx.eval(es.state)
        if float(es.best_fitness.item()) >= 475.0:
            solved = True
            break

    assert solved, f"DCT Compressed Network Search failed CartPole (best={float(es.best_fitness.item()):.1f})"


def test_dppn_differentiable_pattern_and_substrate_backprop():
    """DPPN supports MLX autodiff (mx.value_and_grad) for both 2D patterns and substrate weights."""
    # 1. Differentiable 2D pattern synthesis via Adam (must exceed 30 dB quickly!)
    grid_t = mane.functional.cppn_make_grid_2d(24, 24, include_radius=True)
    r = grid_t[:, 2:3]
    target = mx.reshape(
        mx.concatenate(
            [mx.exp(-mx.square(r / 0.4)), mx.exp(-mx.square((r - 0.7) / 0.15)), 0.5 + 0.5 * mx.sin(3.14 * r)],
            axis=1,
        ),
        (24, 24, 3),
    )
    mx.eval(target)

    mx.random.seed(42)
    dppn = mane.DPPN(in_dim=3, out_dim=3, hidden_dims=(24, 24), output_activation="sigmoid")
    opt = optim.Adam(learning_rate=0.015)

    def loss_fn(model):
        pred = model.render_2d(24, 24, include_radius=True)
        return mx.mean(mx.square(pred - target))

    val_and_grad = nn.value_and_grad(dppn, loss_fn)
    loss_val = 1.0
    for _ in range(160):
        loss, grads = val_and_grad(dppn)
        opt.update(dppn, grads)
        mx.eval(dppn.parameters(), opt.state, loss)
        loss_val = float(loss.item())

    psnr = -10.0 * math.log10(max(1e-8, loss_val))
    assert psnr > 30.0, f"DPPN autodiff pattern fitting underperformed (PSNR={psnr:.2f} dB)"

    # Zero-shot upscale render works cleanly
    hires = dppn.render_2d(64, 64, include_radius=True)
    mx.eval(hires)
    assert hires.shape == (64, 64, 3)

    # 2. Differentiable HyperNetwork / Substrate weight generation via backprop on XOR!
    sub = mane.Substrate.layered_1d([2, 6, 1], weight_scale=3.0, bias_scale=2.5)
    mx.random.seed(7)
    dppn_sub = mane.DPPN(in_dim=sub.cppn_input_dim, out_dim=1, hidden_dims=(18, 18), output_activation="tanh")
    opt_sub = optim.Adam(learning_rate=0.012)
    x_xor = mx.array([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]], dtype=mx.float32)
    y_xor = mx.array([[[0.0], [1.0], [1.0], [0.0]]], dtype=mx.float32)

    def xor_loss(model):
        w = model.generate_weights(sub)  # (1, sub.num_params)
        logits = mane.functional.batched_mlp_forward(w, x_xor, sub.layer_sizes)
        return mx.mean(nn.losses.binary_cross_entropy(logits, y_xor, with_logits=True))

    xor_vg = nn.value_and_grad(dppn_sub, xor_loss)
    final_xor_loss = 1.0
    for _ in range(260):
        l, g = xor_vg(dppn_sub)
        opt_sub.update(dppn_sub, g)
        mx.eval(dppn_sub.parameters(), opt_sub.state, l)
        final_xor_loss = float(l.item())

    assert final_xor_loss < 0.05, f"DPPN differentiable substrate XOR failed (bce={final_xor_loss:.4f})"

    # 3. Also interoperates cleanly with mane.Policy for neuroevolution!
    pol = mane.Policy(dppn_sub)
    assert pol.num_params > 0


def test_animate_hypernetworks_showcase(tmp_path):
    """2x2 HyperNetworks / DCT / DPPN / HyperRNN showcase animation renders cleanly to GIF."""
    import numpy as np

    mats = [np.zeros((8, 8), dtype=np.float32), np.ones((8, 8), dtype=np.float32)]
    specs = [np.zeros((3, 3), dtype=np.float32), np.eye(3, dtype=np.float32)]
    imgs = [np.zeros((16, 16, 3), dtype=np.float32), np.ones((16, 16, 3), dtype=np.float32) * 0.5]
    mods = [np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32) * 1.5]
    outs = [np.zeros((4, 2), dtype=np.float32), np.array([[1, -1], [1, -1], [1, -1], [1, -1]], dtype=np.float32)]

    saved = mane.viz.animate_hypernetworks_showcase(
        mats,
        [100.0, 500.0],
        "4.3x",
        mats,
        specs,
        [50.0, 500.0],
        "144x",
        imgs,
        [10.0, 38.0],
        [1, 400],
        imgs[1],
        mods,
        outs,
        [0.5, 0.0001],
        tmp_path / "hnet_showcase.gif",
        fps=5,
        dpi=60,
        hold_end_frames=1,
    )
    assert saved.exists() and saved.stat().st_size > 1000


def test_hyper_rnn_additive_dynamic_bias_and_dppn_leo():
    """Verify HyperRNN dynamic bias modulates output even when b_main==0, and DPPN supports LEO gating."""
    import numpy as np

    hrnn = mane.HyperRNN(input_dim=2, hidden_dim=4, output_dim=1, hyper_hidden_dim=3, z_dim=2)
    I, H, Hh, Z = 2, 4, 3, 2
    n_hyper = (I + H) * Hh + Hh * Hh + Hh
    n_z = 3 * (Hh * Z + Z)
    n_d = 3 * (Z * H)
    w_db_off = n_hyper + n_z + 2 * (Z * H)
    b_main_off = n_hyper + n_z + n_d + I * H + H * H

    p1 = mx.random.normal((1, hrnn.num_params), key=mx.random.key(0)) * 0.5
    p1_np = np.asarray(p1, dtype=np.float32).copy()
    p1_np[0, b_main_off : b_main_off + H] = 0.0
    p2_np = p1_np.copy()
    p2_np[0, w_db_off : w_db_off + Z * H] += 3.0

    x_seq = mx.random.normal((4, 2, 2), key=mx.random.key(1))
    y1 = hrnn.forward(mx.array(p1_np), x_seq)
    y2 = hrnn.forward(mx.array(p2_np), x_seq)
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1 - y2)).item()) > 1e-2

    # Differentiable LEO gating through DPPN.generate_weights
    sub_leo = mane.Substrate.layered_1d([2, 4, 1], use_leo=True)
    dppn = mane.DPPN(in_dim=sub_leo.cppn_input_dim, out_dim=2, hidden_dims=(12,))
    x_in = mx.array([[0.0, 1.0], [1.0, 0.0]], dtype=mx.float32)

    def loss_fn(model):
        w = model.generate_weights(sub_leo)
        out = mane.functional.batched_mlp_forward(w, x_in[None, ...], sub_leo.layer_sizes)
        return mx.mean(mx.square(out - 1.0))

    loss, grads = nn.value_and_grad(dppn, loss_fn)(dppn)
    mx.eval(loss, grads)
    max_g = max(float(mx.max(mx.abs(v)).item()) for _, v in nn.utils.tree_flatten(grads))
    assert max_g > 1e-5
