import mlx.core as mx
import numpy as np
import pytest

import mane


def _make_visual_target_dataset(grid_size: int, num_samples: int, seed: int = 0):
    """Stanley (2009) Visual Target Localization: locate center of a target box on an N x N retina."""
    rng = np.random.default_rng(seed)
    rad = max(1, grid_size // 8)
    x_list, target_idx = [], []
    for _ in range(num_samples):
        cy = int(rng.integers(rad, grid_size - rad))
        cx = int(rng.integers(rad, grid_size - rad))
        img = np.zeros((grid_size, grid_size), dtype=np.float32)
        img[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = 1.0
        x_list.append(img.ravel())
        target_idx.append(cy * grid_size + cx)
    return mx.array(np.stack(x_list, axis=0)), mx.array(np.array(target_idx, dtype=np.int32))


def test_hyperneat_metal_matches_cpu_fallback():
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    for use_leo in (False, True):
        sub = mane.Substrate.layered_1d(
            [4, 12, 2],
            include_distance=True,
            query_bias=True,
            use_leo=use_leo,
            weight_threshold=0.2,
            weight_scale=3.0,
        )
        hn = mane.HyperNEAT(
            sub,
            popsize=24,
            add_node_rate=0.4,
            add_conn_rate=0.4,
            activation_mutate_rate=0.5,
            seed=17,
        )
        # Evolve a few gens so CPPNs contain diverse geometric activations (sin/gauss/abs/cos)
        for _ in range(6):
            params = hn.ask()
            fit = -mx.mean(mx.square(params), axis=1)
            hn.tell(fit)

        cppn_batch = hn.cppn.ask()
        gpu_params = mane.functional.hyperneat_decode(cppn_batch, sub._raw)
        mx.eval(gpu_params)

        mx.set_default_device(mx.cpu)
        try:
            cpu_params = mane.functional.hyperneat_decode(cppn_batch, sub._raw)
            mx.eval(cpu_params)
        finally:
            mx.set_default_device(mx.gpu)

        diff = float(mx.max(mx.abs(gpu_params - cpu_params)).item())
        assert diff == pytest.approx(0.0, abs=1e-4)


def test_hyperneat_visual_target_and_zero_shot_scaling():
    """Evolve a tiny CPPN on an 8x8 visual substrate (4,160 weights), then zero-shot scale to 16x16 (65,792 weights!)."""
    sub_8 = mane.Substrate.grid_2d([(8, 8), (8, 8)], weight_threshold=0.2, weight_scale=3.0)
    assert sub_8.num_params == 64 * 64 + 64  # 4,160 weights + biases!

    x8, t8 = _make_visual_target_dataset(8, num_samples=24, seed=0)
    # Build smooth Gaussian spatial targets around center so gradient-free evolution sees smooth distance signal
    coords_8 = np.asarray(
        [[x, y] for y in np.linspace(-1, 1, 8) for x in np.linspace(-1, 1, 8)], dtype=np.float32
    )
    t8_np = np.asarray(t8)
    target_coords = coords_8[t8_np]  # (24, 2)
    dists2 = np.sum((coords_8[None, :, :] - target_coords[:, None, :]) ** 2, axis=-1)
    y8_soft = mx.array(np.exp(-dists2 / 0.12).astype(np.float32))  # (24, 64)

    hn = mane.HyperNEAT(
        sub_8,
        popsize=128,
        add_node_rate=0.06,
        add_conn_rate=0.10,
        activation_mutate_rate=0.15,
        target_species=8,
        seed=42,
    )

    best_acc = 0.0
    for _ in range(25):
        params = hn.ask()  # (128, 4160) decoded in ONE Metal dispatch!
        logits = hn.forward(params, x8, output_activation="tanh")  # (128, 24, 64)
        # Reward alignment with target spatial peak + exact argmax accuracy
        preds_idx = mx.argmax(logits, axis=-1)  # (128, 24)
        acc = mx.mean((preds_idx == t8[None, :]).astype(mx.float32), axis=1)
        mse = mx.mean(mx.square(logits - y8_soft[None, :, :]), axis=(1, 2))
        fitness = acc - 0.5 * mse
        hn.tell(fitness)
        best_acc = max(best_acc, float(mx.max(acc).item()))
        if hn.best_fitness >= 0.92:
            break

    assert best_acc >= 0.95, f"HyperNEAT failed 8x8 visual target: best_acc={best_acc:.3f}"

    # Zero-shot resolution scaling: decode the EXACT SAME tiny CPPN onto 16x16 (65,792 weights!)
    # Density-normalize weight_scale by (8*8)/(16*16) = 0.25 so pre-activations stay in the same range
    sub_16 = mane.Substrate.grid_2d(
        [(16, 16), (16, 16)], weight_threshold=0.2, weight_scale=3.0 * (64.0 / 256.0)
    )
    assert sub_16.num_params == 256 * 256 + 256  # 65,792 parameters!

    params_16 = hn.decode_genome(hn.best_genome, substrate=sub_16)  # (1, 65792)
    x16, t16 = _make_visual_target_dataset(16, num_samples=32, seed=99)
    logits_16 = hn.forward(params_16, x16, substrate=sub_16, output_activation="identity")[0]
    preds_16 = np.asarray(mx.argmax(logits_16, axis=-1))
    t16_np = np.asarray(t16)

    # Canonical Stanley (2009) resolution-independent localization metric on [-1, 1]^2
    coords_16 = np.asarray(
        [[x, y] for y in np.linspace(-1, 1, 16) for x in np.linspace(-1, 1, 16)], dtype=np.float32
    )
    mean_err = float(np.mean(np.linalg.norm(coords_16[preds_16] - coords_16[t16_np], axis=-1)))
    assert mean_err < 0.22, f"Zero-shot 16x16 localization error too high: mean_err={mean_err:.3f}"


def test_hyperneat_solves_cartpole():
    sub = mane.Substrate.layered_1d([4, 32, 2], weight_threshold=0.15, weight_scale=2.5)
    hn = mane.HyperNEAT(sub, popsize=128, seed=7)
    rng = mx.random.key(0)

    solved = False
    for _ in range(25):
        rng, key = mx.random.split(rng)
        params = hn.ask()
        fit = hn.cartpole_rollout(params, key, num_episodes=4, max_steps=500)
        hn.tell(fit)
        if hn.best_fitness >= 490.0:
            solved = True
            break

    assert solved, f"HyperNEAT failed to solve CartPole (best={hn.best_fitness})"


def test_animate_hyperneat_evolution(tmp_path):
    sub = mane.Substrate.grid_2d([(4, 4), (4, 4)], weight_threshold=0.2, weight_scale=2.0)
    hn = mane.HyperNEAT(sub, popsize=16, add_node_rate=0.2, seed=3)
    genomes, fits = [], []
    x = mx.ones((2, 16), dtype=mx.float32)
    for _ in range(5):
        p = hn.ask()
        out = hn.forward(p, x)
        fit = -mx.mean(mx.square(out), axis=(1, 2))
        hn.tell(fit)
        genomes.append(hn.best_genome)
        fits.append(hn.best_fitness)

    probe = mx.zeros((16,), dtype=mx.float32)
    gif = mane.viz.animate_hyperneat_evolution(
        genomes,
        fits,
        hn.cppn.config,
        sub,
        probe,
        (4, 4),
        tmp_path / "hyperneat.gif",
        target_box=(2, 2, 0),
        hold_end_frames=1,
        dpi=72,
    )
    assert gif.exists()
    assert gif.stat().st_size > 1024
