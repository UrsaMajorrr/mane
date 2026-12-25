"""Unit & integration tests for ES-MAML (Song et al., 2020 ICLR)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F


def test_es_maml_nav_metal_cpu_parity_and_meta_learning():
    H = 12
    D = F.es_maml_nav_num_params(H)
    assert D == 5 * H + 2

    mp = mx.random.normal((6, D), key=mx.random.key(0)) * 0.3
    goals = mx.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=mx.float32)
    rk = mx.random.key(42)

    g_post, g_pre = F.es_maml_nav_eval(mp, H, goals, rk, inner_steps=1, inner_pop=12, inner_sigma=0.25, inner_lr=0.35)
    mx.eval(g_post, g_pre)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        c_post, c_pre = F.es_maml_nav_eval(mp, H, goals, rk, inner_steps=1, inner_pop=12, inner_sigma=0.25, inner_lr=0.35)
        mx.eval(c_post, c_pre)
    finally:
        mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(g_post), np.asarray(c_post), atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_pre), np.asarray(c_pre), atol=1e-4)

    # Train ES-MAML on 2D Goal Navigation and verify 1-step adaptation beats pre-adaptation cleanly!
    nav = mane.ESMAMLNav(
        hidden_dim=H, outer_popsize=64, outer_sigma=0.18, outer_lr=0.06,
        inner_steps=1, inner_pop=16, inner_sigma=0.25, inner_lr=0.35, horizon=25, seed=3
    )
    for _ in range(35):
        rec = nav.step(batch_size=8)

    tr = nav.adapt_and_record(1.0, 0.0, seed=7, inner_steps=2, inner_pop=24)
    assert tr.post_return > tr.pre_return + 0.20, f"Expected adaptation gain, got pre={tr.pre_return:.3f} post={tr.post_return:.3f}"
    assert tr.pre_traj.shape == (26, 2)
    assert tr.post_traj.shape == (26, 2)
    assert rec["mean_post_return"] > rec["mean_pre_return"]


def test_es_maml_cartpole_metal_cpu_parity_and_adaptation():
    H = 10
    D = 6 * H
    mp = mx.random.normal((5, D), key=mx.random.key(1)) * 0.25
    tasks = mx.array(
        [
            [9.8, 0.5, 0.0, 1.0],
            [9.8, 0.5, 0.0, -1.0],
            [14.0, 0.7, 0.0, 1.0],
            [14.0, 0.7, 0.0, -1.0],
        ],
        dtype=mx.float32,
    )
    rk = mx.random.key(99)

    g_post, g_pre = F.es_maml_cartpole_eval(mp, H, tasks, rk, inner_steps=1, inner_pop=12, max_steps=120)
    mx.eval(g_post, g_pre)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        c_post, c_pre = F.es_maml_cartpole_eval(mp, H, tasks, rk, inner_steps=1, inner_pop=12, max_steps=120)
        mx.eval(c_post, c_pre)
    finally:
        mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(g_post), np.asarray(c_post), atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_pre), np.asarray(c_pre), atol=1e-4)

    # Verify ES-MAML improves post-adaptation return across BOTH +1 and -1 CartPole polarities!
    cp = mane.ESMAMLCartPole(
        hidden_dim=H, outer_popsize=64, outer_sigma=0.25, outer_lr=0.07,
        inner_steps=1, inner_pop=16, inner_sigma=0.30, inner_lr=0.40, max_steps=250, seed=5
    )
    r0 = cp.step(tasks)
    for _ in range(25):
        r1 = cp.step(tasks)
    assert r1["mean_post_return"] > 200.0
    assert r1["mean_post_return"] > r1["mean_pre_return"] + 50.0


def test_es_maml_general_sgd_sine_regression():
    # Simple 2-layer tanh MLP [1, 16, 1] -> D = 1*16 + 16 + 16*1 + 1 = 49
    H = 16
    D = 1 * H + H + H * 1 + 1

    def mlp_fwd(theta: mx.array, x: mx.array) -> mx.array:
        w1 = theta[:H].reshape(1, H)
        b1 = theta[H : 2 * H]
        w2 = theta[2 * H : 3 * H].reshape(H, 1)
        b2 = theta[3 * H : 3 * H + 1]
        return mx.tanh(x @ w1 + b1) @ w2 + b2

    rng = np.random.default_rng(12)

    def make_task():
        amp = float(rng.uniform(0.6, 3.0))
        phase = float(rng.uniform(0.0, math.pi))
        xs = mx.array(rng.uniform(-4.0, 4.0, (10, 1)).astype(np.float32))
        ys = mx.array((amp * np.sin(np.asarray(xs) + phase)).astype(np.float32))
        xq = mx.array(rng.uniform(-4.0, 4.0, (25, 1)).astype(np.float32))
        yq = mx.array((amp * np.sin(np.asarray(xq) + phase)).astype(np.float32))
        return (
            lambda th, x=xs, y=ys: mx.mean((mlp_fwd(th, x) - y) ** 2),
            lambda th, x=xq, y=yq: mx.mean((mlp_fwd(th, x) - y) ** 2),
        )

    maml = mane.ESMAML(
        num_dims=D, outer_popsize=32, outer_sigma=0.10, outer_lr=0.05,
        inner_mode="sgd", inner_steps=3, inner_lr=0.04, learn_inner_lr=True, seed=7
    )
    first = maml.step_sgd_tasks([make_task() for _ in range(4)])
    for _ in range(30):
        last = maml.step_sgd_tasks([make_task() for _ in range(4)])

    assert last["mean_post_loss"] < first["mean_post_loss"] * 0.65
    assert last["mean_post_loss"] < last["mean_pre_loss"] * 0.55
    assert maml.learned_inner_lr > 0.0
