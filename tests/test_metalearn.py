"""Unit & integration tests for Chapter 11 Evolutionary Meta-Learning."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mane
from mane import functional as F


def _make_multiclass_rings(n: int = 150, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.3, 1.3, (n, 2)).astype(np.float32)
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y = np.where(r < 0.55, 0, np.where(r < 1.00, 1, 2)).astype(np.int32)
    return mx.array(X), mx.array(y)


class _SmallMLP(nn.Module):
    def __init__(self, act: nn.Module | None = None, hidden: int = 24, out_dim: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)
        self.act = act if act is not None else nn.ReLU()

    def __call__(self, x: mx.array) -> mx.array:
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        return self.fc3(h)


def test_glo_and_taylorglo_evolved_losses():
    X_tr, y_tr = _make_multiclass_rings(150, seed=1)
    X_va, y_va = _make_multiclass_rings(90, seed=2)

    # Canonical GLO seeds format cleanly and produce finite differentiable losses
    for g in (F.glo_ce_seed(), F.glo_mse_seed(), F.glo_baikal_seed()):
        assert len(g.expr_str) > 0
        loss_fn = mane.GLOLoss(g, num_classes=3)
        v = loss_fn(mx.zeros((8, 3), dtype=mx.float32), mx.zeros((8,), dtype=mx.int32))
        mx.eval(v)
        assert math.isfinite(float(v.item()))

    glo = mane.GLO(num_classes=3, popsize=6, max_depth=4, seed=3)
    rec_g = glo.step(lambda: _SmallMLP(), X_tr, y_tr, X_va, y_va, epochs=22, lr=0.03, seed=1)
    assert rec_g["best_accuracy"] >= 0.85, f"Expected GLO >= 85%, got {rec_g['best_accuracy']:.3f}"

    tglo = mane.TaylorGLO(num_classes=3, popsize=6, sigma=0.35, seed=4)
    rec_t = tglo.step(lambda: _SmallMLP(), X_tr, y_tr, X_va, y_va, epochs=22, lr=0.03, seed=1)
    assert rec_t["best_accuracy"] >= 0.85, f"Expected TaylorGLO >= 85%, got {rec_t['best_accuracy']:.3f}"
    assert rec_t["best_theta"].shape == (8,)


def test_pangaea_parametric_activations():
    X_tr, y_tr = _make_multiclass_rings(150, seed=5)
    X_va, y_va = _make_multiclass_rings(90, seed=6)

    # Verify parametric activation alphas adapt via backprop
    pg_seed = F.pangaea_swish_seed()
    act = mane.PangaeaActivation(pg_seed)
    a_before = np.asarray(act.alphas, dtype=np.float32).copy()
    x_in = mx.linspace(-3.0, 3.0, 32)
    y_out = act(x_in)
    mx.eval(y_out)
    assert y_out.shape == (32,) and np.all(np.isfinite(np.asarray(y_out)))
    assert len(a_before) == len(pg_seed.nodes)

    pangaea = mane.PANGAEA(popsize=6, max_depth=3, seed=7)
    rec = pangaea.step(lambda a: _SmallMLP(act=a), X_tr, y_tr, X_va, y_va, epochs=25, lr=0.03, seed=2)
    assert rec["best_accuracy"] >= 0.85, f"Expected PANGAEA >= 85%, got {rec['best_accuracy']:.3f}"
    assert pangaea.best_activation is not None


def test_pbt_exploit_explore_and_augmentation():
    X_tr, y_tr = _make_multiclass_rings(160, seed=10)
    X_va, y_va = _make_multiclass_rings(80, seed=11)

    pbt = mane.PBT(lambda: _SmallMLP(), num_classes=3, popsize=8, exploit_fraction=0.25, seed=9)
    for _ in range(5):
        rec = pbt.step_round(X_tr, y_tr, X_va, y_va, train_steps=16, batch_size=64)

    assert len(rec["exploited_pairs"]) == 2  # 25% of 8 workers exploited each round
    assert rec["best_accuracy"] >= 0.85, f"Expected PBT >= 85%, got {rec['best_accuracy']:.3f}"


def test_hebbian_plasticity_metal_cpu_parity_and_learning():
    H = 12
    D = F.hebbian_mlp_num_params(4, H, 2)
    assert D == 5 * (4 * H + H * 2)

    # Exact GPU vs CPU parity check on fused Metal Hebbian CartPole kernel!
    hp = mx.random.normal((6, D), key=mx.random.key(0)) * 0.4
    rk = mx.random.key(123)
    with mx.stream(mx.gpu):
        g_ret, g_post = F.hebbian_cartpole_rollout(hp, H, rk, num_episodes=3, max_steps=100, flip_step=40)
        mx.eval(g_ret, g_post)
    with mx.stream(mx.cpu):
        # Force CPU path via default_device
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            c_ret, c_post = F.hebbian_cartpole_rollout(hp, H, rk, num_episodes=3, max_steps=100, flip_step=40)
            mx.eval(c_ret, c_post)
        finally:
            mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(g_ret), np.asarray(c_ret), atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_post), np.asarray(c_post), atol=1e-4)

    # Evolve plastic rules from pure random birth weights on Metal GPU!
    learner = mane.HebbianMetaLearner(hidden_dim=12, popsize=96, sigma=0.25, lr=0.08, max_steps=300, num_episodes=4, seed=5)
    for _ in range(30):
        rec = learner.step()
    assert rec["best_return"] >= 220.0, f"Expected HebbianMetaLearner >= 220 from random weights, got {rec['best_return']:.1f}"

    traces = [learner.record_episode(seed=s) for s in range(4)]
    mean_steps = float(np.mean([t.steps for t in traces]))
    assert mean_steps >= 150.0, f"Expected robust generalization across random birth weights, got mean {mean_steps:.1f}"
    trace = max(traces, key=lambda t: t.steps)
    assert trace.states.shape == (trace.steps, 4)
    assert trace.weight_norms.shape == (trace.steps, 2)


def test_evolved_gradient_optimizer():
    X_tr, y_tr = _make_multiclass_rings(140, seed=15)
    X_va, y_va = _make_multiclass_rings(80, seed=16)

    evo_opt = mane.EvolvedOptimizer(popsize=6, sigma=0.35, seed=8)
    for _ in range(3):
        rec = evo_opt.step(lambda: _SmallMLP(), X_tr, y_tr, X_va, y_va, inner_steps=18, seed=3)
    assert rec["best_val_loss"] < 0.45, f"Expected EvolvedOptimizer val_loss < 0.45, got {rec['best_val_loss']:.4f}"
    assert "Adam" in rec["best_desc"]


def test_hebbian_and_static_ood_metal_cpu_parity():
    H = 12
    ood = F.CartPoleOodConfig()
    ood.gravity = 16.5
    ood.pole_length = 0.85
    ood.force_right = 5.5
    ood.wind_force = -2.5
    ood.obs_noise_std = 0.12
    ood.perturb_step = 30
    ood.flip_step = 50

    rk = mx.random.key(77)
    hp = mx.random.normal((5, F.hebbian_mlp_num_params(4, H, 2)), key=mx.random.key(1)) * 0.3
    sp = mx.random.normal((5, F.static_cartpole_mlp_num_params(H)), key=mx.random.key(2)) * 0.5

    gh_r, gh_p = F.hebbian_cartpole_ood_rollout(hp, H, ood, rk, num_episodes=3, max_steps=120)
    gs_r, gs_p = F.static_cartpole_ood_rollout(sp, H, ood, rk, num_episodes=3, max_steps=120)
    mx.eval(gh_r, gh_p, gs_r, gs_p)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        ch_r, ch_p = F.hebbian_cartpole_ood_rollout(hp, H, ood, rk, num_episodes=3, max_steps=120)
        cs_r, cs_p = F.static_cartpole_ood_rollout(sp, H, ood, rk, num_episodes=3, max_steps=120)
        mx.eval(ch_r, ch_p, cs_r, cs_p)
    finally:
        mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(gh_r), np.asarray(ch_r), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gh_p), np.asarray(ch_p), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gs_r), np.asarray(cs_r), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gs_p), np.asarray(cs_p), atol=1e-4)

    tr_s = F.static_cartpole_ood_record(sp[0], H, ood, seed=4, max_steps=120)
    tr_h = F.hebbian_cartpole_ood_record(hp[0], H, ood, seed=4, max_steps=120)
    assert tr_s.steps >= 1 and tr_h.steps >= 1
    assert tr_s.states.shape == (tr_s.steps, 4)
    assert tr_h.weight_norms.shape == (tr_h.steps, 2)

    # Also verify Neuromodulated Lifetime Hebbian GPU == CPU parity!
    lh_p = mx.random.normal((4, F.lifetime_hebbian_num_params(H)), key=mx.random.key(3)) * 0.3
    ls_p = mx.random.normal((4, F.lifetime_static_num_params(H)), key=mx.random.key(4)) * 0.4
    glh_r, glh_p = F.lifetime_hebbian_cartpole_rollout(lh_p, H, ood, rk, num_lifetimes=2, num_trials=4, max_steps=80, flip_trial=2)
    gls_r, gls_p = F.lifetime_static_cartpole_rollout(ls_p, H, ood, rk, num_lifetimes=2, num_trials=4, max_steps=80, flip_trial=2)
    mx.eval(glh_r, glh_p, gls_r, gls_p)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        clh_r, clh_p = F.lifetime_hebbian_cartpole_rollout(lh_p, H, ood, rk, num_lifetimes=2, num_trials=4, max_steps=80, flip_trial=2)
        cls_r, cls_p = F.lifetime_static_cartpole_rollout(ls_p, H, ood, rk, num_lifetimes=2, num_trials=4, max_steps=80, flip_trial=2)
        mx.eval(clh_r, clh_p, cls_r, cls_p)
    finally:
        mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(glh_r), np.asarray(clh_r), atol=1e-4)
    np.testing.assert_allclose(np.asarray(glh_p), np.asarray(clh_p), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gls_r), np.asarray(cls_r), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gls_p), np.asarray(cls_p), atol=1e-4)

    lt_tr = F.lifetime_hebbian_cartpole_record(lh_p[0], H, ood, seed=5, num_trials=4, max_steps=80, flip_trial=2)
    assert lt_tr.trial_returns.shape == (4,)
    assert lt_tr.w1_trial_end.shape == (4, 6, H)
