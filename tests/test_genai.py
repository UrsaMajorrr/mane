"""Unit & integration tests for Chapter 13 Generative AI Neuroevolution:
1. Evolutionary Model Merging (Task Arithmetic, SLERP, TIES, DARE-TIES, DFS Layer-Stacking)
2. World Models (Ha & Schmidhuber 2018 V-M-C Dream Evolution -> Real Zero-Shot Transfer)
3. Latent Variable Evolution (MarioGAN MLX Generator + C++20 A* + CMA-ES + MAP-Elites)
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

import mane
from mane import functional as F


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(x + self.fc2(nn.gelu(self.fc1(x))))


class _ModularNet(nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 24, num_classes: int = 6, depth: int = 3) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = [_ResBlock(hidden) for _ in range(depth)]
        self.head = nn.Linear(hidden, num_classes)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _make_six_class_clusters(n: int = 240, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [2.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.5, -0.5],
            [-2.0, 0.0, 1.5, 0.0, 0.0, 0.0, -0.5, 0.5],
            [0.0, 2.0, -1.5, 0.0, 0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 2.0, 1.5, 0.0, -0.5, -0.5],
            [0.0, 0.0, 0.0, -2.0, 1.5, 0.0, 0.8, 0.0],
            [0.0, 0.0, 0.0, 0.0, -2.0, 2.0, 0.0, -0.8],
        ],
        dtype=np.float32,
    )
    X = np.zeros((n, 8), dtype=np.float32)
    y = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        c = i % 6
        y[i] = c
        X[i] = centers[c] + rng.normal(0, 0.55, 8)
    perm = rng.permutation(n)
    return mx.array(X[perm]), mx.array(y[perm])


def _pretrain_base_autoencoder(model: _ModularNet, X: mx.array, epochs: int = 25, lr: float = 0.015) -> None:
    """Unsupervised representation pretraining (establishes shared LMC basin with untrained head)."""
    hidden = int(model.stem.weight.shape[0])
    dec = nn.Linear(hidden, int(X.shape[-1]))
    mx.eval(dec.parameters())
    opt = optim.Adam(learning_rate=lr)

    def _loss(m: _ModularNet, x: mx.array) -> mx.array:
        h = nn.gelu(m.stem(x))
        for blk in m.blocks:
            h = blk(h)
        return mx.mean((dec(h) - x) ** 2)

    vag = nn.value_and_grad(model, _loss)
    for _ in range(epochs):
        l, g = vag(model, X)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, l)


def _train_domain_specialist(
    model: nn.Module, X: mx.array, y: mx.array, offset: int, epochs: int = 35, lr: float = 0.015
) -> None:
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.05)

    def _loss(m: nn.Module, x: mx.array, t: mx.array) -> mx.array:
        logits = m(x)
        ce = mx.mean(nn.losses.cross_entropy(logits[:, offset : offset + 3], (t - offset).astype(mx.int32)))
        return ce + 0.03 * mx.mean(logits**2)

    vag = nn.value_and_grad(model, _loss)
    for _ in range(epochs):
        l, g = vag(model, X, y)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, l)


def test_model_merging_ops_ps_and_dfs():
    # 1. Exact functional sanity checks for Task Arithmetic, SLERP, TIES, DARE-TIES
    base = mx.zeros((4,), dtype=mx.float32)
    m1 = mx.array([2.0, -1.0, 0.1, 3.0], dtype=mx.float32)
    m2 = mx.array([2.0, 1.0, -0.1, -0.2], dtype=mx.float32)
    models = mx.stack([m1, m2], axis=0)

    ta = F.merge_task_arithmetic(base, models, mx.array([0.5, 0.5]))
    sl = F.merge_slerp(m1, m2, 0.5)
    ti = F.merge_ties(base, models, mx.array([1.0, 1.0]), mx.array([0.75, 0.75]))
    dt = F.merge_dare_ties(base, models, mx.array([1.0, 1.0]), mx.array([0.2, 0.2]), mx.random.key(0))
    mx.eval(ta, sl, ti, dt)
    np.testing.assert_allclose(np.asarray(ta), np.array([2.0, 0.0, 0.0, 1.4], dtype=np.float32), atol=1e-5)
    assert sl.shape == (4,) and ti.shape == (4,) and dt.shape == (4,)
    assert float(ti[0].item()) == pytest.approx(2.0, abs=1e-4)  # Agreeing positive signs preserved!

    # 2. Merge two disjoint MLX specialists (Domain A: 0..2, Domain B: 3..5) via CMA-ES TIES & DFS!
    X_tr, y_tr = _make_six_class_clusters(300, seed=1)
    X_va, y_va = _make_six_class_clusters(210, seed=2)
    mask_a = np.asarray(y_tr) < 3
    mask_b = np.asarray(y_tr) >= 3

    mx.random.seed(0)
    base_m = _ModularNet()
    mx.eval(base_m.parameters())
    _pretrain_base_autoencoder(base_m, X_tr, epochs=25)

    def _clone_base():
        m = _ModularNet()
        m.update(base_m.parameters())
        mx.eval(m.parameters())
        return m

    spec_a, spec_b = _clone_base(), _clone_base()
    _train_domain_specialist(spec_a, mx.array(np.asarray(X_tr)[mask_a]), mx.array(np.asarray(y_tr)[mask_a]), 0, epochs=40, lr=0.014)
    _train_domain_specialist(spec_b, mx.array(np.asarray(X_tr)[mask_b]), mx.array(np.asarray(y_tr)[mask_b]), 3, epochs=26, lr=0.010)

    def _acc(m: nn.Module) -> float:
        p = mx.argmax(m(X_va), axis=-1).astype(mx.int32)
        return float(mx.mean(p == y_va).item())

    # Specialists each know ONLY half the classes (~50% max on combined 6-class benchmark)
    assert _acc(spec_a) <= 0.55 and _acc(spec_b) <= 0.55

    # CMA-ES TIES-Merging recovers >90% on ALL 6 classes with ZERO gradient fine-tuning!
    merger = mane.EvolutionaryModelMerge(base_m, [spec_a, spec_b], _ModularNet, method="ties", popsize=16, sigma=0.5, seed=3)
    for _ in range(15):
        rec = merger.step(_acc)
    assert rec["best_fitness"] >= 0.90, f"Expected TIES merge >= 90%, got {rec['best_fitness']:.3f}"

    # Data-Flow Space (DFS) Layer-Stacking also recovers >80% with ZERO block weight averaging!
    dfs = mane.DataFlowModelMerge([spec_a, spec_b], base_model=base_m, max_steps=5, popsize=18, seed=3)
    for _ in range(15):
        rec_d = dfs.step(_acc)
    assert rec_d["best_fitness"] >= 0.80, f"Expected DFS merge >= 80%, got {rec_d['best_fitness']:.3f}"


def test_world_model_vmc_pipeline():
    wm = mane.WorldModel(latent_dim=6, rnn_hidden=20, num_mixtures=2, seed=5)
    rollouts = wm.collect_random_rollouts(num_episodes=20, max_steps=35)
    assert rollouts["frames"].shape == (20, 36, 16, 16, 3)

    v_losses = wm.train_vae(rollouts["frames"], epochs=10, batch_size=128)
    assert v_losses[-1] < v_losses[0]

    m_losses = wm.train_mdn_rnn(rollouts, epochs=12)
    assert m_losses[-1] < m_losses[0]

    hist = wm.evolve_controller_in_dream(rollouts, gens=6, popsize=12, dream_steps=35, eval_real_every=3)
    assert len(hist) == 6
    assert hist[-1]["dream_best"] > 0.0
    assert hist[-1]["real_zero_shot"] > 0.0

    rec = wm.record_real_and_dream(max_steps=30, seed=42)
    assert rec["real_frames"].ndim == 4 and rec["dream_frames"].shape == rec["real_frames"].shape


def test_latent_variable_evolution_and_platformer_astar():
    # Direct C++20 A* sanity check: flat ground with 1 gap & 1 coin is playable!
    g = np.zeros((10, 20), dtype=np.int32)
    g[8:, :] = 1
    g[8:, 7:9] = 0  # 2-tile jumpable gap!
    g[7, 5] = 3     # Coin
    ev = F.evaluate_platformer_level(mx.array(g))
    assert ev.playable
    assert ev.num_jumps >= 1
    assert ev.coins_collected >= 1
    assert len(ev.path_xy) >= 10

    # Full LVE pipeline: train MLX PlatformerLevelVAE -> CMA-ES + MAP-Elites!
    lve = mane.LatentVariableEvolution(height=10, width=20, latent_dim=8, seed=11)
    losses = lve.train_generator(num_levels=160, epochs=22, batch_size=64)
    assert losses[-1] < losses[0]

    cma_res = lve.evolve_cmaes(target_jumps=4, gens=10, popsize=20)
    assert cma_res["best_eval"].playable

    me_res = lve.illuminate_map_elites(grid_shape=(6, 6), gens=10, batch_size=32)
    assert me_res["snapshots"][-1]["filled"] >= 6
    assert me_res["snapshots"][-1]["qd_score"] > 5.0
