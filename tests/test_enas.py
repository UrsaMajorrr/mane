"""Unit & integration tests for Chapter 10 Evolutionary Neural Architecture Search (ENAS)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import functional as F


def _make_circles(n: int = 120, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    n2 = n // 2
    ang = rng.uniform(0, 2 * math.pi, size=n2)
    r0 = rng.normal(0.45, 0.08, size=n2)
    r1 = rng.normal(1.05, 0.08, size=n2)
    x0 = np.stack([r0 * np.cos(ang), r0 * np.sin(ang)], axis=1)
    x1 = np.stack([r1 * np.cos(ang), r1 * np.sin(ang)], axis=1)
    X = np.concatenate([x0, x1], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n2, dtype=np.int32), np.ones(n2, dtype=np.int32)])
    perm = rng.permutation(n)
    return mx.array(X[perm]), mx.array(y[perm])


def _make_tiny_shapes(n: int = 96, hw: int = 12, seed: int = 0) -> tuple[mx.array, mx.array]:
    """4-class synthetic 2D vision dataset (horizontal stripes, vertical stripes, ring, cross)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, hw), np.linspace(-1, 1, hw), indexing="ij")
    imgs = np.zeros((n, hw, hw, 3), dtype=np.float32)
    labels = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        c = i % 4
        labels[i] = c
        shift_x = rng.uniform(-0.18, 0.18)
        shift_y = rng.uniform(-0.18, 0.18)
        x = xx - shift_x
        y = yy - shift_y
        if c == 0:
            pat = (np.sin(y * 5.0) > 0).astype(np.float32)
        elif c == 1:
            pat = (np.sin(x * 5.0) > 0).astype(np.float32)
        elif c == 2:
            r = np.sqrt(x * x + y * y)
            pat = ((r > 0.32) & (r < 0.72)).astype(np.float32)
        else:
            pat = ((np.abs(x) < 0.22) | (np.abs(y) < 0.22)).astype(np.float32)
        # Put pattern across channels with distinct tint + mild noise
        imgs[i, :, :, 0] = pat + rng.normal(0, 0.15, (hw, hw))
        imgs[i, :, :, 1] = pat * (0.8 if c % 2 == 0 else 0.4) + rng.normal(0, 0.15, (hw, hw))
        imgs[i, :, :, 2] = (1.0 - pat) * 0.5 + rng.normal(0, 0.15, (hw, hw))
    perm = rng.permutation(n)
    return mx.array(imgs[perm]), mx.array(labels[perm])


def test_backprop_neat_lamarckian_and_baldwinian():
    X_tr, y_tr = _make_circles(120, seed=1)
    X_va, y_va = _make_circles(80, seed=2)

    bp = mane.BackpropNEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=10,
        add_node_rate=0.25,
        add_conn_rate=0.25,
        lamarckian=True,
        seed=7,
    )
    # Verify trainable param bridge round-trips cleanly
    g0 = bp.ask()[0]
    mod0 = mane.BackpropNeatModule(g0)
    w_before, b_before = F.neat_get_trainable_params(g0)
    assert len(w_before) == g0.num_enabled_connections
    assert len(b_before) >= 1

    # Train one genome and verify Lamarckian export actually changes weights
    mod_tr, _, _ = bp.train_genome(g0, X_tr, y_tr, X_va, y_va, epochs=15, lr=0.08)
    g_exp = mod_tr.export_genome()
    w_after, _ = F.neat_get_trainable_params(g_exp)
    assert not np.allclose(w_before, w_after)

    for _ in range(7):
        rec = bp.step(X_tr, y_tr, X_va, y_va, epochs=24, lr=0.08)
    assert bp.best_accuracy >= 0.90, f"Expected BackpropNEAT >= 90% on circles, got {bp.best_accuracy:.3f}"
    assert bp.best_module is not None
    assert rec["generation"] == 7.0

    # Baldwinian mode also runs cleanly without mutating pre-tell weights
    bp_bald = mane.BackpropNEAT(num_inputs=2, num_outputs=1, popsize=6, lamarckian=False, seed=3)
    rec_b = bp_bald.step(X_tr, y_tr, X_va, y_va, epochs=8, lr=0.08)
    assert math.isfinite(rec_b["best_fitness"])


def test_recurrent_nas_and_canonical_cells():
    # Canonical seeds compile and run cleanly through BPTT
    for g in (F.rnn_cell_simple_seed(16), F.rnn_cell_gru_seed(16), F.rnn_cell_lstm_seed(16)):
        order = F.rnn_cell_topo_order(g)
        assert len(order) == len(g.nodes)
        mod = mane.EvolvedSequenceModel(g, input_dim=1, output_dim=1, seq_to_seq=True)
        out = mod(mx.zeros((4, 10, 1), dtype=mx.float32))
        mx.eval(out)
        assert out.shape == (4, 10, 1)

    # Sequence next-step forecasting task (multi-frequency sine wave)
    rng = np.random.default_rng(42)
    T = 18
    t = np.linspace(0, 3.0 * math.pi, T + 1, dtype=np.float32)
    phases = rng.uniform(0, 2 * math.pi, size=(32, 1)).astype(np.float32)
    sig = 0.65 * np.sin(t[None, :] + phases) + 0.35 * np.cos(2.0 * t[None, :] - 0.5 * phases)
    X_tr = mx.array(sig[:24, :-1, None])
    y_tr = mx.array(sig[:24, 1:, None])
    X_va = mx.array(sig[24:, :-1, None])
    y_va = mx.array(sig[24:, 1:, None])

    rnas = mane.RecurrentNAS(popsize=6, hidden_size=16, max_nodes=14, seed=5)
    for _ in range(2):
        rec = rnas.step(X_tr, y_tr, X_va, y_va, seq_to_seq=True, epochs=22)
    assert rec["best_mse"] < 0.08, f"Expected evolved RNN cell MSE < 0.08, got {rec['best_mse']:.4f}"
    assert rnas.best_genome is not None
    assert rnas.best_model is not None


def test_amoebanet_aging_eviction_and_mlx_cnn():
    # 1. Strictly verify Regularized Evolution FIFO aging eviction:
    #    Even if individual #1 has fitness=999.0, it MUST be evicted once queue exceeds popsize!
    cfg = F.AmoebaConfig()
    cfg.popsize = 4
    cfg.sample_size = 2
    cfg.num_blocks = 3
    cfg.base_channels = 8
    st = F.amoeba_init(cfg, seed=0)

    for step_i in range(6):
        child, st = F.amoeba_propose(st, cfg)
        child.fitness = 999.0 if step_i == 0 else float(step_i)
        child.accuracy = 0.99 if step_i == 0 else 0.50
        st = F.amoeba_tell_one(st, child, cfg)

    assert len(st.queue) == 4
    assert len(st.history) == 6
    queue_birth_steps = [g.birth_step for g in st.queue]
    assert queue_birth_steps == [2, 3, 4, 5], f"Oldest must be evicted FIFO! Got {queue_birth_steps}"
    # Best genome archive still remembers the all-time champion (birth_step 0)
    assert st.best_genome.birth_step == 0
    assert st.best_fitness == pytest.approx(999.0)

    # 2. Train real MLX AmoebaMLXModel on 4-class 2D images
    X_tr, y_tr = _make_tiny_shapes(96, hw=12, seed=10)
    X_va, y_va = _make_tiny_shapes(48, hw=12, seed=11)
    amoeba = mane.AmoebaNet(popsize=6, sample_size=3, num_blocks=3, base_channels=8, input_hw=12, seed=2)
    snap = amoeba.step_batch(X_tr, y_tr, X_va, y_va, num_classes=4, batch_size_eval=4, epochs=12, seed=1)
    assert snap["best_accuracy"] >= 0.70, f"Expected AmoebaNet >= 70% on 4-class shapes, got {snap['best_accuracy']:.3f}"
    assert amoeba.best_model is not None
    assert amoeba.best_model.num_params > 0


def test_multiobjective_nas_pareto_and_hypervolume():
    # Exact 2D hypervolume sanity check:
    # Points (2, 1) and (1, 2) above ref (0, 0) dominate area = 2*1 + 1*1 = 3.0
    pts = mx.array([[2.0, 1.0], [1.0, 2.0], [0.5, 0.5]], dtype=mx.float32)
    hv = F.mo_hypervolume_2d(pts, ref_x=0.0, ref_y=0.0)
    assert hv == pytest.approx(3.0, abs=1e-5)

    X_tr, y_tr = _make_tiny_shapes(80, hw=12, seed=20)
    X_va, y_va = _make_tiny_shapes(40, hw=12, seed=21)
    monas = mane.MultiObjectiveNAS(popsize=8, offspring_size=4, num_blocks=3, channel_choices=(6, 10, 14), seed=4)
    s1 = monas.step(X_tr, y_tr, X_va, y_va, num_classes=4, epochs=8, seed=1)
    s2 = monas.step(X_tr, y_tr, X_va, y_va, num_classes=4, epochs=8, seed=2)
    assert len(s2["pareto_front"]) >= 1
    assert s2["hypervolume"] >= s1["hypervolume"] - 1e-5  # Elitist NSGA-II preserves non-dominated front HV!
    assert s2["hypervolume"] > 0.0


def test_multitask_soft_ordering_nas():
    # Build 3 distinct 2D classification tasks trained simultaneously with shared modules
    X0_tr, y0_tr = _make_circles(90, seed=1)
    X0_va, y0_va = _make_circles(50, seed=2)

    rng = np.random.default_rng(3)
    X1 = rng.uniform(-1.2, 1.2, (140, 2)).astype(np.float32)
    y1 = ((X1[:, 0] * X1[:, 1]) > 0).astype(np.int32)  # XOR quadrants
    X2 = rng.uniform(-1.2, 1.2, (140, 2)).astype(np.float32)
    y2 = ((X2[:, 0] + 0.6 * X2[:, 1]) > 0.1).astype(np.int32)  # Diagonal half-plane

    tasks_train = [(X0_tr, y0_tr), (mx.array(X1[:90]), mx.array(y1[:90])), (mx.array(X2[:90]), mx.array(y2[:90]))]
    tasks_val = [(X0_va, y0_va), (mx.array(X1[90:]), mx.array(y1[90:])), (mx.array(X2[90:]), mx.array(y2[90:]))]

    mtnas = mane.MultitaskNAS(num_tasks=3, popsize=6, num_modules=4, depth=3, hidden_dim=24, seed=9)
    rec = mtnas.step(tasks_train, tasks_val, output_dims=[1, 1, 1], epochs=35, seed=0)

    assert rec["best_mean_accuracy"] >= 0.85, f"Expected MultitaskNAS >= 85%, got {rec['best_mean_accuracy']:.3f}"
    routing = rec["best_routing"]
    assert routing is not None and routing.shape == (3, 3, 4)
    # Routing probabilities across modules must sum to 1 for every (task, depth)
    np.testing.assert_allclose(routing.sum(axis=-1), np.ones((3, 3), dtype=np.float32), atol=1e-5)
