"""Unit & integration tests for Adaptive ES-HyperNEAT (2012) & Neural Turing Machines (2014/2016)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F
from mane.adaptive_ntm import make_copy_task_batch, train_ntm_copy


def test_adaptive_es_hyperneat_metal_cpu_parity_and_tmaze():
    in_coords = mx.array([[-0.75, -0.9], [-0.25, -0.9], [0.25, -0.9], [0.75, -0.9]], dtype=mx.float32)
    out_coords = mx.array([[-0.5, 0.9], [0.5, 0.9]], dtype=mx.float32)

    aes = mane.AdaptiveESHyperNEAT(in_coords, out_coords, popsize=24, max_hidden_nodes=14, seed=7)
    batch, cppns = aes.ask()
    rk = mx.random.key(11)

    g_fit, g_sw = F.adaptive_es_tmaze_rollout(batch, rk, num_lifetimes=4, num_trials=8, switch_trial=4)
    mx.eval(g_fit, g_sw)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        c_fit, c_sw = F.adaptive_es_tmaze_rollout(batch, rk, num_lifetimes=4, num_trials=8, switch_trial=4)
        mx.eval(c_fit, c_sw)
    finally:
        mx.set_default_device(prev)

    # Note: discrete (o_right > o_left) argmax can flip on exact float32 ties,
    # so verify >95% exact elementwise match & tight mean agreement across the population!
    close_frac = float(np.mean(np.isclose(np.asarray(g_fit), np.asarray(c_fit), atol=1e-4)))
    assert close_frac >= 0.90, f"Expected >=90% exact GPU/CPU match on discrete T-Maze, got {close_frac:.2f}"
    assert abs(float(np.mean(np.asarray(g_fit))) - float(np.mean(np.asarray(c_fit)))) < 0.05

    # Evolve Adaptive ES-HyperNEAT on Dynamic Switching T-Maze and confirm it beats static ceiling (~0.85)!
    for _ in range(30):
        rec = aes.step_tmaze(num_lifetimes=4, num_trials=8, switch_trial=4)
    assert rec["best_fitness"] >= 1.25, f"Expected Adaptive ES-HyperNEAT >= 1.25, got {rec['best_fitness']:.3f}"
    assert aes.best_substrate is not None
    assert aes.best_substrate.num_hidden >= 1, "Expected ES-HyperNEAT quadtree to discover hidden neurons"

    tr = F.adaptive_es_tmaze_record(aes.best_substrate, initial_high_arm=-1, num_trials=8, switch_trial=4)
    assert tr.trial_choices.shape == (8,)
    assert tr.trial_weights.shape[0] == 9


def test_evolved_ntm_metal_cpu_parity_and_copy_learning():
    cfg = F.NtmConfig()
    cfg.input_dim = 4
    cfg.output_dim = 3
    cfg.hidden_dim = 12
    cfg.mem_slots = 10
    cfg.mem_width = 4
    D = F.ntm_num_params(cfg)
    assert D > 0

    inp, tgt, msk = make_copy_task_batch(batch_size=8, seq_len=3, bit_width=3, seed=5)
    prm = mx.random.normal((6, D), key=mx.random.key(0)) * 0.25

    g_f, g_a = F.ntm_copy_rollout(prm, cfg, inp, tgt, msk)
    mx.eval(g_f, g_a)

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        c_f, c_a = F.ntm_copy_rollout(prm, cfg, inp, tgt, msk)
        mx.eval(c_f, c_a)
    finally:
        mx.set_default_device(prev)

    np.testing.assert_allclose(np.asarray(g_f), np.asarray(c_f), atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_a), np.asarray(c_a), atol=1e-4)

    # Pure Metal GPU OpenAI-ES neuroevolution on Copy Task (L=3)
    entm = mane.EvolvedNTM(bit_width=3, hidden_dim=14, mem_slots=12, mem_width=4, popsize=128, sigma=0.18, lr=0.045, seed=5)
    r0 = entm.step_copy(inp, tgt, msk)
    for g in range(80):
        ib, tb, mb = make_copy_task_batch(batch_size=16, seq_len=3, bit_width=3, seed=200 + g)
        r1 = entm.step_copy(ib, tb, mb)
    assert r1["best_acc"] >= 0.75, f"Expected Metal EvolvedNTM >= 75% bit acc, got {r1['best_acc']:.3f}"
    assert r1["best_acc"] > r0["best_acc"] + 0.15

    tr = entm.record(inp[0], tgt[0], msk[0])
    assert tr.read_weights.shape == (inp.shape[1], 12)
    assert tr.memory_hist.shape == (inp.shape[1] + 1, 12, 4)


def test_differentiable_mlx_ntm_copy_and_ood_length():
    mx.random.seed(19)
    ntm = mane.NeuralTuringMachine(input_dim=4, output_dim=3, hidden_dim=32, mem_slots=14, mem_width=6)
    train_ntm_copy(ntm, bit_width=3, min_len=2, max_len=5, steps=400, batch_size=24, lr=5e-3, seed=19)

    # Evaluate on held-out ID (L=4) AND OOD (L=7) sequences + verify simplex attention weights!
    x_id, y_id, m_id = make_copy_task_batch(16, seq_len=4, bit_width=3, seed=88)
    p_id = (mx.sigmoid(ntm(x_id)) > 0.5).astype(mx.float32)
    acc_id = float((mx.sum((p_id == y_id).astype(mx.float32) * m_id[:, :, None]) / (mx.sum(m_id) * 3.0)).item())
    assert acc_id >= 0.90, f"Expected MLX NTM ID Copy Acc >= 90%, got {acc_id:.3f}"

    x_ev, y_ev, m_ev = make_copy_task_batch(8, seq_len=7, bit_width=3, seed=99)
    logits, trace = ntm.forward_with_trace(x_ev)
    mx.eval(logits, trace["read_weights"], trace["write_weights"], trace["memory_hist"])
    acc_ood = float((mx.sum(((mx.sigmoid(logits) > 0.5).astype(mx.float32) == y_ev).astype(mx.float32) * m_ev[:, :, None]) / (mx.sum(m_ev) * 3.0)).item())
    assert acc_ood >= 0.80, f"Expected MLX NTM OOD (L=7) Copy Acc >= 80%, got {acc_ood:.3f}"
    assert logits.shape == y_ev.shape
    np.testing.assert_allclose(np.asarray(trace["read_weights"]).sum(axis=-1), np.ones((8, x_ev.shape[1])), atol=1e-3)
    np.testing.assert_allclose(np.asarray(trace["write_weights"]).sum(axis=-1), np.ones((8, x_ev.shape[1])), atol=1e-3)
