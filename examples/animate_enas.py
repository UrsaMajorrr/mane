"""Chapter 10 Evolutionary Neural Architecture Search (ENAS) Showcase Animations.

Generates two publication-grade 4-panel animated dashboards:
  1. ``assets/enas_backprop_rnn.gif``:
     Backprop NEAT (Lamarckian MLX Adam on 2-Spiral) + Evolved RNN/LSTM Cell DAGs
     (multi-frequency sequence forecasting vs. Vanilla RNN & LSTM baselines).
  2. ``assets/enas_amoeba_pareto_multitask.gif``:
     AmoebaNet Regularized Aging Evolution + Multi-Objective NSGA-Net Pareto Front
     (Accuracy vs. Params + Hypervolume) + Multitask Soft-Ordering NAS across 4 tasks.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F
from mane import viz


def _make_two_spirals(n_per_arm: int = 110, noise: float = 0.08, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.25, 2.55 * math.pi, n_per_arm, dtype=np.float32)
    r = t / (2.55 * math.pi)
    x0 = np.stack([r * np.cos(t), r * np.sin(t)], axis=1) + rng.normal(0, noise, (n_per_arm, 2))
    x1 = np.stack([-r * np.cos(t), -r * np.sin(t)], axis=1) + rng.normal(0, noise, (n_per_arm, 2))
    X = np.concatenate([x0, x1], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n_per_arm, dtype=np.int32), np.ones(n_per_arm, dtype=np.int32)])
    perm = rng.permutation(len(X))
    return mx.array(X[perm]), mx.array(y[perm])


def _make_sequence_dataset(n_seq: int = 48, T: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    ts = np.linspace(0.0, 4.0 * math.pi, T + 1, dtype=np.float32)
    ph = rng.uniform(0.0, 2.0 * math.pi, (n_seq, 1)).astype(np.float32)
    freq = rng.uniform(0.85, 1.15, (n_seq, 1)).astype(np.float32)
    wave = 0.65 * np.sin(freq * ts[None, :] + ph) + 0.40 * np.cos(2.3 * freq * ts[None, :] - 0.7 * ph)
    X = mx.array(wave[:, :-1, None])
    y = mx.array(wave[:, 1:, None])
    return X, y


def _make_vision_shapes(n: int = 240, hw: int = 16, seed: int = 0) -> tuple[mx.array, mx.array]:
    """4-class synthetic 2D vision benchmark (Horiz-Waves, Vert-Waves, Bullseye, Checker)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, hw), np.linspace(-1, 1, hw), indexing="ij")
    imgs = np.zeros((n, hw, hw, 3), dtype=np.float32)
    labels = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        c = i % 4
        labels[i] = c
        sx, sy = rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22)
        f = rng.uniform(4.0, 6.2)
        x, y = xx - sx, yy - sy
        if c == 0:
            pat = 0.5 + 0.5 * np.sin(y * f)
        elif c == 1:
            pat = 0.5 + 0.5 * np.sin(x * f)
        elif c == 2:
            r = np.sqrt(x * x + y * y)
            pat = 0.5 + 0.5 * np.cos(r * f * 1.4)
        else:
            pat = ((np.sin(x * f) * np.sin(y * f)) > 0).astype(np.float32)
        imgs[i, :, :, 0] = pat + rng.normal(0, 0.22, (hw, hw))
        imgs[i, :, :, 1] = pat * rng.uniform(0.6, 1.0) + rng.normal(0, 0.22, (hw, hw))
        imgs[i, :, :, 2] = (1.0 - pat) * rng.uniform(0.5, 0.9) + rng.normal(0, 0.22, (hw, hw))
    perm = rng.permutation(n)
    return mx.array(imgs[perm]), mx.array(labels[perm])


def _make_multitask_datasets(seed: int = 0):
    rng = np.random.default_rng(seed)
    # Task 0: Concentric Rings
    X0 = rng.uniform(-1.2, 1.2, (220, 2)).astype(np.float32)
    r0 = np.sqrt(X0[:, 0] ** 2 + X0[:, 1] ** 2)
    y0 = ((r0 > 0.55) & (r0 < 1.05)).astype(np.int32)
    # Task 1: XOR Quadrants
    X1 = rng.uniform(-1.2, 1.2, (220, 2)).astype(np.float32)
    y1 = ((X1[:, 0] * X1[:, 1]) > 0.0).astype(np.int32)
    # Task 2: Two Moons-like Sinusoid Boundary
    X2 = rng.uniform(-1.2, 1.2, (220, 2)).astype(np.float32)
    y2 = (X2[:, 1] > 0.55 * np.sin(2.5 * X2[:, 0])).astype(np.int32)
    # Task 3: Checkerboard 2x2
    X3 = rng.uniform(-1.2, 1.2, (220, 2)).astype(np.float32)
    y3 = ((np.sin(2.6 * X3[:, 0]) * np.sin(2.6 * X3[:, 1])) > 0.0).astype(np.int32)

    raw = [(X0, y0), (X1, y1), (X2, y2), (X3, y3)]
    train = [(mx.array(x[:140]), mx.array(y[:140])) for x, y in raw]
    val = [(mx.array(x[140:]), mx.array(y[140:])) for x, y in raw]
    return train, val, ["Rings", "XOR", "Wave", "Checker"]


def main() -> None:
    print(f"Device: {mx.default_device()} | Running Chapter 10 ENAS Showcase...")
    t_start = time.perf_counter()

    # ========================================================================
    # PART 1: Backprop NEAT (2-Spiral) & Evolved RNN/LSTM Cells
    # ========================================================================
    X_sp_tr, y_sp_tr = _make_two_spirals(110, noise=0.06, seed=1)
    X_sp_va, y_sp_va = _make_two_spirals(65, noise=0.06, seed=2)

    lin = np.linspace(-1.25, 1.25, 90, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    grid_in = mx.array(np.stack([gx.ravel(), gy.ravel()], axis=1))

    bp = mane.BackpropNEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=16,
        add_node_rate=0.22,
        add_conn_rate=0.28,
        allowed_hidden_activations=[
            F.NeatActivation.Tanh,
            F.NeatActivation.Sin,
            F.NeatActivation.ReLU,
            F.NeatActivation.Gaussian,
        ],
        lamarckian=True,
        complexity_penalty=0.0015,
        seed=11,
    )
    bp_snaps = []
    for gen in range(1, 13):
        rec = bp.step(X_sp_tr, y_sp_tr, X_sp_va, y_sp_va, epochs=28, lr=0.07)
        probs = mx.sigmoid(bp.best_module(grid_in).squeeze(-1))
        mx.eval(probs)
        bp_snaps.append(
            {
                "gen": gen,
                "accuracy": float(bp.best_accuracy),
                "genome": bp.best_genome,
                "grid_probs": np.asarray(probs, dtype=np.float32).reshape(gx.shape),
            }
        )
    print(
        f"BackpropNEAT finished 12 gens | Best Spiral Acc={bp.best_accuracy*100:.1f}% "
        f"| Hidden={bp.best_genome.num_hidden}, Conns={bp.best_genome.num_enabled_connections}"
    )

    # Evolved RNN/LSTM Cell NAS
    X_seq_tr, y_seq_tr = _make_sequence_dataset(40, T=24, seed=3)
    X_seq_va, y_seq_va = _make_sequence_dataset(16, T=24, seed=4)
    _, rnn_base_mse = mane.RecurrentNAS.train_cell(
        F.rnn_cell_simple_seed(20, 6e-3), X_seq_tr, y_seq_tr, X_seq_va, y_seq_va, epochs=32
    )
    _, lstm_base_mse = mane.RecurrentNAS.train_cell(
        F.rnn_cell_lstm_seed(20, 6e-3), X_seq_tr, y_seq_tr, X_seq_va, y_seq_va, epochs=32
    )

    rnas = mane.RecurrentNAS(popsize=10, hidden_size=20, max_nodes=14, tournament_size=3, seed=7)
    rnn_snaps = []
    for gen in range(1, 13):
        rec = rnas.step(X_seq_tr, y_seq_tr, X_seq_va, y_seq_va, seq_to_seq=True, epochs=32)
        pred0 = rnas.best_model(X_seq_va[:1])[0, :, 0]
        mx.eval(pred0)
        rnn_snaps.append(
            {
                "gen": gen,
                "best_mse": float(rec["best_mse"]),
                "genome": rnas.best_genome,
                "seq_pred": np.asarray(pred0, dtype=np.float32),
            }
        )
    print(
        f"RecurrentNAS finished 12 gens | Evolved MSE={rnn_snaps[-1]['best_mse']:.4f} "
        f"(Vanilla RNN={rnn_base_mse:.4f}, LSTM={lstm_base_mse:.4f})"
    )

    out1 = viz.animate_backprop_neat_and_rnn(
        bp_snaps,
        np.asarray(X_sp_va, dtype=np.float32),
        np.asarray(y_sp_va, dtype=np.int32),
        (gx, gy),
        rnn_snaps,
        np.asarray(y_seq_va[0, :, 0], dtype=np.float32),
        {"rnn": rnn_base_mse, "lstm": lstm_base_mse},
        Path("assets/enas_backprop_rnn.gif"),
        fps=3,
    )
    print(f"Saved {out1} ({out1.stat().st_size / 1024 / 1024:.2f} MB)")

    # ========================================================================
    # PART 2: AmoebaNet + Multi-Objective NSGA-Net + Multitask Soft-Ordering NAS
    # ========================================================================
    X_vis_tr, y_vis_tr = _make_vision_shapes(192, hw=16, seed=10)
    X_vis_va, y_vis_va = _make_vision_shapes(80, hw=16, seed=11)

    amoeba = mane.AmoebaNet(popsize=12, sample_size=4, num_blocks=4, base_channels=10, input_hw=16, seed=5)
    for _ in range(10):
        amoeba.step_batch(X_vis_tr, y_vis_tr, X_vis_va, y_vis_va, num_classes=4, batch_size_eval=4, epochs=12, seed=5)
    amoeba_all_steps = [int(g.birth_step) for g in amoeba.state.history]
    amoeba_all_accs = [float(g.accuracy) for g in amoeba.state.history]
    print(
        f"AmoebaNet finished {amoeba.state.step} evals | Best Acc={amoeba.state.best_genome.accuracy*100:.1f}% "
        f"| Params={amoeba.state.best_genome.param_count}"
    )

    monas = mane.MultiObjectiveNAS(
        popsize=14, offspring_size=6, num_blocks=4, channel_choices=(6, 8, 12, 16), seed=8
    )
    for _ in range(10):
        monas.step(X_vis_tr, y_vis_tr, X_vis_va, y_vis_va, num_classes=4, epochs=11, seed=8)
    print(
        f"MultiObjectiveNAS finished 10 gens | Pareto Front={len(monas.pareto_front)} models | HV={monas.hypervolume:.3f}"
    )

    mt_tr, mt_va, task_names = _make_multitask_datasets(seed=15)
    mtnas = mane.MultitaskNAS(num_tasks=4, popsize=10, num_modules=4, depth=4, hidden_dim=28, seed=12)
    for _ in range(10):
        mtnas.step(mt_tr, mt_va, output_dims=[1, 1, 1, 1], epochs=36, seed=12)
    print(
        f"MultitaskNAS finished 10 gens | 4-Task Mean Acc={mtnas.state.best_genome.mean_accuracy*100:.1f}% "
        f"| Per-Task={[round(a*100, 1) for a in mtnas.state.best_genome.task_accuracies]}"
    )

    out2 = viz.animate_amoebanet_and_multiobjective_nas(
        amoeba.history_snapshots,
        amoeba_all_steps,
        amoeba_all_accs,
        monas.history_snapshots,
        mtnas.history,
        task_names,
        Path("assets/enas_amoeba_pareto_multitask.gif"),
        fps=2,
    )
    print(f"Saved {out2} ({out2.stat().st_size / 1024 / 1024:.2f} MB) | Total elapsed {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
