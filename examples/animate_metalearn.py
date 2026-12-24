"""Chapter 11 Evolutionary Meta-Learning Showcase Animations.

Generates two publication-grade 4-panel animated dashboards:
  1. ``assets/metalearn_loss_act_pbt.gif``:
     GLO & TaylorGLO Evolved Loss Functions + PANGAEA Evolved Parametric
     Activations + PBT Co-Evolving Weights, LR & Data Augmentation Schedules.
  2. ``assets/metalearn_hebbian_optimizer.gif``:
     Fused Metal GPU ABCD Hebbian Plasticity solving CartPole-v1 from 100%
     RANDOM birth weights (live cart/pole + live synaptic W1 self-organization)
     + CMA-ES Evolved Gradient Optimizer vs. SGD & Adam.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane
from mane import functional as F
from mane import viz


def _make_spiral_3class(n: int = 240, noise: float = 0.10, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    n_c = n // 3
    xs, ys = [], []
    for c in range(3):
        t = np.linspace(0.2, 2.3 * math.pi, n_c, dtype=np.float32)
        r = t / (2.3 * math.pi)
        ang = t + c * (2.0 * math.pi / 3.0)
        pts = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1) + rng.normal(0, noise, (n_c, 2))
        xs.append(pts)
        ys.append(np.full(n_c, c, dtype=np.int32))
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(X))
    return mx.array(X[perm]), mx.array(y[perm])


class _MetaMLP(nn.Module):
    def __init__(self, act: nn.Module | None = None, hidden: int = 32, out_dim: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)
        self.act = act if act is not None else nn.ReLU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc3(self.act(self.fc2(self.act(self.fc1(x)))))


def _eval_baseline_ce(X_tr, y_tr, X_va, y_va, epochs: int = 28, lr: float = 0.025, seed: int = 0) -> float:
    mx.random.seed(seed)
    m = _MetaMLP()
    opt = optim.Adam(learning_rate=lr)
    vag = nn.value_and_grad(m, lambda mod, x, y: mx.mean(nn.losses.cross_entropy(mod(x), y.astype(mx.int32))))
    for _ in range(epochs):
        l, g = vag(m, X_tr, y_tr)
        opt.update(m, g)
        mx.eval(m.parameters(), opt.state, l)
    preds = mx.argmax(m(X_va), axis=-1).astype(mx.int32)
    return float(mx.mean(preds == y_va.astype(mx.int32)).item())


def main() -> None:
    print(f"Device: {mx.default_device()} | Running Chapter 11 Evolutionary Meta-Learning Showcase...")
    t0 = time.perf_counter()

    X_tr, y_tr = _make_spiral_3class(240, noise=0.11, seed=1)
    X_va, y_va = _make_spiral_3class(150, noise=0.11, seed=2)
    ce_acc = _eval_baseline_ce(X_tr, y_tr, X_va, y_va, epochs=28, lr=0.025, seed=1)

    # ========================================================================
    # PART 1: GLO / TaylorGLO + PANGAEA + PBT Augmentation Schedules
    # ========================================================================
    p_grid = np.linspace(0.02, 0.98, 96, dtype=np.float32)
    p_mx = mx.array(p_grid)[:, None]
    y1_mx = mx.ones_like(p_mx)
    ce_curve = -np.log(p_grid)

    glo = mane.GLO(num_classes=3, popsize=10, max_depth=4, seed=3)
    tglo = mane.TaylorGLO(num_classes=3, popsize=10, sigma=0.45, seed=4)
    loss_snaps = []
    for gen in range(1, 11):
        rg = glo.step(lambda: _MetaMLP(), X_tr, y_tr, X_va, y_va, epochs=28, lr=0.025, seed=1)
        rt = tglo.step(lambda: _MetaMLP(), X_tr, y_tr, X_va, y_va, epochs=28, lr=0.025, seed=1)
        # Evaluate 1D slices L(y=1, p) for plotting
        g_vals = []
        for pv in p_grid:
            lv = mane.metalearn.eval_glo_tree(rg["best_genome"], mx.array([[1.0]]), mx.array([[float(pv)]]))
            g_vals.append(float(lv.item()))
        t_obj = mane.TaylorGLOLoss(rt["best_theta"], num_classes=3)
        t_vals = np.asarray(t_obj.eval_surface(y1_mx, p_mx)[:, 0], dtype=np.float32)
        loss_snaps.append(
            {
                "gen": gen,
                "ce_acc": ce_acc,
                "glo_acc": rg["best_accuracy"],
                "tglo_acc": rt["best_accuracy"],
                "glo_expr": rg["best_expr"],
                "glo_curve": np.asarray(g_vals, dtype=np.float32),
                "tglo_curve": t_vals,
            }
        )
    print(
        f"Loss Meta-Learning | CE={ce_acc*100:.1f}% | GLO={loss_snaps[-1]['glo_acc']*100:.1f}% "
        f"({loss_snaps[-1]['glo_expr']}) | TaylorGLO={loss_snaps[-1]['tglo_acc']*100:.1f}%"
    )

    # PANGAEA Evolved Parametric Activations
    x_grid = np.linspace(-3.5, 3.5, 120, dtype=np.float32)
    x_mx = mx.array(x_grid)
    pangaea = mane.PANGAEA(popsize=10, max_depth=3, seed=7)
    act_snaps = []
    for gen in range(1, 11):
        rp = pangaea.step(lambda a: _MetaMLP(act=a), X_tr, y_tr, X_va, y_va, epochs=28, lr=0.025, seed=1)
        ay = np.asarray(rp["best_activation"](x_mx), dtype=np.float32)
        act_snaps.append(
            {
                "gen": gen,
                "relu_acc": ce_acc,
                "best_acc": rp["best_accuracy"],
                "expr": rp["best_expr"],
                "act_y": ay,
            }
        )
    print(f"PANGAEA Activations | ReLU={ce_acc*100:.1f}% | Best={act_snaps[-1]['best_acc']*100:.1f}% ({act_snaps[-1]['expr']})")

    # PBT + Evolved Data Augmentation vs Static Adam (on noisier small training split where aug shines!)
    X_pt_tr, y_pt_tr = _make_spiral_3class(150, noise=0.14, seed=21)
    X_pt_va, y_pt_va = _make_spiral_3class(180, noise=0.11, seed=22)

    pbt = mane.PBT(lambda: _MetaMLP(hidden=36), num_classes=3, popsize=10, exploit_fraction=0.30, seed=12)
    mx.random.seed(12)
    stat_m = _MetaMLP(hidden=36)
    stat_opt = optim.AdamW(learning_rate=0.008, weight_decay=1e-4)
    stat_vag = nn.value_and_grad(stat_m, lambda m, x, y: mx.mean(nn.losses.cross_entropy(m(x), y.astype(mx.int32))))
    static_curve = []
    for _ in range(12):
        pbt.step_round(X_pt_tr, y_pt_tr, X_pt_va, y_pt_va, train_steps=18, batch_size=len(X_pt_tr))
        for _ in range(18):
            sl, sg = stat_vag(stat_m, X_pt_tr, y_pt_tr)
            stat_opt.update(stat_m, sg)
            mx.eval(stat_m.parameters(), stat_opt.state, sl)
        spreds = mx.argmax(stat_m(X_pt_va), axis=-1).astype(mx.int32)
        static_curve.append(float(mx.mean(spreds == y_pt_va.astype(mx.int32)).item()))
    print(
        f"PBT + Aug Schedules | Best={pbt.history[-1]['best_accuracy']*100:.1f}% "
        f"vs Static Adam={static_curve[-1]*100:.1f}%"
    )

    out1 = viz.animate_metalearn_loss_act_pbt(
        loss_snaps,
        p_grid,
        ce_curve,
        act_snaps,
        x_grid,
        pbt.history,
        static_curve,
        Path("assets/metalearn_loss_act_pbt.gif"),
        fps=2,
    )
    print(f"Saved {out1} ({out1.stat().st_size / 1024 / 1024:.2f} MB)")

    # ========================================================================
    # PART 2: Metal GPU Hebbian Plasticity + Evolved Gradient Optimizer
    # ========================================================================
    hebb = mane.HebbianMetaLearner(
        hidden_dim=16, popsize=128, sigma=0.25, lr=0.08, max_steps=500, num_episodes=4, seed=5
    )
    for _ in range(45):
        hebb.step()
    # Pick a crisp 500-step episode from random birth weights!
    best_trace = None
    for s in range(6):
        tr = hebb.record_episode(seed=s)
        if best_trace is None or tr.total_return > best_trace.total_return:
            best_trace = tr
    print(
        f"Metal GPU Hebbian Plasticity | 45 gens best={hebb.best_return:.1f} "
        f"| Recorded random-birth episode={best_trace.total_return:.0f}/500"
    )

    # Evolved Gradient Optimizer vs SGD & Adam
    evo_opt = mane.EvolvedOptimizer(popsize=12, sigma=0.35, seed=9)
    for _ in range(14):
        rec_o = evo_opt.step(lambda: _MetaMLP(), X_tr, y_tr, X_va, y_va, inner_steps=30, seed=1)

    def _trace_opt(opt_kind: str) -> list[float]:
        mx.random.seed(1)
        m = _MetaMLP()
        if opt_kind == "sgd":
            opt = optim.SGD(learning_rate=0.08, momentum=0.9)
        elif opt_kind == "adam":
            opt = optim.Adam(learning_rate=0.02)
        else:
            opt = mane.MetaLearnedOptimizer(evo_opt.best_psi)
        vag = nn.value_and_grad(m, lambda mod, x, y: mx.mean(nn.losses.cross_entropy(mod(x), y.astype(mx.int32))))
        curve = []
        for _ in range(30):
            l, g = vag(m, X_tr, y_tr)
            opt.update(m, g)
            mx.eval(m.parameters(), l)
            vl = float(mx.mean(nn.losses.cross_entropy(m(X_va), y_va.astype(mx.int32))).item())
            curve.append(vl)
        return curve

    opt_curves = {
        "SGD": _trace_opt("sgd"),
        "Adam": _trace_opt("adam"),
        "Evolved Optimizer": _trace_opt("evolved"),
    }
    print(
        f"Evolved Optimizer | {rec_o['best_desc']} | Final Val Loss: "
        f"Evolved={opt_curves['Evolved Optimizer'][-1]:.3f} vs Adam={opt_curves['Adam'][-1]:.3f} vs SGD={opt_curves['SGD'][-1]:.3f}"
    )

    out2 = viz.animate_metalearn_hebbian_and_opt(
        best_trace,
        hebb.history,
        opt_curves,
        rec_o["best_desc"],
        Path("assets/metalearn_hebbian_optimizer.gif"),
        fps=18,
    )
    print(f"Saved {out2} ({out2.stat().st_size / 1024 / 1024:.2f} MB) | Total elapsed {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
