"""Chapter 13 (Synergies with Generative AI) Showcase Animations on Apple Silicon MLX.

Generates three 4-panel animations:
  1. ``assets/model_merging.gif`` — Evolutionary Model Merging (Task Arithmetic, SLERP,
     TIES, DARE-TIES, and Data-Flow Space Layer-Stacking vs. Naive 50/50 Averaging).
  2. ``assets/world_models.gif`` — Ha & Schmidhuber (2018) V–M–C World Model (Vision VAE,
     MDN-RNN Dream Rollout, and CMA-ES Dream Evolution → Zero-Shot Real Transfer).
  3. ``assets/latent_variable_evolution.gif`` — MarioGAN-style Latent Variable Evolution
     (MLX Level Generator + C++20 Jump-Physics A* + CMA-ES & MAP-Elites QD Illumination).
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane
from mane import functional as F
from mane import viz
from mane.model_merge import _group_param_keys, merge_mlx_models


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(x + self.fc2(nn.gelu(self.fc1(x))))


class _SpecialistNet(nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 32, num_classes: int = 6, depth: int = 4) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = [_ResBlock(hidden) for _ in range(depth)]
        self.head = nn.Linear(hidden, num_classes)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _make_two_domain_data(n: int = 420, seed: int = 0) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [2.0, 0.2, 1.6, -0.3, 0.1, 0.0, 0.8, -0.6],
            [-2.0, -0.2, 1.5, 0.2, -0.1, 0.1, -0.7, 0.7],
            [0.2, 2.1, -1.6, 0.1, 0.2, -0.1, 0.6, 0.8],
            [0.1, -0.2, 0.1, 2.1, 1.6, -0.2, -0.8, -0.6],
            [-0.1, 0.2, -0.1, -2.1, 1.5, 0.3, 0.9, -0.1],
            [0.2, -0.1, 0.2, -0.1, -2.0, 2.1, -0.1, -0.9],
        ],
        dtype=np.float32,
    )
    X = np.zeros((n, 8), dtype=np.float32)
    y = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        c = i % 6
        y[i] = c
        X[i] = centers[c] + rng.normal(0, 0.72, 8)
    perm = rng.permutation(n)
    return mx.array(X[perm]), mx.array(y[perm])


def _pretrain_base(model: _SpecialistNet, X: mx.array, epochs: int = 30, lr: float = 0.015) -> None:
    """Unsupervised autoencoder pretraining on unlabeled data (shared LMC basin, untrained head)."""
    hidden = int(model.stem.weight.shape[0])
    dec = nn.Linear(hidden, int(X.shape[-1]))
    mx.eval(dec.parameters())
    opt = optim.Adam(learning_rate=lr)

    def _loss(m: _SpecialistNet, x: mx.array) -> mx.array:
        h = nn.gelu(m.stem(x))
        for blk in m.blocks:
            h = blk(h)
        return mx.mean((dec(h) - x) ** 2)

    vag = nn.value_and_grad(model, _loss)
    for _ in range(epochs):
        l, g = vag(model, X)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, l)


def _train_specialist(
    model: nn.Module, X: mx.array, y: mx.array, offset: int, epochs: int = 55, lr: float = 0.02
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


def main() -> None:
    print(f"Device: {mx.default_device()} | Running Chapter 13 Generative AI Neuroevolution Showcase...")
    t_all = time.perf_counter()

    # ========================================================================
    # 1. Evolutionary Model Merging (PS: Task Arith, SLERP, TIES, DARE-TIES + DFS)
    # ========================================================================
    t1 = time.perf_counter()
    X_tr, y_tr = _make_two_domain_data(420, seed=1)
    X_va, y_va = _make_two_domain_data(300, seed=2)
    y_tr_np, y_va_np = np.asarray(y_tr), np.asarray(y_va)
    Xa_tr, ya_tr = mx.array(np.asarray(X_tr)[y_tr_np < 3]), mx.array(y_tr_np[y_tr_np < 3])
    Xb_tr, yb_tr = mx.array(np.asarray(X_tr)[y_tr_np >= 3]), mx.array(y_tr_np[y_tr_np >= 3])
    Xa_va, ya_va = mx.array(np.asarray(X_va)[y_va_np < 3]), mx.array(y_va_np[y_va_np < 3])
    Xb_va, yb_va = mx.array(np.asarray(X_va)[y_va_np >= 3]), mx.array(y_va_np[y_va_np >= 3])

    mx.random.seed(0)
    base_m = _SpecialistNet()
    mx.eval(base_m.parameters())
    _pretrain_base(base_m, X_tr, epochs=30, lr=0.015)

    def _clone_base():
        m = _SpecialistNet()
        m.update(base_m.parameters())
        mx.eval(m.parameters())
        return m

    spec_a, spec_b = _clone_base(), _clone_base()
    _train_specialist(spec_a, Xa_tr, ya_tr, 0, epochs=42, lr=0.015)
    _train_specialist(spec_b, Xb_tr, yb_tr, 3, epochs=26, lr=0.010)

    def _eval_split(m: nn.Module) -> tuple[float, float, float]:
        pa = mx.argmax(m(Xa_va), axis=-1).astype(mx.int32)
        pb = mx.argmax(m(Xb_va), axis=-1).astype(mx.int32)
        pc = mx.argmax(m(X_va), axis=-1).astype(mx.int32)
        return (
            float(mx.mean(pa == ya_va).item()),
            float(mx.mean(pb == yb_va).item()),
            float(mx.mean(pc == y_va).item()),
        )

    def _eval_comb(m: nn.Module) -> float:
        return float(mx.mean(mx.argmax(m(X_va), axis=-1).astype(mx.int32) == y_va).item())

    # Naive 50/50 weight average baseline
    groups = _group_param_keys(base_m)
    naive_m = merge_mlx_models(
        base_m, [spec_a, spec_b], [0.5] * (2 * len(groups)), _SpecialistNet(), method="task_arithmetic"
    )

    ps_histories = {}
    best_ps_models = {}
    ties_merger = None
    for label, meth in [
        ("Task Arithmetic", "task_arithmetic"),
        ("SLERP", "slerp"),
        ("TIES-Merging", "ties"),
        ("DARE-TIES", "dare_ties"),
    ]:
        em = mane.EvolutionaryModelMerge(base_m, [spec_a, spec_b], _SpecialistNet, method=meth, popsize=24, sigma=0.55, seed=7)
        for _ in range(24):
            em.step(_eval_comb)
        ps_histories[label] = em.history
        best_ps_models[label] = em.build_model()
        if meth == "ties":
            ties_merger = em

    dfs = mane.DataFlowModelMerge([spec_a, spec_b], base_model=base_m, max_steps=6, popsize=32, seed=13)

    def _eval_dfs(m: mane.DataFlowMergedModel) -> float:
        # Prefer true cross-model interleaving (at least 1 active block from each specialist!)
        models_used = {int(st.model_idx) for st in m.genome.steps if st.active}
        acc = _eval_comb(m)
        return acc - (0.04 if len(models_used) < 2 else 0.0)

    for _ in range(24):
        dfs.step(_eval_dfs)
    dfs_model = dfs.build_model()

    entries = [
        ("Spec A", spec_a),
        ("Spec B", spec_b),
        ("Naive 50/50", naive_m),
        ("Task Arith", best_ps_models["Task Arithmetic"]),
        ("SLERP", best_ps_models["SLERP"]),
        ("TIES", best_ps_models["TIES-Merging"]),
        ("DARE-TIES", best_ps_models["DARE-TIES"]),
        ("DFS Stack", dfs_model),
    ]
    m_names, dom_a, dom_b, comb = [], [], [], []
    print(f"\n=== 1. Evolutionary Model Merging ({time.perf_counter()-t1:.1f}s) ===")
    for nm, mod in entries:
        aa, ab, ac = _eval_split(mod)
        m_names.append(nm)
        dom_a.append(aa)
        dom_b.append(ab)
        comb.append(ac)
        print(f"  {nm:<12} | DomA={aa*100:5.1f}% | DomB={ab*100:5.1f}% | Combined={ac*100:5.1f}%")

    # Extract per-layer TIES recipe parameters for heatmap
    raw_t = np.asarray(ties_merger.best_recipe, dtype=np.float32).reshape(len(groups), 5)
    ties_mat = np.zeros_like(raw_t)
    ties_mat[:, 0:2] = np.clip(raw_t[:, 0:2], 0.0, 2.0)
    ties_mat[:, 2:4] = 1.0 / (1.0 + np.exp(-np.clip(raw_t[:, 2:4], -4.0, 4.0)))
    ties_mat[:, 4] = np.clip(raw_t[:, 4], 0.2, 2.5)
    layer_lbls = ["Stem", "Blk0", "Blk1", "Blk2", "Blk3", "Head"][: len(groups)]

    out1 = viz.animate_model_merging(
        m_names, dom_a, dom_b, comb, ps_histories, dfs.history, dfs.best_genome,
        ties_mat, layer_lbls, Path("assets/model_merging.gif"), fps=3
    )
    print(f"Saved {out1} ({out1.stat().st_size / 1024 / 1024:.2f} MB)")

    # ========================================================================
    # 2. World Models (Ha & Schmidhuber 2018: V -> M -> Dream-C via CMA-ES)
    # ========================================================================
    t2 = time.perf_counter()
    wm = mane.WorldModel(latent_dim=8, rnn_hidden=32, num_mixtures=3, seed=11)
    rollouts = wm.collect_random_rollouts(num_episodes=140, max_steps=75)
    v_loss = wm.train_vae(rollouts["frames"], epochs=40, batch_size=128, lr=4e-3)
    m_loss = wm.train_mdn_rnn(rollouts, epochs=60, lr=4e-3)
    rand_score = wm.evaluate_real_zero_shot(mx.zeros((wm.ctrl_dims,), dtype=mx.float32), num_episodes=20, max_steps=120, seed=700)
    wm_hist = wm.evolve_controller_in_dream(
        rollouts, gens=36, popsize=32, sigma=0.50, dream_steps=90, eval_real_every=3
    )
    # Pick a long, actively-steering real+dream episode to animate
    best_rec = None
    best_score = -1.0
    for s in range(12):
        r = wm.record_real_and_dream(max_steps=100, seed=800 + s)
        sc = float(len(r["real_frames"])) + 20.0 * float(np.std(r["actions"]))
        if best_rec is None or sc > best_score:
            best_rec = r
            best_score = sc
    print(
        f"\n=== 2. World Models V-M-C ({time.perf_counter()-t2:.1f}s) ===\n"
        f"  VAE loss: {v_loss[0]:.2f} → {v_loss[-1]:.2f} | MDN-RNN loss: {m_loss[0]:.2f} → {m_loss[-1]:.2f}\n"
        f"  Random Policy Real Return={rand_score:.1f} → Dream-Evolved Zero-Shot Real Return={wm_hist[-1]['real_zero_shot']:.1f}"
    )
    out2 = viz.animate_world_model(best_rec, wm_hist, rand_score, Path("assets/world_models.gif"), fps=12)
    print(f"Saved {out2} ({out2.stat().st_size / 1024 / 1024:.2f} MB)")

    # ========================================================================
    # 3. Latent Variable Evolution (MarioGAN: MLX Generator + C++20 A* + MAP-Elites)
    # ========================================================================
    t3 = time.perf_counter()
    lve = mane.LatentVariableEvolution(height=10, width=20, latent_dim=12, seed=21)
    l_loss = lve.train_generator(num_levels=540, epochs=55, batch_size=64, lr=5e-3)
    cma_res = lve.evolve_cmaes(target_jumps=6, gens=30, popsize=36, sigma=0.90)
    me_res = lve.illuminate_map_elites(grid_shape=(10, 10), gens=45, batch_size=64)

    # Pick 3 diverse playable elites from the MAP-Elites archive (Easy, Medium, Hardcore)
    playable_idx = [i for i, ev in enumerate(me_res["elites_eval"]) if ev.playable]
    playable_idx.sort(key=lambda i: me_res["elites_eval"][i].difficulty)
    gallery = []
    if len(playable_idx) >= 3:
        picks = [playable_idx[0], playable_idx[len(playable_idx) // 2], playable_idx[-1]]
        for lbl, pi in zip(["Easy / Open", "Balanced / Coins", "Hardcore / Gaps"], picks):
            gallery.append((lbl, me_res["elites_tiles"][pi], me_res["elites_eval"][pi]))
    print(
        f"\n=== 3. Latent Variable Evolution ({time.perf_counter()-t3:.1f}s) ===\n"
        f"  Generator loss: {l_loss[0]:.2f} → {l_loss[-1]:.2f}\n"
        f"  CMA-ES Champion: Playable={cma_res['best_eval'].playable}, Jumps={cma_res['best_eval'].num_jumps}, "
        f"Gaps={cma_res['best_eval'].num_gaps}, Coins={cma_res['best_eval'].coins_collected}\n"
        f"  MAP-Elites Archive: {me_res['snapshots'][-1]['filled']}/100 Niches, QD={me_res['snapshots'][-1]['qd_score']:.1f}"
    )
    out3 = viz.animate_latent_variable_evolution(
        cma_res["best_tiles"],
        cma_res["best_eval"],
        me_res["snapshots"],
        gallery,
        Path("assets/latent_variable_evolution.gif"),
        fps=3,
    )
    print(f"Saved {out3} ({out3.stat().st_size / 1024 / 1024:.2f} MB) | Total elapsed {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
