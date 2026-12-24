"""Render showcase animations for the entire NCA & NDP developmental families on Metal GPU:
  1. assets/nca_and_caneat.gif  — Growing Self-Repairing NCA, CA-NEAT, and HyperNCA
  2. assets/ndp_and_lifelong.gif — GCA, NDP Cellular Mitosis, and Lifelong Hebbian NDP
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def _make_emblem(size: int = 18) -> mx.array:
    ys, xs = np.mgrid[0:size, 0:size]
    cy = cx = (size - 1) / 2.0
    dx = (xs - cx) / (size * 0.5)
    dy = (ys - cy) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    # Organic star-petal emblem with golden core & cyan-violet rim
    boundary = 0.72 + 0.11 * np.cos(5.0 * ang)
    alpha = (r < boundary).astype(np.float32)
    core = r < 0.34
    red = np.where(core, 0.98, 0.18 + 0.45 * (0.5 + 0.5 * np.sin(3.0 * ang))) * alpha
    green = np.where(core, 0.78, 0.75 * (1.0 - 0.3 * r)) * alpha
    blue = np.where(core, 0.18, 0.96) * alpha
    return mx.array(np.stack([red, green, blue, alpha], axis=-1), dtype=mx.float32)


def run_nca_showcase() -> Path:
    t0 = time.perf_counter()
    # 1. Growing & Self-Repairing NCA (550 pool-regeneration steps on 16x16 emblem!)
    size = 16
    target = _make_emblem(size)
    nca = mane.NCA(channels=12, hidden_dim=64, fire_rate=0.5, alive_threshold=0.1, step_size=1.0)
    params, losses = nca.train_pool(
        target,
        train_steps=550,
        pool_size=32,
        batch_size=8,
        rollout_min=20,
        rollout_max=30,
        damage_count=2,
        lr=6e-3,
        seed=42,
    )
    dmg_step = 28
    traj_mx = nca.rollout_trajectory(
        nca.seed(1, size, size),
        params,
        steps=60,
        rng_key=mx.random.key(7),
        damage_step=dmg_step,
        damage_circle=(size * 0.56, size * 0.46, size * 0.24),
    )
    mx.eval(*traj_mx)
    nca_traj = [np.asarray(g[0], dtype=np.float32) for g in traj_mx]
    print(f"NCA trained in {time.perf_counter()-t0:.2f}s | loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

    # 2. CA-NEAT Evolved Cellular Automaton (90 gens on Metal GPU!)
    t1 = time.perf_counter()
    target_ca = _make_emblem(14)
    ca = mane.CANEAT(channels=4, popsize=80, use_sobel=True, fire_rate=1.0, step_size=0.35, seed=9)
    seed_ca = ca.seed(80, 14, 14)
    rk = mx.random.key(1)
    for _ in range(90):
        rk, sk = mx.random.split(rk)
        b = ca.ask()
        out = ca.rollout(seed_ca, b, 14, sk)
        fit = -mx.mean(mx.square(out - target_ca), axis=(1, 2, 3))
        ca.tell(fit)
    best_ca = ca.best_genome
    ca_traj_mx = ca.rollout_genome(best_ca, 14, 14, steps=18, rng_key=mx.random.key(3))
    mx.eval(*ca_traj_mx)
    ca_traj = [np.asarray(g[0], dtype=np.float32) for g in ca_traj_mx]
    ca_lbl = f"H={best_ca.num_hidden}, E={best_ca.num_enabled_connections} (fit={ca.best_fitness:+.3f})"
    print(f"CA-NEAT evolved in {time.perf_counter()-t1:.2f}s | {ca_lbl}")

    # 3. HyperNCA -> CartPole 500/500
    t2 = time.perf_counter()
    layers = [4, 16, 2]
    hnca = mane.HyperNCA(layers, grid_height=8, grid_width=8, channels=6, hidden_dim=16, dev_steps=10)
    es = mane.OpenAIES(hnca.num_params, popsize=64, sigma=0.18, lr=0.08, seed=7)
    env = mane.CartPole(max_steps=500)
    rk = mx.random.key(5)
    for _ in range(25):
        rk, dk, ek = mx.random.split(rk, 3)
        hp = es.ask()
        w = hnca.decode(hp, dk)
        fit = env.evaluate_mlp(w, layers, ek, num_episodes=4)
        es.tell(hp, fit)
        mx.eval(es.state, fit)

    # Record HyperNCA substrate development across steps 0..dev_steps
    hn_grids, hn_weights = [], []
    orig_ds = hnca.config.dev_steps
    best_hp = mx.expand_dims(es.best_params, 0)
    for s in range(orig_ds + 1):
        hnca.config.dev_steps = s
        w_s, g_s = hnca.develop_and_decode(best_hp, mx.random.key(99))
        mx.eval(w_s, g_s)
        hn_grids.append(np.asarray(g_s[0], dtype=np.float32))
        hn_weights.append(np.asarray(w_s[0], dtype=np.float32))
    hnca.config.dev_steps = orig_ds
    print(f"HyperNCA evolved in {time.perf_counter()-t2:.2f}s | CartPole best={es.best_fitness:.1f}/500")

    return viz.animate_nca_family(
        nca_traj,
        np.asarray(target, dtype=np.float32),
        dmg_step,
        ca_traj,
        ca_lbl,
        hn_grids,
        hn_weights,
        float(es.best_fitness),
        Path("assets/nca_and_caneat.gif"),
        fps=10,
    )


def run_ndp_showcase() -> Path:
    t0 = time.perf_counter()
    # 1. GCA Ring Graph Harmonic Wave
    n_ring = 16
    gca = mane.GCA(node_dim=4, hidden_dim=24, agg_mode="mean", fire_rate=1.0, step_size=0.4)
    adj = gca.ring_graph(n_ring, k=2)
    h0_np = np.zeros((1, n_ring, 4), dtype=np.float32)
    h0_np[0, 0, :] = [1.0, 0.0, 1.0, 0.0]
    h0_np[0, 4, :] = [0.0, 1.0, 0.0, 1.0]
    h0 = mx.array(h0_np)
    ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False, dtype=np.float32)
    tgt = mx.array(np.stack([np.cos(ang), np.sin(ang), np.cos(2 * ang), np.sin(2 * ang)], axis=-1))[None]
    p_gca = mx.random.normal((gca.num_params,), key=mx.random.key(1)) * 0.1
    m_g = mx.zeros_like(p_gca); v_g = mx.zeros_like(p_gca)
    vag = mx.value_and_grad(lambda p: mx.mean(mx.square(gca.rollout(h0, adj, p, 12, mx.random.key(0)) - tgt)))
    for st in range(1, 161):
        l, g = vag(p_gca)
        m_g = 0.9 * m_g + 0.1 * g; v_g = 0.999 * v_g + 0.001 * mx.square(g)
        p_gca = p_gca - 0.02 * (m_g / (1.0 - 0.9**st)) / (mx.sqrt(v_g / (1.0 - 0.999**st)) + 1e-8)
        mx.eval(p_gca, m_g, v_g, l)
    gca_traj_mx = gca.rollout_trajectory(h0, adj, p_gca, 14, mx.random.key(0))
    mx.eval(*gca_traj_mx)
    gca_traj = [np.asarray(s[0], dtype=np.float32) for s in gca_traj_mx]
    print(f"GCA trained in {time.perf_counter()-t0:.2f}s | final MSE={float(l.item()):.4f}")

    # 2. NDP Mitosis Growth -> XOR (start from 4 seed cells & grow rich structured interneurons!)
    t1 = time.perf_counter()
    ndp = mane.NDP(
        num_inputs=2, num_outputs=1, init_nodes=4, max_nodes=14, node_dim=6,
        hidden_dim=16, dev_steps=6, mitosis_threshold=-0.25, max_divisions_per_step=2, recurrent_steps=3,
    )
    es_ndp = mane.OpenAIES(ndp.num_params, popsize=64, sigma=0.28, lr=0.12, seed=13)
    x_xor = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y_xor = mx.array([[-1.0], [1.0], [1.0], [-1.0]], dtype=mx.float32)
    x_b = mx.broadcast_to(mx.expand_dims(x_xor, 0), (64, 4, 2))
    rk = mx.random.key(0)
    for _ in range(85):
        rk, gk = mx.random.split(rk)
        p = es_ndp.ask()
        g = ndp.grow(p, gk)
        xor_fit = -mx.mean(mx.square(ndp.forward(g, x_b) - y_xor), axis=(1, 2))
        growth_bonus = 0.015 * mx.minimum(mx.astype(g.node_counts, mx.float32), mx.array(12.0))
        fit = xor_fit + growth_bonus
        es_ndp.tell(p, fit)
        mx.eval(es_ndp.state, fit)
    snaps = ndp.grow_trajectory(es_ndp.best_params, mx.random.key(0))
    ndp_snaps = []
    for s in snaps:
        mx.eval(s.weights, s.active_mask, s.node_counts)
        ndp_snaps.append((np.asarray(s.weights[0]), np.asarray(s.active_mask[0]), int(s.node_counts[0].item())))
    print(f"NDP evolved in {time.perf_counter()-t1:.2f}s | nodes: {ndp_snaps[0][2]} -> {ndp_snaps[-1][2]}, XOR fit={es_ndp.best_fitness:+.4f}")

    # 3. Lifelong NDP Online Hebbian Adaptation across mid-life cue flip
    t2 = time.perf_counter()
    lndp = mane.LifelongNDP(
        num_inputs=2, num_outputs=1, init_nodes=5, max_nodes=10, node_dim=6,
        hidden_dim=14, plasticity_hidden=12, dev_steps=3, eta_scale=0.35, recurrent_steps=2,
    )
    pop = 64
    es_ln = mane.OpenAIES(lndp.num_params, popsize=pop, sigma=0.22, lr=0.08, seed=17)
    n_ticks, flip_t = 30, 15
    rng_c = np.random.default_rng(7)
    cues = rng_c.choice([-1.0, 1.0], size=n_ticks).astype(np.float32)

    def eval_ln(pp, key):
        gr = lndp.grow(pp, key)
        w, b, m, hebb = gr.graph.weights, gr.graph.biases, gr.graph.active_mask, gr.hebb_coeffs
        pr = mx.zeros((pop,), dtype=mx.float32)
        p1 = mx.zeros((pop,), dtype=mx.float32)
        p2 = mx.zeros((pop,), dtype=mx.float32)
        for t in range(n_ticks):
            cv = float(cues[t]); tv = cv if t < flip_t else -cv
            obs = mx.stack([mx.full((pop,), cv), pr], axis=1)
            ao, _ = lndp.step(w, b, m, hebb, obs, reward=mx.zeros((pop,)))
            pred = mx.squeeze(ao, 1)
            sr = mx.where(pred * tv > 0.0, mx.ones((pop,)), -mx.ones((pop,)))
            _, w = lndp.step(w, b, m, hebb, obs, reward=sr)
            pr = sr
            if t < flip_t: p1 = p1 + (pred * tv > 0.0).astype(mx.float32)
            else: p2 = p2 + (pred * tv > 0.0).astype(mx.float32)
        return (p1 + 1.5 * p2) / (flip_t + 1.5 * (n_ticks - flip_t))

    rk = mx.random.key(3)
    for _ in range(35):
        rk, gk = mx.random.split(rk)
        p = es_ln.ask()
        f = eval_ln(p, gk)
        es_ln.tell(p, f)
        mx.eval(es_ln.state, f)

    # Record single-agent lifelong trajectory
    gr1 = lndp.grow(es_ln.best_params, mx.random.key(99))
    w, b, m, hebb = gr1.graph.weights, gr1.graph.biases, gr1.graph.active_mask, gr1.hebb_coeffs
    pr = mx.zeros((1,), dtype=mx.float32)
    ln_weights, ln_hits = [], []
    for t in range(n_ticks):
        cv = float(cues[t]); tv = cv if t < flip_t else -cv
        obs = mx.array([[cv, float(pr[0].item())]], dtype=mx.float32)
        ao, _ = lndp.step(w, b, m, hebb, obs, reward=mx.zeros((1,)))
        hit = 1.0 if float(ao[0, 0].item()) * tv > 0.0 else 0.0
        sr = mx.array([1.0 if hit > 0.5 else -1.0], dtype=mx.float32)
        _, w = lndp.step(w, b, m, hebb, obs, reward=sr)
        mx.eval(w)
        pr = sr
        ln_weights.append(np.asarray(w[0], dtype=np.float32))
        ln_hits.append(hit)
    ln_acc = [float(np.mean(ln_hits[max(0, i - 4) : i + 1])) for i in range(n_ticks)]
    print(f"Lifelong NDP evolved in {time.perf_counter()-t2:.2f}s | Phase1={np.mean(ln_hits[:flip_t]):.2f}, Phase2={np.mean(ln_hits[flip_t:]):.2f}")

    return viz.animate_ndp_family(
        gca_traj,
        np.asarray(adj, dtype=np.float32),
        ndp_snaps,
        (2, 1),
        ln_weights,
        ln_acc,
        flip_t,
        Path("assets/ndp_and_lifelong.gif"),
        fps=7,
    )


def main() -> None:
    print(f"Device: {mx.default_device()}")
    p1 = run_nca_showcase()
    print(f"Saved {p1} ({p1.stat().st_size / 1024 / 1024:.2f} MB)")
    p2 = run_ndp_showcase()
    print(f"Saved {p2} ({p2.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
