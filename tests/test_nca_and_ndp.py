"""Tests for NCA, CA-NEAT, HyperNCA, GCA, NDP, and Lifelong NDP."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F


def _make_target_ring(size: int = 16) -> mx.array:
    """Create a crisp RGBA target badge (cyan-gold ring on transparent background)."""
    ys, xs = np.mgrid[0:size, 0:size]
    cy = cx = (size - 1) / 2.0
    r = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / (size * 0.5)
    alpha = (r < 0.72).astype(np.float32)
    red = np.where(r < 0.36, 0.95, 0.15) * alpha
    green = np.where(r < 0.36, 0.75, 0.78) * alpha
    blue = np.where(r < 0.36, 0.20, 0.98) * alpha
    return mx.array(np.stack([red, green, blue, alpha], axis=-1), dtype=mx.float32)


def test_nca_metal_matches_cpu_and_trains_self_repair():
    """Verify population NCA Metal == CPU parity AND Mordvintsev sample-pool self-repair via mx.grad."""
    nca_pop = mane.NCA(channels=8, hidden_dim=16, fire_rate=0.6, alive_threshold=0.1, use_laplacian=True)
    rk = mx.random.key(11)
    k1, k2 = mx.random.split(rk)
    params_pop = mx.random.normal((6, nca_pop.num_params), key=k1) * 0.15
    grid0 = nca_pop.seed(6, 12, 12)
    mx.eval(params_pop, grid0)

    mx.set_default_device(mx.gpu)
    out_gpu = nca_pop.rollout(grid0, params_pop, 5, k2)
    mx.eval(out_gpu)

    mx.set_default_device(mx.cpu)
    out_cpu = nca_pop.rollout(grid0, params_pop, 5, k2)
    mx.eval(out_cpu)
    mx.set_default_device(mx.gpu)

    max_diff = float(mx.max(mx.abs(out_gpu - out_cpu)).item())
    assert max_diff < 1e-4, f"NCA Metal vs CPU mismatch: {max_diff}"

    # Train a compact Growing & Self-Repairing NCA on a 12x12 RGBA target badge
    target = _make_target_ring(12)
    nca = mane.NCA(channels=10, hidden_dim=40, fire_rate=0.5, alive_threshold=0.1, step_size=1.0)
    params, losses = nca.train_pool(
        target,
        train_steps=200,
        pool_size=24,
        batch_size=6,
        rollout_min=16,
        rollout_max=24,
        damage_count=1,
        lr=8e-3,
        seed=42,
    )
    assert losses[-1] < losses[0] * 0.25, f"Expected strong NCA loss drop: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Verify growth from single seed AND regeneration after punching a circular hole
    grown = nca.rollout(nca.seed(1, 12, 12), params, 22, mx.random.key(7))
    damaged = nca.damage(grown, cx=6.0, cy=6.0, radius=3.0)
    healed = nca.rollout(damaged, params, 22, mx.random.key(8))
    mx.eval(grown, damaged, healed)

    mse_damaged = float(mx.mean(mx.square(damaged[0, :, :, :4] - target)).item())
    mse_healed = float(mx.mean(mx.square(healed[0, :, :, :4] - target)).item())
    assert mse_healed < mse_damaged * 0.65, (
        f"Expected NCA to self-repair after circular damage: damaged={mse_damaged:.4f}, healed={mse_healed:.4f}"
    )


def test_ca_neat_metal_matches_cpu_and_evolves_pattern():
    """Verify fused Metal CA-NEAT matches CPU fallback and evolves a spatial morphogenesis pattern."""
    for use_sobel in (True, False):
        ca = mane.CANEAT(channels=4, popsize=12, use_sobel=use_sobel, fire_rate=0.8, step_size=0.25, seed=3)
        batch = ca.ask()
        grid0 = ca.seed(12, 10, 10)
        rk = mx.random.key(19)
        mx.eval(grid0)

        mx.set_default_device(mx.gpu)
        g_out = ca.rollout(grid0, batch, 4, rk)
        mx.eval(g_out)

        mx.set_default_device(mx.cpu)
        c_out = ca.rollout(grid0, batch, 4, rk)
        mx.eval(c_out)
        mx.set_default_device(mx.gpu)

        diff = float(mx.max(mx.abs(g_out - c_out)).item())
        assert diff < 1e-4, f"CA-NEAT Metal vs CPU mismatch (sobel={use_sobel}): {diff}"

    # Evolve a 10x10 pattern for 18 generations on Metal GPU
    target = _make_target_ring(10)
    ca = mane.CANEAT(channels=4, popsize=48, use_sobel=True, fire_rate=1.0, step_size=0.25, seed=9)
    seed_grid = ca.seed(48, 10, 10)
    rk = mx.random.key(0)
    first_best = None
    for _ in range(18):
        rk, sk = mx.random.split(rk)
        batch = ca.ask()
        out = ca.rollout(seed_grid, batch, 10, sk)
        fit = -mx.mean(mx.square(out - target), axis=(1, 2, 3))
        ca.tell(fit)
        if first_best is None:
            first_best = ca.best_fitness
    assert ca.best_fitness > first_best + 0.02


def test_hypernca_develops_substrate_and_solves_cartpole():
    """Verify HyperNCA grows 2D morphogenetic substrates into working CartPole MLP controllers."""
    layers = [4, 16, 2]
    hnca = mane.HyperNCA(layers, grid_height=6, grid_width=6, channels=6, hidden_dim=16, dev_steps=6)
    es = mane.OpenAIES(hnca.num_params, popsize=64, sigma=0.18, lr=0.08, seed=7)
    env = mane.CartPole(max_steps=500)
    rk = mx.random.key(5)

    for _ in range(18):
        rk, dk, ek = mx.random.split(rk, 3)
        hp = es.ask()
        w = hnca.decode(hp, dk)
        assert w.shape == (64, hnca.target_num_params)
        fit = env.evaluate_mlp(w, layers, ek, num_episodes=3)
        es.tell(hp, fit)
        mx.eval(es.state, fit)

    w_best, sub_best = hnca.develop_and_decode(mx.expand_dims(es.best_params, 0), mx.random.key(99))
    mx.eval(w_best, sub_best)
    assert sub_best.shape == (1, 6, 6, 6)
    assert es.best_fitness >= 250.0, f"Expected HyperNCA to balance CartPole strongly, got {es.best_fitness:.1f}"


def test_gca_message_passing_and_gradient_convergence():
    """Verify GCA supports ring/grid graphs, batched populations, and mx.grad optimization."""
    gca = mane.GCA(node_dim=4, hidden_dim=24, agg_mode="mean", fire_rate=1.0, step_size=0.4)
    adj = gca.ring_graph(12, k=2)
    h0_np = np.zeros((1, 12, 4), dtype=np.float32)
    h0_np[0, 0, :] = [1.0, 0.0, 1.0, 0.0]   # directional symmetry-breaking seed pair
    h0_np[0, 3, :] = [0.0, 1.0, 0.0, 1.0]
    h0 = mx.array(h0_np)

    # Target: smooth spatial wave around the ring
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False, dtype=np.float32)
    tgt = mx.array(np.stack([np.cos(angles), np.sin(angles), np.cos(2 * angles), np.sin(2 * angles)], axis=-1))[None]

    p = mx.random.normal((gca.num_params,), key=mx.random.key(1)) * 0.1
    m = mx.zeros_like(p)
    v = mx.zeros_like(p)

    def loss_fn(params):
        out = gca.rollout(h0, adj, params, steps=8, rng_key=mx.random.key(0))
        return mx.mean(mx.square(out - tgt))

    vag = mx.value_and_grad(loss_fn)
    loss0 = float(loss_fn(p).item())
    for step in range(1, 121):
        l, g = vag(p)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * mx.square(g)
        p = p - 0.02 * (m / (1.0 - 0.9**step)) / (mx.sqrt(v / (1.0 - 0.999**step)) + 1e-8)
        mx.eval(p, m, v, l)
    loss_end = float(loss_fn(p).item())
    assert loss_end < loss0 * 0.20, f"Expected GCA to learn graph wave: {loss0:.4f} -> {loss_end:.4f}"

    # Verify population-batched GCA shape
    p_pop = mx.random.normal((8, gca.num_params), key=mx.random.key(2)) * 0.1
    h_pop = mx.repeat(h0, 8, axis=0)
    out_pop = gca.rollout(h_pop, adj, p_pop, steps=4, rng_key=mx.random.key(3))
    mx.eval(out_pop)
    assert out_pop.shape == (8, 12, 4)


def test_ndp_mitosis_grows_topology_and_solves_xor():
    """Verify NDP grows networks via mitosis beyond seed size and evolves a working XOR controller."""
    ndp = mane.NDP(
        num_inputs=2,
        num_outputs=1,
        init_nodes=5,
        max_nodes=14,
        node_dim=6,
        hidden_dim=16,
        dev_steps=4,
        mitosis_threshold=-0.1,
        max_divisions_per_step=3,
        recurrent_steps=3,
    )
    es = mane.OpenAIES(ndp.num_params, popsize=64, sigma=0.25, lr=0.12, seed=13)
    x_xor = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y_xor = mx.array([[-1.0], [1.0], [1.0], [-1.0]], dtype=mx.float32)
    x_batch = mx.broadcast_to(mx.expand_dims(x_xor, 0), (64, 4, 2))
    rk = mx.random.key(0)

    saw_mitosis = False
    for _ in range(60):
        rk, gk = mx.random.split(rk)
        p = es.ask()
        grown = ndp.grow(p, gk)
        if int(mx.max(grown.node_counts).item()) > ndp.config.init_nodes:
            saw_mitosis = True
        preds = ndp.forward(grown, x_batch)  # (64, 4, 1)
        fit = -mx.mean(mx.square(preds - y_xor), axis=(1, 2))
        es.tell(p, fit)
        mx.eval(es.state, fit)

    assert saw_mitosis, "Expected NDP mitosis to spawn new nodes beyond init_nodes"
    assert es.best_fitness > -0.25, f"Expected grown NDP to solve XOR well, got fit={es.best_fitness:.4f}"

    # Verify inactive slots have strictly zero weights
    snaps = ndp.grow_trajectory(es.best_params, mx.random.key(0))
    assert len(snaps) == ndp.config.dev_steps + 1
    final_g = snaps[-1]
    mx.eval(final_g.weights, final_g.active_mask)
    w_np = np.asarray(final_g.weights)[0]
    m_np = np.asarray(final_g.active_mask)[0]
    inactive = np.where(m_np < 0.5)[0]
    if len(inactive) > 0:
        assert np.max(np.abs(w_np[inactive, :])) == 0.0
        assert np.max(np.abs(w_np[:, inactive])) == 0.0


def test_lifelong_ndp_adapts_online_across_midlife_cue_flip():
    """Verify Lifelong NDP uses local Hebbian plasticity to re-adapt online when task cue polarity flips!"""
    lndp = mane.LifelongNDP(
        num_inputs=2,
        num_outputs=1,
        init_nodes=5,
        max_nodes=10,
        node_dim=6,
        hidden_dim=14,
        plasticity_hidden=12,
        dev_steps=3,
        eta_scale=0.35,
        recurrent_steps=2,
        modulate_by_reward=True,
    )
    pop = 64
    es = mane.OpenAIES(lndp.num_params, popsize=pop, sigma=0.22, lr=0.08, seed=17)

    # Non-stationary associative cue task (20 lifetime ticks):
    #   Ticks 0..9:  target action = +cue  (reward = +1 if correct, -1 if wrong)
    #   Ticks 10..19: target action = -cue (mid-lifetime environment inversion!)
    #   obs = [cue, prev_reward] — purely local Hebbian plasticity rewires the grown network mid-life!
    cues = np.array([1, -1, 1, 1, -1, 1, -1, -1, 1, -1] * 2, dtype=np.float32)

    def eval_lifelong(params_pop: mx.array, key: mx.array):
        grown = lndp.grow(params_pop, key)
        w = grown.graph.weights
        b = grown.graph.biases
        m = grown.graph.active_mask
        hebb = grown.hebb_coeffs
        w0 = w

        prev_r = mx.zeros((pop,), dtype=mx.float32)
        p1_corr = mx.zeros((pop,), dtype=mx.float32)
        p2_corr = mx.zeros((pop,), dtype=mx.float32)
        for t in range(20):
            cue_v = float(cues[t])
            tgt_v = cue_v if t < 10 else -cue_v
            obs = mx.stack([mx.full((pop,), cue_v), prev_r], axis=1)
            # First act with current weights, compute reward, then apply reward-modulated Hebbian update
            act_out, _ = lndp.step(w, b, m, hebb, obs, reward=mx.zeros((pop,)))
            pred = mx.squeeze(act_out, 1)
            signed_r = mx.where(pred * tgt_v > 0.0, mx.ones((pop,)), -mx.ones((pop,)))
            _, w = lndp.step(w, b, m, hebb, obs, reward=signed_r)
            prev_r = signed_r
            if t < 10:
                p1_corr = p1_corr + (pred * tgt_v > 0.0).astype(mx.float32)
            else:
                p2_corr = p2_corr + (pred * tgt_v > 0.0).astype(mx.float32)

        # Reward strong performance in BOTH Phase 1 AND post-flip Phase 2!
        total_fit = (p1_corr + 1.5 * p2_corr) / 25.0
        dw_norm = mx.mean(mx.abs(w - w0), axis=(1, 2))
        return total_fit, p1_corr / 10.0, p2_corr / 10.0, dw_norm

    rk = mx.random.key(3)
    for _ in range(30):
        rk, gk = mx.random.split(rk)
        p = es.ask()
        fit, _, _, _ = eval_lifelong(p, gk)
        es.tell(p, fit)
        mx.eval(es.state, fit)

    # Evaluate best evolved Lifelong NDP on the exact cue-flip lifetime
    best_pop = mx.broadcast_to(mx.expand_dims(es.best_params, 0), (pop, lndp.num_params))
    fit_b, p1_acc, p2_acc, dw_norm = eval_lifelong(best_pop, mx.random.key(99))
    mx.eval(fit_b, p1_acc, p2_acc, dw_norm)
    assert float(dw_norm[0].item()) > 1e-3, "Expected online Hebbian weight updates during lifetime"
    assert float(p1_acc[0].item()) >= 0.70 and float(p2_acc[0].item()) >= 0.70, (
        f"Expected strong pre- and post-flip adaptation: phase1={p1_acc[0].item():.2f}, phase2={p2_acc[0].item():.2f}"
    )
