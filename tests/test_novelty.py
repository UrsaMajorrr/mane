import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import functional as F


def _numpy_exact_novelty(pop_d: np.ndarray, arch_d: np.ndarray, pop_f: np.ndarray, arch_f: np.ndarray, k: int):
    ref_d = np.concatenate([pop_d, arch_d], axis=0) if len(arch_d) > 0 else pop_d
    ref_f = np.concatenate([pop_f, arch_f], axis=0) if len(arch_f) > 0 else pop_f
    P, M = len(pop_d), len(ref_d)
    k_eff = min(k, M - 1)
    nov = np.zeros(P, dtype=np.float32)
    lc = np.zeros(P, dtype=np.float32)
    for i in range(P):
        d = np.sqrt(np.sum((ref_d - pop_d[i]) ** 2, axis=-1))
        d[i] = np.inf
        idx = np.argsort(d)[:k_eff]
        nov[i] = np.mean(d[idx])
        lc[i] = np.mean(pop_f[i] > ref_f[idx])
    return nov, lc


def test_novelty_knn_matches_numpy_exact_and_gpu_cpu_parity():
    """Verify Metal k-NN novelty & NSLC local competition match exact NumPy and CPU fallback."""
    rng = np.random.default_rng(42)
    arch_d = rng.uniform(0, 1, size=(50, 3)).astype(np.float32)
    arch_f = rng.normal(size=(50,)).astype(np.float32)
    pop_d = rng.uniform(0, 1, size=(24, 3)).astype(np.float32)
    pop_f = rng.normal(size=(24,)).astype(np.float32)

    for k in (5, 15, 32):
        arc = mane.NoveltyArchive(descriptor_dim=3, k=k, threshold_init=0.0, max_add_per_gen=64)
        arc.update(mx.array(arch_d), fitness=mx.array(arch_f))
        assert arc.size == 50

        # Test non-contiguous slice input as well
        pop_d_mx = mx.array(pop_d.T).T
        nov_gpu, lc_gpu = arc.score(pop_d_mx, fitness=mx.array(pop_f), return_local_competition=True)
        mx.eval(nov_gpu, lc_gpu)

        ref_nov, ref_lc = _numpy_exact_novelty(pop_d, arch_d, pop_f, arch_f, k)
        assert float(np.max(np.abs(np.asarray(nov_gpu) - ref_nov))) < 1e-5
        assert float(np.max(np.abs(np.asarray(lc_gpu) - ref_lc))) < 1e-5

        if mx.default_device() == mx.gpu:
            mx.set_default_device(mx.cpu)
            try:
                nov_cpu, lc_cpu = arc.score(pop_d_mx, fitness=mx.array(pop_f), return_local_competition=True)
                mx.eval(nov_cpu, lc_cpu)
            finally:
                mx.set_default_device(mx.gpu)
            assert float(mx.max(mx.abs(nov_gpu - nov_cpu)).item()) < 1e-5
            assert float(mx.max(mx.abs(lc_gpu - lc_cpu)).item()) < 1e-5


def test_novelty_archive_dynamic_threshold_and_fifo_cap():
    """Verify Lehman & Stanley (2011) dynamic rho_min adaptation and max_archive_size FIFO cap."""
    arc = mane.NoveltyArchive(
        descriptor_dim=2,
        k=5,
        threshold_init=0.1,
        target_add_high=2,
        adjust_gens=2,
        max_archive_size=10,
        max_add_per_gen=6,
    )
    # 1st gen adds up to max_add_per_gen novel points & raises threshold (> target_add_high=2)
    t_before = arc.threshold
    pts1 = mx.array([[float(i), 0.0] for i in range(8)], dtype=mx.float32)
    arc.update(pts1)
    assert arc.size == 6
    assert arc.threshold > t_before

    # Far-away batch pushes archive past max_archive_size=10 -> FIFO capped at 10
    pts2 = mx.array([[float(i) * 5.0, float(i) * 3.0] for i in range(8)], dtype=mx.float32)
    arc.update(pts2)
    assert arc.size == 10
    assert arc.descriptors.shape == (10, 2)

    # Identical collapsed points (novelty=0) for adjust_gens=2 -> threshold must decrease
    t_high = arc.threshold
    collapsed = mx.zeros((8, 2), dtype=mx.float32)
    arc.update(collapsed)
    arc.update(collapsed)
    assert arc.threshold < t_high


def test_novelty_search_solves_deceptive_hard_maze_lehman_stanley():
    """Canonical Lehman & Stanley (2011) test: pure Novelty Search escapes the Hard Maze trap!"""
    maze = mane.MazeRobot(preset="hard", max_steps=400)
    neat = mane.NEAT(
        num_inputs=10,
        num_outputs=2,
        popsize=128,
        weight_mutate_power=0.8,
        bias_mutate_power=0.8,
        add_node_rate=0.05,
        add_conn_rate=0.08,
        target_species=8,
        seed=42,
    )
    ns = mane.NoveltySearch(
        neat,
        descriptor_dim=2,
        mode="novelty",
        k=15,
        threshold_init=0.03,
        max_add_per_gen=6,
        seed=42,
    )

    solved = False
    for _ in range(120):
        batch = ns.ask()
        obj_fit, final_xy = maze.evaluate_neat(batch, return_final_xy=True)
        ns.tell(final_xy, objective=obj_fit)
        if ns.best_objective > 1.8:
            solved = True
            break

    assert solved, f"Novelty Search did not solve Hard Maze (best_obj={ns.best_objective:.3f}, archive={ns.archive.size})"
    best_batch = neat.compile_genome(ns.best_solution)
    traj = maze.record_neat(best_batch)
    assert traj.reached_goal
    assert ns.archive.size > 30


def test_novelty_search_nslc_and_hybrid_with_vector_strategy():
    """Verify NSLC and Hybrid (NS-ES) modes work seamlessly with vector strategies like SimpleGA/OpenAIES."""
    maze = mane.MazeRobot(preset="open", max_steps=220)
    layers = [10, 8, 2]
    nd = F.mlp_num_params(layers)

    for mode in ("nslc", "hybrid"):
        ga = mane.SimpleGA(nd, popsize=32, sigma=0.3, seed=3)
        ns = mane.NoveltySearch(ga, descriptor_dim=2, mode=mode, alpha=0.6, k=10, seed=3)
        for _ in range(10):
            sols = ns.ask()
            fit, xy = maze.evaluate_mlp(sols, layers, return_final_xy=True)
            scores = ns.tell(xy, objective=fit, solutions=sols)
            mx.eval(scores)
            assert scores.shape == (32,)
        assert ns.best_solution is not None
        assert ns.archive.size >= 1


def test_animate_novelty_search_maze(tmp_path):
    """Smoke test for the side-by-side Novelty vs Objective Hard Maze animation."""
    maze = mane.MazeRobot(preset="hard", max_steps=40)
    neat = mane.NEAT(10, 2, popsize=8, seed=1)
    batch = neat.ask()
    fit, xy = maze.evaluate_neat(batch, return_final_xy=True)
    neat.tell(fit)
    xy_np = np.asarray(xy, dtype=np.float32)
    hist = [
        {"gen": g, "pop_xy": xy_np, "archive_xy": xy_np[:4], "best_dist": 0.5 / g, "coverage": 10.0 * g, "solved": g == 2}
        for g in (1, 2)
    ]
    traj = maze.record_neat(neat.compile_genome(neat.best_genome))
    out = mane.viz.animate_novelty_search_maze(
        maze.spec, hist, hist, traj, traj, tmp_path / "novelty.gif", rollout_frames=4, hold_end_frames=1, dpi=60
    )
    assert out.exists() and out.stat().st_size > 1000
