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


def test_nsga2_exact_fronts_crowding_and_nan_safety():
    """Verify exact Deb et al. (2002) NSGA-II non-dominated sorting and crowding distance."""
    # Front 0: (1.0, 0.0), (0.6, 0.5), (0.0, 1.0)
    # Front 1: (0.5, 0.4), (0.2, 0.45) [both dominated by (0.6, 0.5)]
    # Front 2: (0.1, 0.1)              [dominated by Front 1]
    # Front 3: (nan, 0.5)              [non-finite treated as -inf]
    obj1 = mx.array([1.0, 0.6, 0.0, 0.5, 0.2, 0.1, float("nan")], dtype=mx.float32)
    obj2 = mx.array([0.0, 0.5, 1.0, 0.4, 0.45, 0.1, 0.5], dtype=mx.float32)
    ranks, crowd, scores = F.nsga2_rank_and_crowding(obj1, obj2)
    mx.eval(ranks, crowd, scores)

    r_np = np.asarray(ranks)
    c_np = np.asarray(crowd)
    s_np = np.asarray(scores)
    assert list(r_np) == [0, 0, 0, 1, 1, 2, 3]
    # Boundary points on Front 0 must have infinite crowding distance
    assert np.isinf(c_np[0]) and np.isinf(c_np[2])
    assert np.isfinite(c_np[1]) and c_np[1] > 0.0
    # Composite score strictly orders Front 0 > Front 1 > Front 2 > Front 3
    assert min(s_np[0], s_np[1], s_np[2]) > max(s_np[3], s_np[4]) > s_np[5] > s_np[6]


def test_standalone_nslc_illuminates_12dof_arm_repertoire():
    """Verify standalone Pareto NSLC discovers a smooth, high-quality repertoire across the 12-DOF arm workspace."""
    L = 12
    scale = 1.0 / L

    def eval_arm(theta: mx.array):
        ang = mx.cumsum(theta, axis=1)
        x = mx.sum(mx.cos(ang), axis=1) * scale
        y = mx.sum(mx.sin(ang), axis=1) * scale
        bd = mx.stack([x, y], axis=1)
        # Smoothness quality in (0, 1]: 1.0 = zero joint variance (constant-curvature arc)
        fit = mx.exp(-mx.std(theta, axis=1))
        return bd, fit

    nslc = mane.NSLC(
        num_dims=L,
        descriptor_dim=2,
        popsize=64,
        k=15,
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.12,
        line_sigma=0.25,
        threshold_init=0.08,
        local_radius=0.06,
        max_archive_size=1024,
        max_add_per_gen=12,
        seed=7,
    )
    for _ in range(90):
        sols = nslc.ask()
        bd, fit = eval_arm(sols)
        nslc.tell(sols, bd, fit)

    mx.eval(nslc.archive_descriptors, nslc.archive_fitness)
    mean_q = float(mx.mean(nslc.archive_fitness).item())
    assert nslc.archive_size >= 150, f"Expected diverse repertoire, got archive_size={nslc.archive_size}"
    assert nslc.total_replaced >= 30, f"Expected local competition replacements, got {nslc.total_replaced}"
    assert nslc.pareto_front_size >= 2
    assert mean_q > 0.62, f"Expected high-quality smooth arms across niches, got mean_q={mean_q:.3f}"
    assert nslc.best_fitness > 0.90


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
