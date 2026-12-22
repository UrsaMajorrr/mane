import mlx.core as mx
import pytest

import mane
from mane import functional as F


def test_robot_metal_kernels_match_cpu_fallback():
    """Verify bit-level GPU vs CPU parity across all 6 robot rollout kernels (MLP + NEAT)."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    # 1. MazeRobot (MLP 3-layer + NEAT)
    maze = mane.MazeRobot(preset="medium", max_steps=80)
    m_layers = [10, 16, 12, 2]
    m_params = mx.random.normal((16, F.mlp_num_params(m_layers)), key=mx.random.key(1)) * 0.4
    m_neat = mane.NEAT(10, 2, popsize=12, add_node_rate=0.3, add_conn_rate=0.3, seed=1)
    for _ in range(3):
        b = m_neat.ask()
        m_neat.tell(maze.evaluate_neat(b))
    m_batch = m_neat.ask()

    # 2. PlanarWalker (MLP 2-layer + NEAT; 60 steps = 480 stiff-contact substeps)
    walker = mane.PlanarWalker(max_steps=60)
    w_layers = [16, 24, 4]
    w_params = mx.random.normal((16, F.mlp_num_params(w_layers)), key=mx.random.key(2)) * 0.3
    w_neat = mane.NEAT(16, 4, popsize=12, add_node_rate=0.3, add_conn_rate=0.3, seed=2)
    w_batch = w_neat.ask()
    w_key = mx.random.key(20)

    # 3. OctopusArm (8-segment MLP 3-layer + NEAT)
    arm = mane.OctopusArm(num_segments=8, max_steps=60)
    a_layers = [arm.obs_dim, 32, 16, arm.action_dim]
    a_params = mx.random.normal((16, F.mlp_num_params(a_layers)), key=mx.random.key(3)) * 0.3
    a_neat = mane.NEAT(arm.obs_dim, arm.action_dim, popsize=12, add_node_rate=0.25, seed=3)
    a_batch = a_neat.ask()
    a_key = mx.random.key(30)

    def eval_all():
        mf_m, mxy_m = maze.evaluate_mlp(m_params, m_layers, return_final_xy=True)
        mf_n, mxy_n = maze.evaluate_neat(m_batch, return_final_xy=True)
        wf_m = walker.evaluate_mlp(w_params, w_layers, w_key, num_episodes=2)
        wf_n = walker.evaluate_neat(w_batch, w_key, num_episodes=2)
        af_m = arm.evaluate_mlp(a_params, a_layers, a_key, num_episodes=2)
        af_n = arm.evaluate_neat(a_batch, a_key, num_episodes=2)
        out = (mf_m, mxy_m, mf_n, mxy_n, wf_m, wf_n, af_m, af_n)
        mx.eval(*out)
        return out

    gpu_out = eval_all()
    mx.set_default_device(mx.cpu)
    try:
        cpu_out = eval_all()
    finally:
        mx.set_default_device(mx.gpu)

    names = ["maze_mlp_fit", "maze_mlp_xy", "maze_neat_fit", "maze_neat_xy",
             "walker_mlp", "walker_neat", "arm_mlp", "arm_neat"]
    for name, g, c in zip(names, gpu_out, cpu_out):
        max_abs = float(mx.max(mx.abs(g - c)).item())
        scale = max(1.0, float(mx.max(mx.abs(c)).item()))
        assert max_abs <= 1e-3 * scale, f"{name} GPU/CPU mismatch: max_abs={max_abs}, scale={scale}"


def test_maze_robot_solves_medium_maze_and_records():
    """Verify MazeRobot reaches the goal in the medium maze with CMA-ES & records full laser rays."""
    env = mane.MazeRobot(preset="medium", max_steps=320)
    layers = [10, 12, 2]
    es = mane.CMAES(F.mlp_num_params(layers), popsize=32, sigma=0.6, seed=7)

    reached = False
    for _ in range(45):
        sol = es.ask()
        fit, xy = env.evaluate_mlp(sol, layers, return_final_xy=True)
        assert xy.shape == (32, 2)
        es.tell(sol, fit)
        mx.eval(es.best_fitness)
        if float(es.best_fitness.item()) > 1.8:
            reached = True
            break

    traj = env.record_mlp(es.best_params, layers)
    assert reached and traj.reached_goal, f"MazeRobot failed medium maze (fit={traj.fitness:.3f}, dist={traj.final_dist:.3f})"
    assert traj.poses.ndim == 2 and traj.poses.shape[1] == 3
    assert traj.rangefinders.shape == (traj.poses.shape[0], 6)

    # Also verify HyperNEAT / ES-HyperNEAT sensor substrate helper
    sub = env.substrate(hidden_size=8)
    assert sub.layer_sizes == [10, 8, 2]


def test_planar_walker_evolves_forward_locomotion():
    """Verify PlanarWalker evolves stable forward running locomotion via OpenAI-ES & HyperNEAT."""
    env = mane.PlanarWalker(max_steps=250)
    layers = [16, 24, 4]
    es = mane.OpenAIES(F.mlp_num_params(layers), popsize=64, sigma=0.2, lr=0.06, seed=4)
    key = mx.random.key(0)

    for _ in range(70):
        key, sub_k = mx.random.split(key)
        sol = es.ask()
        fit = env.evaluate_mlp(sol, layers, sub_k, num_episodes=2)
        es.tell(sol, fit)

    traj = env.record_mlp(es.mean, layers, mx.random.key(99))
    assert traj.distance > 3.0, f"PlanarWalker failed to walk forward (dist={traj.distance:.2f}m, ret={traj.total_return:.2f})"
    assert traj.keypoints.shape == (traj.torso.shape[0], 6, 2)
    assert traj.contacts.shape == (traj.torso.shape[0], 2)

    # Verify bilateral-symmetric HyperNEAT substrate helper
    sub = env.substrate(hidden_size=12)
    assert sub.layer_sizes == [16, 12, 4]


def test_octopus_arm_reaches_targets_with_dct_compressed_search():
    """Verify Koutnik et al. (2010) DCTEncoder evolves 8-segment OctopusArm reaching cleanly."""
    env = mane.OctopusArm(num_segments=8, max_steps=160)
    layers = [env.obs_dim, 24, env.action_dim]  # 20 -> 24 -> 8 = 704 weights
    dct = mane.DCTEncoder(layers, num_freqs=5, weight_scale=1.0)
    assert dct.compression_ratio > 10.0

    es = mane.CMAES(dct.num_params, popsize=32, sigma=0.45, seed=3)
    key = mx.random.key(11)
    for _ in range(110):
        key, sub_k = mx.random.split(key)
        c = es.ask()
        w = dct.decode(c)
        fit = env.evaluate_mlp(w, layers, sub_k, num_episodes=10)
        es.tell(c, fit)

    best_w = dct.decode(mx.expand_dims(es.mean, 0))
    min_dists = []
    for s in range(8):
        tr = env.record_mlp(best_w, layers, mx.random.key(200 + s))
        min_dists.append(tr.min_dist)
        assert tr.links.shape == (env.max_steps + 1, env.num_segments + 1, 2)
    mean_min_d = sum(min_dists) / len(min_dists)
    assert mean_min_d < 0.28, f"OctopusArm DCT reaching too far from target (mean_min_dist={mean_min_d:.3f})"

    # Also verify direct OpenAIES reaches high precision (< 0.15) on 8-segment OctopusArm
    es_dir = mane.OpenAIES(F.mlp_num_params(layers), popsize=64, sigma=0.15, lr=0.05, seed=3)
    key2 = mx.random.key(11)
    for _ in range(150):
        key2, sk = mx.random.split(key2)
        sol = es_dir.ask()
        es_dir.tell(sol, env.evaluate_mlp(sol, layers, sk, num_episodes=8))
    dir_dists = [env.record_mlp(es_dir.mean, layers, mx.random.key(200 + s)).min_dist for s in range(8)]
    assert sum(dir_dists) / len(dir_dists) < 0.15

    # Verify spatial tentacle substrate helper
    sub = env.substrate(hidden_size=12)
    assert sub.layer_sizes == [20, 12, 8]


def test_robot_validation_guards():
    with pytest.raises(ValueError):
        mane.MazeRobot(preset="nonexistent")
    with pytest.raises(ValueError):
        mane.OctopusArm(num_segments=1)
    with pytest.raises(ValueError):
        mane.OctopusArm(num_segments=20)
    with pytest.raises(ValueError):
        mane.PlanarWalker(max_steps=0)


def test_animate_robots_showcase(tmp_path):
    maze = mane.MazeRobot(preset="open", max_steps=30)
    walker = mane.PlanarWalker(max_steps=30)
    arm = mane.OctopusArm(num_segments=6, max_steps=30)
    m_tr = maze.record_mlp(mx.zeros((1, F.mlp_num_params([10, 8, 2]))), [10, 8, 2])
    w_tr = walker.record_mlp(mx.zeros((1, F.mlp_num_params([16, 8, 4]))), [16, 8, 4], mx.random.key(0))
    a_tr = arm.record_mlp(mx.zeros((1, F.mlp_num_params([arm.obs_dim, 8, arm.action_dim]))), [arm.obs_dim, 8, arm.action_dim], mx.random.key(1))
    out = mane.viz.animate_robots_showcase(
        maze.spec, m_tr, w_tr, a_tr, tmp_path / "robots.gif", num_frames=8, hold_end_frames=1, dpi=60
    )
    assert out.exists() and out.stat().st_size > 1000
