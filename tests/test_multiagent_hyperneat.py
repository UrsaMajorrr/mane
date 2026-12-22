"""Tests for Multiagent HyperNEAT (D'Ambrosio & Stanley, 2008/2013) on Metal GPU + CPU."""

import mlx.core as mx
import pytest

import mane


def test_multiagent_hyperneat_metal_matches_cpu():
    """Fused Metal multi-agent CPPN decoder must match CPU fallback across team geometries & LEO."""
    subs = [
        mane.MultiAgentSubstrate.line([4, 6, 2], num_agents=4),
        mane.MultiAgentSubstrate.ring([4, 6, 2], num_agents=5, use_leo=True),
        mane.MultiAgentSubstrate.grid([4, 4, 2], team_shape=(2, 3), query_bias=False),
        mane.MultiAgentSubstrate.homogeneous([4, 6, 2], num_agents=4),
    ]
    orig_dev = mx.default_device()
    try:
        for idx, sub in enumerate(subs):
            ma = mane.MultiAgentHyperNEAT(sub, popsize=12, seed=10 + idx)
            # Grow topology slightly so hidden CPPN activations are exercised
            for _ in range(3):
                tp = ma.ask()
                mx.eval(tp)
                ma.tell(mx.mean(mx.abs(tp), axis=(1, 2)))

            batch = ma.cppn.ask()

            mx.set_default_device(mx.gpu)
            w_gpu = mane.functional.hyperneat_decode_multiagent(batch, sub._raw)
            mx.eval(w_gpu)

            mx.set_default_device(mx.cpu)
            w_cpu = mane.functional.hyperneat_decode_multiagent(batch, sub._raw)
            mx.eval(w_cpu)

            assert w_gpu.shape == (12, sub.num_agents, sub.params_per_agent)
            assert mx.allclose(w_gpu, w_cpu, atol=1e-4).item(), f"GPU/CPU mismatch on substrate #{idx}"

            if sub.agent_coord_dim == 0:
                # Homogeneous team: all K agents must have bit-identical decoded weights
                for k in range(1, sub.num_agents):
                    assert mx.allclose(w_gpu[:, 0, :], w_gpu[:, k, :], atol=1e-6).item()
    finally:
        mx.set_default_device(orig_dev)


def test_multiagent_non_contiguous_agent_coords_and_forward_shapes():
    """Transposed agent_coords and 2D/3D/4D multi-agent forward inputs must work identically."""
    ac_T = mx.transpose(mx.array([[-1.0, 0.0, 1.0], [0.5, -0.5, 0.25]], dtype=mx.float32))  # (3, 2) non-contiguous
    base_coords = [
        mx.array([[-1.0, -1.0], [0.0, -1.0], [1.0, -1.0]], dtype=mx.float32),
        mx.array([[-0.5, 1.0], [0.5, 1.0]], dtype=mx.float32),
    ]
    sub_nc = mane.MultiAgentSubstrate(base_coords, ac_T)
    sub_c = mane.MultiAgentSubstrate(base_coords, mx.contiguous(ac_T))
    mx.eval(sub_nc.queries, sub_c.queries)
    assert mx.allclose(sub_nc.queries, sub_c.queries, atol=1e-6).item()

    ma = mane.MultiAgentHyperNEAT(sub_c, popsize=6, seed=3)
    team_params = ma.ask()  # (6, 3, params_per_agent)

    # 2D shared input: (K, in_dim) -> (P, K, out_dim)
    y2 = ma.forward(team_params, mx.ones((3, 3), dtype=mx.float32), output_activation="tanh")
    # 3D per-team input: (P, K, in_dim) -> (P, K, out_dim)
    y3 = ma.forward(team_params, mx.ones((6, 3, 3), dtype=mx.float32), output_activation="tanh")
    # 4D batched per-team input: (P, K, B, in_dim) -> (P, K, B, out_dim)
    y4 = ma.forward(team_params, mx.ones((6, 3, 5, 3), dtype=mx.float32), output_activation="tanh")
    mx.eval(y2, y3, y4)

    assert y2.shape == (6, 3, 2)
    assert y3.shape == (6, 3, 2)
    assert y4.shape == (6, 3, 5, 2)
    assert mx.allclose(y2, y3, atol=1e-6).item()
    assert mx.allclose(y2[:, :, None, :], y4, atol=1e-6).item()


def test_multiagent_heterogeneous_role_specialization_impossible_for_homogeneous():
    """Single CPPN must specialize 4 agents to output 4 distinct target directions from identical inputs."""
    # All 4 agents receive the exact same observation [1, 1], but must produce distinct 2D role vectors
    # (N, E, S, W) around the unit circle — impossible with homogeneous weights!
    target_roles = mx.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=mx.float32)
    shared_obs = mx.ones((4, 2), dtype=mx.float32)

    sub = mane.MultiAgentSubstrate.ring([2, 2], num_agents=4, weight_threshold=0.05)
    ma = mane.MultiAgentHyperNEAT(sub, popsize=96, add_node_rate=0.08, add_conn_rate=0.12, seed=7)

    best_mse = 1.0
    for _ in range(120):
        team_params = ma.ask()
        out = ma.forward(team_params, shared_obs, output_activation="tanh")  # (P, 4, 2)
        mse = mx.mean(mx.square(out - target_roles[None, :, :]), axis=(1, 2))
        ma.tell(1.0 / (mse + 1e-2))
        cur_min = float(mx.min(mse).item())
        if cur_min < best_mse:
            best_mse = cur_min

    # Homogeneous theoretical lower bound on zero-mean unit vectors is MSE = 0.50
    assert best_mse < 0.05, f"Multiagent HyperNEAT failed to specialize roles (best_mse={best_mse:.4f})"


def test_multiagent_pursuit_metal_matches_cpu_and_record():
    """Fused Metal cooperative pursuit rollout must match CPU fallback and trajectory recorder."""
    sub = mane.MultiAgentSubstrate.ring([6, 8, 2], num_agents=4)
    ma = mane.MultiAgentHyperNEAT(sub, popsize=12, seed=21)
    team_params = ma.ask()
    key = mx.random.key(123)

    orig_dev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        r_gpu = ma.pursuit_rollout(team_params, key, num_episodes=3, max_steps=60)
        mx.eval(r_gpu)

        mx.set_default_device(mx.cpu)
        r_cpu = ma.pursuit_rollout(team_params, key, num_episodes=3, max_steps=60)
        mx.eval(r_cpu)

        assert r_gpu.shape == (12,)
        assert mx.allclose(r_gpu, r_cpu, atol=1e-2).item()
    finally:
        mx.set_default_device(orig_dev)

    # Record trajectory for team 0 and verify shapes & consistency
    traj = ma.record_pursuit(team_params[0], mx.random.key(42), max_steps=60)
    mx.eval(traj.agent_positions, traj.prey_positions)
    assert traj.agent_positions.ndim == 3
    assert traj.agent_positions.shape[1] == 4
    assert traj.agent_positions.shape[2] == 2
    assert traj.prey_positions.shape == (traj.agent_positions.shape[0], 2)


def test_multiagent_hyperneat_solves_pursuit_and_scales_zero_shot():
    """Evolve a 4-agent team on Cooperative Pursuit, then scale zero-shot to 8 agents!"""
    sub_4 = mane.MultiAgentSubstrate.ring([6, 8, 2], num_agents=4)
    sub_8 = mane.MultiAgentSubstrate.ring([6, 8, 2], num_agents=8)
    ma = mane.MultiAgentHyperNEAT(sub_4, popsize=64, seed=7)
    rng = mx.random.key(0)

    for _ in range(40):
        rng, key = mx.random.split(rng)
        teams = ma.ask()
        fit = ma.pursuit_rollout(teams, key, num_episodes=8, max_steps=140)
        ma.tell(fit)

    # Must achieve reliable prey capture (capture reward starts at 10.0+)
    assert ma.best_fitness > 11.0, f"4-agent Multiagent HyperNEAT failed to capture prey (best={ma.best_fitness:.2f})"

    # Zero-shot scale the EXACT same evolved CPPN from 4 agents -> 8 agents!
    team_8 = ma.decode_genome(ma.best_genome, substrate=sub_8)
    assert team_8.shape == (1, 8, sub_4.params_per_agent)
    eval_8 = ma.pursuit_rollout(team_8, mx.random.key(777), substrate=sub_8, num_episodes=16, max_steps=140)
    mx.eval(eval_8)
    assert float(eval_8[0].item()) > 11.0, (
        f"Zero-shot 4->8 agent scaling underperformed ({float(eval_8[0].item()):.2f})"
    )


def test_z_stack_and_coupled_multiagent_3d_inter_agent_connections():
    """Verify canonical 1D z_stack and coupled 3D (x1, y1, z1, x2, y2, z2, d) inter-agent substrate."""
    # 1. Decentralized z_stack: K=4 slices along z in [-1, 1]
    z_sub = mane.MultiAgentSubstrate.z_stack([4, 6, 2], num_agents=4)
    assert z_sub.agent_coord_dim == 1
    assert z_sub.cppn_input_dim == 6  # (x1, y1, x2, y2, d, z)
    zs = [float(z_sub.agent_coords[k, 0].item()) for k in range(4)]
    assert zs[0] == pytest.approx(-1.0) and zs[-1] == pytest.approx(1.0)

    # 2. Coupled 3D multi-agent brain: inter-agent connections (z1 != z2) decoded in one Metal launch
    coupled = mane.Substrate.coupled_multiagent_3d([3, 4, 2], num_agents=3)
    assert coupled.coord_dim == 3
    assert coupled.cppn_input_dim == 7  # (x1, y1, z1, x2, y2, z2, d)
    assert coupled.layer_sizes == [9, 12, 6]

    # Verify cross-agent queries (z1 != z2) are present in the substrate query table
    q = coupled.queries
    mx.eval(q)
    cross_agent = mx.any(mx.abs(q[:, 2] - q[:, 5]) > 0.1).item()
    assert cross_agent, "Coupled 3D substrate must include inter-agent (z1 != z2) queries"

    hn = mane.HyperNEAT(coupled, popsize=8, seed=5)
    params = hn.ask()
    out = hn.forward(params, mx.ones((2, 9), dtype=mx.float32), output_activation="tanh")
    mx.eval(out)
    assert out.shape == (8, 2, 6)


def test_animate_multiagent_hyperneat_evolution(tmp_path):
    """Multiagent HyperNEAT 2x2 3D z-stack animation renders cleanly to GIF."""
    sub_4 = mane.MultiAgentSubstrate.z_stack([6, 6, 2], num_agents=4)
    sub_8 = mane.MultiAgentSubstrate.z_stack([6, 6, 2], num_agents=8)
    ma = mane.MultiAgentHyperNEAT(sub_4, popsize=16, seed=9)
    g0 = ma.cppn.population[0]
    rng = mx.random.key(1)
    for _ in range(4):
        rng, key = mx.random.split(rng)
        ma.tell(ma.pursuit_rollout(ma.ask(), key, num_episodes=2, max_steps=40))

    out_gif = tmp_path / "ma_hyperneat.gif"
    saved = mane.viz.animate_multiagent_hyperneat_evolution(
        milestone_genomes=[g0, ma.best_genome],
        milestone_labels=["Gen 0", "Gen 4"],
        cppn_config=ma.config,
        train_substrate=sub_4,
        scaled_substrate=sub_8,
        output_path=out_gif,
        max_steps=30,
        step_stride=10,
        hold_stage_frames=1,
        hold_end_frames=1,
        fps=6,
        dpi=60,
    )
    assert saved.exists() and saved.stat().st_size > 1000
