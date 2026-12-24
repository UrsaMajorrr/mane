"""Tests for POET (2019), Enhanced POET (2020), PATA-EC, CPPN terrains, and Metal POET walker."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F


def test_poet_walker_metal_matches_cpu_on_direct_and_cppn_terrains():
    """Verify single-dispatch coalesced Metal POET walker matches CPU fallback on both terrain encodings."""
    layers = [24, 16, 4]
    n_p = F.mlp_num_params(layers)
    rk = mx.random.key(11)
    k1, k2 = mx.random.split(rk)
    params = mx.random.normal((12, n_p), key=k1) * 0.25
    mx.eval(params)

    # 1. Direct obstacle-course terrain (roughness + stumps + pits + stairs)
    env_dir = mane.PoetEnv.direct(
        roughness=0.8, stump_height=0.35, pit_width=0.5, stair_height=0.18, terrain_seed=42, max_steps=160
    )
    mx.set_default_device(mx.gpu)
    g_dir = env_dir.evaluate_mlp(params, layers, k2, num_episodes=2)
    mx.eval(g_dir)
    mx.set_default_device(mx.cpu)
    c_dir = env_dir.evaluate_mlp(params, layers, k2, num_episodes=2)
    mx.eval(c_dir)
    mx.set_default_device(mx.gpu)
    diff_dir = float(mx.max(mx.abs(g_dir - c_dir)).item())
    assert diff_dir < 1.5, f"Direct POET walker Metal vs CPU mismatch: {diff_dir}"

    # 2. Unbounded 1D-CPPN terrain (Enhanced POET)
    cfg = F.NeatConfig()
    cfg.num_inputs = 3
    cfg.num_outputs = 2
    cfg.popsize = 4
    st = F.neat_init(cfg, seed=7)
    env_cppn = mane.PoetEnv.from_cppn(st.population[0], cfg, difficulty_scale=0.9, max_steps=160)
    mx.set_default_device(mx.gpu)
    g_cp = env_cppn.evaluate_mlp(params, layers, k2, num_episodes=2)
    mx.eval(g_cp)
    mx.set_default_device(mx.cpu)
    c_cp = env_cppn.evaluate_mlp(params, layers, k2, num_episodes=2)
    mx.eval(c_cp)
    mx.set_default_device(mx.gpu)
    diff_cp = float(mx.max(mx.abs(g_cp - c_cp)).item())
    assert diff_cp < 1.5, f"CPPN POET walker Metal vs CPU mismatch: {diff_cp}"

    # Trajectory recorder sanity
    traj = env_dir.record_mlp(params[0], layers, k2)
    assert traj.steps > 0
    assert traj.torso_xyth.shape == (traj.steps, 3)
    assert traj.keypoints.shape == (traj.steps, 12)


def test_pata_ec_rank_normalization_and_knn_novelty():
    """Verify Enhanced POET PATA-EC clipping, tie-aware [-0.5, +0.5] rank normalization, and k-NN novelty."""
    scores = mx.array(
        [
            [5.0, 50.0, 100.0, 250.0],   # clips to [10, 50, 100, 200] -> ranks [-0.5, -1/6, +1/6, +0.5]
            [200.0, 100.0, 50.0, 10.0],  # reversed specialist order -> [+0.5, +1/6, -1/6, -0.5]
            [50.0, 50.0, 50.0, 50.0],    # all tied -> all 0.0
        ],
        dtype=mx.float32,
    )
    desc = F.poet_pata_ec_descriptors(scores, mc_lower=10.0, mc_upper=200.0)
    mx.eval(desc)
    d_np = np.asarray(desc, dtype=np.float32)
    assert np.allclose(d_np[0], [-0.5, -1.0 / 6.0, 1.0 / 6.0, 0.5], atol=1e-5)
    assert np.allclose(d_np[1], [0.5, 1.0 / 6.0, -1.0 / 6.0, -0.5], atol=1e-5)
    assert np.allclose(d_np[2], [0.0, 0.0, 0.0, 0.0], atol=1e-5)

    # Candidate identical to env 0 has 0 novelty vs [env 0], while reversed env 1 has high novelty!
    nov = F.poet_knn_novelty(desc[:2], desc[0:1], k=1)
    mx.eval(nov)
    assert float(nov[0].item()) < 1e-5
    assert float(nov[1].item()) > 1.0


def test_poet_coevolution_admits_niches_and_transfers():
    """Verify Original POET (2019) evolves walkers, passes Minimal Criterion, admits niches, and transfers."""
    poet = mane.POET(
        hidden_dim=16,
        es_popsize=32,
        es_sigma=0.16,
        es_lr=0.08,
        max_active=4,
        mc_lower=10.0,
        mc_upper=250.0,
        repro_threshold=28.0,
        solve_threshold=55.0,
        mutate_interval=4,
        transfer_interval=3,
        max_admitted_per_cycle=2,
        num_children_per_parent=3,
        max_steps=260,
        num_episodes=1,
        seed=11,
    )
    hist = poet.run(18)
    assert len(hist) == 18
    assert len(poet.all_niches) >= 3, f"Expected POET to invent & admit new terrains, got {len(poet.all_niches)}"
    assert poet.annecs >= 1, f"Expected POET to solve >= 1 terrain (ANNECS), got {poet.annecs}"
    assert max(n.env.complexity_score for n in poet.all_niches) > 0.15


def test_enhanced_poet_cppn_terrains_pata_ec_and_annecs():
    """Verify Enhanced POET (2020) evolves unbounded 1D-CPPN terrains with PATA-EC novelty and ANNECS growth."""
    ep = mane.EnhancedPOET(
        terrain_mode="cppn",
        hidden_dim=16,
        es_popsize=48,
        es_sigma=0.18,
        es_lr=0.08,
        es_steps_per_iter=2,
        max_active=4,
        mc_lower=10.0,
        mc_upper=250.0,
        repro_threshold=28.0,
        solve_threshold=55.0,
        mutate_interval=4,
        transfer_interval=3,
        max_admitted_per_cycle=2,
        num_children_per_parent=3,
        max_steps=260,
        num_episodes=1,
        seed=23,
    )
    ep.run(22)
    assert len(ep.all_niches) >= 3, f"Expected Enhanced POET to invent CPPN terrains, got {len(ep.all_niches)}"
    assert ep.annecs >= 1, f"Expected Enhanced POET ANNECS >= 1, got {ep.annecs}"
    # Verify invented terrains are genuinely backed by mutated CPPN genomes with non-flat elevation
    cppn_niches = [n for n in ep.all_niches if n.env.cppn_genome is not None]
    assert len(cppn_niches) == len(ep.all_niches)
    assert max(n.env.complexity_score for n in ep.all_niches) > 0.15


def test_box2d_bipedal_walker_poet_direct_and_cppn_render():
    """Verify authentic Gymnasium Box2D BipedalWalkerPOET builds direct & CPPN terrains and renders RGB frames."""
    from mane.poet_gym import HAS_BOX2D_GYM

    if not HAS_BOX2D_GYM:
        return

    layers = [24, 16, 4]
    n_p = F.mlp_num_params(layers)
    p0 = mx.zeros((n_p,), dtype=mx.float32)

    # 1. Direct POET 2019 Box2D obstacle course
    cfg_dir = mane.PoetGymConfig(
        name="hardcore_test",
        ground_roughness=1.2,
        stump_height=(0.4, 1.0),
        stump_width=(1.0, 2.0),
        pit_gap=(0.5, 1.2),
        stair_height=(0.4, 0.8),
        stair_width=(4, 5),
        stair_steps=(2, 4),
        terrain_seed=7,
    )
    env_dir = mane.GymPoetEnv(cfg_dir, max_steps=60, num_workers=1)
    frames, ret, _ = env_dir.render_episode(p0, layers, seed=0, max_steps=30, frame_stride=10)
    assert len(frames) >= 2
    assert frames[0].shape == (400, 600, 3) and frames[0].dtype == np.uint8
    assert np.isfinite(ret)

    # 2. Enhanced POET 2020 Box2D CPPN terrain
    ncfg = F.NeatConfig()
    ncfg.num_inputs = 3
    ncfg.num_outputs = 2
    ncfg.popsize = 2
    nst = F.neat_init(ncfg, seed=11)
    env_cppn = mane.GymPoetEnv.from_cppn(nst.population[0], ncfg, difficulty_scale=1.0, max_steps=60, num_workers=1)
    frames_c, ret_c, _ = env_cppn.render_episode(p0, layers, seed=0, max_steps=30, frame_stride=10)
    assert len(frames_c) >= 2
    assert frames_c[0].shape == (400, 600, 3)
    assert np.isfinite(ret_c)

