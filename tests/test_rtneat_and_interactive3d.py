import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import functional as F


def test_rtneat_min_lifetime_protection_and_single_slot_replacement():
    """Verify Stanley et al. (2005) rtNEAT protects young agents and replaces 1 worst eligible agent per interval."""
    rt = mane.RtNEAT(
        num_inputs=4,
        num_outputs=2,
        popsize=12,
        min_lifetime=20,
        replacement_interval=5,
        seed=7,
    )
    obs = mx.zeros((12, 4), dtype=mx.float32)
    # Assign deterministic distinct rewards: slot 3 always gets the lowest reward (-10.0)
    rewards = mx.array([float(i) for i in range(12)], dtype=mx.float32)
    rewards_np = np.arange(12, dtype=np.float32)
    rewards_np[3] = -10.0
    rewards = mx.array(rewards_np)

    # First 19 ticks: NO agent reaches min_lifetime=20 -> zero replacements!
    for _ in range(19):
        act = rt.act(obs)
        assert act.shape == (12, 2)
        assert rt.step(rewards) == -1
    assert rt.total_replacements == 0

    # Tick 20: all agents reach age 20 -> slot 3 (worst fitness) is hot-swapped!
    rep = rt.step(rewards)
    assert rep == 3
    assert rt.total_replacements == 1
    ages = rt.ages
    assert int(ages[3]) == 0
    assert all(int(ages[i]) == 20 for i in range(12) if i != 3)

    # Next 4 ticks: replacement_interval=5 -> no replacement until tick 25
    for _ in range(4):
        assert rt.step(rewards) == -1
    rep2 = rt.step(rewards)
    assert rep2 >= 0 and rep2 != 3  # slot 3 is protected because its age is only 5 < 20!


def test_rtneat_live_nero_arena_adapts_across_midrun_objective_flip():
    """Canonical Stanley et al. (2005) NERO test: rtNEAT squad learns to swarm beacon, then flips to evade live!"""
    pop = 36
    arena = mane.RtNeatArena(popsize=pop, approach_beacon=2.0, avoid_hazard=0.5, speed_bonus=0.1, seed=42)
    rt = mane.RtNEAT(
        arena.obs_dim,
        arena.action_dim,
        popsize=pop,
        min_lifetime=100,
        replacement_interval=8,
        fitness_ema_alpha=0.04,
        weight_mutate_power=0.6,
        add_node_rate=0.05,
        add_conn_rate=0.10,
        target_species=5,
        seed=42,
    )

    # Phase 1: Approach moving beacon (ticks 1..1500)
    p1_dists = []
    for t in range(1500):
        actions = rt.act(arena.observe())
        rew, info = arena.step(actions)
        replaced = rt.step(rew)
        if replaced >= 0:
            arena.reset_agent(replaced)
        if t >= 1200:
            p1_dists.append(info["mean_beacon_dist"])
    mean_approach_d = float(np.mean(p1_dists))

    # Phase 2: LIVE NERO REWARD FLIP mid-simulation (ZERO population resets!) -> Flee from beacon!
    arena.set_weights(approach_beacon=-2.0, avoid_hazard=0.3)
    p2_dists = []
    for t in range(1500):
        actions = rt.act(arena.observe())
        rew, info = arena.step(actions)
        replaced = rt.step(rew)
        if replaced >= 0:
            arena.reset_agent(replaced)
        if t >= 1200:
            p2_dists.append(info["mean_beacon_dist"])
    mean_evade_d = float(np.mean(p2_dists))

    assert rt.total_replacements > 250
    assert mean_approach_d < 0.55, f"rtNEAT failed to approach beacon (dist={mean_approach_d:.3f})"
    assert mean_evade_d > mean_approach_d + 0.35, (
        f"rtNEAT failed to flip from approach ({mean_approach_d:.3f}) to evade ({mean_evade_d:.3f})"
    )


def test_cppn_3d_metal_matches_cpu_and_exports_obj_stl(tmp_path):
    """Verify single-dispatch Metal 3D CPPN renderer matches CPU fallback and exports valid OBJ/STL meshes."""
    studio = mane.InteractiveCPPN3D(gallery_size=4, resolution=16, mirror_x=True, seed=11)
    vol_gpu = studio.render_volumes(resolution=14)
    mx.eval(vol_gpu)
    assert vol_gpu.shape == (4, 14, 14, 14, 4)

    # Verify bilateral symmetry (mirror_x=True): vol[:, :, :, ix, :] == vol[:, :, :, W-1-ix, :]
    v_np = np.asarray(vol_gpu, dtype=np.float32)
    assert float(np.max(np.abs(v_np[:, :, :, 0, :] - v_np[:, :, :, -1, :]))) < 1e-5

    if mx.default_device() == mx.gpu:
        mx.set_default_device(mx.cpu)
        try:
            vol_cpu = studio.render_volumes(resolution=14)
            mx.eval(vol_cpu)
        finally:
            mx.set_default_device(mx.gpu)
        assert float(mx.max(mx.abs(vol_gpu - vol_cpu)).item()) < 1e-4

    # Extract watertight Marching Tetrahedra mesh & verify OBJ + binary STL export
    mesh = studio.extract_mesh(0, resolution=18)
    assert mesh.num_vertices > 20 and mesh.num_faces > 20
    norms = np.asarray(mesh.normals, dtype=np.float32)
    cols = np.asarray(mesh.colors, dtype=np.float32)
    assert np.allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-3)
    assert float(cols.min()) >= 0.0 and float(cols.max()) <= 1.0

    obj_path = studio.save_obj(0, tmp_path / "artifact.obj", resolution=18)
    stl_path = studio.save_stl(0, tmp_path / "artifact.stl", resolution=18)
    assert obj_path.exists() and "v " in obj_path.read_text() and "f " in obj_path.read_text()
    # Binary STL exact byte size = 80 header + 4 count + 50 bytes per triangle
    assert stl_path.exists() and stl_path.stat().st_size == 84 + 50 * mesh.num_faces


def test_interactive_cppn_3d_breeding_and_undo_loop():
    """Verify EndlessForms-style interactive selection, crossover/mutation breeding, and undo stack."""
    studio = mane.InteractiveCPPN3D(gallery_size=6, resolution=14, seed=5)
    assert studio.generation == 0
    gen0_meshes = studio.extract_meshes(resolution=14)
    assert len(gen0_meshes) == 6
    assert all(m.num_faces > 0 for m in gen0_meshes)

    studio.select([0, 2], mutation_scale=1.2)
    assert studio.generation == 1
    gen1_meshes = studio.extract_meshes(resolution=14)
    assert len(gen1_meshes) == 6
    assert all(m.num_faces > 0 for m in gen1_meshes)

    assert studio.undo() is True
    assert studio.generation == 0
    assert studio.undo() is False


def test_animate_rtneat_and_3d_cppn_gallery(tmp_path):
    """Smoke tests for both rtNEAT arena and rotating 3D CPPN artifact gallery animations."""
    arena = mane.RtNeatArena(popsize=8, seed=1)
    rt = mane.RtNEAT(arena.obs_dim, arena.action_dim, popsize=8, min_lifetime=5, replacement_interval=2, seed=1)
    hist = []
    for t in range(1, 5):
        rew, info = arena.step(rt.act(arena.observe()))
        rt.step(rew)
        hist.append(
            {
                "tick": t, "pos": arena.pos.copy(), "heading": arena.heading.copy(),
                "beacon": arena.beacon.copy(), "hazard": arena.hazard.copy(),
                "species_ids": rt.species_ids, "ages": rt.ages.copy(),
                "mean_beacon_dist": info["mean_beacon_dist"],
                "replacements": rt.total_replacements, "num_species": rt.num_species,
            }
        )
    out_rt = mane.viz.animate_rtneat_arena(hist, tmp_path / "rt.gif", flip_tick=3, hold_end_frames=1, dpi=60)
    assert out_rt.exists() and out_rt.stat().st_size > 1000

    studio = mane.InteractiveCPPN3D(gallery_size=3, resolution=12, seed=3)
    meshes = studio.extract_meshes(resolution=12)
    out_3d = mane.viz.animate_cppn_3d_gallery(
        meshes, [f"Art {i}" for i in range(3)], tmp_path / "cppn3d.gif", num_frames=4, dpi=60
    )
    assert out_3d.exists() and out_3d.stat().st_size > 1000
