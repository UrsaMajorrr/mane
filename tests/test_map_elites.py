import mlx.core as mx
import numpy as np
import pytest

import mane


def _eval_12dof_arm(theta: mx.array):
    """Canonical Mouret & Clune (2015) / Vassiliades et al. (2018) 12-DOF redundant arm."""
    L = theta.shape[1]
    ang = mx.cumsum(theta, axis=1)
    x = mx.sum(mx.cos(ang), axis=1) / float(L)
    y = mx.sum(mx.sin(ang), axis=1) / float(L)
    bd = mx.stack([x, y], axis=1)
    fit = mx.exp(-mx.std(theta, axis=1))
    return bd, fit


def test_map_elites_grid_batch_dedup_and_bounds():
    """Verify exact grid cell indexing, batch-internal max-fitness winner, and NaN safety."""
    me = mane.MAPElites(
        num_dims=3,
        descriptor_dim=2,
        batch_size=4,
        mode="grid",
        grid_shape=(4, 4),
        bd_min=(0.0, 0.0),
        bd_max=(1.0, 1.0),
        init_batches=1,
        seed=0,
    )
    sols = mx.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
        ],
        dtype=mx.float32,
    )
    # First two land in cell (0,0)=0; third in (3,3)=15; fourth has NaN fitness (ignored)
    bds = mx.array([[0.1, 0.1], [0.2, 0.2], [0.99, 0.99], [0.5, 0.5]], dtype=mx.float32)
    fits = mx.array([0.4, 0.9, 0.7, float("nan")], dtype=mx.float32)

    cells, inserted = me.tell(sols, bds, fits)
    mx.eval(cells, inserted)
    assert list(np.asarray(cells)) == [0, 0, 15, 10]
    assert list(np.asarray(inserted)) == [False, True, True, False]
    assert me.num_filled == 2
    assert abs(me.best_fitness - 0.9) < 1e-6
    assert abs(me.qd_score - (0.9 + 0.7)) < 1e-5
    grid = me.fitness_grid
    assert grid.shape == (4, 4)
    assert abs(float(grid[0, 0]) - 0.9) < 1e-6
    assert abs(float(grid[3, 3]) - 0.7) < 1e-6
    assert np.isnan(grid[2, 2])


def test_cvt_map_elites_metal_assign_matches_cpu_and_numpy():
    """Verify single-dispatch Metal CVT nearest-centroid kernel matches CPU fallback and exact NumPy."""
    me = mane.MAPElites(
        num_dims=4,
        descriptor_dim=5,
        batch_size=32,
        mode="cvt",
        num_centroids=128,
        cvt_samples=2048,
        cvt_iters=10,
        bd_min=[-1.0] * 5,
        bd_max=[1.0] * 5,
        seed=11,
    )
    rng = np.random.default_rng(99)
    pts_np = rng.uniform(-1.0, 1.0, size=(64, 5)).astype(np.float32)
    pts_mx = mx.array(pts_np.T).T  # non-contiguous input

    cells_gpu = me.assign_cells(pts_mx)
    mx.eval(cells_gpu)

    cents_np = np.asarray(me.centroids, dtype=np.float32)
    d2 = np.sum((pts_np[:, None, :] - cents_np[None, :, :]) ** 2, axis=-1)
    ref_cells = np.argmin(d2, axis=1)
    assert np.array_equal(np.asarray(cells_gpu), ref_cells)

    if mx.default_device() == mx.gpu:
        mx.set_default_device(mx.cpu)
        try:
            cells_cpu = me.assign_cells(pts_mx)
            mx.eval(cells_cpu)
        finally:
            mx.set_default_device(mx.gpu)
        assert np.array_equal(np.asarray(cells_gpu), np.asarray(cells_cpu))


def test_grid_map_elites_illuminates_12dof_arm():
    """Canonical Mouret & Clune (2015) test: Grid MAP-Elites illuminates the 12-DOF arm disk."""
    me = mane.MAPElites(
        num_dims=12,
        descriptor_dim=2,
        batch_size=128,
        mode="grid",
        grid_shape=(25, 25),
        bd_min=(-1.0, -1.0),
        bd_max=(1.0, 1.0),
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.10,
        line_sigma=0.25,
        init_batches=3,
        use_curiosity=True,
        seed=7,
    )
    for _ in range(120):
        sols = me.ask()
        bd, fit = _eval_12dof_arm(sols)
        me.tell(sols, bd, fit)

    # Unit disk area / [-1,1]^2 square area = pi/4 ≈ 78.5% max possible coverage
    assert me.coverage > 0.65, f"Expected >65% disk coverage, got {me.coverage:.3f}"
    _, _, f_occ = me.filled_elites
    assert float(np.mean(f_occ)) > 0.78, f"Expected high mean quality across elites, got {np.mean(f_occ):.3f}"
    assert me.best_fitness > 0.95
    assert me.total_improved > 500


def test_cvt_map_elites_scales_to_6d_behavioral_space():
    """Verify CVT-MAP-Elites (Vassiliades et al., 2018) illuminates a 6D behavioral space cleanly."""
    me = mane.MAPElites(
        num_dims=12,
        descriptor_dim=6,
        batch_size=128,
        mode="cvt",
        num_centroids=256,
        cvt_samples=4096,
        cvt_iters=15,
        bd_min=[-1.0] * 6,
        bd_max=[1.0] * 6,
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.15,
        line_sigma=0.25,
        seed=5,
    )
    for _ in range(60):
        sols = me.ask()
        # 6D descriptor: normalized sine of first 6 joint angles
        bd = mx.sin(sols[:, :6])
        fit = mx.exp(-0.25 * mx.mean(sols * sols, axis=1))
        me.tell(sols, bd, fit)

    assert me.coverage > 0.60, f"Expected >60% 6D CVT coverage, got {me.coverage:.3f}"
    assert me.qd_score > 100.0


def test_map_elites_validation_guards():
    with pytest.raises(ValueError):
        mane.MAPElites(num_dims=4, descriptor_dim=2, mode="invalid")
    with pytest.raises(ValueError):
        mane.MAPElites(num_dims=4, descriptor_dim=2, grid_shape=(10, 10, 10))
    with pytest.raises(ValueError):
        mane.MAPElites(num_dims=4, descriptor_dim=2, bd_min=(1.0, 0.0), bd_max=(0.0, 1.0))


def test_animate_qd_illumination(tmp_path):
    """Smoke test for side-by-side NSLC / Grid MAP-Elites / CVT-MAP-Elites animation."""
    me_g = mane.MAPElites(6, 2, batch_size=16, mode="grid", grid_shape=(6, 6), bd_min=(-1, -1), bd_max=(1, 1), seed=1)
    me_c = mane.MAPElites(6, 2, batch_size=16, mode="cvt", num_centroids=16, cvt_samples=128, cvt_iters=4, bd_min=(-1, -1), bd_max=(1, 1), seed=1)
    nslc = mane.NSLC(6, 2, popsize=16, k=5, min_bound=-np.pi, max_bound=np.pi, seed=1)
    for _ in range(3):
        sg = me_g.ask()
        bdg, fg = _eval_12dof_arm(sg)
        me_g.tell(sg, bdg, fg)
        sc = me_c.ask()
        bdc, fc = _eval_12dof_arm(sc)
        me_c.tell(sc, bdc, fc)
        sn = nslc.ask()
        bdn, fn = _eval_12dof_arm(sn)
        nslc.tell(sn, bdn, fn)

    ep, ed, ef = me_g.filled_elites
    nh = [{"gen": g, "descriptors": np.asarray(nslc.archive_descriptors), "fitness": np.asarray(nslc.archive_fitness), "replaced": 2, "qd_score": 5.0 * g} for g in (1, 2)]
    gh = [{"gen": g, "fitness_grid": me_g.fitness_grid, "elite_params": ep, "elite_descriptors": ed, "elite_fitness": ef, "filled": me_g.num_filled, "mean_q": 0.7, "qd_score": 8.0 * g} for g in (1, 2)]
    ch = [{"gen": g, "elite_fitness": np.asarray(me_c.archive_fitness), "occupied": np.asarray(me_c.occupied), "filled": me_c.num_filled, "mean_q": 0.7, "qd_score": 7.0 * g} for g in (1, 2)]
    oh = [{"gen": g, "qd_score": 3.0 * g} for g in (1, 2)]
    out = mane.viz.animate_qd_illumination(
        nh, gh, ch, oh, np.asarray(me_c.centroids), tmp_path / "qd.gif", hold_end_frames=1, dpi=60
    )
    assert out.exists() and out.stat().st_size > 1000
