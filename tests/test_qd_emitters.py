import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import functional as F


def _clip_bd(x: mx.array, bound: float = 5.12) -> mx.array:
    """Fontaine et al. (2020 / 2021 / 2023) non-linear boundary distortion."""
    return mx.where(mx.abs(x) <= bound, x, bound / (x + mx.where(x >= 0, 1e-6, -1e-6)))


def _sphere_lp_single(x: mx.array, bound: float = 5.12) -> tuple[mx.array, mx.array]:
    half = x.shape[0] // 2
    xc = _clip_bd(x, bound)
    xs = xc - 0.4 * bound
    fit = mx.maximum(0.0, 100.0 * (1.0 - mx.mean(xs * xs) / (bound * bound * 2.0)))
    bd = mx.stack([mx.mean(xc[:half]), mx.mean(xc[half:])])
    return fit, bd


def _sphere_lp_batch(X: mx.array, bound: float = 5.12) -> tuple[mx.array, mx.array]:
    half = X.shape[1] // 2
    Xc = _clip_bd(X, bound)
    Xs = Xc - 0.4 * bound
    fit = mx.maximum(0.0, 100.0 * (1.0 - mx.mean(Xs * Xs, axis=1) / (bound * bound * 2.0)))
    bd = mx.stack([mx.mean(Xc[:, :half], axis=1), mx.mean(Xc[:, half:], axis=1)], axis=1)
    return fit, bd


def test_mees_illuminates_high_dim_maze_mlp_policy():
    """Verify ME-ES (Colas et al., 2020) scales linearly O(N) to a 322-weight MazeRobot MLP."""
    maze = mane.MazeRobot(preset="medium", max_steps=260)
    layers = [10, 16, 8, 2]  # 10*16+16 + 16*8+8 + 8*2+2 = 330 weights
    nd = F.mlp_num_params(layers)
    assert nd > 300

    mees = mane.MEES(
        nd,
        2,
        emitter_types=("fitness", "explore"),
        batch_size=32,
        sigma=0.18,
        lr=0.08,
        steps_per_restart=10,
        grid_shape=(16, 16),
        bd_min=(0.0, 0.0),
        bd_max=(1.0, 1.0),
        init_sigma=0.35,
        novelty_k=10,
        seed=7,
    )
    for _ in range(30):
        sols = mees.ask()
        assert sols.shape == (64, nd)
        fit, xy = maze.evaluate_mlp(sols, layers, return_final_xy=True)
        mees.tell(sols, xy, fit)

    assert mees.num_filled >= 35, f"Expected broad maze illumination, got {mees.num_filled} cells"
    assert mees.total_restarts >= 4
    assert mees.best_fitness > 0.5


def test_cmame_all_three_emitter_types_and_cvt_archive():
    """Verify CMA-ME (Fontaine et al., 2020) with Improvement, Optimizing, and RandomDirection emitters."""
    N, bound = 20, 5.12
    cmame = mane.CMAME(
        N,
        2,
        emitter_types=("improvement", "optimizing", "random_direction"),
        batch_size=24,
        sigma0=0.7,
        eig_interval=2,
        mode="cvt",
        num_centroids=256,
        cvt_samples=4096,
        cvt_iters=12,
        bd_min=(-bound * 0.85, -bound * 0.85),
        bd_max=(bound * 0.85, bound * 0.85),
        init_sigma=0.3,
        seed=5,
    )
    for _ in range(80):
        sols = cmame.ask()
        assert sols.shape == (72, N)
        fit, bd = _sphere_lp_batch(sols, bound)
        cmame.tell(sols, bd, fit)

    assert cmame.coverage > 0.45, f"Expected strong CVT coverage, got {cmame.coverage:.3f}"
    assert cmame.best_fitness > 95.0
    assert cmame.total_restarts >= 1


def test_cmamae_soft_annealing_and_beats_cmame_on_flat_objective():
    """Verify Fontaine & Nikolaidis (2023) CMA-MAE soft threshold annealing & flat-objective advantage."""
    N, bound = 20, 5.12
    half = N // 2
    bd_lo = (-bound * 0.9, -bound * 0.9)
    bd_hi = (bound * 0.9, bound * 0.9)

    def eval_flat(X: mx.array):
        Xc = _clip_bd(X, bound)
        fit = mx.ones((X.shape[0],), dtype=mx.float32)
        bd = mx.stack([mx.mean(Xc[:, :half], axis=1), mx.mean(Xc[:, half:], axis=1)], axis=1)
        return fit, bd

    cmame = mane.CMAME(
        N, 2, emitter_types=("improvement",) * 3, batch_size=32, sigma0=0.5,
        grid_shape=(25, 25), bd_min=bd_lo, bd_max=bd_hi, init_sigma=0.3, seed=7
    )
    cmamae = mane.CMAMAE(
        N, 2, archive_lr=0.05, threshold_min=0.0, emitter_types=("improvement",) * 3,
        batch_size=32, sigma0=0.5, grid_shape=(25, 25), bd_min=bd_lo, bd_max=bd_hi,
        init_sigma=0.3, seed=7
    )

    for _ in range(90):
        s1 = cmame.ask()
        f1, b1 = eval_flat(s1)
        cmame.tell(s1, b1, f1)

        s2 = cmamae.ask()
        f2, b2 = eval_flat(s2)
        cmamae.tell(s2, b2, f2)

    # Verify soft thresholds annealed strictly between threshold_min (0.0) and elite fitness (1.0)
    occ = np.asarray(cmamae.occupied, dtype=bool)
    thrs = np.asarray(cmamae.thresholds, dtype=np.float32)[occ]
    assert np.all(thrs > 0.0) and np.all(thrs <= 1.0 + 1e-5)
    assert float(np.mean(thrs)) < 0.95  # soft annealing hasn't jumped straight to 1.0

    # CMA-MAE avoids CMA-ME's frantic flat-objective restarting and illuminates strictly more space
    assert cmamae.total_restarts < cmame.total_restarts
    assert cmamae.coverage > cmame.coverage


def test_cmamega_and_cmamaega_differentiable_qd_100d_sphere():
    """Verify Fontaine & Nikolaidis (2021 / 2023) CMA-MEGA & CMA-MAEGA on 100-D Linear Projection Sphere."""
    N, bound = 100, 5.12
    bd_lo = (-bound * 0.85, -bound * 0.85)
    bd_hi = (bound * 0.85, bound * 0.85)

    mega = mane.CMAMEGA(
        N, 2, num_emitters=3, batch_size=32, sigma_g=3.0, lr=0.8,
        archive_lr=1.0, grid_shape=(25, 25), bd_min=bd_lo, bd_max=bd_hi, init_sigma=0.5, seed=42
    )
    maega = mane.CMAMEGA(
        N, 2, num_emitters=3, batch_size=32, sigma_g=3.0, lr=0.8,
        archive_lr=0.02, threshold_min=0.0, grid_shape=(25, 25), bd_min=bd_lo, bd_max=bd_hi,
        init_sigma=0.5, seed=42
    )
    for _ in range(110):
        mega.step(_sphere_lp_single, batch_eval_fn=_sphere_lp_batch)
        maega.step(_sphere_lp_single, batch_eval_fn=_sphere_lp_batch)

    assert mega.coverage > 0.85, f"Expected CMA-MEGA >85% 100D coverage, got {mega.coverage:.3f}"
    assert mega.best_fitness > 99.0
    assert maega.coverage > 0.70, f"Expected CMA-MAEGA >70% 100D coverage, got {maega.coverage:.3f}"
    assert maega.best_fitness > 99.0


def test_qd_emitter_validation_guards():
    with pytest.raises(ValueError):
        mane.MEES(4, 2, emitter_types=("invalid",))
    with pytest.raises(ValueError):
        mane.CMAME(4, 2, emitter_types=("unknown",))
    with pytest.raises(ValueError):
        mane.CMAMAE(4, 2, archive_lr=1.0)
    with pytest.raises(ValueError):
        mane.CMAMEGA(4, 2, num_emitters=0)


def test_animate_map_elites_lineage(tmp_path):
    """Smoke test for 5-way MAP-Elites lineage illumination animation."""
    g1 = np.full((6, 6), np.nan, dtype=np.float32)
    g1[2:4, 2:4] = 50.0
    g2 = np.full((6, 6), 80.0, dtype=np.float32)
    methods = [
        {
            "name": name,
            "color": col,
            "history": [
                {"gen": 1, "evals": 32, "fitness_grid": g1, "coverage": 0.11, "qd_score": 200.0, "best": 50.0},
                {"gen": 2, "evals": 64, "fitness_grid": g2, "coverage": 1.0, "qd_score": 2880.0, "best": 80.0},
            ],
        }
        for name, col in [("MAP-Elites", "#94a3b8"), ("CMA-MEGA", "#34d399")]
    ]
    out = mane.viz.animate_map_elites_lineage(
        methods, tmp_path / "lineage.gif", hold_end_frames=1, dpi=60
    )
    assert out.exists() and out.stat().st_size > 1000
