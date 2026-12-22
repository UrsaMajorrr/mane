"""Quality-Diversity Illumination Showcase: Pareto NSLC vs. Grid MAP-Elites vs. CVT-MAP-Elites.

Runs all three Quality-Diversity algorithms plus an Objective GA baseline on the canonical
12-DOF redundant planar kinematic arm (Mouret & Clune, 2015; Vassiliades et al., 2018;
Cully & Demiris, 2018) on Metal GPU, then renders ``assets/qd_illumination.gif``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def _eval_12dof_arm(theta: mx.array) -> tuple[mx.array, mx.array]:
    L = theta.shape[1]
    ang = mx.cumsum(theta, axis=1)
    x = mx.sum(mx.cos(ang), axis=1) / float(L)
    y = mx.sum(mx.sin(ang), axis=1) / float(L)
    bd = mx.stack([x, y], axis=1)
    fit = mx.exp(-mx.std(theta, axis=1))
    return bd, fit


def _eval_on_25x25(bds_np: np.ndarray, fits_np: np.ndarray) -> float:
    if len(bds_np) == 0:
        return 0.0
    grid = np.full((25, 25), -np.inf, dtype=np.float32)
    ix = np.clip(np.floor((bds_np[:, 0] + 1.0) * 0.5 * 25).astype(int), 0, 24)
    iy = np.clip(np.floor((bds_np[:, 1] + 1.0) * 0.5 * 25).astype(int), 0, 24)
    for x, y, f in zip(ix, iy, fits_np):
        if f > grid[x, y]:
            grid[x, y] = f
    occ = np.isfinite(grid)
    return float(grid[occ].sum()) if occ.any() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate NSLC, Grid MAP-Elites, and CVT-MAP-Elites.")
    parser.add_argument("--out", type=Path, default=Path("assets/qd_illumination.gif"))
    parser.add_argument("--gens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    ga = mane.SimpleGA(12, popsize=128, sigma=0.25, seed=args.seed)
    nslc = mane.NSLC(
        12,
        2,
        popsize=128,
        k=15,
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.10,
        line_sigma=0.25,
        threshold_init=0.06,
        local_radius=0.06,
        max_archive_size=2048,
        max_add_per_gen=16,
        seed=args.seed,
    )
    me_grid = mane.MAPElites(
        12,
        2,
        batch_size=128,
        mode="grid",
        grid_shape=(25, 25),
        bd_min=(-1.0, -1.0),
        bd_max=(1.0, 1.0),
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.10,
        line_sigma=0.25,
        init_batches=2,
        use_curiosity=True,
        seed=args.seed,
    )
    me_cvt = mane.MAPElites(
        12,
        2,
        batch_size=128,
        mode="cvt",
        num_centroids=625,
        cvt_samples=16384,
        cvt_iters=20,
        bd_min=(-1.0, -1.0),
        bd_max=(1.0, 1.0),
        min_bound=-np.pi,
        max_bound=np.pi,
        iso_sigma=0.10,
        line_sigma=0.25,
        init_batches=2,
        use_curiosity=True,
        seed=args.seed,
    )

    obj_hist, nslc_hist, grid_hist, cvt_hist = [], [], [], []
    obj_grid = np.full((25, 25), -np.inf, dtype=np.float32)

    # Record dense early frames + every 3rd later frame (~50 frames total)
    snap_gens = set(range(1, 16)) | set(range(16, args.gens + 1, 3)) | {args.gens}

    for g in range(1, args.gens + 1):
        # 1. Objective GA
        s_o = mx.clip(ga.ask(), -np.pi, np.pi)
        bd_o, f_o = _eval_12dof_arm(s_o)
        ga.tell(s_o, f_o)
        bd_o_np = np.asarray(bd_o, dtype=np.float32)
        f_o_np = np.asarray(f_o, dtype=np.float32)
        ix = np.clip(np.floor((bd_o_np[:, 0] + 1.0) * 0.5 * 25).astype(int), 0, 24)
        iy = np.clip(np.floor((bd_o_np[:, 1] + 1.0) * 0.5 * 25).astype(int), 0, 24)
        for xi, yi, fi in zip(ix, iy, f_o_np):
            if fi > obj_grid[xi, yi]:
                obj_grid[xi, yi] = fi

        # 2. Pareto NSLC
        s_n = nslc.ask()
        bd_n, f_n = _eval_12dof_arm(s_n)
        nslc.tell(s_n, bd_n, f_n)

        # 3. Grid MAP-Elites
        s_g = me_grid.ask()
        bd_g, f_g = _eval_12dof_arm(s_g)
        me_grid.tell(s_g, bd_g, f_g)

        # 4. CVT-MAP-Elites
        s_c = me_cvt.ask()
        bd_c, f_c = _eval_12dof_arm(s_c)
        me_cvt.tell(s_c, bd_c, f_c)

        if g in snap_gens:
            occ_o = np.isfinite(obj_grid)
            obj_hist.append({"gen": g, "qd_score": float(obj_grid[occ_o].sum()) if occ_o.any() else 0.0})

            nd_np = np.asarray(nslc.archive_descriptors, dtype=np.float32)
            nf_np = np.asarray(nslc.archive_fitness, dtype=np.float32)
            nslc_hist.append(
                {
                    "gen": g,
                    "descriptors": nd_np,
                    "fitness": nf_np,
                    "replaced": nslc.total_replaced,
                    "qd_score": _eval_on_25x25(nd_np, nf_np),
                }
            )

            ep_g, ed_g, ef_g = me_grid.filled_elites
            grid_hist.append(
                {
                    "gen": g,
                    "fitness_grid": me_grid.fitness_grid.copy(),
                    "elite_params": ep_g.copy(),
                    "elite_descriptors": ed_g.copy(),
                    "elite_fitness": ef_g.copy(),
                    "filled": me_grid.num_filled,
                    "mean_q": float(ef_g.mean()) if len(ef_g) else 0.0,
                    "qd_score": me_grid.qd_score,
                }
            )

            _, ed_c, ef_c = me_cvt.filled_elites
            cvt_hist.append(
                {
                    "gen": g,
                    "elite_fitness": np.asarray(me_cvt.archive_fitness, dtype=np.float32).copy(),
                    "occupied": np.asarray(me_cvt.occupied, dtype=bool).copy(),
                    "filled": me_cvt.num_filled,
                    "mean_q": float(ef_c.mean()) if len(ef_c) else 0.0,
                    "qd_score": _eval_on_25x25(ed_c, ef_c),
                }
            )

    print(
        f"All 4 QD runs ({args.gens}g × 128) completed on Metal GPU in {time.perf_counter() - t0:.2f}s:\n"
        f"  Objective GA    : QD={obj_hist[-1]['qd_score']:.1f}\n"
        f"  Pareto NSLC     : Niches={nslc.archive_size}, Repl={nslc.total_replaced}, QD={nslc_hist[-1]['qd_score']:.1f}\n"
        f"  Grid MAP-Elites : Filled={me_grid.num_filled}/625, MeanQ={grid_hist[-1]['mean_q']:.3f}, QD={grid_hist[-1]['qd_score']:.1f}\n"
        f"  CVT MAP-Elites  : Filled={me_cvt.num_filled}/625, MeanQ={cvt_hist[-1]['mean_q']:.3f}, QD={cvt_hist[-1]['qd_score']:.1f}"
    )

    out = viz.animate_qd_illumination(
        nslc_hist,
        grid_hist,
        cvt_hist,
        obj_hist,
        np.asarray(me_cvt.centroids, dtype=np.float32),
        args.out,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
