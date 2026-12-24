"""Run POET (2019) & Enhanced POET (2020) in the ACTUAL Box2D BipedalWalkerHardcore Gym
environment from the papers and render real Box2D rgb_array frames into assets/poet_enhanced.gif!
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F
from mane import viz


def main() -> None:
    workers = min(10, os.cpu_count() or 8)
    print(f"Device: {mx.default_device()} | Backend: Authentic Box2D BipedalWalkerPOET Gym ({workers} workers)")

    # Phase 0: Evolve the shared flat-ground env_0 walker to a crisp upright gait (same env_0 for both!)
    layers = [24, 32, 4]
    flat_env = mane.GymPoetEnv.flat(max_steps=650, num_workers=workers)
    seed_es = mane.OpenAIES(F.mlp_num_params(layers), popsize=128, sigma=0.15, lr=0.04, seed=7)
    rk = mx.random.key(0)
    t0 = time.perf_counter()
    for g in range(1, 131):
        rk, k = mx.random.split(rk)
        p = seed_es.ask()
        f = flat_env.evaluate_mlp(p, layers, k, num_episodes=1)
        seed_es.tell(p, f)
        mx.eval(seed_es.state, f)
    seed_params = seed_es.mean
    seed_sc = float(flat_env.evaluate_mlp(seed_params, layers, mx.random.key(99), num_episodes=1)[0].item())
    print(f"Shared flat Box2D seed walker ready in {time.perf_counter()-t0:.1f}s | flat score = {seed_sc:.1f}")

    iters = 24
    common_kw = dict(
        hidden_dim=32,
        env_backend="gym",
        gym_workers=workers,
        es_popsize=64,
        es_sigma=0.12,
        es_lr=0.035,
        es_steps_per_iter=2,
        max_active=5,
        mc_lower=15.0,
        mc_upper=310.0,
        repro_threshold=55.0,
        solve_threshold=95.0,
        mutate_interval=3,
        transfer_interval=3,
        max_admitted_per_cycle=2,
        num_children_per_parent=3,
        max_steps=700,
        num_episodes=1,
        init_seed_params=seed_params,
    )

    # 1. Original POET (2019) on real Box2D BipedalWalkerHardcore (stumps, pits, stairs, roughness)
    t1 = time.perf_counter()
    poet = mane.POET(seed=11, **common_kw)
    poet_hist = poet.run(iters)
    print(
        f"POET (2019 Box2D) finished {iters} iters in {time.perf_counter()-t1:.1f}s | "
        f"Created={len(poet.all_niches)}, ANNECS={poet.annecs}, Transfers={poet.total_transfers}"
    )

    # 2. Enhanced POET (2020) on real Box2D BipedalWalkerHardcore with unbounded 1D-CPPN terrains + PATA-EC!
    t2 = time.perf_counter()
    epoet = mane.EnhancedPOET(terrain_mode="cppn", seed=17, **common_kw)
    epoet_hist = epoet.run(iters)
    print(
        f"Enhanced POET (2020 Box2D CPPN) finished {iters} iters in {time.perf_counter()-t2:.1f}s | "
        f"Created={len(epoet.all_niches)}, ANNECS={epoet.annecs}, Transfers={epoet.total_transfers}"
    )

    # Pick the most visually interesting, complex, high-scoring invented Box2D terrain from each!
    def _pick_showcase(niches):
        non_flat = [n for n in niches if n.env.complexity_score > 0.25 and n.best_score > 40.0]
        pool = non_flat if non_flat else [n for n in niches if n.env.complexity_score > 0.1] or niches
        return max(pool, key=lambda n: n.best_score * (0.4 + n.env.complexity_score))

    p_best = _pick_showcase(poet.all_niches)
    e_best = _pick_showcase(epoet.all_niches)

    def _best_render(niche, layer_sizes):
        best = None
        for rs in (0, 7, 13, 21):
            fr, ret, dx = niche.env.render_episode(
                niche.best_params, layer_sizes, seed=rs, max_steps=700, frame_stride=3
            )
            if best is None or ret > best[1]:
                best = (fr, ret, dx)
        return best

    p_frames, p_ret, p_dx = _best_render(p_best, poet.layer_sizes)
    e_frames, e_ret, e_dx = _best_render(e_best, epoet.layer_sizes)
    print(
        f"Box2D Renders | POET env_{p_best.env_id} (comp={p_best.env.complexity_score:.2f}, ret={p_ret:.1f}, dx={p_dx:.1f}m, {len(p_frames)} fr) | "
        f"Enhanced POET env_{e_best.env_id} (comp={e_best.env.complexity_score:.2f}, ret={e_ret:.1f}, dx={e_dx:.1f}m, {len(e_frames)} fr)"
    )

    # Compute Enhanced POET cross-terrain PATA-EC score matrix
    all_e = epoet.all_niches
    pols = mx.stack([n.best_params for n in all_e], axis=0)
    rows = [n.env.evaluate_mlp(pols, epoet.layer_sizes, mx.random.key(99), num_episodes=1) for n in all_e]
    score_mat = np.asarray(mx.stack(rows, axis=0), dtype=np.float32)

    out = viz.animate_poet_gym_showcase(
        p_frames,
        f"POET (2019) Box2D Direct Terrain #{p_best.env_id} (score={p_ret:.0f}, comp={p_best.env.complexity_score:.2f})",
        e_frames,
        f"Enhanced POET (2020) Box2D CPPN Terrain #{e_best.env_id} (score={e_ret:.0f}, comp={e_best.env.complexity_score:.2f})",
        poet_hist,
        epoet_hist,
        score_mat,
        Path("assets/poet_enhanced.gif"),
        fps=18,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
