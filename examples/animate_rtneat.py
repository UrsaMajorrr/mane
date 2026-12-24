"""Animate rtNEAT (Stanley, Bryant & Miikkulainen, 2005) in a live NERO-style Arena.

Phase 1 (ticks 1..1500): Live squad learns in real time to swarm the moving emerald beacon.
Phase 2 (ticks 1500..3000): Reward slider flips LIVE mid-simulation (ZERO resets!) to EVADE
the beacon — watch the live rtNEAT squad smoothly reorganize via steady-state single-agent
hot-swaps! Renders ``assets/rtneat_arena.gif``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx

import mane
from mane import viz


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate live rtNEAT NERO arena adaptation.")
    parser.add_argument("--out", type=Path, default=Path("assets/rtneat_arena.gif"))
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--flip-tick", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    pop = 36
    arena = mane.RtNeatArena(popsize=pop, approach_beacon=2.0, avoid_hazard=0.5, speed_bonus=0.1, seed=args.seed)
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
        seed=args.seed,
    )

    history = []
    stride = max(1, args.ticks // 75)
    for t in range(1, args.ticks + 1):
        if t == args.flip_tick:
            arena.set_weights(approach_beacon=-2.0, avoid_hazard=0.3)
        actions = rt.act(arena.observe())
        rew, info = arena.step(actions)
        rep = rt.step(rew)
        if rep >= 0:
            arena.reset_agent(rep)

        if t % stride == 0 or t == args.flip_tick or t == args.ticks:
            history.append(
                {
                    "tick": t,
                    "pos": arena.pos.copy(),
                    "heading": arena.heading.copy(),
                    "beacon": arena.beacon.copy(),
                    "hazard": arena.hazard.copy(),
                    "species_ids": rt.species_ids,
                    "ages": rt.ages.copy(),
                    "mean_beacon_dist": info["mean_beacon_dist"],
                    "replacements": rt.total_replacements,
                    "num_species": rt.num_species,
                }
            )

    p1_d = history[len(history) // 2 - 1]["mean_beacon_dist"]
    p2_d = history[-1]["mean_beacon_dist"]
    print(
        f"rtNEAT {args.ticks} live ticks finished in {time.perf_counter() - t0:.2f}s | "
        f"Hot-swaps: {rt.total_replacements} | Phase 1 dist: {p1_d:.3f} -> Phase 2 dist: {p2_d:.3f}"
    )
    out = viz.animate_rtneat_arena(history, args.out, flip_tick=args.flip_tick)
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
