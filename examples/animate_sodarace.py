"""Train & animate MANE's Metal-accelerated Sodarace simulation & neuroevolution suite.

Runs four complementary neuroevolution methods on Metal GPU:
  1. CMA-ES Muscle + Morphology Co-Optimization (via SodaraceMuscleAdapter)
  2. CPPN-NEAT Indirect Morphology & Muscle Wave Evolution (via CPPNSodaracer)
  3. Open-Ended Structural Graph Evolution (via SodaraceMorphologyEvolver)
  4. MAP-Elites Quality-Diversity Gait Illumination (CoM Height x Vertical Bounce)

Then runs a head-to-head Sodarace on the AgilityZone track comparing classic presets
against the GPU-evolved champions and renders `assets/sodarace_showcase.gif`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import sodarace_viz


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve & animate MANE Sodarace champions on Metal GPU.")
    parser.add_argument("--track", type=str, default="agility", choices=list(mane.SODARACE_TRACKS))
    parser.add_argument("--out", type=Path, default=Path("assets/sodarace_showcase.gif"))
    parser.add_argument("--generations", type=int, default=40)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()} | Track: {args.track}")
    env = mane.SodaraceEnv(args.track, max_steps=600)

    # 0. Metal GPU throughput benchmark (2048 creatures x 600 steps)
    bench_adapter = mane.SodaraceMuscleAdapter(mane.sodarace_preset("daintywalker"))
    bench_pop = mx.random.normal((2048, bench_adapter.num_dims), key=mx.random.key(0)) * 0.6
    mx.eval(bench_adapter.evaluate(env, bench_pop))  # warmup
    t_b0 = time.perf_counter()
    mx.eval(bench_adapter.evaluate(env, bench_pop))
    bench_dt = time.perf_counter() - t_b0
    msteps = (2048 * 600 / bench_dt) / 1e6
    print(f"  [Metal Benchmark] 2048 creatures x 600 steps in {bench_dt*1000:.1f}ms ({msteps:.1f}M creature-steps/s)")

    # 1. CMA-ES Muscle + Morphology Co-Optimization on Daintywalker
    t0 = time.perf_counter()
    walker_tpl = mane.sodarace_preset("daintywalker")
    cma_adapter = mane.SodaraceMuscleAdapter(
        walker_tpl, evolve_positions=True, evolve_stiffness=True, max_amplitude=0.40, pos_scale=0.28
    )
    cma = mane.CMAES(
        cma_adapter.num_dims,
        popsize=128,
        sigma=0.60,
        init_mean=cma_adapter.initial_params(),
        seed=7,
    )
    cma_curve: list[float] = []
    for _ in range(args.generations):
        sol = cma.ask()
        fit = cma_adapter.evaluate(env, sol)
        cma.tell(sol, fit)
        mx.eval(cma.best_fitness)
        cma_curve.append(float(cma.best_fitness.item()))
    cma_champ = cma_adapter.decode(cma.best_params, name="CMA-ES Champ")
    print(f"  [CMA-ES Morph]    best={cma_curve[-1]:.2f}m in {time.perf_counter()-t0:.2f}s")

    # 2. CPPN-NEAT Indirect Morphology & Muscle Wave Evolution
    t1 = time.perf_counter()
    cppn_enc = mane.CPPNSodaracer(cols=4, rows=2)
    neat = cppn_enc.make_neat(popsize=96, seed=11)
    cppn_curve: list[float] = []
    cppn_best_fit = -1e9
    cppn_champ = walker_tpl.clone(name="CPPN-NEAT Champ")
    for _ in range(args.generations):
        batch = neat.ask()
        creatures = cppn_enc.decode_batch(batch)
        fits = env.evaluate(creatures)
        mx.eval(fits)
        neat.tell(fits)
        f_np = np.asarray(fits, dtype=np.float32)
        bi = int(np.argmax(f_np))
        if float(f_np[bi]) > cppn_best_fit:
            cppn_best_fit = float(f_np[bi])
            cppn_champ = creatures[bi].clone(name="CPPN-NEAT Champ")
        cppn_curve.append(cppn_best_fit)
    print(f"  [CPPN-NEAT]       best={cppn_best_fit:.2f}m in {time.perf_counter()-t1:.2f}s")

    # 3. Open-Ended Structural Graph Evolution
    t2 = time.perf_counter()
    evolver = mane.SodaraceMorphologyEvolver(
        env,
        popsize=96,
        seed_creatures=[mane.sodarace_preset("quadruped"), mane.sodarace_preset("hopper")],
        max_masses=14,
        seed=19,
    )
    struct_curve: list[float] = []
    for _ in range(args.generations):
        rec = evolver.step()
        struct_curve.append(float(rec["best_fitness"]))
    struct_champ = evolver.best_creature.clone(name="Structural Champ")
    print(f"  [Structural Evo]  best={struct_curve[-1]:.2f}m in {time.perf_counter()-t2:.2f}s")

    # 4. MAP-Elites Quality-Diversity Gait Illumination (CoM Height vs Bounce Std)
    t3 = time.perf_counter()
    qd_adapter = mane.SodaraceMuscleAdapter(mane.sodarace_preset("quadruped"), max_amplitude=0.40)
    qd_bounds = ((0.25, 1.05), (0.02, 0.36))
    me = mane.MAPElites(
        num_dims=qd_adapter.num_dims,
        descriptor_dim=2,
        grid_shape=(12, 12),
        bd_min=[qd_bounds[0][0], qd_bounds[1][0]],
        bd_max=[qd_bounds[0][1], qd_bounds[1][1]],
        batch_size=128,
        init_batches=4,
        iso_sigma=0.35,
        line_sigma=0.25,
        seed=5,
    )
    for _ in range(28):
        sol = me.ask()
        res = qd_adapter.evaluate(env, sol, return_details=True)
        mx.eval(res.fitness, res.descriptors)
        me.tell(sol, res.descriptors[:, :2], res.fitness)
    qd_grid = me.fitness_grid
    print(f"  [MAP-Elites QD]   filled={int(np.sum(np.isfinite(qd_grid)))}/144 niches in {time.perf_counter()-t3:.2f}s")

    # 5. Head-to-Head Sodarace Final!
    racers = [
        cma_champ,
        struct_champ,
        cppn_champ,
        mane.sodarace_preset("amoeba"),
        mane.sodarace_preset("daintywalker"),
    ]
    race = env.race(racers)
    print("\n" + race.summary_table())

    out = sodarace_viz.animate_sodarace_showcase(
        race,
        {
            "CMA-ES Morph": cma_curve,
            "Structural Evo": struct_curve,
            "CPPN-NEAT": cppn_curve,
        },
        qd_grid,
        qd_bounds,
        args.out,
        throughput_label=f"{msteps:.0f}M steps/s Metal",
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
