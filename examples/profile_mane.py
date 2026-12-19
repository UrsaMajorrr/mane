"""Detailed Apple Silicon GPU profiler for MANE strategies and CartPole rollouts."""

from __future__ import annotations

import time

import mlx.core as mx
import mlx.nn as nn

import mane
from mane import functional as F


def time_fn(fn, iters: int = 100, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e6  # microseconds per iter


def profile_strategies():
    print("=" * 78)
    print(f"STRATEGY PHASE BREAKDOWN ({mx.default_device()})")
    print("=" * 78)

    for num_dims, popsize in [(32, 256), (128, 256), (512, 256)]:
        print(f"\n--- num_dims={num_dims}, popsize={popsize} ---")
        specs = [
            ("SimpleGA", mane.SimpleGA(num_dims, popsize, seed=0)),
            ("OpenAIES", mane.OpenAIES(num_dims, popsize, seed=0)),
            ("SNES", mane.SNES(num_dims, popsize, seed=0)),
        ]
        if num_dims <= 256:
            specs.append(("CMAES", mane.CMAES(num_dims, popsize, seed=0)))

        for name, es in specs:
            # Warmup
            for _ in range(5):
                p = es.ask()
                f = mane.sphere(p)
                es.tell(p, f)
                mx.eval(es.state)

            iters = 100 if num_dims <= 128 else 50
            t_ask = t_fit = t_tell = t_build_total = 0.0
            for _ in range(iters):
                t0 = time.perf_counter()
                p = es.ask()
                mx.eval(p)
                t1 = time.perf_counter()
                f = mane.sphere(p)
                mx.eval(f)
                t2 = time.perf_counter()
                es.tell(p, f)
                mx.eval(es.state)
                t3 = time.perf_counter()
                t_ask += t1 - t0
                t_fit += t2 - t1
                t_tell += t3 - t2

            # Fused 1-eval-per-gen
            t0 = time.perf_counter()
            for _ in range(iters):
                p = es.ask()
                f = mane.sphere(p)
                es.tell(p, f)
                mx.eval(es.state)
            t_1eval = (time.perf_counter() - t0) / iters * 1e6

            # Async pipelined: eval every 10 gens
            t0 = time.perf_counter()
            for i in range(iters):
                p = es.ask()
                f = mane.sphere(p)
                es.tell(p, f)
                if (i + 1) % 10 == 0:
                    mx.eval(es.state)
            mx.eval(es.state)
            t_async10 = (time.perf_counter() - t0) / iters * 1e6

            print(
                f"  {name:<10} | ask={t_ask/iters*1e6:6.1f}us | fit={t_fit/iters*1e6:5.1f}us | "
                f"tell={t_tell/iters*1e6:7.1f}us | 1-eval/gen={t_1eval:7.1f}us | "
                f"eval/10gen={t_async10:6.1f}us ({t_1eval/t_async10:.2f}x)"
            )


def profile_cmaes_eigh():
    print("\n" + "=" * 78)
    print("CMA-ES EIGH vs REST BREAKDOWN")
    print("=" * 78)
    for n in [16, 32, 64, 128, 256]:
        popsize = 256
        es = mane.CMAES(n, popsize, seed=0)
        p = es.ask()
        f = mane.sphere(p)
        es.tell(p, f)
        mx.eval(es.state)

        C = es.covariance
        mx.eval(C)

        iters = 80 if n <= 128 else 25
        eigh_us = time_fn(lambda: mx.eval(mx.linalg.eigh(C, stream=mx.cpu)), iters=iters, warmup=5)

        def full_gen():
            pop = es.ask()
            fit = mane.sphere(pop)
            es.tell(pop, fit)
            mx.eval(es.state)

        gen_us = time_fn(full_gen, iters=iters, warmup=5)
        pct = 100.0 * eigh_us / gen_us

        es_lazy = mane.CMAES(n, popsize, eig_interval=5, seed=0)
        def lazy_gen():
            pop = es_lazy.ask()
            fit = mane.sphere(pop)
            es_lazy.tell(pop, fit)
            mx.eval(es_lazy.state)

        lazy_us = time_fn(lazy_gen, iters=iters, warmup=5)
        print(
            f"  N={n:3d} | total_gen={gen_us:7.1f}us | eigh(cpu)={eigh_us:7.1f}us ({pct:5.1f}%) | "
            f"eig_interval=5: {lazy_us:7.1f}us ({gen_us/lazy_us:.2f}x)"
        )


def profile_cartpole():
    print("\n" + "=" * 78)
    print("CARTPOLE ROLLOUT BREAKDOWN (max_steps=500)")
    print("=" * 78)

    layer_sizes = [4, 32, 2]
    num_params = F.mlp_num_params(layer_sizes)
    env = mane.CartPole(max_steps=500)

    for popsize, episodes in [(128, 4), (512, 4), (1024, 4)]:
        total_envs = popsize * episodes
        # Use a balancing-ish / random population (force full 500 steps vs random early exit)
        params = mx.random.normal((popsize, num_params)) * 0.1
        key = mx.random.key(0)
        mx.eval(params, key)

        # 1. Measure single step of MLP forward vs CartPole physics
        obs = mx.random.normal((popsize, episodes, 4))
        st = mane.CartPole.reset(total_envs, key)
        acts = mx.zeros((total_envs,), dtype=mx.int32)
        mx.eval(obs, st.obs, st.done, st.total_reward, st.steps, acts)

        mlp_us = time_fn(
            lambda: mx.eval(F.batched_mlp_forward(params, obs, layer_sizes)), iters=100, warmup=10
        )
        step_us = time_fn(lambda: mx.eval(mane.CartPole.step(st, acts).obs), iters=100, warmup=10)

        # 2. Measure full C++ cartpole_rollout_mlp
        # Create a single-env surviving state by setting zero weights? Random weights exit early (~15 steps),
        # so let's time both random weights and a trained 500-step policy!
        es = mane.OpenAIES(num_dims=num_params, popsize=128, sigma=0.2, lr=0.1, seed=42)
        rk = mx.random.key(1)
        for _ in range(25):
            rk, ek = mx.random.split(rk)
            pop = es.ask()
            fit = env.evaluate_mlp(pop, layer_sizes, ek, num_episodes=4)
            es.tell(pop, fit)
            mx.eval(es.state, fit)
        # Replicate best params to fill popsize so all envs run ~500 steps!
        full_params = mx.broadcast_to(es.best_params, (popsize, num_params))
        mx.eval(full_params)

        def run_cpp():
            fit = env.evaluate_mlp(full_params, layer_sizes, key, num_episodes=episodes)
            mx.eval(fit)
            return fit

        cpp_ms = time_fn(run_cpp, iters=15, warmup=3) / 1000.0
        steps_per_sec = (total_envs * 500) / (cpp_ms / 1000.0)
        print(
            f"  envs={total_envs:4d} ({popsize}x{episodes}) | 1x mlp={mlp_us:5.1f}us | "
            f"1x cp_step={step_us:5.1f}us | 500-step C++ rollout={cpp_ms:6.2f}ms "
            f"({steps_per_sec / 1e6:5.2f}M env steps/sec)"
        )

    # Compare Python evaluate_policy (mx.vmap) vs C++ evaluate_mlp at 128x4
    model = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    policy = mane.Policy(model)
    p128 = mx.random.normal((128, policy.num_params)) * 0.1
    key = mx.random.key(0)
    mx.eval(p128, key)
    py_ms = time_fn(lambda: mx.eval(env.evaluate_policy(policy, p128, key, num_episodes=4)), iters=5, warmup=1) / 1000.0
    cpp_ms = time_fn(lambda: mx.eval(env.evaluate_mlp(p128, [4, 32, 2], key, num_episodes=4)), iters=10, warmup=2) / 1000.0
    print(f"\n  Random-init 128x4 comparison: Python mx.vmap={py_ms:.2f}ms vs C++ rollout={cpp_ms:.2f}ms ({py_ms/cpp_ms:.1f}x faster)")


def profile_neat():
    print("\n" + "=" * 78)
    print("NEAT PHASE BREAKDOWN (ask/CSR compile vs forward/rollout vs tell/speciation)")
    print("=" * 78)

    for popsize in [128, 256, 512]:
        neat = mane.NEAT(
            num_inputs=4,
            num_outputs=2,
            popsize=popsize,
            hidden_activation="tanh",
            output_activation="identity",
            add_node_rate=0.12,
            add_conn_rate=0.18,
            target_species=8,
            seed=7,
        )
        # Evolve 20 gens first so genomes have realistic multi-node/multi-edge topologies & species!
        rng = mx.random.key(0)
        for _ in range(20):
            rng, k = mx.random.split(rng)
            b = neat.ask()
            fit = neat.cartpole_rollout(b, k, num_episodes=4, max_steps=500)
            neat.tell(fit)

        avg_hid = sum(g.num_hidden for g in neat.population) / popsize
        avg_conns = sum(g.num_enabled_connections for g in neat.population) / popsize
        n_sp = neat.num_species

        # Measure each phase cleanly
        x = mx.random.normal((64, 4))
        mx.eval(x)

        iters = 30
        t_ask = t_fwd = t_cp = t_tell = 0.0
        for _ in range(iters):
            rng, k = mx.random.split(rng)

            t0 = time.perf_counter()
            b = neat.ask()
            mx.eval(b.node_bias, b.edge_weight)
            t1 = time.perf_counter()

            out = neat.forward(b, x)
            mx.eval(out)
            t2 = time.perf_counter()

            fit = neat.cartpole_rollout(b, k, num_episodes=4, max_steps=500)
            mx.eval(fit)
            t3 = time.perf_counter()

            neat.tell(fit)
            t4 = time.perf_counter()

            t_ask += t1 - t0
            t_fwd += t2 - t1
            t_cp += t3 - t2
            t_tell += t4 - t3

        print(
            f"  P={popsize:3d} (sp={n_sp:2d}, avgH={avg_hid:.1f}, avgE={avg_conns:.1f}) | "
            f"ask/CSR={t_ask/iters*1e6:6.1f}us | fwd(64)={t_fwd/iters*1e6:5.1f}us | "
            f"cp500(x4)={t_cp/iters*1e3:5.2f}ms | tell={t_tell/iters*1e6:6.1f}us"
        )


if __name__ == "__main__":
    profile_strategies()
    profile_cmaes_eigh()
    profile_cartpole()
    profile_neat()
