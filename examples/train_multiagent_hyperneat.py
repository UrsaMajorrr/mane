"""Train Multiagent HyperNEAT on Cooperative Pursuit & benchmark zero-shot team-size scaling."""

from __future__ import annotations

import time
import mlx.core as mx
import mane


def run_benchmark(label: str, substrate: mane.MultiAgentSubstrate, gens: int = 80, popsize: int = 128):
    ma = mane.MultiAgentHyperNEAT(substrate, popsize=popsize, seed=42)
    rng = mx.random.key(0)

    # Warmup Metal kernels
    mx.eval(ma.pursuit_rollout(ma.ask(), rng, num_episodes=4, max_steps=160))

    t0 = time.perf_counter()
    for gen in range(1, gens + 1):
        rng, key = mx.random.split(rng)
        team_params = ma.ask()
        fit = ma.pursuit_rollout(team_params, key, num_episodes=4, max_steps=160)
        ma.tell(fit)
        if gen == 1 or gen % 20 == 0 or gen == gens:
            b = ma.best_genome
            print(
                f"  [{label}] Gen {gen:3d} | best={ma.best_fitness:6.2f} | "
                f"species={ma.num_species:2d} | CPPN(H={b.num_hidden:2d}, E={b.num_enabled_connections:2d})"
            )
    dt = time.perf_counter() - t0
    eps_total = gens * popsize * 4
    print(
        f"--> [{label}] {gens} gens in {dt:.2f}s "
        f"({eps_total / dt:,.0f} multi-agent episodes/sec, "
        f"{substrate.total_params:,} team weights decoded/genome)\n"
    )
    return ma


def main():
    print(f"Device: {mx.default_device()}\n")

    # 1. Heterogeneous Multiagent HyperNEAT (4 agents on a 2D ring geometry)
    sub_het4 = mane.MultiAgentSubstrate.ring([6, 10, 2], num_agents=4)
    ma_het = run_benchmark("Heterogeneous Ring K=4", sub_het4, gens=80, popsize=128)

    # 2. Homogeneous baseline (agent_coord_dim=0 => all 4 agents share identical weights)
    sub_hom4 = mane.MultiAgentSubstrate.homogeneous([6, 10, 2], num_agents=4)
    ma_hom = run_benchmark("Homogeneous Baseline K=4", sub_hom4, gens=80, popsize=128)

    # 3. Zero-shot team-size scaling: decode the EXACT SAME 4-agent CPPN onto K=4, 8, 12, 16 agents!
    print("Zero-shot team-size scaling from the single CPPN evolved on K=4:")
    eval_key = mx.random.key(2026)
    for k in (4, 8, 12, 16):
        sub_k = mane.MultiAgentSubstrate.ring([6, 10, 2], num_agents=k)
        team_k = ma_het.decode_genome(ma_het.best_genome, substrate=sub_k)
        ret_k = ma_het.pursuit_rollout(team_k, eval_key, substrate=sub_k, num_episodes=16, max_steps=160)
        traj = ma_het.record_pursuit(team_k, eval_key, substrate=sub_k, max_steps=160)
        mx.eval(ret_k)
        # Measure inter-agent weight diversity (std across agents)
        w_std = float(mx.mean(mx.std(team_k[0], axis=0)).item())
        status = f"CAPTURED @ step {traj.capture_step}" if traj.captured else "escaped"
        print(
            f"  K={k:2d} ({sub_k.total_params:4d} weights) | "
            f"mean_return={float(ret_k[0].item()):5.2f} | "
            f"role_weight_std={w_std:.3f} | sample: {status}"
        )

    # Compare homogeneous champion on K=4
    hom_team = ma_hom.decode_genome(ma_hom.best_genome, substrate=sub_hom4)
    hom_ret = ma_hom.pursuit_rollout(hom_team, eval_key, substrate=sub_hom4, num_episodes=16, max_steps=160)
    mx.eval(hom_ret)
    print(f"\n  Homogeneous K=4 (role_weight_std=0.000) | mean_return={float(hom_ret[0].item()):5.2f}")


if __name__ == "__main__":
    main()
