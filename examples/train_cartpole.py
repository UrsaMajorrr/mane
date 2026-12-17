"""End-to-end Apple Silicon GPU neuroevolution solving CartPole-v1 with MANE."""

import time

import mlx.core as mx

import mane
from mane import functional as F


def main():
    layer_sizes = [4, 32, 2]
    num_params = F.mlp_num_params(layer_sizes)
    popsize = 128
    num_episodes = 4
    max_steps = 500

    print(f"Device: {mx.default_device()}")
    print(
        f"Evolving MLP {layer_sizes} ({num_params} params) | "
        f"popsize={popsize}, episodes/ind={num_episodes} ({popsize * num_episodes} parallel envs)"
    )

    es = mane.OpenAIES(
        num_dims=num_params,
        popsize=popsize,
        sigma=0.2,
        sigma_decay=0.99,
        lr=0.1,
        seed=42,
    )
    env = mane.CartPole(max_steps=max_steps)
    rng = mx.random.key(0)

    total_env_steps = 0
    t0 = time.perf_counter()

    for gen in range(1, 51):
        rng, eval_key = mx.random.split(rng)
        pop = es.ask()
        fitness = env.evaluate_mlp(pop, layer_sizes, eval_key, num_episodes=num_episodes)
        es.tell(pop, fitness)
        mx.eval(es.state, fitness)

        mean_fit = float(mx.mean(fitness).item())
        max_fit = float(mx.max(fitness).item())
        total_env_steps += int(mx.sum(fitness).item() * num_episodes)

        if gen == 1 or gen % 5 == 0 or mean_fit >= 495.0:
            elapsed = time.perf_counter() - t0
            print(
                f"Gen {gen:3d} | mean={mean_fit:6.1f} | max={max_fit:6.1f} | "
                f"best={float(es.best_fitness.item()):6.1f} | elapsed={elapsed:.2f}s"
            )
        if mean_fit >= 495.0:
            break

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.2f}s ({total_env_steps / elapsed:,.0f} env steps/sec)")


if __name__ == "__main__":
    main()
