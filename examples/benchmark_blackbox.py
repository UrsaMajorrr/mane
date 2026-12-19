"""Benchmark SimpleGA, OpenAI-ES, and SNES on Sphere, Rosenbrock, and Rastrigin."""

import time

import mlx.core as mx

import mane


def run_benchmark(name: str, fn, num_dims: int = 32, popsize: int = 256, generations: int = 300):
    print(f"\n=== {name} (dims={num_dims}, popsize={popsize}, gens={generations}) ===")
    init_mean = mx.full((num_dims,), 2.0)

    strategies = {
        "SimpleGA": mane.SimpleGA(
            num_dims=num_dims,
            popsize=popsize,
            sigma=0.25,
            sigma_decay=0.992,
            elite_ratio=0.2,
            crossover_rate=0.5,
            seed=0,
            init_mean=init_mean,
        ),
        "OpenAIES": mane.OpenAIES(
            num_dims=num_dims,
            popsize=popsize,
            sigma=0.2,
            sigma_decay=0.995,
            lr=0.1,
            seed=0,
            init_mean=init_mean,
        ),
        "SNES": mane.SNES(
            num_dims=num_dims,
            popsize=popsize,
            sigma=0.5,
            seed=0,
            init_mean=init_mean,
        ),
        "CMAES": mane.CMAES(
            num_dims=num_dims,
            popsize=popsize,
            sigma=0.5,
            seed=0,
            init_mean=init_mean,
        ),
    }

    for label, es in strategies.items():
        # Warmup JIT Metal kernels
        pop = es.ask()
        fit = fn(pop)
        es.tell(pop, fit)
        mx.eval(es.state)

        t0 = time.perf_counter()
        for _ in range(generations - 1):
            pop = es.ask()
            fit = fn(pop)
            es.tell(pop, fit)
            mx.eval(es.state)
        dt = time.perf_counter() - t0
        evals_per_sec = (popsize * (generations - 1)) / dt
        print(
            f"  {label:<10} best_fitness={float(es.best_fitness.item()):10.4f}  "
            f"time={dt * 1000:6.1f} ms  ({evals_per_sec:,.0f} evals/sec)"
        )


def main():
    print(f"Device: {mx.default_device()}")
    run_benchmark("Sphere", mane.sphere)
    run_benchmark("Rosenbrock", mane.rosenbrock)
    run_benchmark("Rastrigin", mane.rastrigin)


if __name__ == "__main__":
    main()
