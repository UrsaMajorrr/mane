import mlx.core as mx
import mlx.nn as nn
import pytest

import mane
from mane import functional as F


def test_blackbox_known_optima():
    zeros = mx.zeros((2, 5))
    ones = mx.ones((2, 5))

    s = mane.sphere(zeros)
    rb = mane.rosenbrock(ones)
    ra = mane.rastrigin(zeros)
    mx.eval(s, rb, ra)

    assert float(s[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(rb[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(ra[0].item()) == pytest.approx(0.0, abs=1e-6)

    # Away from optimum must be strictly negative fitness
    s_off = mane.sphere(ones)
    rb_off = mane.rosenbrock(zeros)
    ra_off = mane.rastrigin(ones * 0.5)
    mx.eval(s_off, rb_off, ra_off)
    assert float(s_off[0].item()) == pytest.approx(-5.0, abs=1e-5)
    assert float(rb_off[0].item()) == pytest.approx(-4.0, abs=1e-5)
    assert float(ra_off[0].item()) < -50.0


def test_cartpole_step_physics_and_termination():
    key = mx.random.key(0)
    env = mane.CartPole.reset(16, key)
    mx.eval(env.obs, env.done, env.total_reward)
    assert env.obs.shape == (16, 4)
    assert float(mx.max(mx.abs(env.obs)).item()) <= 0.05 + 1e-6
    assert not bool(mx.any(env.done).item())

    # Always pushing right must eventually tip the pole and terminate all envs
    actions = mx.ones((16,), dtype=mx.int32)
    for _ in range(100):
        env = mane.CartPole.step(env, actions)
    mx.eval(env.done, env.total_reward, env.steps)
    assert bool(mx.all(env.done).item())
    assert float(mx.min(env.total_reward).item()) >= 5.0
    assert float(mx.max(env.total_reward).item()) < 50.0


def test_cartpole_rollout_solves_with_openai_es():
    layer_sizes = [4, 16, 2]
    num_params = F.mlp_num_params(layer_sizes)
    es = mane.OpenAIES(
        num_dims=num_params,
        popsize=64,
        sigma=0.2,
        lr=0.1,
        seed=42,
    )
    env = mane.CartPole(max_steps=500)
    rng = mx.random.key(7)

    solved = False
    for _ in range(50):
        rng, eval_key = mx.random.split(rng)
        pop = es.ask()
        fit = env.evaluate_mlp(pop, layer_sizes, eval_key, num_episodes=4)
        es.tell(pop, fit)
        mx.eval(es.state, fit)
        if float(mx.max(fit).item()) >= 490.0:
            solved = True
            break

    assert solved, f"Did not solve CartPole within 50 gens (best={float(es.best_fitness.item())})"


def test_metal_kernels_match_cpu_fallback():
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    def run_all_kernels():
        # 1. CartPole step kernel
        env = mane.CartPole.reset(32, mx.random.key(11))
        actions = mx.arange(32, dtype=mx.int32) % 2
        for _ in range(15):
            env = mane.CartPole.step(env, actions)

        # 2. OpenAI-ES fused Adam kernel (non-zero init_mean so sphere gradient is non-degenerate)
        init_m = mx.ones((16,), dtype=mx.float32)
        es = mane.OpenAIES(num_dims=16, popsize=32, sigma=0.2, lr=0.05, seed=3, init_mean=init_m)
        pop = es.ask()
        es.tell(pop, mane.sphere(pop))

        # 3. SNES fused update kernel
        snes = mane.SNES(num_dims=16, popsize=32, sigma=0.5, seed=3, init_mean=init_m)
        spop = snes.ask()
        snes.tell(spop, mane.sphere(spop))

        # 4. CMA-ES fused covariance update kernel
        cma = mane.CMAES(num_dims=8, popsize=16, sigma=0.5, seed=3)
        cpop = cma.ask()
        cma.tell(cpop, mane.rosenbrock(cpop))

        # 5. Fused 2D black-box kernels (sphere, rosenbrock, rastrigin)
        pts = mx.random.normal((32, 16), key=mx.random.key(5))
        f_sp = mane.sphere(pts)
        f_rb = mane.rosenbrock(pts)
        f_ra = mane.rastrigin(pts)

        # 6. Fused single-dispatch CartPole MLP rollout kernel
        mlp_params = mx.random.normal((16, F.mlp_num_params([4, 16, 2])), key=mx.random.key(8)) * 0.2
        cp_ret = F.cartpole_rollout_mlp(mlp_params, [4, 16, 2], mx.random.key(9), num_episodes=4, max_steps=100)

        mx.eval(
            env.obs,
            env.total_reward,
            es.mean,
            snes.mean,
            snes.sigma,
            cma.mean,
            cma.covariance,
            f_sp,
            f_rb,
            f_ra,
            cp_ret,
        )
        return (
            env.obs,
            env.total_reward,
            es.mean,
            snes.mean,
            snes.sigma,
            cma.mean,
            cma.covariance,
            f_sp,
            f_rb,
            f_ra,
            cp_ret,
        )

    gpu_out = run_all_kernels()
    mx.set_default_device(mx.cpu)
    try:
        cpu_out = run_all_kernels()
    finally:
        mx.set_default_device(mx.gpu)

    for g, c in zip(gpu_out, cpu_out):
        max_abs = float(mx.max(mx.abs(g - c)).item())
        scale = max(1.0, float(mx.max(mx.abs(c)).item()))
        assert max_abs <= 1e-4 * scale, f"GPU/CPU mismatch: max_abs={max_abs}, scale={scale}"


def test_cartpole_evaluate_mlx_nn_policy():
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    policy = mane.Policy(model)
    env = mane.CartPole(max_steps=50)
    params = mx.random.normal((8, policy.num_params))
    fit = env.evaluate_policy(policy, params, mx.random.key(0), num_episodes=2)
    mx.eval(fit)
    assert fit.shape == (8,)
    assert float(mx.min(fit).item()) >= 1.0
