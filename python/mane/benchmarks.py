"""Black-box optimization benchmarks and pure-MLX C++/Metal CartPole environment."""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core
from mane.policy import Policy

sphere = _core.sphere_fitness
rosenbrock = _core.rosenbrock_fitness
rastrigin = _core.rastrigin_fitness


class CartPole:
    """Vectorized CartPole-v1 backed by a fused C++/Metal physics kernel.

    Supports both:
      1. Ultra-fast zero-Python-loop MLP evaluation via :meth:`evaluate_mlp`.
      2. General ``mane.Policy(mlx.nn.Module)`` evaluation via :meth:`evaluate_policy`
         or manual :meth:`reset` / :meth:`step` calls.
    """

    obs_dim: int = 4
    action_dim: int = 2

    def __init__(self, max_steps: int = 500) -> None:
        if max_steps <= 0:
            raise ValueError("CartPole max_steps must be > 0")
        self.max_steps = max_steps

    @staticmethod
    def reset(batch_size: int, rng_key: mx.array) -> _core.CartPoleState:
        return _core.cartpole_reset(batch_size, rng_key)

    @staticmethod
    def step(state: _core.CartPoleState, action: mx.array) -> _core.CartPoleState:
        return _core.cartpole_step(state, action)

    def evaluate_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
    ) -> mx.array:
        """Run complete vectorized CartPole rollouts for an MLP population inside C++/Metal."""
        return _core.cartpole_rollout_mlp(
            params,
            list(layer_sizes),
            rng_key,
            num_episodes=num_episodes,
            max_steps=self.max_steps,
        )

    def evaluate_policy(
        self,
        policy: Policy,
        params: mx.array,
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
    ) -> mx.array:
        """Evaluate any arbitrary ``mane.Policy(mlx.nn.Module)`` using ``mx.vmap`` + C++ CartPole."""
        if num_episodes <= 0:
            raise ValueError("num_episodes must be > 0")
        if params.ndim != 2 or int(params.shape[0]) <= 0:
            raise ValueError(f"Expected 2D params (popsize > 0, num_params), got {tuple(params.shape)}")
        popsize = int(params.shape[0])
        total_envs = popsize * num_episodes
        env = self.reset(total_envs, rng_key)

        for t in range(self.max_steps):
            obs = mx.reshape(env.obs, (popsize, num_episodes, self.obs_dim))
            logits = policy.batched_forward(params, obs)
            actions = mx.reshape(mx.argmax(logits, axis=-1), (total_envs,))
            env = self.step(env, actions)

            if (t + 1) % 32 == 0:
                mx.eval(env.obs, env.done, env.total_reward, env.steps)
                if not bool(mx.any(mx.logical_not(env.done)).item()):
                    break

        returns = mx.reshape(env.total_reward, (popsize, num_episodes))
        return mx.mean(returns, axis=1)


__all__ = ["CartPole", "rastrigin", "rosenbrock", "sphere"]
