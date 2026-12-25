"""ES-MAML: Simple Hessian-Free Meta-Learning (Song et al., 2020 ICLR).

Implements both:
1. **General-Purpose ``ESMAML``** over any MLX ``Policy`` / parameter vector:
   - ``inner_mode="es"``: Pure zero-order Hessian-free ES-MAML (antithetic ES inner
     adaptation + antithetic OpenAI-ES outer meta-optimizer, optional meta-learned
     inner step-size ``alpha`` and Song et al. Hill-Climbing selection).
   - ``inner_mode="sgd"``: Hybrid Hessian-free ES-MAML (MLX ``mx.grad`` inner-loop
     adaptation on support batches + Hessian-free outer ES over post-adaptation query
     fitness — zero second-order Hessians!).
2. **Fused Metal GPU ``ESMAMLNav`` & ``ESMAMLCartPole``**:
   Ultra-fast Metal GPU zero-order ES-MAML engines where the ENTIRE inner-loop
   antithetic ES adaptation runs in thread-private Metal registers!
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core
from mane.strategies import OpenAIES


class ESMAML:
    """General Hessian-Free ES-MAML meta-learner (Song et al., 2020 ICLR).

    Supports both zero-order ES inner adaptation (``inner_mode="es"``) and
    first-order MLX autodiff inner adaptation (``inner_mode="sgd"``), with
    an optional meta-learned inner step-size ``alpha`` co-evolved in the outer loop!
    """

    def __init__(
        self,
        num_dims: int,
        *,
        outer_popsize: int = 64,
        outer_sigma: float = 0.12,
        outer_lr: float = 0.04,
        inner_mode: str = "es",
        inner_steps: int = 1,
        inner_popsize: int = 16,
        inner_sigma: float = 0.20,
        inner_lr: float = 0.25,
        learn_inner_lr: bool = False,
        hill_climb: bool = False,
        init_mean: mx.array | None = None,
        seed: int = 0,
    ) -> None:
        if inner_mode not in ("es", "sgd"):
            raise ValueError(f"inner_mode must be 'es' or 'sgd', got {inner_mode!r}")
        self.num_dims = int(num_dims)
        self.inner_mode = inner_mode
        self.inner_steps = int(inner_steps)
        self.inner_popsize = int(inner_popsize)
        self.inner_sigma = float(inner_sigma)
        self.inner_lr = float(inner_lr)
        self.learn_inner_lr = bool(learn_inner_lr)
        self.hill_climb = bool(hill_climb)

        es_dims = self.num_dims + (1 if self.learn_inner_lr else 0)
        if init_mean is not None:
            im = mx.reshape(mx.astype(init_mean, mx.float32), (-1,))
            if self.learn_inner_lr:
                im = mx.concatenate([im, mx.array([math.log(max(1e-5, self.inner_lr))], dtype=mx.float32)])
        elif self.learn_inner_lr:
            im = mx.concatenate(
                [
                    mx.zeros((self.num_dims,), dtype=mx.float32),
                    mx.array([math.log(max(1e-5, self.inner_lr))], dtype=mx.float32),
                ]
            )
        else:
            im = None

        self.outer_es = OpenAIES(
            num_dims=es_dims,
            popsize=int(outer_popsize),
            sigma=float(outer_sigma),
            lr=float(outer_lr),
            seed=int(seed),
            init_mean=im,
        )
        self._rng = mx.random.key(int(seed) + 31337)
        self.history: list[dict[str, float]] = []

    @property
    def meta_params(self) -> mx.array:
        m = self.outer_es.mean
        return m[: self.num_dims] if self.learn_inner_lr else m

    @property
    def learned_inner_lr(self) -> float:
        if not self.learn_inner_lr:
            return self.inner_lr
        log_a = float(self.outer_es.mean[self.num_dims].item())
        return float(math.exp(max(-6.0, min(2.0, log_a))))

    @property
    def generation(self) -> int:
        return int(self.outer_es.generation)

    def _unpack_candidate(self, vec: mx.array) -> tuple[mx.array, float]:
        if self.learn_inner_lr:
            alpha = float(math.exp(max(-6.0, min(2.0, float(vec[self.num_dims].item())))))
            return vec[: self.num_dims], alpha
        return vec, self.inner_lr

    def adapt_es(
        self,
        theta0: mx.array,
        task_eval_fn: Callable[[mx.array], mx.array],
        *,
        steps: int | None = None,
        inner_lr: float | None = None,
        rng_key: mx.array | None = None,
    ) -> mx.array:
        """Adapt ``theta0`` to a single task via zero-order antithetic ES steps.

        ``task_eval_fn(params_batch)`` takes shape ``(M, D)`` and returns fitness ``(M,)``.
        """
        theta = mx.array(theta0, dtype=mx.float32)
        n_steps = self.inner_steps if steps is None else int(steps)
        alpha = self.learned_inner_lr if inner_lr is None else float(inner_lr)
        half_m = max(1, self.inner_popsize // 2)
        rk = rng_key if rng_key is not None else self._rng

        for _ in range(n_steps):
            rk, k = mx.random.split(rk)
            eps = mx.random.normal((half_m, self.num_dims), key=k)
            eps_all = mx.concatenate([eps, -eps], axis=0)
            cands = theta[None, :] + self.inner_sigma * eps_all
            fits = task_eval_fn(cands)
            mean_f = mx.mean(fits)
            std_f = mx.sqrt(mx.mean((fits - mean_f) ** 2)) + 1e-6
            norm_f = (fits - mean_f) / std_f
            grad = mx.mean(norm_f[:, None] * eps_all, axis=0) / max(1e-4, self.inner_sigma)
            theta_next = mx.clip(theta + alpha * grad, -10.0, 10.0)
            if self.hill_climb:
                best_i = int(mx.argmax(fits).item())
                step_f = float(task_eval_fn(theta_next[None, :])[0].item())
                theta = cands[best_i] if float(fits[best_i].item()) > step_f else theta_next
            else:
                theta = theta_next
            mx.eval(theta)
        return theta

    def adapt_sgd(
        self,
        theta0: mx.array,
        support_loss_fn: Callable[[mx.array], mx.array],
        *,
        steps: int | None = None,
        inner_lr: float | None = None,
    ) -> mx.array:
        """Adapt ``theta0`` via MLX first-order gradient descent on ``support_loss_fn(theta)``."""
        theta = mx.array(theta0, dtype=mx.float32)
        n_steps = self.inner_steps if steps is None else int(steps)
        alpha = self.learned_inner_lr if inner_lr is None else float(inner_lr)
        grad_fn = mx.grad(support_loss_fn)
        for _ in range(n_steps):
            g = mx.clip(grad_fn(theta), -5.0, 5.0)
            theta = theta - alpha * g
        return theta

    def step_sgd_tasks(
        self,
        tasks: Sequence[tuple[Callable[[mx.array], mx.array], Callable[[mx.array], mx.array]]],
    ) -> dict[str, float]:
        """One outer Hessian-free ES-MAML step over a batch of differentiable ``(support_loss, query_loss)`` tasks.

        Uses ``mx.vmap`` over the entire outer population ``(P, D)`` so all ``P`` inner-loop
        adaptations and query evaluations run fused on Metal GPU in milliseconds!
        """
        pop = self.outer_es.ask()
        mx.eval(pop)

        if self.learn_inner_lr:
            thetas = pop[:, : self.num_dims]
            alphas = mx.exp(mx.clip(pop[:, self.num_dims], -6.0, 2.0))
        else:
            thetas = pop
            alphas = mx.full((pop.shape[0],), self.inner_lr, dtype=mx.float32)

        n_steps = self.inner_steps
        total_pre = mx.zeros((pop.shape[0],), dtype=mx.float32)
        total_post = mx.zeros((pop.shape[0],), dtype=mx.float32)

        for support_loss_fn, query_loss_fn in tasks:
            grad_fn = mx.grad(support_loss_fn)

            def _adapt_and_eval_one(th0: mx.array, a: mx.array) -> tuple[mx.array, mx.array]:
                pre_l = query_loss_fn(th0)
                th = th0
                for _ in range(n_steps):
                    g = mx.clip(grad_fn(th), -5.0, 5.0)
                    th = th - a * g
                post_l = query_loss_fn(th)
                return pre_l, post_l

            pre_losses, post_losses = mx.vmap(_adapt_and_eval_one)(thetas, alphas)
            total_pre = total_pre + pre_losses
            total_post = total_post + post_losses

        n_t = float(len(tasks))
        mean_pre = total_pre / n_t
        mean_post = total_post / n_t
        # Maximize negative post-adaptation query loss (guard NaN/inf)
        safe_post = mx.where(mx.isfinite(mean_post), mean_post, mx.full_like(mean_post, 1e3))
        fitness = -safe_post
        self.outer_es.tell(pop, fitness)
        mx.eval(self.outer_es.state, mean_pre, safe_post)

        rec = {
            "generation": float(self.generation),
            "mean_pre_loss": float(mx.mean(mean_pre).item()),
            "mean_post_loss": float(mx.mean(safe_post).item()),
            "best_post_loss": float(mx.min(safe_post).item()),
            "inner_lr": float(self.learned_inner_lr),
        }
        self.history.append(rec)
        return rec


class ESMAMLNav:
    """Fused Metal GPU Zero-Order ES-MAML on 2D Goal Navigation (Song et al., 2020 ICLR)."""

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        outer_popsize: int = 128,
        outer_sigma: float = 0.15,
        outer_lr: float = 0.05,
        inner_steps: int = 1,
        inner_pop: int = 16,
        inner_sigma: float = 0.25,
        inner_lr: float = 0.35,
        horizon: int = 30,
        hill_climb: bool = False,
        seed: int = 0,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_dims = int(_core.es_maml_nav_num_params(self.hidden_dim))
        self.inner_steps = int(inner_steps)
        self.inner_pop = int(inner_pop)
        self.inner_sigma = float(inner_sigma)
        self.inner_lr = float(inner_lr)
        self.horizon = int(horizon)
        self.hill_climb = bool(hill_climb)
        self.outer_es = OpenAIES(
            num_dims=self.num_dims,
            popsize=int(outer_popsize),
            sigma=float(outer_sigma),
            lr=float(outer_lr),
            seed=int(seed),
        )
        self._rng = mx.random.key(int(seed) + 555)
        self.history: list[dict[str, float]] = []

    @property
    def meta_params(self) -> mx.array:
        return self.outer_es.mean

    def sample_goals(self, batch_size: int = 8, radius_range: tuple[float, float] = (0.7, 1.25)) -> mx.array:
        self._rng, k1, k2 = mx.random.split(self._rng, 3)
        ang = mx.random.uniform(0.0, 2.0 * math.pi, shape=(batch_size,), key=k1)
        rad = mx.random.uniform(radius_range[0], radius_range[1], shape=(batch_size,), key=k2)
        return mx.stack([rad * mx.cos(ang), rad * mx.sin(ang)], axis=-1)

    def step(self, goals: mx.array | None = None, batch_size: int = 8) -> dict[str, float]:
        if goals is None:
            goals = self.sample_goals(batch_size)
        self._rng, k = mx.random.split(self._rng)
        pop = self.outer_es.ask()
        post_ret, pre_ret = _core.es_maml_nav_eval(
            pop,
            self.hidden_dim,
            goals,
            k,
            inner_steps=self.inner_steps,
            inner_pop=self.inner_pop,
            inner_sigma=self.inner_sigma,
            inner_lr=self.inner_lr,
            horizon=self.horizon,
            hill_climb=self.hill_climb,
        )
        self.outer_es.tell(pop, post_ret)
        mx.eval(self.outer_es.state, post_ret, pre_ret)
        rec = {
            "generation": float(self.outer_es.generation),
            "mean_pre_return": float(mx.mean(pre_ret).item()),
            "mean_post_return": float(mx.mean(post_ret).item()),
            "best_post_return": float(mx.max(post_ret).item()),
        }
        self.history.append(rec)
        return rec

    def adapt_and_record(
        self,
        goal_x: float,
        goal_y: float,
        *,
        seed: int = 0,
        inner_steps: int | None = None,
        inner_pop: int | None = None,
    ) -> _core.EsMamlNavTrace:
        return _core.es_maml_nav_adapt_and_record(
            self.meta_params,
            self.hidden_dim,
            float(goal_x),
            float(goal_y),
            seed=int(seed),
            inner_steps=self.inner_steps if inner_steps is None else int(inner_steps),
            inner_pop=self.inner_pop if inner_pop is None else int(inner_pop),
            inner_sigma=self.inner_sigma,
            inner_lr=self.inner_lr,
            horizon=self.horizon,
            hill_climb=self.hill_climb,
        )


class ESMAMLCartPole:
    """Fused Metal GPU Zero-Order ES-MAML on Variable-Physics & Inverted-Motor CartPole."""

    def __init__(
        self,
        *,
        hidden_dim: int = 12,
        outer_popsize: int = 128,
        outer_sigma: float = 0.20,
        outer_lr: float = 0.05,
        inner_steps: int = 1,
        inner_pop: int = 16,
        inner_sigma: float = 0.30,
        inner_lr: float = 0.35,
        max_steps: int = 250,
        seed: int = 0,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_dims = int(6 * self.hidden_dim)
        self.inner_steps = int(inner_steps)
        self.inner_pop = int(inner_pop)
        self.inner_sigma = float(inner_sigma)
        self.inner_lr = float(inner_lr)
        self.max_steps = int(max_steps)
        self.outer_es = OpenAIES(
            num_dims=self.num_dims,
            popsize=int(outer_popsize),
            sigma=float(outer_sigma),
            lr=float(outer_lr),
            seed=int(seed),
        )
        self._rng = mx.random.key(int(seed) + 888)
        self.history: list[dict[str, float]] = []

    @property
    def meta_params(self) -> mx.array:
        return self.outer_es.mean

    def step(self, tasks: mx.array) -> dict[str, float]:
        self._rng, k = mx.random.split(self._rng)
        pop = self.outer_es.ask()
        post_ret, pre_ret = _core.es_maml_cartpole_eval(
            pop,
            self.hidden_dim,
            tasks,
            k,
            inner_steps=self.inner_steps,
            inner_pop=self.inner_pop,
            inner_sigma=self.inner_sigma,
            inner_lr=self.inner_lr,
            max_steps=self.max_steps,
        )
        self.outer_es.tell(pop, post_ret)
        mx.eval(self.outer_es.state, post_ret, pre_ret)
        rec = {
            "generation": float(self.outer_es.generation),
            "mean_pre_return": float(mx.mean(pre_ret).item()),
            "mean_post_return": float(mx.mean(post_ret).item()),
            "best_post_return": float(mx.max(post_ret).item()),
        }
        self.history.append(rec)
        return rec
