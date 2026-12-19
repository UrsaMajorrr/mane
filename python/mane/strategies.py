"""Thin object-oriented evolution strategies mirroring ``mlx.optimizers`` / PyTorch.

Every heavy operation delegates directly to the C++20/Metal functional core in
``mane._core`` with zero-copy ``mlx.core.array`` interop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import mlx.core as mx

from mane import _core


class Strategy(ABC):
    """Base class for stateful ask/tell evolution strategies."""

    @abstractmethod
    def ask(self) -> mx.array:
        """Sample a candidate population of shape ``(popsize, num_dims)``."""

    @abstractmethod
    def tell(self, solutions: mx.array, fitness: mx.array) -> None:
        """Update strategy state from candidate solutions and scalar fitnesses (higher is better)."""

    @property
    @abstractmethod
    def state(self) -> dict[str, mx.array]:
        """Return a dict of all backing ``mx.array`` tensors for ``mx.eval(es.state)``."""

    @property
    @abstractmethod
    def best_params(self) -> mx.array:
        """Best parameter vector seen so far."""

    @property
    @abstractmethod
    def best_fitness(self) -> mx.array:
        """Scalar fitness of ``best_params``."""

    @property
    @abstractmethod
    def generation(self) -> mx.array:
        """Number of completed generations."""


class SimpleGA(Strategy):
    """Elitist Genetic Algorithm with Gaussian mutation and optional uniform crossover."""

    def __init__(
        self,
        num_dims: int,
        popsize: int = 64,
        *,
        sigma: float = 0.1,
        sigma_decay: float = 0.999,
        sigma_min: float = 0.001,
        elite_ratio: float = 0.25,
        crossover_rate: float = 0.0,
        init_std: float = 0.1,
        seed: int = 0,
        init_mean: mx.array | None = None,
    ) -> None:
        self.config = _core.SimpleGAConfig(
            num_dims=num_dims,
            popsize=popsize,
            sigma_init=sigma,
            sigma_decay=sigma_decay,
            sigma_min=sigma_min,
            elite_ratio=elite_ratio,
            crossover_rate=crossover_rate,
            init_std=init_std,
        )
        self._state = _core.simple_ga_init(self.config, seed=seed, init_mean=init_mean)

    def ask(self) -> mx.array:
        solutions, self._state = _core.simple_ga_ask(self._state, self.config)
        return solutions

    def tell(self, solutions: mx.array, fitness: mx.array) -> None:
        self._state = _core.simple_ga_tell(self._state, solutions, fitness, self.config)

    @property
    def state(self) -> dict[str, mx.array]:
        return self._state.as_dict()

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_fitness(self) -> mx.array:
        return self._state.best_fitness

    @property
    def generation(self) -> mx.array:
        return self._state.generation

    @property
    def sigma(self) -> mx.array:
        return self._state.sigma


class OpenAIES(Strategy):
    """OpenAI Evolution Strategies (antithetic sampling, centered rank shaping, fused Adam)."""

    def __init__(
        self,
        num_dims: int,
        popsize: int = 64,
        *,
        sigma: float = 0.1,
        sigma_decay: float = 0.999,
        sigma_min: float = 0.001,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        l2_decay: float = 0.0,
        use_rank_shaping: bool = True,
        seed: int = 0,
        init_mean: mx.array | None = None,
    ) -> None:
        self.config = _core.OpenAIESConfig(
            num_dims=num_dims,
            popsize=popsize,
            sigma_init=sigma,
            sigma_decay=sigma_decay,
            sigma_min=sigma_min,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            l2_decay=l2_decay,
            use_rank_shaping=use_rank_shaping,
        )
        self._state = _core.openai_es_init(self.config, seed=seed, init_mean=init_mean)

    def ask(self) -> mx.array:
        solutions, self._state = _core.openai_es_ask(self._state, self.config)
        return solutions

    def tell(self, solutions: mx.array, fitness: mx.array) -> None:
        self._state = _core.openai_es_tell(self._state, solutions, fitness, self.config)

    @property
    def state(self) -> dict[str, mx.array]:
        return self._state.as_dict()

    @property
    def mean(self) -> mx.array:
        return self._state.mean

    @property
    def sigma(self) -> mx.array:
        return self._state.sigma

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_fitness(self) -> mx.array:
        return self._state.best_fitness

    @property
    def generation(self) -> mx.array:
        return self._state.generation


class SNES(Strategy):
    """Separable Natural Evolution Strategies with per-dimension log-sigma adaptation."""

    def __init__(
        self,
        num_dims: int,
        popsize: int = 64,
        *,
        sigma: float = 0.5,
        sigma_min: float = 1e-4,
        sigma_max: float = 10.0,
        lr_mean: float = 1.0,
        lr_sigma: float = -1.0,
        seed: int = 0,
        init_mean: mx.array | None = None,
    ) -> None:
        self.config = _core.SNESConfig(
            num_dims=num_dims,
            popsize=popsize,
            sigma_init=sigma,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            lr_mean=lr_mean,
            lr_sigma=lr_sigma,
        )
        self._state = _core.snes_init(self.config, seed=seed, init_mean=init_mean)

    def ask(self) -> mx.array:
        solutions, self._state = _core.snes_ask(self._state, self.config)
        return solutions

    def tell(self, solutions: mx.array, fitness: mx.array) -> None:
        self._state = _core.snes_tell(self._state, solutions, fitness, self.config)

    @property
    def state(self) -> dict[str, mx.array]:
        return self._state.as_dict()

    @property
    def mean(self) -> mx.array:
        return self._state.mean

    @property
    def sigma(self) -> mx.array:
        return mx.exp(self._state.log_sigma)

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_fitness(self) -> mx.array:
        return self._state.best_fitness

    @property
    def generation(self) -> mx.array:
        return self._state.generation


class CMAES(Strategy):
    """Canonical (mu/mu_w, lambda)-CMA-ES with full covariance matrix adaptation."""

    def __init__(
        self,
        num_dims: int,
        popsize: int = 0,
        *,
        sigma: float = 0.5,
        sigma_min: float = 1e-6,
        sigma_max: float = 1e6,
        elite_ratio: float = 0.5,
        c_m: float = 1.0,
        eig_eps: float = 1e-12,
        antithetic: bool = False,
        eig_interval: int = 0,
        seed: int = 0,
        init_mean: mx.array | None = None,
    ) -> None:
        effective_pop = popsize if popsize > 0 else _core.cma_es_default_popsize(num_dims)
        self.popsize = effective_pop
        self.config = _core.CMAESConfig(
            num_dims=num_dims,
            popsize=effective_pop,
            sigma_init=sigma,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            elite_ratio=elite_ratio,
            c_m=c_m,
            eig_eps=eig_eps,
            antithetic=antithetic,
            eig_interval=eig_interval,
        )
        self._state = _core.cma_es_init(self.config, seed=seed, init_mean=init_mean)

    def ask(self) -> mx.array:
        solutions, self._state = _core.cma_es_ask(self._state, self.config)
        return solutions

    def tell(self, solutions: mx.array, fitness: mx.array) -> None:
        self._state = _core.cma_es_tell(self._state, solutions, fitness, self.config)

    @property
    def state(self) -> dict[str, mx.array]:
        return self._state.as_dict()

    @property
    def mean(self) -> mx.array:
        return self._state.mean

    @property
    def sigma(self) -> mx.array:
        return self._state.sigma

    @property
    def covariance(self) -> mx.array:
        return self._state.C

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_fitness(self) -> mx.array:
        return self._state.best_fitness

    @property
    def generation(self) -> mx.array:
        return self._state.generation
