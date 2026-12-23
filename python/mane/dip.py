"""Deep Innovation Protection (DIP) — Risi & Stanley (2021, AAAI).

Confronts the evolutionary credit-assignment problem in heterogeneous multi-component
neural architectures (e.g., Vision/Encoder + Memory/RNN + Controller World Models) by
protecting newly mutated upstream components via multi-objective NSGA-II over
``(task_fitness, -age_0, ..., -age_{K-1})``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn

from mane import _core
from mane.policy import Policy


class DIP:
    """Deep Innovation Protection (Risi & Stanley, 2021 AAAI) backed by MANE's C++20 NSGA-II core."""

    def __init__(
        self,
        module_dims: Sequence[int],
        *,
        protected_modules: Sequence[int] = (0,),
        module_mutate_probs: Sequence[float] | None = None,
        module_mutate_sigmas: Sequence[float] | None = None,
        popsize: int = 64,
        offspring_size: int | None = None,
        init_sigma: float = 0.5,
        crossover_rate: float = 0.25,
        age_cap: int = 0,
        always_mutate_downstream: bool = True,
        min_bound: float = -math.inf,
        max_bound: float = math.inf,
        seed: int = 0,
    ) -> None:
        cfg = _core.DipConfig()
        cfg.module_dims = [int(d) for d in module_dims]
        cfg.protected_modules = [int(i) for i in protected_modules]
        if module_mutate_probs is not None:
            cfg.module_mutate_probs = [float(p) for p in module_mutate_probs]
        if module_mutate_sigmas is not None:
            cfg.module_mutate_sigmas = [float(s) for s in module_mutate_sigmas]
        cfg.popsize = int(popsize)
        cfg.offspring_size = int(offspring_size if offspring_size is not None else popsize)
        cfg.init_sigma = float(init_sigma)
        cfg.crossover_rate = float(crossover_rate)
        cfg.age_cap = int(age_cap)
        cfg.always_mutate_downstream = bool(always_mutate_downstream)
        cfg.min_bound = float(min_bound)
        cfg.max_bound = float(max_bound)

        self.config = cfg
        self._state = _core.dip_init(cfg, seed=seed)
        self._policies: list[Policy] | None = None

        # Precompute flat slice boundaries per module
        offsets = [0]
        for d in cfg.module_dims:
            offsets.append(offsets[-1] + d)
        self._offsets = offsets

    @classmethod
    def from_modules(
        cls,
        modules: Sequence[nn.Module],
        *,
        protected_modules: Sequence[int] = (0,),
        **kwargs,
    ) -> DIP:
        """Build a DIP optimizer directly from a sequence of heterogeneous ``mlx.nn.Module``
        subnetworks (e.g. ``[encoder, memory_rnn, controller]``)."""
        policies = [Policy(m) for m in modules]
        dims = [p.num_params for p in policies]
        inst = cls(dims, protected_modules=protected_modules, **kwargs)
        inst._policies = policies
        return inst

    def split_params(self, flat_params: mx.array) -> list[mx.array]:
        """Split a flat ``(N,)`` or batched ``(P, N)`` parameter tensor into per-module slices."""
        out = []
        for i in range(len(self._offsets) - 1):
            a, b = self._offsets[i], self._offsets[i + 1]
            out.append(flat_params[..., a:b])
        return out

    def ask(self) -> mx.array:
        """Sample the next offspring batch ``(offspring_size, num_dims)``."""
        sols, self._state = _core.dip_ask(self._state, self.config)
        return sols

    def tell(self, solutions: mx.array, fitness: mx.array) -> tuple[mx.array, mx.array]:
        """Run (mu + lambda) M-objective NSGA-II survival on ``[fitness, -ages...]``.

        Returns ``(pop_rank (P,) int32, pop_ages (P, K) int32)``.
        """
        return _core.dip_tell_inplace(self._state, solutions, fitness, self.config)

    @property
    def state(self) -> _core.DipState:
        return self._state

    @property
    def num_dims(self) -> int:
        return int(self._state.num_dims)

    @property
    def pop_params(self) -> mx.array:
        return self._state.pop_params

    @property
    def pop_fitness(self) -> mx.array:
        return self._state.pop_fitness

    @property
    def pop_ages(self) -> mx.array:
        return self._state.pop_ages

    @property
    def pop_rank(self) -> mx.array:
        return self._state.pop_rank

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_ages(self) -> mx.array:
        return self._state.best_ages

    @property
    def best_fitness(self) -> float:
        return float(self._state.best_fitness)

    @property
    def pareto_front_size(self) -> int:
        return int(self._state.pareto_front_size)

    @property
    def total_upstream_innovations(self) -> int:
        return int(self._state.total_upstream_innovations)

    @property
    def generation(self) -> int:
        return int(self._state.generation)


__all__ = ["DIP"]
