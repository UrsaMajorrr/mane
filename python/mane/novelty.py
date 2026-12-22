"""Novelty Search & Novelty Search with Local Competition (NSLC) on Metal GPU.

Implements:
  - Lehman & Stanley (2008 / 2011): *Abandoning Objectives: Evolution Through the Search
    for Novelty Alone* (pure k-NN behavioral novelty + dynamic threshold archive).
  - Lehman & Stanley (2011, GECCO): *Evolving a Diversity of Virtual Creatures through
    Novelty Search and Local Competition* (NSLC) — true multi-objective NSGA-II Pareto
    selection over ``(novelty, local_competition)``, plus unstructured QD archive with
    novel niche insertion & local elitist replacement (Cully & Demiris, 2018).
  - Cuccu & Gomez (2011) / Conti et al. (2018): Hybrid / NS-ES weighted novelty + objective.

Backed by MANE's register-resident single-dispatch Metal k-NN kernel (``mane._core``).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx

from mane import _core


def _minmax_norm(x: mx.array) -> mx.array:
    lo = mx.min(x)
    hi = mx.max(x)
    span = hi - lo
    return mx.where(span > 1e-8, (x - lo) / (span + 1e-8), mx.zeros_like(x))


class NoveltyArchive:
    """Metal-accelerated k-NN behavioral novelty archive (Lehman & Stanley, 2008 / 2011)."""

    def __init__(
        self,
        descriptor_dim: int,
        *,
        k: int = 15,
        threshold_init: float = 0.05,
        threshold_min: float = 1e-4,
        threshold_max: float = 1e4,
        threshold_inc: float = 1.05,
        threshold_dec: float = 0.95,
        target_add_high: int = 4,
        adjust_gens: int = 5,
        archive_add_prob: float = 0.0,
        max_archive_size: int = 4096,
        max_add_per_gen: int = 8,
        seed: int = 0,
    ) -> None:
        cfg = _core.NoveltyConfig()
        cfg.descriptor_dim = int(descriptor_dim)
        cfg.k = int(k)
        cfg.threshold_init = float(threshold_init)
        cfg.threshold_min = float(threshold_min)
        cfg.threshold_max = float(threshold_max)
        cfg.threshold_inc = float(threshold_inc)
        cfg.threshold_dec = float(threshold_dec)
        cfg.target_add_high = int(target_add_high)
        cfg.adjust_gens = int(adjust_gens)
        cfg.archive_add_prob = float(archive_add_prob)
        cfg.max_archive_size = int(max_archive_size)
        cfg.max_add_per_gen = int(max_add_per_gen)

        self.config = cfg
        self._state = _core.novelty_init(cfg, seed=seed)

    def score(
        self,
        descriptors: mx.array,
        *,
        fitness: mx.array | None = None,
        return_local_competition: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Score behavioral novelty (and optional NSLC local competition) without modifying archive."""
        nov, lc = _core.novelty_score(self._state, descriptors, self.config, fitness=fitness)
        return (nov, lc) if return_local_competition else nov

    def update(
        self,
        descriptors: mx.array,
        *,
        fitness: mx.array | None = None,
        return_local_competition: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Compute novelty, insert novel behaviors into archive, and adapt threshold ``rho_min``."""
        nov, lc = _core.novelty_update_inplace(self._state, descriptors, self.config, fitness=fitness)
        return (nov, lc) if return_local_competition else nov

    @property
    def descriptors(self) -> mx.array:
        return self._state.archive_descriptors

    @property
    def fitness(self) -> mx.array:
        return self._state.archive_fitness

    @property
    def size(self) -> int:
        return int(self._state.archive_size)

    @property
    def threshold(self) -> float:
        return float(self._state.threshold)

    @property
    def total_added(self) -> int:
        return int(self._state.total_added)

    @property
    def generation(self) -> int:
        return int(self._state.generation)


class NoveltySearch:
    """Composable Novelty Search / Pareto-NSLC / Hybrid driver wrapping any MANE evolver.

    Works seamlessly with BOTH:
      - Topology-evolving strategies: ``NEAT``, ``ESHyperNEAT``, ``HyperNEAT``, ``MultiAgentHyperNEAT``
      - Vector strategies: ``SimpleGA``, ``OpenAIES``, ``SNES``, ``CMAES``

    Modes:
      - ``"novelty"``: Pure Novelty Search (Lehman & Stanley, 2011) — novelty alone.
      - ``"nslc"``:    True Pareto NSGA-II Novelty Search with Local Competition
                       (non-dominated sorting + crowding distance over ``(novelty, local_comp)``;
                       pass ``pareto=False`` to use legacy linear scalarization with ``alpha``).
      - ``"hybrid"``:  Weighted ``alpha * norm(novelty) + (1 - alpha) * norm(objective)`` (NS-ES).
    """

    def __init__(
        self,
        strategy: Any,
        descriptor_dim: int,
        *,
        mode: str = "novelty",
        alpha: float = 0.5,
        pareto: bool = True,
        k: int = 15,
        threshold_init: float = 0.05,
        archive_add_prob: float = 0.0,
        max_archive_size: int = 4096,
        max_add_per_gen: int = 8,
        seed: int = 0,
        **archive_kwargs,
    ) -> None:
        mode_l = mode.strip().lower()
        if mode_l not in ("novelty", "nslc", "hybrid"):
            raise ValueError(f"mode must be 'novelty', 'nslc', or 'hybrid', got {mode!r}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0, 1]")

        self.strategy = strategy
        self.mode = mode_l
        self.alpha = float(alpha)
        self.pareto = bool(pareto)
        self.archive = NoveltyArchive(
            descriptor_dim,
            k=k,
            threshold_init=threshold_init,
            archive_add_prob=archive_add_prob,
            max_archive_size=max_archive_size,
            max_add_per_gen=max_add_per_gen,
            seed=seed,
            **archive_kwargs,
        )
        self.best_objective: float = -math.inf
        self.best_solution: Any = None
        self.best_descriptor: mx.array | None = None
        self.last_pareto_rank: mx.array | None = None
        self._last_ask: Any = None

    def ask(self) -> Any:
        """Delegate ``ask()`` to the wrapped strategy."""
        self._last_ask = self.strategy.ask()
        return self._last_ask

    def tell(
        self,
        descriptors: mx.array,
        *,
        objective: mx.array | None = None,
        solutions: Any = None,
    ) -> mx.array:
        """Update novelty archive, track best objective solution, and step the wrapped strategy."""
        nov, lc = self.archive.update(descriptors, fitness=objective, return_local_competition=True)

        if objective is not None:
            obj_f = mx.reshape(objective.astype(mx.float32), (-1,))
            best_idx = int(mx.argmax(obj_f).item())
            gen_best = float(obj_f[best_idx].item())
            if math.isfinite(gen_best) and gen_best > self.best_objective:
                self.best_objective = gen_best
                self.best_descriptor = descriptors[best_idx]
                if hasattr(self.strategy, "population"):
                    self.best_solution = self.strategy.population[best_idx]
                elif hasattr(self.strategy, "cppn") and hasattr(self.strategy.cppn, "population"):
                    self.best_solution = self.strategy.cppn.population[best_idx]
                elif solutions is not None:
                    self.best_solution = solutions[best_idx]
                elif isinstance(self._last_ask, mx.array):
                    self.best_solution = self._last_ask[best_idx]

        if self.mode == "novelty":
            scores = nov
            self.last_pareto_rank = None
        elif self.mode == "nslc":
            if objective is None:
                raise ValueError("mode='nslc' requires objective fitness array")
            if self.pareto:
                ranks, _, scores = _core.nsga2_rank_and_crowding(nov, lc)
                self.last_pareto_rank = ranks
            else:
                scores = self.alpha * _minmax_norm(nov) + (1.0 - self.alpha) * lc
                self.last_pareto_rank = None
        else:  # hybrid / NS-ES
            if objective is None:
                raise ValueError("mode='hybrid' requires objective fitness array")
            scores = self.alpha * _minmax_norm(nov) + (1.0 - self.alpha) * _minmax_norm(
                mx.reshape(objective.astype(mx.float32), (-1,))
            )
            self.last_pareto_rank = None

        sols = solutions if solutions is not None else self._last_ask
        if hasattr(self.strategy, "population") or hasattr(self.strategy, "cppn"):
            self.strategy.tell(scores)
        else:
            self.strategy.tell(sols, scores)
        return scores


class NSLC:
    """First-Class Quality-Diversity NSLC (Lehman & Stanley, 2011 GECCO; Cully & Demiris, 2018).

    Combines:
      1. Single-dispatch Metal k-NN behavioral novelty & local competition scoring
      2. ``(mu + lambda)`` elitist NSGA-II Pareto-front + crowding-distance survival selection
      3. Iso+LineDD directional variation (Vassiliades & Mouret, 2018)
      4. Unstructured QD repertoire storing ``(params, descriptors, fitness)`` with dynamic
         novelty admission and local elitist niche replacement.
    """

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        popsize: int = 64,
        k: int = 15,
        init_mean: float = 0.0,
        init_sigma: float = 0.5,
        iso_sigma: float = 0.08,
        line_sigma: float = 0.20,
        archive_sample_rate: float = 0.25,
        min_bound: float = -math.inf,
        max_bound: float = math.inf,
        threshold_init: float = 0.05,
        threshold_min: float = 1e-4,
        threshold_max: float = 1e4,
        threshold_inc: float = 1.05,
        threshold_dec: float = 0.95,
        target_add_high: int = 4,
        adjust_gens: int = 5,
        local_radius: float = 0.0,
        local_radius_ratio: float = 0.5,
        max_archive_size: int = 2048,
        max_add_per_gen: int = 8,
        seed: int = 0,
    ) -> None:
        cfg = _core.NslcConfig()
        cfg.num_dims = int(num_dims)
        cfg.descriptor_dim = int(descriptor_dim)
        cfg.popsize = int(popsize)
        cfg.k = int(k)
        cfg.init_mean = float(init_mean)
        cfg.init_sigma = float(init_sigma)
        cfg.iso_sigma = float(iso_sigma)
        cfg.line_sigma = float(line_sigma)
        cfg.archive_sample_rate = float(archive_sample_rate)
        cfg.min_bound = float(min_bound)
        cfg.max_bound = float(max_bound)
        cfg.threshold_init = float(threshold_init)
        cfg.threshold_min = float(threshold_min)
        cfg.threshold_max = float(threshold_max)
        cfg.threshold_inc = float(threshold_inc)
        cfg.threshold_dec = float(threshold_dec)
        cfg.target_add_high = int(target_add_high)
        cfg.adjust_gens = int(adjust_gens)
        cfg.local_radius = float(local_radius)
        cfg.local_radius_ratio = float(local_radius_ratio)
        cfg.max_archive_size = int(max_archive_size)
        cfg.max_add_per_gen = int(max_add_per_gen)

        self.config = cfg
        self._state = _core.nslc_init(cfg, seed=seed)

    def ask(self) -> mx.array:
        """Sample next offspring batch ``(popsize, num_dims)``."""
        sols, self._state = _core.nslc_ask(self._state, self.config)
        return sols

    def tell(
        self,
        solutions: mx.array,
        descriptors: mx.array,
        fitness: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run Metal k-NN NSLC scoring, (mu+lambda) NSGA-II survival, and QD archive update.

        Returns ``(pop_novelty, pop_local_comp, pop_pareto_rank)`` of surviving parents.
        """
        return _core.nslc_tell_inplace(self._state, solutions, descriptors, fitness, self.config)

    @property
    def state(self) -> _core.NslcState:
        return self._state

    @property
    def archive_params(self) -> mx.array:
        return self._state.archive_params

    @property
    def archive_descriptors(self) -> mx.array:
        return self._state.archive_descriptors

    @property
    def archive_fitness(self) -> mx.array:
        return self._state.archive_fitness

    @property
    def archive_size(self) -> int:
        return int(self._state.archive_size)

    @property
    def best_params(self) -> mx.array:
        return self._state.best_params

    @property
    def best_descriptor(self) -> mx.array:
        return self._state.best_descriptor

    @property
    def best_fitness(self) -> float:
        return float(self._state.best_fitness)

    @property
    def threshold(self) -> float:
        return float(self._state.threshold)

    @property
    def pareto_front_size(self) -> int:
        return int(self._state.pareto_front_size)

    @property
    def total_added(self) -> int:
        return int(self._state.total_added)

    @property
    def total_replaced(self) -> int:
        return int(self._state.total_replaced)

    @property
    def generation(self) -> int:
        return int(self._state.generation)


__all__ = ["NSLC", "NoveltyArchive", "NoveltySearch"]
