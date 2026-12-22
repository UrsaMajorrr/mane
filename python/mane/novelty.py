"""Novelty Search & Novelty Search with Local Competition (NSLC) on Metal GPU.

Implements:
  - Lehman & Stanley (2008 / 2011): *Abandoning Objectives: Evolution Through the Search
    for Novelty Alone* (pure k-NN behavioral novelty + dynamic threshold archive).
  - Lehman & Stanley (2011): *Evolving a Diversity of Virtual Creatures through Novelty
    Search and Local Competition* (NSLC).
  - Cuccu & Gomez (2011) / Conti et al. (2018): Hybrid / NS-ES weighted novelty + objective.

Backed by MANE's register-resident single-dispatch Metal k-NN kernel (`mane._core`),
composable with ANY MANE evolver (`NEAT`, `ESHyperNEAT`, `HyperNEAT`, `OpenAIES`,
`CMAES`, `SNES`, `SimpleGA`).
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
        """Archive behavioral descriptors of shape ``(archive_size, descriptor_dim)``."""
        return self._state.archive_descriptors

    @property
    def fitness(self) -> mx.array:
        """Objective fitnesses stored alongside archive descriptors of shape ``(archive_size,)``."""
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
    """Composable Novelty Search / NSLC / Hybrid driver wrapping any MANE evolver.

    Works seamlessly with BOTH:
      - Topology-evolving strategies: ``NEAT``, ``ESHyperNEAT``, ``HyperNEAT``, ``MultiAgentHyperNEAT``
        (calls ``strategy.tell(scores)`` and tracks ``best_genome`` by objective fitness).
      - Vector strategies: ``SimpleGA``, ``OpenAIES``, ``SNES``, ``CMAES``
        (calls ``strategy.tell(solutions, scores)`` and tracks ``best_params`` by objective fitness).

    Modes:
      - ``"novelty"``: Pure Novelty Search (Lehman & Stanley, 2011) — drives evolution by novelty alone.
      - ``"nslc"``:    Novelty Search with Local Competition — blends normalized novelty and local rank.
      - ``"hybrid"``:  Weighted ``alpha * norm(novelty) + (1 - alpha) * norm(objective)`` (NS-ES / Cuccu 2011).
    """

    def __init__(
        self,
        strategy: Any,
        descriptor_dim: int,
        *,
        mode: str = "novelty",
        alpha: float = 0.5,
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
        """Update novelty archive, track best objective solution, and step the wrapped strategy.

        Returns the selection score array passed to ``strategy.tell(...)``.
        """
        nov, lc = self.archive.update(descriptors, fitness=objective, return_local_competition=True)

        # Track best objective solution discovered along the way (critical for pure novelty search!)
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

        # Build selection score according to mode
        if self.mode == "novelty":
            scores = nov
        elif self.mode == "nslc":
            if objective is None:
                raise ValueError("mode='nslc' requires objective fitness array")
            scores = self.alpha * _minmax_norm(nov) + (1.0 - self.alpha) * lc
        else:  # hybrid / NS-ES
            if objective is None:
                raise ValueError("mode='hybrid' requires objective fitness array")
            scores = self.alpha * _minmax_norm(nov) + (1.0 - self.alpha) * _minmax_norm(
                mx.reshape(objective.astype(mx.float32), (-1,))
            )

        # Dispatch to either vector Strategy.tell(solutions, scores) or NEAT-family tell(scores)
        sols = solutions if solutions is not None else self._last_ask
        if hasattr(self.strategy, "population") or hasattr(self.strategy, "cppn"):
            self.strategy.tell(scores)
        else:
            self.strategy.tell(sols, scores)
        return scores


__all__ = ["NoveltyArchive", "NoveltySearch"]
