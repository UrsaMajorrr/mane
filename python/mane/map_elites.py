"""MAP-Elites Quality-Diversity Suite on Metal GPU:
  - ``MAPElites``: Grid MAP-Elites (Mouret & Clune, 2015) & CVT-MAP-Elites (Vassiliades et al., 2018)
  - ``MEES``:      MAP-Elites with Evolution Strategies (Colas et al., 2020)
  - ``CMAME``:     Covariance Matrix Adaptation MAP-Elites (Fontaine et al., 2020)
  - ``CMAMAE``:    Covariance Matrix Adaptation MAP-Annealing (Fontaine & Nikolaidis, 2023)
  - ``CMAMEGA``:   Differentiable Quality Diversity via Gradient Arborescence
                   (Fontaine & Nikolaidis, 2021 NeurIPS; + CMA-MAEGA when ``archive_lr < 1.0``)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import mlx.core as mx
import numpy as np

from mane import _core


def _build_archive_config(
    num_dims: int,
    descriptor_dim: int,
    *,
    batch_size: int = 64,
    mode: str = "grid",
    grid_shape: Sequence[int] | None = None,
    num_centroids: int = 512,
    cvt_samples: int = 16384,
    cvt_iters: int = 25,
    bd_min: Sequence[float] | None = None,
    bd_max: Sequence[float] | None = None,
    init_batches: int = 2,
    init_mean: float = 0.0,
    init_sigma: float = 0.5,
    iso_sigma: float = 0.08,
    line_sigma: float = 0.20,
    min_bound: float = -math.inf,
    max_bound: float = math.inf,
    use_curiosity: bool = False,
    qd_score_offset: float = 0.0,
    archive_lr: float = 1.0,
    threshold_min: float = -math.inf,
) -> tuple[_core.MapElitesConfig, str]:
    mode_l = mode.strip().lower()
    if mode_l not in ("grid", "cvt"):
        raise ValueError(f"mode must be 'grid' or 'cvt', got {mode!r}")

    cfg = _core.MapElitesConfig()
    cfg.num_dims = int(num_dims)
    cfg.descriptor_dim = int(descriptor_dim)
    cfg.batch_size = int(batch_size)
    cfg.mode = _core.MapElitesMode.Grid if mode_l == "grid" else _core.MapElitesMode.CVT
    cfg.grid_shape = [int(x) for x in grid_shape] if grid_shape is not None else [25] * int(descriptor_dim)
    cfg.num_centroids = int(num_centroids)
    cfg.cvt_samples = int(cvt_samples)
    cfg.cvt_iters = int(cvt_iters)
    cfg.bd_min = [float(x) for x in bd_min] if bd_min is not None else [0.0] * int(descriptor_dim)
    cfg.bd_max = [float(x) for x in bd_max] if bd_max is not None else [1.0] * int(descriptor_dim)
    cfg.init_batches = int(init_batches)
    cfg.init_mean = float(init_mean)
    cfg.init_sigma = float(init_sigma)
    cfg.iso_sigma = float(iso_sigma)
    cfg.line_sigma = float(line_sigma)
    cfg.min_bound = float(min_bound)
    cfg.max_bound = float(max_bound)
    cfg.use_curiosity = bool(use_curiosity)
    cfg.qd_score_offset = float(qd_score_offset)
    cfg.archive_lr = float(archive_lr)
    cfg.threshold_min = float(threshold_min)
    return cfg, mode_l


class _ArchivePropertiesMixin:
    """Shared read-only archive accessors across MAPElites, MEES, CMAME, CMAMAE, CMAMEGA."""

    _archive_cfg: _core.MapElitesConfig
    mode: str

    @property
    def _archive_state(self) -> _core.MapElitesState:
        raise NotImplementedError

    @property
    def archive_params(self) -> mx.array:
        return self._archive_state.elite_params

    @property
    def archive_descriptors(self) -> mx.array:
        return self._archive_state.elite_descriptors

    @property
    def archive_fitness(self) -> mx.array:
        return self._archive_state.elite_fitness

    @property
    def occupied(self) -> mx.array:
        return self._archive_state.occupied

    @property
    def thresholds(self) -> mx.array:
        return self._archive_state.thresholds

    @property
    def centroids(self) -> mx.array:
        return self._archive_state.centroids

    @property
    def fitness_grid(self) -> np.ndarray:
        if self.mode != "grid":
            raise ValueError("fitness_grid is only available in mode='grid'")
        fit = np.asarray(self._archive_state.elite_fitness, dtype=np.float32)
        occ = np.asarray(self._archive_state.occupied, dtype=bool)
        grid = np.where(occ, fit, np.nan)
        return grid.reshape(tuple(self._archive_cfg.grid_shape))

    @property
    def filled_elites(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        occ = np.asarray(self._archive_state.occupied, dtype=bool)
        p = np.asarray(self._archive_state.elite_params, dtype=np.float32)[occ]
        d = np.asarray(self._archive_state.elite_descriptors, dtype=np.float32)[occ]
        f = np.asarray(self._archive_state.elite_fitness, dtype=np.float32)[occ]
        return p, d, f

    @property
    def num_cells(self) -> int:
        return int(self._archive_state.num_cells)

    @property
    def num_filled(self) -> int:
        return int(self._archive_state.num_filled)

    @property
    def coverage(self) -> float:
        return float(self._archive_state.coverage)

    @property
    def qd_score(self) -> float:
        return float(self._archive_state.qd_score)

    @property
    def best_fitness(self) -> float:
        return float(self._archive_state.best_fitness)

    @property
    def best_params(self) -> mx.array:
        return self._archive_state.best_params

    @property
    def best_descriptor(self) -> mx.array:
        return self._archive_state.best_descriptor

    @property
    def total_added(self) -> int:
        return int(self._archive_state.total_added)

    @property
    def total_improved(self) -> int:
        return int(self._archive_state.total_improved)


class MAPElites(_ArchivePropertiesMixin):
    """Grid & CVT MAP-Elites Quality-Diversity optimizer backed by MANE's C++20/Metal core."""

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        batch_size: int = 64,
        mode: str = "grid",
        grid_shape: Sequence[int] | None = None,
        num_centroids: int = 512,
        cvt_samples: int = 16384,
        cvt_iters: int = 25,
        bd_min: Sequence[float] | None = None,
        bd_max: Sequence[float] | None = None,
        init_batches: int = 2,
        init_mean: float = 0.0,
        init_sigma: float = 0.5,
        iso_sigma: float = 0.08,
        line_sigma: float = 0.20,
        min_bound: float = -math.inf,
        max_bound: float = math.inf,
        use_curiosity: bool = False,
        qd_score_offset: float = 0.0,
        archive_lr: float = 1.0,
        threshold_min: float = -math.inf,
        seed: int = 0,
    ) -> None:
        cfg, mode_l = _build_archive_config(
            num_dims,
            descriptor_dim,
            batch_size=batch_size,
            mode=mode,
            grid_shape=grid_shape,
            num_centroids=num_centroids,
            cvt_samples=cvt_samples,
            cvt_iters=cvt_iters,
            bd_min=bd_min,
            bd_max=bd_max,
            init_batches=init_batches,
            init_mean=init_mean,
            init_sigma=init_sigma,
            iso_sigma=iso_sigma,
            line_sigma=line_sigma,
            min_bound=min_bound,
            max_bound=max_bound,
            use_curiosity=use_curiosity,
            qd_score_offset=qd_score_offset,
            archive_lr=archive_lr,
            threshold_min=threshold_min,
        )
        self.config = cfg
        self._archive_cfg = cfg
        self.mode = mode_l
        self._state = _core.map_elites_init(cfg, seed=seed)

    @property
    def _archive_state(self) -> _core.MapElitesState:
        return self._state

    @property
    def state(self) -> _core.MapElitesState:
        return self._state

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> mx.array:
        sols, self._state = _core.map_elites_ask(self._state, self.config)
        return sols

    def tell(self, solutions: mx.array, descriptors: mx.array, fitness: mx.array) -> tuple[mx.array, mx.array]:
        return _core.map_elites_tell_inplace(self._state, solutions, descriptors, fitness, self.config)

    def assign_cells(self, descriptors: mx.array) -> mx.array:
        return _core.map_elites_assign_cells(descriptors, self._state, self.config)


class MEES(_ArchivePropertiesMixin):
    """ME-ES: MAP-Elites with Evolution Strategies (Colas, Madhavan, Huizinga & Clune, 2020).

    Pairs Fitness OpenAI-ES emitters and Explore (Metal k-NN Novelty) OpenAI-ES emitters
    with antithetic rank-shaped Adam updates and periodic restarts from archive elites.
    """

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        emitter_types: Sequence[str] = ("fitness", "explore"),
        batch_size: int = 32,
        sigma: float = 0.08,
        lr: float = 0.05,
        steps_per_restart: int = 20,
        antithetic: bool = True,
        novelty_k: int = 15,
        novelty_threshold: float = 0.05,
        seed: int = 0,
        **archive_kwargs,
    ) -> None:
        arch_cfg, mode_l = _build_archive_config(num_dims, descriptor_dim, batch_size=batch_size, **archive_kwargs)
        et_map = {"fitness": _core.MeesEmitterType.Fitness, "explore": _core.MeesEmitterType.Explore}
        parsed = []
        for t in emitter_types:
            tl = t.strip().lower()
            if tl not in et_map:
                raise ValueError(f"MEES emitter_type must be 'fitness' or 'explore', got {t!r}")
            parsed.append(et_map[tl])

        cfg = _core.MeesConfig()
        cfg.archive = arch_cfg
        ncfg = _core.NoveltyConfig()
        ncfg.descriptor_dim = int(descriptor_dim)
        ncfg.k = int(novelty_k)
        ncfg.threshold_init = float(novelty_threshold)
        cfg.novelty = ncfg
        cfg.emitter_types = parsed
        cfg.batch_size = int(batch_size)
        cfg.sigma = float(sigma)
        cfg.lr = float(lr)
        cfg.steps_per_restart = int(steps_per_restart)
        cfg.antithetic = bool(antithetic)

        self.config = cfg
        self._archive_cfg = arch_cfg
        self.mode = mode_l
        self._state = _core.mees_init(cfg, seed=seed)

    @property
    def _archive_state(self) -> _core.MapElitesState:
        return self._state.archive

    @property
    def state(self) -> _core.MeesState:
        return self._state

    @property
    def total_restarts(self) -> int:
        return int(self._state.total_restarts)

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> mx.array:
        sols, self._state = _core.mees_ask(self._state, self.config)
        return sols

    def tell(self, solutions: mx.array, descriptors: mx.array, fitness: mx.array) -> tuple[mx.array, mx.array]:
        return _core.mees_tell_inplace(self._state, solutions, descriptors, fitness, self.config)


class CMAME(_ArchivePropertiesMixin):
    """CMA-ME: Covariance Matrix Adaptation MAP-Elites (Fontaine et al., 2020 GECCO).

    Supports all 3 canonical emitter types: ``"improvement"``, ``"optimizing"``, and
    ``"random_direction"`` with full Hansen (2016) CMA-ES adaptation and automatic elite restarts.
    """

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        emitter_types: Sequence[str] = ("improvement", "improvement", "improvement"),
        batch_size: int = 32,
        sigma0: float = 0.25,
        sigma_min: float = 1e-6,
        sigma_max: float = 10.0,
        eig_interval: int = 1,
        restart_on_empty: bool = True,
        seed: int = 0,
        **archive_kwargs,
    ) -> None:
        archive_kwargs.setdefault("archive_lr", 1.0)
        arch_cfg, mode_l = _build_archive_config(num_dims, descriptor_dim, batch_size=batch_size, **archive_kwargs)
        et_map = {
            "improvement": _core.CmaEmitterType.Improvement,
            "optimizing": _core.CmaEmitterType.Optimizing,
            "random_direction": _core.CmaEmitterType.RandomDirection,
        }
        parsed = []
        for t in emitter_types:
            tl = t.strip().lower()
            if tl not in et_map:
                raise ValueError(
                    f"CMA emitter_type must be 'improvement', 'optimizing', or 'random_direction', got {t!r}"
                )
            parsed.append(et_map[tl])

        cfg = _core.CmaQdConfig()
        cfg.archive = arch_cfg
        cfg.emitter_types = parsed
        cfg.batch_size = int(batch_size)
        cfg.sigma0 = float(sigma0)
        cfg.sigma_min = float(sigma_min)
        cfg.sigma_max = float(sigma_max)
        cfg.eig_interval = int(eig_interval)
        cfg.restart_on_empty = bool(restart_on_empty)

        self.config = cfg
        self._archive_cfg = arch_cfg
        self.mode = mode_l
        self._state = _core.cma_qd_init(cfg, seed=seed)

    @property
    def _archive_state(self) -> _core.MapElitesState:
        return self._state.archive

    @property
    def state(self) -> _core.CmaQdState:
        return self._state

    @property
    def total_restarts(self) -> int:
        return int(self._state.total_restarts)

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> mx.array:
        sols, self._state = _core.cma_qd_ask(self._state, self.config)
        return sols

    def tell(self, solutions: mx.array, descriptors: mx.array, fitness: mx.array) -> tuple[mx.array, mx.array]:
        return _core.cma_qd_tell_inplace(self._state, solutions, descriptors, fitness, self.config)


class CMAMAE(CMAME):
    """CMA-MAE: Covariance Matrix Adaptation MAP-Annealing (Fontaine & Nikolaidis, 2023 GECCO Best Paper).

    Generalizes CMA-ME with soft per-cell acceptance thresholds ``t_c`` initialized at
    ``threshold_min`` and annealed via ``t_c <- (1 - archive_lr)^v * t_c + (1 - (1 - archive_lr)^v) * mean(f)``,
    eliminating flat-objective stalling while strictly preserving archive elitism.
    """

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        archive_lr: float = 0.02,
        threshold_min: float = 0.0,
        emitter_types: Sequence[str] = ("improvement", "improvement", "improvement"),
        batch_size: int = 32,
        sigma0: float = 0.25,
        seed: int = 0,
        **archive_kwargs,
    ) -> None:
        if not (0.0 < archive_lr < 1.0):
            raise ValueError("CMAMAE requires archive_lr in (0, 1); use CMAME for archive_lr == 1.0")
        super().__init__(
            num_dims,
            descriptor_dim,
            emitter_types=emitter_types,
            batch_size=batch_size,
            sigma0=sigma0,
            archive_lr=archive_lr,
            threshold_min=threshold_min,
            seed=seed,
            **archive_kwargs,
        )


class CMAMEGA(_ArchivePropertiesMixin):
    """CMA-MEGA / CMA-MAEGA: Differentiable Quality Diversity via Gradient Arborescence
    (Fontaine & Nikolaidis, 2021 NeurIPS; 2023 GECCO).

    Operates CMA-ES in the tiny ``(1 + descriptor_dim)``-D space of normalized gradient
    coefficients ``(c_0, c_1, ..., c_D)`` and steps each emitter solution point with Adam.
    Set ``archive_lr < 1.0`` (with ``threshold_min``) to run **CMA-MAEGA**!

    Provides both:
      - Manual loop: ``pts = dqd.solution_points()``, ``branches = dqd.ask(grad_f, jac_bd)``,
        ``dqd.tell(branches, bd, fit)``
      - Autograd helper: ``dqd.step(single_eval_fn, batch_eval_fn=...)`` using MLX
        ``mx.value_and_grad`` + ``mx.vmap`` on Metal GPU!
    """

    def __init__(
        self,
        num_dims: int,
        descriptor_dim: int,
        *,
        num_emitters: int = 3,
        batch_size: int = 32,
        sigma_g: float = 0.5,
        lr: float = 0.1,
        normalize_grads: bool = True,
        archive_lr: float = 1.0,
        threshold_min: float = -math.inf,
        seed: int = 0,
        **archive_kwargs,
    ) -> None:
        arch_cfg, mode_l = _build_archive_config(
            num_dims,
            descriptor_dim,
            batch_size=batch_size,
            archive_lr=archive_lr,
            threshold_min=threshold_min,
            **archive_kwargs,
        )
        cfg = _core.CmaMegaConfig()
        cfg.archive = arch_cfg
        cfg.num_emitters = int(num_emitters)
        cfg.batch_size = int(batch_size)
        cfg.sigma_g = float(sigma_g)
        cfg.lr = float(lr)
        cfg.normalize_grads = bool(normalize_grads)

        self.config = cfg
        self._archive_cfg = arch_cfg
        self.mode = mode_l
        self._state = _core.cma_mega_init(cfg, seed=seed)

    @property
    def _archive_state(self) -> _core.MapElitesState:
        return self._state.archive

    @property
    def state(self) -> _core.CmaMegaState:
        return self._state

    @property
    def total_restarts(self) -> int:
        return int(self._state.total_restarts)

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def solution_points(self) -> mx.array:
        """Return current emitter solution points ``(num_emitters, num_dims)``."""
        return _core.cma_mega_solution_points(self._state)

    def ask(self, grad_f: mx.array, jac_bd: mx.array) -> mx.array:
        """Sample Gradient Arborescence branches ``(num_emitters * batch_size, num_dims)``."""
        branches, self._state = _core.cma_mega_ask(self._state, grad_f, jac_bd, self.config)
        return branches

    def tell(self, branches: mx.array, descriptors: mx.array, fitness: mx.array) -> tuple[mx.array, mx.array]:
        """Insert branches into archive, step emitter points with Adam, and adapt (D+1)-D CMA-ES."""
        return _core.cma_mega_tell_inplace(self._state, branches, descriptors, fitness, self.config)

    def step(
        self,
        single_eval_fn: Callable[[mx.array], tuple[mx.array, mx.array]],
        *,
        batch_eval_fn: Callable[[mx.array], tuple[mx.array, mx.array]] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """One complete Differentiable QD iteration using MLX autograd on Metal GPU.

        Args:
            single_eval_fn: Differentiable MLX function mapping a single solution ``theta (N,)``
                to ``(fitness scalar, descriptor (D,))``.
            batch_eval_fn: Optional vectorized batch evaluator mapping ``(B, N) -> (fit (B,), bd (B, D))``;
                defaults to ``mx.vmap(single_eval_fn)``.
        """
        D = self._archive_cfg.descriptor_dim
        pts = self.solution_points()  # (E, N)
        E = pts.shape[0]

        def _f_only(x: mx.array) -> mx.array:
            return single_eval_fn(x)[0]

        grad_f_fn = mx.vmap(mx.grad(_f_only))
        grad_f = grad_f_fn(pts)  # (E, N)

        jac_rows = []
        for d in range(D):
            def _bd_d(x: mx.array, dim_idx: int = d) -> mx.array:
                return single_eval_fn(x)[1][dim_idx]

            jac_rows.append(mx.vmap(mx.grad(_bd_d))(pts))  # (E, N)
        jac_bd = mx.stack(jac_rows, axis=1)  # (E, D, N)

        # Also evaluate & insert the emitter solution points themselves (per Alg. 1)
        eval_b = batch_eval_fn if batch_eval_fn is not None else mx.vmap(single_eval_fn)
        branches = self.ask(grad_f, jac_bd)
        b_fit, b_bd = eval_b(branches)
        return self.tell(branches, b_bd, b_fit)


__all__ = ["CMAMAE", "CMAME", "CMAMEGA", "MAPElites", "MEES"]
