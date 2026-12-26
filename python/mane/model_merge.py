"""Evolutionary Model Merging (Akiba et al., 2024 Nature Machine Intelligence / Sakana AI).

Combines multiple specialist MLX ``nn.Module`` models with **zero gradient fine-tuning**
via MANE's C++20/MLX merging primitives and evolutionary optimization:

- **Parameter-Space (PS) Merging** (`EvolutionaryModelMerge`, `merge_mlx_models`):
  Uses MANE's `CMAES` to optimize per-layer / per-block recipes for:
  - ``"task_arithmetic"`` (Ilharco et al., 2023)
  - ``"slerp"`` (per-layer Spherical Linear Interpolation)
  - ``"ties"`` (Yadav et al., 2023 — Trim, Elect Sign, Disjoint Merge)
  - ``"dare_ties"`` (Yu et al., 2024 — Drop-And-Rescale + TIES)
- **Data-Flow Space (DFS) Merging** (`DataFlowModelMerge`, `DataFlowMergedModel`):
  Evolves the **layer execution order & residual routing** across $K$ specialist models
  so complementary blocks interleave without destructive weight averaging!
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from mane import _core
from mane.strategies import CMAES


def _group_param_keys(model: nn.Module) -> list[list[str]]:
    """Group parameter keys by top-level layer/block prefix (e.g. ``blocks.0``, ``stem``, ``head``)."""
    flat = tree_flatten(model.parameters())
    groups: dict[str, list[str]] = {}
    order: list[str] = []
    for k, _ in flat:
        parts = k.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            prefix = f"{parts[0]}.{parts[1]}"
        else:
            prefix = parts[0]
        if prefix not in groups:
            groups[prefix] = []
            order.append(prefix)
        groups[prefix].append(k)
    return [groups[p] for p in order]


def merge_mlx_models(
    base_model: nn.Module,
    specialists: Sequence[nn.Module],
    recipe_vec: mx.array | Sequence[float],
    target_model: nn.Module,
    *,
    method: str = "ties",
    layer_groups: Sequence[Sequence[str]] | None = None,
    rng_key: mx.array | None = None,
) -> nn.Module:
    """Apply a Parameter-Space merge recipe vector to ``specialists`` into ``target_model``.

    Recipe layout across ``G = len(layer_groups)`` layer groups and ``K = len(specialists)``:
      - ``"task_arithmetic"``: ``G * K`` weights ``lambda_{g,k}`` (clipped to ``[-0.5, 2.0]``).
      - ``"slerp"`` (K=2): ``G`` interpolation factors ``t_g = sigmoid(raw_g)`` in ``[0, 1]``.
      - ``"ties"``: ``G * (2*K + 1)`` params: per-group ``weights (K)``, ``densities (K)``, ``scale (1)``.
      - ``"dare_ties"``: ``G * (2*K + 1)`` params: per-group ``weights (K)``, ``drop_rates (K)``, ``scale (1)``.
    """
    K = len(specialists)
    groups = list(layer_groups) if layer_groups is not None else _group_param_keys(base_model)
    G = len(groups)
    vec = np.asarray(recipe_vec, dtype=np.float32).reshape(-1)

    base_flat = dict(tree_flatten(base_model.parameters()))
    spec_flats = [dict(tree_flatten(m.parameters())) for m in specialists]
    merged_flat: dict[str, mx.array] = {}
    rk = rng_key if rng_key is not None else mx.random.key(0)

    for gi, keys in enumerate(groups):
        if method == "slerp":
            if K != 2:
                raise ValueError("SLERP requires exactly 2 specialist models")
            t = float(1.0 / (1.0 + math.exp(-float(np.clip(vec[gi], -6.0, 6.0)))))
            for k in keys:
                merged_flat[k] = _core.merge_slerp(spec_flats[0][k], spec_flats[1][k], t)
        elif method == "task_arithmetic":
            w_raw = np.clip(vec[gi * K : (gi + 1) * K], -0.5, 2.0)
            w_arr = mx.array(w_raw, dtype=mx.float32)
            for k in keys:
                stk = mx.stack([sf[k] for sf in spec_flats], axis=0)
                merged_flat[k] = _core.merge_task_arithmetic(base_flat[k], stk, w_arr)
        elif method == "ties":
            stride = 2 * K + 1
            seg = vec[gi * stride : (gi + 1) * stride]
            w_arr = mx.array(np.clip(seg[:K], 0.0, 2.0), dtype=mx.float32)
            d_arr = mx.array(1.0 / (1.0 + np.exp(-np.clip(seg[K : 2 * K], -4.0, 4.0))), dtype=mx.float32)
            scale = float(np.clip(seg[2 * K], 0.2, 2.5))
            for k in keys:
                stk = mx.stack([sf[k] for sf in spec_flats], axis=0)
                merged_flat[k] = _core.merge_ties(base_flat[k], stk, w_arr, d_arr, global_scale=scale)
        elif method == "dare_ties":
            stride = 2 * K + 1
            seg = vec[gi * stride : (gi + 1) * stride]
            w_arr = mx.array(np.clip(seg[:K], 0.0, 2.0), dtype=mx.float32)
            # Drop rate in [0.05, 0.85]
            drop_arr = mx.array(0.05 + 0.80 / (1.0 + np.exp(-np.clip(seg[K : 2 * K], -4.0, 4.0))), dtype=mx.float32)
            scale = float(np.clip(seg[2 * K], 0.2, 2.5))
            for k in keys:
                rk, sub_k = mx.random.split(rk)
                stk = mx.stack([sf[k] for sf in spec_flats], axis=0)
                merged_flat[k] = _core.merge_dare_ties(base_flat[k], stk, w_arr, drop_arr, sub_k, global_scale=scale)
        else:
            raise ValueError(f"Unknown merge method: {method!r}")

    ordered = [(k, merged_flat[k]) for k, _ in tree_flatten(base_model.parameters())]
    target_model.update(tree_unflatten(ordered))
    return target_model


def recipe_num_dims(num_groups: int, num_models: int, method: str) -> int:
    if method == "slerp":
        return int(num_groups)
    if method == "task_arithmetic":
        return int(num_groups * num_models)
    if method in ("ties", "dare_ties"):
        return int(num_groups * (2 * num_models + 1))
    raise ValueError(f"Unknown merge method: {method!r}")


class EvolutionaryModelMerge:
    """CMA-ES Parameter-Space Evolutionary Model Merging (Akiba et al., 2024)."""

    def __init__(
        self,
        base_model: nn.Module,
        specialists: Sequence[nn.Module],
        model_factory: Callable[[], nn.Module],
        *,
        method: str = "ties",
        popsize: int = 16,
        sigma: float = 0.35,
        seed: int = 0,
    ) -> None:
        self.base_model = base_model
        self.specialists = list(specialists)
        self.model_factory = model_factory
        self.method = method
        self.layer_groups = _group_param_keys(base_model)
        self.num_groups = len(self.layer_groups)
        self.num_models = len(self.specialists)
        self.num_dims = recipe_num_dims(self.num_groups, self.num_models, method)

        # Smart neutral initialization for each merge method
        if method == "slerp":
            init_m = np.zeros(self.num_dims, dtype=np.float32)  # sigmoid(0) = 0.5
        elif method == "task_arithmetic":
            init_m = np.full(self.num_dims, 1.0 / max(1, self.num_models), dtype=np.float32)
        else:
            stride = 2 * self.num_models + 1
            init_m = np.zeros(self.num_dims, dtype=np.float32)
            for g in range(self.num_groups):
                init_m[g * stride : g * stride + self.num_models] = 0.8
                init_m[g * stride + self.num_models : g * stride + 2 * self.num_models] = 0.2
                init_m[g * stride + 2 * self.num_models] = 1.0

        self.cma = CMAES(
            num_dims=self.num_dims,
            popsize=int(popsize),
            sigma=float(sigma),
            seed=int(seed),
            init_mean=mx.array(init_m),
        )
        self._scratch_model = model_factory()
        self._rng = mx.random.key(int(seed) + 1234)
        self.best_recipe: mx.array = mx.array(init_m)
        self.best_rng_key: mx.array = self._rng
        self.best_fitness: float = -float("inf")
        self.history: list[dict[str, float]] = []

    def build_model(self, recipe: mx.array | None = None, *, seed: int | None = None) -> nn.Module:
        m = self.model_factory()
        rec = self.best_recipe if recipe is None else recipe
        rk = self.best_rng_key if seed is None else mx.random.key(int(seed))
        return merge_mlx_models(
            self.base_model,
            self.specialists,
            rec,
            m,
            method=self.method,
            layer_groups=self.layer_groups,
            rng_key=rk,
        )

    def step(self, eval_fn: Callable[[nn.Module], float]) -> dict[str, float]:
        pop = self.cma.ask()
        mx.eval(pop)
        fits: list[float] = []
        for i in range(int(pop.shape[0])):
            self._rng, k = mx.random.split(self._rng)
            merged = merge_mlx_models(
                self.base_model,
                self.specialists,
                pop[i],
                self._scratch_model,
                method=self.method,
                layer_groups=self.layer_groups,
                rng_key=k,
            )
            f = float(eval_fn(merged))
            if not math.isfinite(f):
                f = -1e6
            fits.append(f)
            if f > self.best_fitness:
                self.best_fitness = f
                self.best_recipe = mx.array(pop[i])
                self.best_rng_key = k

        self.cma.tell(pop, mx.array(fits, dtype=mx.float32))
        mx.eval(self.cma.state, self.best_recipe)
        rec = {
            "generation": float(self.cma.generation),
            "best_fitness": float(self.best_fitness),
            "gen_best_fitness": float(max(fits)),
            "mean_fitness": float(np.mean(fits)),
        }
        self.history.append(rec)
        return rec


class DataFlowMergedModel(nn.Module):
    """Executes an evolved Data-Flow Space (DFS) layer-stacking recipe across ``K`` specialist models.

    Each specialist must expose ``.stem(x)``, ``.blocks`` (sequence of residual/feature layers of
    equal width), and ``.head(h)``. When ``base_model`` is provided, input ``stem`` and output
    ``head`` use base-anchored task-vector blending with evolved per-specialist scales while all
    intermediate blocks run strictly through the evolved DFS layer-stacking graph (zero weight
    averaging across hidden blocks).
    """

    def __init__(
        self,
        specialists: Sequence[nn.Module],
        genome: _core.DfsMergeGenome,
        *,
        base_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.specialists = list(specialists)
        self.genome = genome
        self.base_model = base_model
        hl = np.asarray(genome.head_logits, dtype=np.float32)
        if base_model is not None:
            self.head_weights = [float(np.exp(0.5 * np.clip(v, -4.0, 4.0))) for v in hl]
        else:
            hl = hl - np.max(hl)
            probs = np.exp(hl) / np.sum(np.exp(hl))
            self.head_weights = [float(p) for p in probs]

    def __call__(self, x: mx.array) -> mx.array:
        # Blended input stem across specialists
        if self.base_model is not None:
            s0 = self.base_model.stem(x)
            s_out = s0
            for k, sp in enumerate(self.specialists):
                s_out = s_out + self.head_weights[k] * (sp.stem(x) - s0)
            h = nn.gelu(s_out)
        else:
            h = self.head_weights[0] * nn.gelu(self.specialists[0].stem(x))
            for k in range(1, len(self.specialists)):
                h = h + self.head_weights[k] * nn.gelu(self.specialists[k].stem(x))

        # Execute evolved Data-Flow Space layer-stacking graph (zero block weight averaging)!
        for st in self.genome.steps:
            if not st.active:
                continue
            m = self.specialists[int(st.model_idx)]
            blk = m.blocks[int(st.layer_idx)]
            h = h + float(st.scale) * (blk(h) - h)

        if self.base_model is not None:
            h0 = self.base_model.head(h)
            out = h0
            for k, sp in enumerate(self.specialists):
                out = out + self.head_weights[k] * (sp.head(h) - h0)
            return out

        out = self.head_weights[0] * self.specialists[0].head(h)
        for k in range(1, len(self.specialists)):
            out = out + self.head_weights[k] * self.specialists[k].head(h)
        return out


class DataFlowModelMerge:
    """Evolutionary Data-Flow Space (DFS) Layer-Stacking Model Merger (Akiba et al., 2024)."""

    def __init__(
        self,
        specialists: Sequence[nn.Module],
        *,
        base_model: nn.Module | None = None,
        max_steps: int = 6,
        popsize: int = 20,
        seed: int = 0,
    ) -> None:
        self.specialists = list(specialists)
        self.base_model = base_model
        cfg = _core.DfsMergeConfig()
        cfg.popsize = int(popsize)
        cfg.num_models = len(self.specialists)
        cfg.num_layers_per_model = len(self.specialists[0].blocks)
        cfg.max_steps = int(max_steps)
        self.config = cfg
        self._state = _core.dfs_merge_init(cfg, seed=int(seed))
        self.history: list[dict[str, float]] = []

    @property
    def state(self) -> _core.DfsMergeState:
        return self._state

    @property
    def best_genome(self) -> _core.DfsMergeGenome:
        return self._state.best_genome

    def build_model(self, genome: _core.DfsMergeGenome | None = None) -> DataFlowMergedModel:
        g = self.best_genome if genome is None else genome
        return DataFlowMergedModel(self.specialists, g, base_model=self.base_model)

    def step(self, eval_fn: Callable[[DataFlowMergedModel], float]) -> dict[str, float]:
        genomes = list(_core.dfs_merge_ask(self._state))
        fits: list[float] = []
        for g in genomes:
            mod = DataFlowMergedModel(self.specialists, g, base_model=self.base_model)
            f = float(eval_fn(mod))
            fits.append(f if math.isfinite(f) else -1e6)
        self._state = _core.dfs_merge_tell(self._state, fits, self.config)
        rec = {
            "generation": float(self._state.generation),
            "best_fitness": float(self._state.best_fitness),
            "gen_best_fitness": float(max(fits)),
            "mean_fitness": float(np.mean(fits)),
        }
        self.history.append(rec)
        return rec
