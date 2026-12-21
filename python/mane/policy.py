"""Adapter bridging arbitrary ``mlx.nn.Module`` networks to flat genome vectors and ``mx.vmap``."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten


class Policy:
    """Flattens/unflattens an ``mlx.nn.Module`` and provides ``mx.vmap`` batched forward passes.

    Example:
        >>> model = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
        >>> policy = mane.Policy(model)
        >>> params = es.ask()                         # (popsize, policy.num_params)
        >>> logits = policy.batched_forward(params, obs)  # (popsize, ..., 2)
    """

    def __init__(self, module: nn.Module) -> None:
        self.module = module
        flat = tree_flatten(module.trainable_parameters())
        if not flat:
            raise ValueError("Policy module has no trainable parameters")

        self._keys: list[str] = []
        self._shapes: list[tuple[int, ...]] = []
        self._sizes: list[int] = []
        self._offsets: list[tuple[int, int]] = []

        offset = 0
        for key, arr in flat:
            size = int(arr.size)
            self._keys.append(key)
            self._shapes.append(tuple(arr.shape))
            self._sizes.append(size)
            self._offsets.append((offset, offset + size))
            offset += size

        self.num_params: int = offset

        def _single_forward(flat_params: mx.array, x: mx.array) -> mx.array:
            param_tree = self.unflatten(flat_params)
            self.module.update(param_tree)
            return self.module(x)

        self._vmap_forward = mx.vmap(_single_forward, in_axes=(0, 0))

    def flatten(self) -> mx.array:
        """Pack the module's current trainable parameters into a 1D float32 genome."""
        flat = dict(tree_flatten(self.module.trainable_parameters()))
        parts = [mx.reshape(flat[k].astype(mx.float32), (-1,)) for k in self._keys]
        return mx.concatenate(parts, axis=0)

    def unflatten(self, flat_params: mx.array) -> Any:
        """Unpack a 1D genome of shape ``(num_params,)`` into the module's parameter pytree."""
        if flat_params.ndim != 1 or flat_params.shape[0] != self.num_params:
            raise ValueError(
                f"Expected flat_params shape ({self.num_params},), got {tuple(flat_params.shape)}"
            )
        items = [
            (key, mx.reshape(flat_params[start:end], shape))
            for key, shape, (start, end) in zip(self._keys, self._shapes, self._offsets)
        ]
        return tree_unflatten(items)

    def load_params(self, flat_params: mx.array) -> nn.Module:
        """Load a 1D genome vector back into the underlying ``mlx.nn.Module`` in-place."""
        self.module.update(self.unflatten(flat_params))
        return self.module

    def batched_forward(self, params_batch: mx.array, obs_batch: mx.array) -> mx.array:
        """Run ``mx.vmap`` forward pass across a population of parameter vectors.

        Args:
            params_batch: Shape ``(popsize, num_params)``.
            obs_batch: Shape ``(popsize, obs_dim)`` or ``(popsize, num_episodes, obs_dim)``.
        """
        if params_batch.ndim != 2 or int(params_batch.shape[1]) != self.num_params:
            raise ValueError(
                f"Expected params_batch shape (popsize, {self.num_params}), got {tuple(params_batch.shape)}"
            )
        if obs_batch.ndim < 2 or int(obs_batch.shape[0]) != int(params_batch.shape[0]):
            raise ValueError(
                f"obs_batch leading dimension ({obs_batch.shape[0] if obs_batch.ndim >= 1 else None}) "
                f"must match params_batch popsize ({params_batch.shape[0]})"
            )
        saved_tree = self.module.trainable_parameters()
        try:
            return self._vmap_forward(params_batch, obs_batch)
        finally:
            # Restore original module parameter references after tracing/vmap
            self.module.update(saved_tree)
