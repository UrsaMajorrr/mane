"""Differentiable Pattern Producing Networks (DPPN — Fernando et al., 2016) for MLX.

A DPPN is a smooth, fully differentiable CPPN whose hidden layers combine geometric basis
functions (``sin``, ``cos``, ``gaussian``, ``tanh``, ``smooth_abs``, ``identity``) so it can
be trained end-to-end with MLX autodiff (``mx.value_and_grad``), evolved with MANE strategies
(via ``mane.Policy`` + ``CMAES``/``OpenAIES``/``SNES``), or refined in hybrid Lamarckian loops!

Supports both:
  1. Infinite-resolution 2D spatial pattern synthesis (``render_2d``).
  2. Differentiable HyperNetwork / HyperNEAT substrate weight generation (``generate_weights``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn

from mane import _core

DEFAULT_DPPN_BASIS: tuple[str, ...] = ("sin", "cos", "gaussian", "tanh", "smooth_abs", "identity")


def _apply_basis_group(x: mx.array, name: str) -> mx.array:
    key = name.strip().lower()
    if key == "sin":
        return mx.sin(math.pi * x)
    if key == "cos":
        return mx.cos(math.pi * x)
    if key in ("gaussian", "gauss"):
        return mx.exp(-mx.square(x))
    if key == "tanh":
        return mx.tanh(x)
    if key in ("smooth_abs", "abs"):
        # Smooth C^inf approximation to |x| with non-zero gradient everywhere
        return mx.sqrt(mx.square(x) + 1e-4)
    if key == "sigmoid":
        return mx.sigmoid(x)
    if key == "relu":
        return mx.maximum(x, 0.0)
    if key == "square":
        return mx.minimum(mx.square(x), 16.0)
    if key in ("identity", "linear"):
        return x
    raise ValueError(f"Unknown DPPN basis function {name!r}")


class DPPN(nn.Module):
    """Differentiable Pattern Producing Network (``mlx.nn.Module``).

    Each hidden layer splits its channels evenly across ``basis_functions`` so every hidden
    layer mixes periodic, radial, symmetric, and monotonic nonlinearities while remaining
    100% smooth and differentiable under ``mx.value_and_grad``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int] = (24, 24),
        *,
        basis_functions: Sequence[str] = DEFAULT_DPPN_BASIS,
        output_activation: str = "tanh",
        weight_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("DPPN in_dim and out_dim must be > 0")
        if not basis_functions:
            raise ValueError("DPPN basis_functions must not be empty")

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.basis_functions = tuple(basis_functions)
        self.output_activation = output_activation
        self.weight_scale = float(weight_scale)

        dims = [self.in_dim] + self.hidden_dims + [self.out_dim]
        self.layers = [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]

    def _apply_mixed_basis(self, h: mx.array) -> mx.array:
        k = len(self.basis_functions)
        width = int(h.shape[-1])
        if k == 1 or width < k:
            return _apply_basis_group(h, self.basis_functions[0])
        base = width // k
        rem = width % k
        parts = []
        start = 0
        for idx, bname in enumerate(self.basis_functions):
            sz = base + (1 if idx < rem else 0)
            parts.append(_apply_basis_group(h[..., start : start + sz], bname))
            start += sz
        return mx.concatenate(parts, axis=-1)

    def __call__(self, coords: mx.array) -> mx.array:
        h = coords.astype(mx.float32)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i + 1 < len(self.layers):
                h = self._apply_mixed_basis(h)
        if self.output_activation != "identity":
            h = _apply_basis_group(h, self.output_activation)
        if self.weight_scale != 1.0:
            h = h * self.weight_scale
        return h

    def render_2d(
        self,
        height: int,
        width: int,
        *,
        include_radius: bool = True,
        include_time: bool = False,
        scale: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
        time: float = 0.0,
    ) -> mx.array:
        """Render a differentiable ``(height, width, out_dim)`` 2D pattern."""
        grid = _core.cppn_make_grid_2d(
            height,
            width,
            include_radius=include_radius,
            include_time=include_time,
            scale=scale,
            center_x=center[0],
            center_y=center[1],
            time_val=time,
        )
        out = self(grid)
        return mx.reshape(out, (height, width, self.out_dim))

    def generate_weights(self, substrate) -> mx.array:
        """Generate differentiable target MLP weights ``(1, substrate.num_params)`` over a ``mane.Substrate``.

        Works with both gradient descent (``mx.value_and_grad``) and zero-shot resolution scaling!
        """
        raw_sub = substrate._raw if hasattr(substrate, "_raw") else substrate
        raw = self(raw_sub.queries)  # (num_params, out_dim)
        w = raw[:, 0]
        is_bias = raw_sub.is_bias != 0
        w_scaled = w * float(raw_sub.weight_scale)
        if bool(raw_sub.use_leo):
            if self.out_dim < 2:
                raise ValueError("DPPN.generate_weights requires out_dim >= 2 when substrate.use_leo=True")
            w_scaled = w_scaled * mx.sigmoid(4.9 * raw[:, 1])
        b_scaled = (w * float(raw_sub.bias_scale)) if bool(raw_sub.query_bias) else mx.zeros_like(w)
        params = mx.where(is_bias, b_scaled, w_scaled)
        return mx.expand_dims(params, axis=0)


__all__ = ["DEFAULT_DPPN_BASIS", "DPPN"]
