"""HyperNetworks, Dynamic HyperRNNs, and DCT Compressed Network Search for MANE.

Implements three classic indirect encodings backed by C++20/MLX tensor kernels:
  1. ``HyperNetwork`` (Ha, Dai & Le, 2016): static chunked weight generation & dynamic
     context-conditioned weight generation ``W(c) = H(z_k, c)``.
  2. ``HyperRNN`` (Ha, Dai & Le, 2016): dynamic fast-weight recurrent hypernetwork where
     a small hyper-cell modulates a larger main RNN's weights at every timestep.
  3. ``DCTEncoder`` (Koutnik et al., 2010): Compressed Network Search encoding full 2D
     weight matrices as compact low-frequency 2D Discrete Cosine Transform blocks.

Every encoder outputs flat parameter tensors ``(popsize, target_num_params)`` compatible
with ``CMAES``, ``OpenAIES``, ``SNES``, ``SimpleGA``, ``CartPole``, and ``mx.grad``.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core


class HyperNetwork:
    """Chunked & context-conditioned HyperNetwork (Ha, Dai & Le, 2016).

    Compresses a target MLP of ``target_layer_sizes`` into a compact genome consisting of
    ``num_chunks`` latent embeddings ``z_k`` plus a shared weight-generating MLP.
    When ``context_dim > 0``, generated weights adapt dynamically to runtime context ``c``.
    """

    def __init__(
        self,
        target_layer_sizes: Sequence[int],
        *,
        embed_dim: int = 8,
        chunk_size: int = 64,
        hidden_dim: int = 32,
        context_dim: int = 0,
        output_scale: float = 1.0,
    ) -> None:
        cfg = _core.HyperNetConfig()
        cfg.target_layer_sizes = [int(n) for n in target_layer_sizes]
        cfg.embed_dim = int(embed_dim)
        cfg.chunk_size = int(chunk_size)
        cfg.hidden_dim = int(hidden_dim)
        cfg.context_dim = int(context_dim)
        cfg.output_scale = float(output_scale)

        self.config = cfg
        self.target_layer_sizes = list(cfg.target_layer_sizes)
        self.num_chunks = int(_core.hypernet_num_chunks(cfg))
        self.num_params = int(_core.hypernet_num_params(cfg))
        self.target_num_params = int(_core.mlp_num_params(cfg.target_layer_sizes))

    @property
    def compression_ratio(self) -> float:
        """Ratio of generated target parameters to evolved HyperNetwork parameters."""
        return float(self.target_num_params) / float(self.num_params)

    def generate(
        self,
        hyper_params: mx.array,
        *,
        context: mx.array | None = None,
    ) -> mx.array:
        """Generate target MLP weights ``(popsize, target_num_params)`` from HyperNetwork genomes."""
        return _core.hypernet_generate_weights(hyper_params, self.config, context=context)

    def forward(
        self,
        hyper_params: mx.array,
        x: mx.array,
        *,
        context: mx.array | None = None,
    ) -> mx.array:
        """Generate target weights and run batched target MLP forward pass on ``x``."""
        target_w = self.generate(hyper_params, context=context)
        return _core.batched_mlp_forward(target_w, x, self.target_layer_sizes)


class HyperRNN:
    """Dynamic HyperNetwork RNN (Ha, Dai & Le, 2016 — Section 3.2).

    A small recurrent hyper-cell dynamically generates per-timestep weight scaling vectors
    ``(d_h, d_x, d_b)`` that modulate the larger main RNN at every step of an episode.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        hyper_hidden_dim: int = 6,
        z_dim: int = 4,
    ) -> None:
        cfg = _core.HyperRNNConfig()
        cfg.input_dim = int(input_dim)
        cfg.hidden_dim = int(hidden_dim)
        cfg.output_dim = int(output_dim)
        cfg.hyper_hidden_dim = int(hyper_hidden_dim)
        cfg.z_dim = int(z_dim)

        self.config = cfg
        self.num_params = int(_core.hyper_rnn_num_params(cfg))

    def init_state(self, popsize: int, batch_size: int) -> tuple[mx.array, mx.array]:
        """Initialize zero ``(h_main, h_hyper)`` recurrent states."""
        return (
            mx.zeros((popsize, batch_size, self.config.hidden_dim), dtype=mx.float32),
            mx.zeros((popsize, batch_size, self.config.hyper_hidden_dim), dtype=mx.float32),
        )

    def step(
        self,
        params: mx.array,
        x: mx.array,
        h_main: mx.array,
        h_hyper: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run one dynamic-weight timestep: returns ``(y_t, next_h_main, next_h_hyper)``."""
        return _core.hyper_rnn_step(params, x, h_main, h_hyper, self.config)

    def forward(self, params: mx.array, x_seq: mx.array) -> mx.array:
        """Unroll across a full sequence ``(T, B, in)`` or ``(P, T, B, in)`` -> ``(P, T, B, out)``."""
        return _core.hyper_rnn_forward(params, x_seq, self.config)


class DCTEncoder:
    """Compressed Network Search via 2D/1D Inverse Discrete Cosine Transform (Koutnik et al., 2010).

    Represents each target weight matrix ``W_l`` by a tiny ``(k_m, k_n)`` block of low-frequency
    DCT coefficients and reconstructs full target MLP parameters via cached orthonormal IDCT bases.
    """

    def __init__(
        self,
        target_layer_sizes: Sequence[int],
        *,
        num_freqs: int = 4,
        compress_bias: bool = True,
        weight_scale: float = 1.0,
    ) -> None:
        cfg = _core.DCTConfig()
        cfg.target_layer_sizes = [int(n) for n in target_layer_sizes]
        cfg.num_freqs = int(num_freqs)
        cfg.compress_bias = bool(compress_bias)
        cfg.weight_scale = float(weight_scale)

        self.config = cfg
        self.target_layer_sizes = list(cfg.target_layer_sizes)
        self.num_params = int(_core.dct_num_params(cfg))
        self.target_num_params = int(_core.mlp_num_params(cfg.target_layer_sizes))

    @property
    def compression_ratio(self) -> float:
        """Ratio of reconstructed target weights to evolved DCT frequency coefficients."""
        return float(self.target_num_params) / float(self.num_params)

    def decode(self, coeffs: mx.array) -> mx.array:
        """Reconstruct ``(popsize, target_num_params)`` from compressed DCT genomes."""
        return _core.dct_decode_weights(coeffs, self.config)

    def forward(self, coeffs: mx.array, x: mx.array) -> mx.array:
        """Reconstruct weights via 2D IDCT and evaluate batched target MLP forward pass."""
        target_w = self.decode(coeffs)
        return _core.batched_mlp_forward(target_w, x, self.target_layer_sizes)


__all__ = ["DCTEncoder", "HyperNetwork", "HyperRNN"]
