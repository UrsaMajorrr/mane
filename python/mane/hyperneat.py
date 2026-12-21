"""HyperNEAT (Stanley, D'Ambrosio & Gauci, 2009) accelerated by MANE's Metal CPPN decoder."""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core
from mane.neat import NEAT, _parse_activation

DEFAULT_CPPN_ACTIVATIONS: tuple[str, ...] = ("tanh", "sin", "gaussian", "abs", "cos", "identity")


def _linspace_1d(n: int) -> list[float]:
    if n <= 0:
        raise ValueError(f"Substrate layer dimension must be > 0, got {n}")
    if n == 1:
        return [0.0]
    return [-1.0 + 2.0 * i / float(n - 1) for i in range(n)]


class Substrate:
    """Geometric neural substrate defining spatial coordinates for every phenotype neuron.

    Precomputes CPPN query coordinates aligned with MANE's flat MLP layout so
    ``HyperNEAT.ask()`` decodes an entire population of CPPNs into large substrate
    weight tensors in a single Metal GPU dispatch.
    """

    def __init__(
        self,
        layer_coords: Sequence[mx.array],
        *,
        include_distance: bool = True,
        query_bias: bool = True,
        use_leo: bool = False,
        weight_threshold: float = 0.2,
        weight_scale: float = 3.0,
        bias_scale: float = 1.0,
    ) -> None:
        self._raw = _core.hyperneat_make_substrate(
            [mx.array(c, dtype=mx.float32) for c in layer_coords],
            include_distance=include_distance,
            query_bias=query_bias,
            use_leo=use_leo,
            weight_threshold=weight_threshold,
            weight_scale=weight_scale,
            bias_scale=bias_scale,
        )

    @classmethod
    def from_coords(cls, layer_coords: Sequence[mx.array], **kwargs) -> Substrate:
        """Create a substrate from arbitrary custom per-layer coordinate tensors."""
        return cls(layer_coords, **kwargs)

    @classmethod
    def layered_1d(cls, layer_sizes: Sequence[int], **kwargs) -> Substrate:
        """Place neurons evenly in ``[-1, 1]`` along x, with layer depth y in ``[-1, 1]``."""
        if len(layer_sizes) < 2:
            raise ValueError("layered_1d requires at least 2 layers")
        ys = _linspace_1d(len(layer_sizes))
        coords = []
        for n, y in zip(layer_sizes, ys):
            xs = _linspace_1d(n)
            coords.append(mx.array([[x, y] for x in xs], dtype=mx.float32))
        return cls(coords, **kwargs)

    @classmethod
    def grid_2d(
        cls,
        layer_shapes: Sequence[tuple[int, int]],
        *,
        use_3d_depth: bool = False,
        **kwargs,
    ) -> Substrate:
        """Create a 2D-sheet substrate (e.g., ``[(8, 8), (8, 8)]`` for an 8x8 visual grid).

        When ``use_3d_depth=False`` (default for 2-layer retina->output or shared-plane
        substrates), coordinates are 2D ``(x, y) in [-1, 1]^2``. Set ``use_3d_depth=True``
        for multi-sheet 3D ``(x, y, z)`` substrates so each hidden sheet gets a distinct z.
        """
        if len(layer_shapes) < 2:
            raise ValueError("grid_2d requires at least 2 layer shapes")
        zs = _linspace_1d(len(layer_shapes))
        coords = []
        for (h, w), z in zip(layer_shapes, zs):
            ys = _linspace_1d(h)
            xs = _linspace_1d(w)
            if use_3d_depth:
                pts = [[x, y, z] for y in ys for x in xs]
            else:
                pts = [[x, y] for y in ys for x in xs]
            coords.append(mx.array(pts, dtype=mx.float32))
        return cls(coords, **kwargs)

    @property
    def layer_sizes(self) -> list[int]:
        return list(self._raw.layer_sizes)

    @property
    def coord_dim(self) -> int:
        return int(self._raw.coord_dim)

    @property
    def cppn_input_dim(self) -> int:
        return int(self._raw.cppn_input_dim)

    @property
    def num_params(self) -> int:
        return int(self._raw.num_params)

    @property
    def use_leo(self) -> bool:
        return bool(self._raw.use_leo)

    @property
    def queries(self) -> mx.array:
        return self._raw.queries


class HyperNEAT:
    """HyperNEAT indirect-encoding neuroevolution backed by MANE's C++/Metal CPPN core.

    Evolves compact CPPN genomes with geometric activation functions (``tanh``, ``sin``,
    ``gaussian``, ``abs``, ``cos``, ``identity``) and decodes the entire population over
    a ``Substrate`` into flat MLP weight matrices ``(popsize, substrate.num_params)`` in
    a single fused Metal GPU dispatch.
    """

    def __init__(
        self,
        substrate: Substrate,
        popsize: int = 128,
        *,
        allowed_activations: Sequence[str | _core.NeatActivation] = DEFAULT_CPPN_ACTIVATIONS,
        output_activation: str | _core.NeatActivation = "tanh",
        activation_mutate_rate: float = 0.15,
        add_node_rate: float = 0.05,
        add_conn_rate: float = 0.08,
        target_species: int = 8,
        seed: int = 0,
        **neat_kwargs,
    ) -> None:
        if not allowed_activations:
            raise ValueError("allowed_activations must not be empty")
        self.substrate = substrate
        cppn_outputs = 2 if substrate.use_leo else 1
        self.cppn = NEAT(
            num_inputs=substrate.cppn_input_dim,
            num_outputs=cppn_outputs,
            popsize=popsize,
            hidden_activation=allowed_activations[0],
            output_activation=output_activation,
            allowed_hidden_activations=allowed_activations,
            activation_mutate_rate=activation_mutate_rate,
            add_node_rate=add_node_rate,
            add_conn_rate=add_conn_rate,
            target_species=target_species,
            seed=seed,
            **neat_kwargs,
        )

    def ask(self) -> mx.array:
        """Compile all CPPNs and decode them over the substrate into ``(popsize, num_params)``."""
        cppn_batch = self.cppn.ask()
        return _core.hyperneat_decode(cppn_batch, self.substrate._raw)

    def tell(self, fitness: mx.array) -> None:
        """Evolve the underlying CPPN population from substrate fitness scores."""
        self.cppn.tell(fitness)

    def decode_genome(
        self,
        genome: _core.NeatGenome,
        *,
        substrate: Substrate | None = None,
    ) -> mx.array:
        """Decode a single CPPN genome over the default or a NEW (e.g. higher-res) substrate!

        Returns a flat parameter vector of shape ``(1, target_substrate.num_params)``.
        """
        target = substrate if substrate is not None else self.substrate
        batch = self.cppn.compile_genome(genome)
        return _core.hyperneat_decode(batch, target._raw)

    def forward(
        self,
        params: mx.array,
        x: mx.array,
        *,
        substrate: Substrate | None = None,
        output_activation: str | _core.NeatActivation = "identity",
    ) -> mx.array:
        """Run batched forward pass of decoded substrate networks on inputs ``x``."""
        target = substrate if substrate is not None else self.substrate
        return _core.hyperneat_substrate_forward(
            params, x, target.layer_sizes, _parse_activation(output_activation)
        )

    def cartpole_rollout(
        self,
        params: mx.array,
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
        max_steps: int = 500,
    ) -> mx.array:
        """Evaluate decoded HyperNEAT substrate policies on CartPole-v1 via single-dispatch Metal."""
        return _core.cartpole_rollout_mlp(
            params,
            self.substrate.layer_sizes,
            rng_key,
            num_episodes=num_episodes,
            max_steps=max_steps,
        )

    @property
    def best_genome(self) -> _core.NeatGenome:
        return self.cppn.best_genome

    @property
    def best_fitness(self) -> float:
        return self.cppn.best_fitness

    @property
    def generation(self) -> int:
        return self.cppn.generation

    @property
    def num_species(self) -> int:
        return self.cppn.num_species


__all__ = ["DEFAULT_CPPN_ACTIVATIONS", "HyperNEAT", "Substrate"]
