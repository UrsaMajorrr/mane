"""HyperNEAT (Stanley, D'Ambrosio & Gauci, 2009) accelerated by MANE's Metal CPPN decoder."""

from __future__ import annotations

import math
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

    @classmethod
    def coupled_multiagent_3d(
        cls,
        layer_sizes: Sequence[int],
        num_agents: int,
        **kwargs,
    ) -> Substrate:
        """Create a coupled 3D ``(x, y, z)`` multi-agent substrate with inter-agent connections.

        Stacks ``num_agents`` 2D ``(x, y)`` agent sheets along the team axis ``z in [-1, 1]``
        into a single joint substrate of layer sizes ``[num_agents * n for n in layer_sizes]``.
        The CPPN receives full 3D queries ``(x1, y1, z1, x2, y2, z2, [d])``, allowing both
        intra-agent (``z1 == z2``) and cross-agent inter-communication (``z1 != z2``) weights.
        """
        if len(layer_sizes) < 2:
            raise ValueError("coupled_multiagent_3d requires at least 2 layers")
        zs = _linspace_1d(num_agents)
        ys = _linspace_1d(len(layer_sizes))
        coords = []
        for n, y in zip(layer_sizes, ys):
            xs = _linspace_1d(n)
            pts = [[x, y, z] for z in zs for x in xs]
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


def _resolve_layer_coords(
    layer_spec: Sequence[int] | Sequence[mx.array],
) -> list[mx.array]:
    """Accept either integer layer sizes (auto-building 1D layered coords) or explicit coord arrays."""
    if len(layer_spec) < 2:
        raise ValueError("MultiAgentSubstrate requires at least 2 layers")
    if isinstance(layer_spec[0], int):
        sizes = [int(n) for n in layer_spec]
        ys = _linspace_1d(len(sizes))
        return [mx.array([[x, y] for x in _linspace_1d(n)], dtype=mx.float32) for n, y in zip(sizes, ys)]
    return [mx.array(c, dtype=mx.float32) for c in layer_spec]


class MultiAgentSubstrate:
    """Geometric multi-agent team substrate for Multiagent HyperNEAT (D'Ambrosio & Stanley, 2008/2013).

    Combines an individual agent's layered neural substrate with a team geometry
    ``agent_coords`` of shape ``(num_agents, agent_coord_dim)``. Querying a single CPPN
    with ``(src_coord, dst_coord, [distance], agent_coord_k)`` encodes an entire team of
    heterogeneous yet coordinated policies and supports zero-shot team-size scaling.
    """

    def __init__(
        self,
        layer_coords: Sequence[mx.array],
        agent_coords: mx.array,
        *,
        include_distance: bool = True,
        query_bias: bool = True,
        use_leo: bool = False,
        weight_threshold: float = 0.2,
        weight_scale: float = 3.0,
        bias_scale: float = 1.0,
    ) -> None:
        self._raw = _core.hyperneat_make_multiagent_substrate(
            [mx.array(c, dtype=mx.float32) for c in layer_coords],
            mx.array(agent_coords, dtype=mx.float32),
            include_distance=include_distance,
            query_bias=query_bias,
            use_leo=use_leo,
            weight_threshold=weight_threshold,
            weight_scale=weight_scale,
            bias_scale=bias_scale,
        )

    @classmethod
    def from_coords(
        cls,
        layer_coords: Sequence[mx.array],
        agent_coords: mx.array,
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Create a multi-agent substrate from arbitrary neuron and team coordinates."""
        return cls(layer_coords, agent_coords, **kwargs)

    @classmethod
    def line(
        cls,
        layer_spec: Sequence[int] | Sequence[mx.array],
        num_agents: int,
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Place ``num_agents`` evenly along the canonical 1D team ``z`` axis in ``[-1, 1]``."""
        coords = _resolve_layer_coords(layer_spec)
        agent_coords = mx.array([[z] for z in _linspace_1d(num_agents)], dtype=mx.float32)
        return cls(coords, agent_coords, **kwargs)

    @classmethod
    def z_stack(
        cls,
        layer_spec: Sequence[int] | Sequence[mx.array],
        num_agents: int,
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Canonical D'Ambrosio & Stanley (2008/2013) ``(x, y, z)`` stacked-agent substrate.

        Stacks ``num_agents`` 2D ``(x, y)`` agent sheets along ``z in [-1, 1]`` so the CPPN
        queries ``(x1, y1, x2, y2, [d], z)`` for each agent slice.
        """
        return cls.line(layer_spec, num_agents, **kwargs)

    @classmethod
    def ring(
        cls,
        layer_spec: Sequence[int] | Sequence[mx.array],
        num_agents: int,
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Place ``num_agents`` symmetrically on the 2D unit circle ``(cos θ_k, sin θ_k)``."""
        if num_agents <= 0:
            raise ValueError(f"num_agents must be > 0, got {num_agents}")
        coords = _resolve_layer_coords(layer_spec)
        pts = [
            [math.cos(2.0 * math.pi * k / num_agents), math.sin(2.0 * math.pi * k / num_agents)]
            for k in range(num_agents)
        ]
        return cls(coords, mx.array(pts, dtype=mx.float32), **kwargs)

    @classmethod
    def grid(
        cls,
        layer_spec: Sequence[int] | Sequence[mx.array],
        team_shape: tuple[int, int],
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Place ``rows * cols`` agents on a 2D spatial formation grid in ``[-1, 1]^2``."""
        rows, cols = team_shape
        coords = _resolve_layer_coords(layer_spec)
        ys = _linspace_1d(rows)
        xs = _linspace_1d(cols)
        pts = [[x, y] for y in ys for x in xs]
        return cls(coords, mx.array(pts, dtype=mx.float32), **kwargs)

    @classmethod
    def homogeneous(
        cls,
        layer_spec: Sequence[int] | Sequence[mx.array],
        num_agents: int,
        **kwargs,
    ) -> MultiAgentSubstrate:
        """Create a homogeneous baseline substrate (``agent_coord_dim=0``, shared weights)."""
        if num_agents <= 0:
            raise ValueError(f"num_agents must be > 0, got {num_agents}")
        coords = _resolve_layer_coords(layer_spec)
        return cls(coords, mx.zeros((num_agents, 0), dtype=mx.float32), **kwargs)

    @property
    def layer_sizes(self) -> list[int]:
        return list(self._raw.layer_sizes)

    @property
    def num_agents(self) -> int:
        return int(self._raw.num_agents)

    @property
    def coord_dim(self) -> int:
        return int(self._raw.coord_dim)

    @property
    def agent_coord_dim(self) -> int:
        return int(self._raw.agent_coord_dim)

    @property
    def cppn_input_dim(self) -> int:
        return int(self._raw.cppn_input_dim)

    @property
    def params_per_agent(self) -> int:
        return int(self._raw.params_per_agent)

    @property
    def total_params(self) -> int:
        return int(self._raw.total_params)

    @property
    def use_leo(self) -> bool:
        return bool(self._raw.use_leo)

    @property
    def agent_coords(self) -> mx.array:
        return self._raw.agent_coords

    @property
    def queries(self) -> mx.array:
        return self._raw.queries


class MultiAgentHyperNEAT:
    """Multiagent HyperNEAT (D'Ambrosio & Stanley, 2008/2013) on Metal GPU.

    Evolves a population of compact CPPN team genomes and decodes each CPPN into a full
    team of ``K`` heterogeneous agent neural networks ``(popsize, K, params_per_agent)``
    in a single fused Metal GPU dispatch. Supports zero-shot team-size scaling by decoding
    an evolved CPPN over a larger ``MultiAgentSubstrate`` with the same ``agent_coord_dim``.
    """

    def __init__(
        self,
        substrate: MultiAgentSubstrate,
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
        """Decode all team CPPNs into ``(popsize, num_agents, params_per_agent)`` on Metal GPU."""
        cppn_batch = self.cppn.ask()
        return _core.hyperneat_decode_multiagent(cppn_batch, self.substrate._raw)

    def tell(self, fitness: mx.array) -> None:
        """Evolve the team CPPN population from scalar team fitnesses (higher is better)."""
        self.cppn.tell(fitness)

    def decode_genome(
        self,
        genome: _core.NeatGenome,
        *,
        substrate: MultiAgentSubstrate | None = None,
    ) -> mx.array:
        """Decode a single CPPN over the default or a NEW (e.g., larger-team) substrate!

        Returns shape ``(1, target_substrate.num_agents, target_substrate.params_per_agent)``.
        """
        target = substrate if substrate is not None else self.substrate
        batch = self.cppn.compile_genome(genome)
        return _core.hyperneat_decode_multiagent(batch, target._raw)

    def forward(
        self,
        team_params: mx.array,
        x: mx.array,
        *,
        substrate: MultiAgentSubstrate | None = None,
        output_activation: str | _core.NeatActivation = "identity",
    ) -> mx.array:
        """Run batched multi-agent forward pass across all teams and agents."""
        target = substrate if substrate is not None else self.substrate
        return _core.hyperneat_multiagent_forward(
            team_params, x, target.layer_sizes, _parse_activation(output_activation)
        )

    def pursuit_rollout(
        self,
        team_params: mx.array,
        rng_key: mx.array,
        *,
        substrate: MultiAgentSubstrate | None = None,
        num_episodes: int = 4,
        max_steps: int = 160,
    ) -> mx.array:
        """Evaluate decoded teams on Cooperative Pursuit in one fused Metal dispatch."""
        target = substrate if substrate is not None else self.substrate
        return _core.multiagent_pursuit_rollout(
            team_params,
            target.layer_sizes,
            rng_key,
            num_episodes=num_episodes,
            max_steps=max_steps,
        )

    def record_pursuit(
        self,
        team_params: mx.array,
        rng_key: mx.array,
        *,
        substrate: MultiAgentSubstrate | None = None,
        max_steps: int = 160,
    ) -> _core.MultiAgentPursuitTrajectory:
        """Record a full single-episode Cooperative Pursuit trajectory for one team."""
        target = substrate if substrate is not None else self.substrate
        return _core.multiagent_pursuit_record(
            team_params, target.layer_sizes, rng_key, max_steps=max_steps
        )

    @property
    def config(self) -> _core.NeatConfig:
        return self.cppn.config

    @property
    def num_agents(self) -> int:
        return self.substrate.num_agents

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


__all__ = [
    "DEFAULT_CPPN_ACTIVATIONS",
    "HyperNEAT",
    "MultiAgentHyperNEAT",
    "MultiAgentSubstrate",
    "Substrate",
]
