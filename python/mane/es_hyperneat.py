"""Evolvable Substrate HyperNEAT (Risi & Stanley, 2010 / 2012) on Apple Silicon Metal GPU.

Unlike standard HyperNEAT, the user supplies ONLY 2D input and output neuron coordinates.
Each CPPN automatically discovers hidden neuron placement, density, and sparse connectivity
via adaptive quadtree subdivision + variance & band pruning in C++20, then compiles all
variable-topology substrates into a ``NeatBatch`` for single-dispatch Metal GPU evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core
from mane.hyperneat import DEFAULT_CPPN_ACTIVATIONS, _linspace_1d
from mane.neat import NEAT, _parse_activation


class ESHyperNEAT:
    """Evolvable Substrate HyperNEAT (Risi & Stanley, 2010 / 2012).

    Example:
        >>> es_hn = mane.ESHyperNEAT.from_1d(num_inputs=4, num_outputs=2, popsize=128, seed=42)
        >>> batch = es_hn.ask()  # C++20 adaptive quadtree -> GPU-ready variable-topology NeatBatch
        >>> returns = es_hn.cartpole_rollout(batch, rng_key, num_episodes=4)
        >>> es_hn.tell(returns)
        >>> pheno = es_hn.develop_genome(es_hn.best_genome, record_quadtree=True)
    """

    def __init__(
        self,
        input_coords: mx.array,
        output_coords: mx.array,
        popsize: int = 128,
        *,
        initial_depth: int = 2,
        max_depth: int = 4,
        division_threshold: float = 0.03,
        variance_threshold: float = 0.03,
        band_threshold: float = 0.20,
        iteration_level: int = 1,
        max_hidden_nodes: int = 48,
        max_conns: int = 256,
        include_distance: bool = True,
        query_bias: bool = True,
        allow_direct_connections: bool = False,
        weight_threshold: float = 0.10,
        weight_scale: float = 3.0,
        bias_scale: float = 1.0,
        substrate_hidden_activation: str | _core.NeatActivation = "tanh",
        substrate_output_activation: str | _core.NeatActivation = "identity",
        allowed_activations: Sequence[str | _core.NeatActivation] = DEFAULT_CPPN_ACTIVATIONS,
        cppn_output_activation: str | _core.NeatActivation = "tanh",
        activation_mutate_rate: float = 0.15,
        add_node_rate: float = 0.05,
        add_conn_rate: float = 0.08,
        target_species: int = 8,
        seed: int = 0,
        **neat_kwargs,
    ) -> None:
        if not allowed_activations:
            raise ValueError("allowed_activations must not be empty")

        self.input_coords = mx.array(input_coords, dtype=mx.float32)
        self.output_coords = mx.array(output_coords, dtype=mx.float32)
        if self.input_coords.ndim != 2 or int(self.input_coords.shape[1]) != 2:
            raise ValueError(f"input_coords must have shape (N_in, 2), got {tuple(self.input_coords.shape)}")
        if self.output_coords.ndim != 2 or int(self.output_coords.shape[1]) != 2:
            raise ValueError(f"output_coords must have shape (N_out, 2), got {tuple(self.output_coords.shape)}")
        if initial_depth < 1 or max_depth < initial_depth or max_depth > 6:
            raise ValueError("Require 1 <= initial_depth <= max_depth <= 6")
        if iteration_level < 1 or iteration_level > 4:
            raise ValueError("iteration_level must be in [1, 4]")
        if max_hidden_nodes < 0 or max_conns <= 0:
            raise ValueError("Require max_hidden_nodes >= 0 and max_conns > 0")
        n_io = int(self.input_coords.shape[0]) + int(self.output_coords.shape[0])
        if n_io + max_hidden_nodes > 128:
            raise ValueError(
                f"num_inputs + num_outputs + max_hidden_nodes ({n_io + max_hidden_nodes}) exceeds Metal limit (128)"
            )
        if weight_threshold < 0.0 or weight_threshold >= 1.0:
            raise ValueError("weight_threshold must be in [0, 1)")

        cfg = _core.ESHyperNeatConfig()
        cfg.initial_depth = initial_depth
        cfg.max_depth = max_depth
        cfg.division_threshold = division_threshold
        cfg.variance_threshold = variance_threshold
        cfg.band_threshold = band_threshold
        cfg.iteration_level = iteration_level
        cfg.max_hidden_nodes = max_hidden_nodes
        cfg.max_conns = max_conns
        cfg.include_distance = include_distance
        cfg.query_bias = query_bias
        cfg.allow_direct_connections = allow_direct_connections
        cfg.weight_threshold = weight_threshold
        cfg.weight_scale = weight_scale
        cfg.bias_scale = bias_scale
        cfg.hidden_activation = _parse_activation(substrate_hidden_activation)
        cfg.output_activation = _parse_activation(substrate_output_activation)
        self.es_config = cfg

        cppn_inputs = 5 if include_distance else 4
        self.cppn = NEAT(
            num_inputs=cppn_inputs,
            num_outputs=1,
            popsize=popsize,
            hidden_activation=allowed_activations[0],
            output_activation=cppn_output_activation,
            allowed_hidden_activations=allowed_activations,
            activation_mutate_rate=activation_mutate_rate,
            add_node_rate=add_node_rate,
            add_conn_rate=add_conn_rate,
            target_species=target_species,
            seed=seed,
            **neat_kwargs,
        )

    @classmethod
    def from_1d(
        cls,
        num_inputs: int,
        num_outputs: int,
        popsize: int = 128,
        **kwargs,
    ) -> ESHyperNEAT:
        """Place inputs evenly along ``y = -1`` and outputs along ``y = +1`` in ``[-1, 1]^2``."""
        in_xs = _linspace_1d(num_inputs)
        out_xs = _linspace_1d(num_outputs)
        in_coords = mx.array([[x, -1.0] for x in in_xs], dtype=mx.float32)
        out_coords = mx.array([[x, 1.0] for x in out_xs], dtype=mx.float32)
        return cls(in_coords, out_coords, popsize=popsize, **kwargs)

    def ask(self) -> _core.NeatBatch:
        """Develop all CPPNs via adaptive quadtrees into a GPU-ready CSR ``NeatBatch``."""
        return _core.es_hyperneat_develop_state(
            self.cppn._state, self.input_coords, self.output_coords, self.es_config
        )

    def tell(self, fitness: mx.array) -> None:
        """Evolve the CPPN population from scalar phenotype fitnesses (higher is better)."""
        self.cppn.tell(fitness)

    def develop_genome(
        self,
        genome: _core.NeatGenome,
        *,
        record_quadtree: bool = False,
    ) -> _core.ESSubstratePhenotype:
        """Develop a single CPPN genome and inspect its discovered hidden nodes & quadtree."""
        return _core.es_hyperneat_develop_genome(
            genome,
            self.input_coords,
            self.output_coords,
            self.es_config,
            record_quadtree=record_quadtree,
        )

    def compile_genome(self, genome: _core.NeatGenome) -> _core.NeatBatch:
        """Develop and compile a single CPPN genome into a size-1 GPU-ready ``NeatBatch``."""
        return _core.es_hyperneat_develop_batch(
            [genome], self.input_coords, self.output_coords, self.es_config
        )

    @staticmethod
    def forward(batch: _core.NeatBatch, x: mx.array) -> mx.array:
        """Evaluate all developed variable-topology substrates on Metal GPU in one dispatch."""
        return _core.neat_forward(batch, x)

    @staticmethod
    def cartpole_rollout(
        batch: _core.NeatBatch,
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
        max_steps: int = 500,
    ) -> mx.array:
        """Evaluate all developed ES-HyperNEAT substrates on CartPole-v1 in one Metal dispatch."""
        return _core.neat_cartpole_rollout(
            batch, rng_key, num_episodes=num_episodes, max_steps=max_steps
        )

    @property
    def num_inputs(self) -> int:
        return int(self.input_coords.shape[0])

    @property
    def num_outputs(self) -> int:
        return int(self.output_coords.shape[0])

    @property
    def config(self) -> _core.NeatConfig:
        return self.cppn.config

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


__all__ = ["ESHyperNEAT"]
