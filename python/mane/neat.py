"""Object-oriented NEAT frontend wrapping the C++20/Metal topological evolution core."""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core

_ACTIVATION_MAP = {
    "identity": _core.NeatActivation.Identity,
    "linear": _core.NeatActivation.Identity,
    "tanh": _core.NeatActivation.Tanh,
    "sigmoid": _core.NeatActivation.Sigmoid,
    "relu": _core.NeatActivation.ReLU,
    "sin": _core.NeatActivation.Sin,
    "gaussian": _core.NeatActivation.Gaussian,
    "gauss": _core.NeatActivation.Gaussian,
    "abs": _core.NeatActivation.Abs,
    "cos": _core.NeatActivation.Cos,
    "square": _core.NeatActivation.Square,
    "sq": _core.NeatActivation.Square,
    "step": _core.NeatActivation.Step,
    "hat": _core.NeatActivation.Hat,
}


def _parse_activation(act: str | _core.NeatActivation) -> _core.NeatActivation:
    if isinstance(act, _core.NeatActivation):
        return act
    key = act.strip().lower()
    if key not in _ACTIVATION_MAP:
        raise ValueError(f"Unknown activation {act!r}; expected one of {sorted(_ACTIVATION_MAP)}")
    return _ACTIVATION_MAP[key]


class NEAT:
    """NeuroEvolution of Augmenting Topologies with CSR Metal GPU evaluation.

    Evolves both network topology (nodes + connections via global innovation numbers,
    historical-marking crossover, and speciation) and weights in C++20, while evaluating
    variable-topology DAG populations in a single Metal GPU dispatch.
    """

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        popsize: int = 150,
        *,
        max_nodes: int = 64,
        max_conns: int = 256,
        hidden_activation: str | _core.NeatActivation = "tanh",
        output_activation: str | _core.NeatActivation = "identity",
        allowed_hidden_activations: Sequence[str | _core.NeatActivation] | None = None,
        activation_mutate_rate: float = 0.0,
        initial_full_connect: bool = True,
        initial_connect_prob: float = 1.0,
        weight_init_std: float = 1.0,
        weight_mutate_rate: float = 0.8,
        weight_perturb_rate: float = 0.9,
        weight_mutate_power: float = 0.4,
        weight_clamp: float = 8.0,
        bias_mutate_rate: float = 0.7,
        bias_mutate_power: float = 0.4,
        bias_clamp: float = 8.0,
        add_node_rate: float = 0.03,
        add_conn_rate: float = 0.05,
        toggle_conn_rate: float = 0.01,
        crossover_rate: float = 0.75,
        disable_inherited_rate: float = 0.75,
        survival_threshold: float = 0.25,
        species_elitism: int = 2,
        c1_excess: float = 1.0,
        c2_disjoint: float = 1.0,
        c3_weight: float = 0.4,
        compat_threshold: float = 3.0,
        target_species: int = 0,
        compat_step: float = 0.2,
        max_stagnation: int = 20,
        seed: int = 0,
    ) -> None:
        cfg = _core.NeatConfig()
        cfg.num_inputs = num_inputs
        cfg.num_outputs = num_outputs
        cfg.popsize = popsize
        cfg.max_nodes = max_nodes
        cfg.max_conns = max_conns
        cfg.hidden_activation = _parse_activation(hidden_activation)
        cfg.output_activation = _parse_activation(output_activation)
        if allowed_hidden_activations is not None:
            cfg.allowed_hidden_activations = [
                _parse_activation(a) for a in allowed_hidden_activations
            ]
        cfg.activation_mutate_rate = activation_mutate_rate
        cfg.initial_full_connect = initial_full_connect
        cfg.initial_connect_prob = initial_connect_prob
        cfg.weight_init_std = weight_init_std
        cfg.weight_mutate_rate = weight_mutate_rate
        cfg.weight_perturb_rate = weight_perturb_rate
        cfg.weight_mutate_power = weight_mutate_power
        cfg.weight_clamp = weight_clamp
        cfg.bias_mutate_rate = bias_mutate_rate
        cfg.bias_mutate_power = bias_mutate_power
        cfg.bias_clamp = bias_clamp
        cfg.add_node_rate = add_node_rate
        cfg.add_conn_rate = add_conn_rate
        cfg.toggle_conn_rate = toggle_conn_rate
        cfg.crossover_rate = crossover_rate
        cfg.disable_inherited_rate = disable_inherited_rate
        cfg.survival_threshold = survival_threshold
        cfg.species_elitism = species_elitism
        cfg.c1_excess = c1_excess
        cfg.c2_disjoint = c2_disjoint
        cfg.c3_weight = c3_weight
        cfg.compat_threshold = compat_threshold
        cfg.target_species = target_species
        cfg.compat_step = compat_step
        cfg.max_stagnation = max_stagnation

        self.config = cfg
        self._state = _core.neat_init(cfg, seed=seed)

    def ask(self) -> _core.NeatBatch:
        """Compile the current variable-topology population into a GPU-ready CSR batch."""
        return _core.neat_compile_state(self._state, self.config)

    def tell(self, fitness: mx.array) -> None:
        """Speciate, share fitness, crossover, and structurally mutate the population."""
        _core.neat_tell_inplace(self._state, fitness, self.config)

    @staticmethod
    def forward(batch: _core.NeatBatch, x: mx.array) -> mx.array:
        """Evaluate all genomes in ``batch`` on inputs ``x`` via the fused Metal CSR kernel."""
        return _core.neat_forward(batch, x)

    @staticmethod
    def cartpole_rollout(
        batch: _core.NeatBatch,
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
        max_steps: int = 500,
    ) -> mx.array:
        """Evaluate all genomes in ``batch`` on CartPole-v1 in one fused Metal dispatch."""
        return _core.neat_cartpole_rollout(
            batch, rng_key, num_episodes=num_episodes, max_steps=max_steps
        )

    def compile_genome(self, genome: _core.NeatGenome) -> _core.NeatBatch:
        """Compile a single genome into a size-1 ``NeatBatch`` for inference."""
        return _core.neat_compile_batch([genome], self.config)

    @property
    def population(self) -> list[_core.NeatGenome]:
        return self._state.population

    @property
    def best_genome(self) -> _core.NeatGenome:
        return self._state.best_genome

    @property
    def best_fitness(self) -> float:
        return float(self._state.best_fitness)

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    @property
    def num_species(self) -> int:
        return int(self._state.num_species)

    @property
    def species_sizes(self) -> list[int]:
        return list(self._state.species_sizes)


__all__ = ["NEAT"]
