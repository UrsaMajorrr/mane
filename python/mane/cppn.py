"""Standalone Compositional Pattern Producing Networks (CPPNs) on Apple Silicon Metal GPU.

Supports Picbreeder-style 2D/spatial pattern evolution, target-image fitting, and
infinite-resolution Metal rendering with zero coordinate-buffer overhead.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from mane import _core
from mane.neat import NEAT

CPPN_BASIS_ACTIVATIONS: tuple[str, ...] = (
    "tanh",
    "sin",
    "gaussian",
    "abs",
    "cos",
    "square",
    "hat",
    "step",
    "identity",
)


class CPPN:
    """Standalone CPPN-NEAT evolver & GPU spatial pattern renderer.

    Inputs are spatial coordinates ``(x, y)`` plus optional radial distance ``r = sqrt(x^2 + y^2)``
    and optional time/latent scalar ``t``. Outputs are ``channels`` values per pixel
    (e.g., ``channels=1`` grayscale or ``channels=3`` RGB).

    Example:
        >>> cppn = mane.CPPN(channels=3, popsize=128, seed=42)
        >>> batch = cppn.ask()
        >>> imgs = cppn.render(batch, height=64, width=64)  # (128, 64, 64, 3) on Metal GPU
        >>> fitness = -mx.mean(mx.square(imgs - target), axis=(1, 2, 3))
        >>> cppn.tell(fitness)
        >>> hires = cppn.render_genome(cppn.best_genome, height=512, width=512)
    """

    def __init__(
        self,
        channels: int = 3,
        popsize: int = 128,
        *,
        include_radius: bool = True,
        include_time: bool = False,
        allowed_activations: Sequence[str | _core.NeatActivation] = CPPN_BASIS_ACTIVATIONS,
        output_activation: str | _core.NeatActivation = "sigmoid",
        activation_mutate_rate: float = 0.20,
        add_node_rate: float = 0.06,
        add_conn_rate: float = 0.10,
        target_species: int = 8,
        seed: int = 0,
        **neat_kwargs,
    ) -> None:
        if not allowed_activations:
            raise ValueError("allowed_activations must not be empty")
        self.channels = channels
        self.include_radius = include_radius
        self.include_time = include_time
        self.num_inputs = 2 + (1 if include_radius else 0) + (1 if include_time else 0)

        self.neat = NEAT(
            num_inputs=self.num_inputs,
            num_outputs=channels,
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

    def ask(self) -> _core.NeatBatch:
        """Compile all CPPN genomes into a GPU-ready CSR batch."""
        return self.neat.ask()

    def tell(self, fitness: mx.array) -> None:
        """Evolve the CPPN population from scalar fitness scores (higher is better)."""
        self.neat.tell(fitness)

    def render(
        self,
        batch: _core.NeatBatch,
        height: int,
        width: int,
        *,
        scale: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
        time: float = 0.0,
    ) -> mx.array:
        """Render every CPPN in ``batch`` to ``(popsize, height, width, channels)`` on Metal GPU."""
        return _core.cppn_render_2d(
            batch,
            height,
            width,
            include_radius=self.include_radius,
            include_time=self.include_time,
            scale=scale,
            center_x=center[0],
            center_y=center[1],
            time_val=time,
        )

    def render_genome(
        self,
        genome: _core.NeatGenome,
        height: int,
        width: int,
        *,
        scale: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
        time: float = 0.0,
    ) -> mx.array:
        """Render a single CPPN genome at arbitrary resolution ``(height, width, channels)``."""
        batch = self.neat.compile_genome(genome)
        return self.render(batch, height, width, scale=scale, center=center, time=time)[0]

    def make_grid(
        self,
        height: int,
        width: int,
        *,
        scale: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
        time: float = 0.0,
    ) -> mx.array:
        """Generate the explicit ``(height * width, num_inputs)`` coordinate grid."""
        return _core.cppn_make_grid_2d(
            height,
            width,
            include_radius=self.include_radius,
            include_time=self.include_time,
            scale=scale,
            center_x=center[0],
            center_y=center[1],
            time_val=time,
        )

    @property
    def config(self) -> _core.NeatConfig:
        return self.neat.config

    @property
    def population(self) -> list[_core.NeatGenome]:
        return self.neat.population

    @property
    def best_genome(self) -> _core.NeatGenome:
        return self.neat.best_genome

    @property
    def best_fitness(self) -> float:
        return self.neat.best_fitness

    @property
    def generation(self) -> int:
        return self.neat.generation

    @property
    def num_species(self) -> int:
        return self.neat.num_species


__all__ = ["CPPN", "CPPN_BASIS_ACTIVATIONS"]
