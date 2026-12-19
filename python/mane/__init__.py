"""MANE: Minimal MLX-Accelerated NeuroEvolution library with a C++20/Metal core."""

from mane import benchmarks, functional, viz
from mane.benchmarks import CartPole, rastrigin, rosenbrock, sphere
from mane.neat import NEAT
from mane.policy import Policy
from mane.strategies import CMAES, OpenAIES, SimpleGA, SNES, Strategy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CartPole",
    "CMAES",
    "NEAT",
    "OpenAIES",
    "Policy",
    "SimpleGA",
    "SNES",
    "Strategy",
    "benchmarks",
    "functional",
    "rastrigin",
    "rosenbrock",
    "sphere",
    "viz",
]
