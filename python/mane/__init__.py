"""MANE: Minimal MLX-Accelerated NeuroEvolution library with a C++20/Metal core."""

from mane import benchmarks, functional, viz
from mane.benchmarks import CartPole, rastrigin, rosenbrock, sphere
from mane.cppn import CPPN
from mane.dppn import DPPN
from mane.es_hyperneat import ESHyperNEAT
from mane.hyperneat import HyperNEAT, MultiAgentHyperNEAT, MultiAgentSubstrate, Substrate
from mane.hypernetwork import DCTEncoder, HyperNetwork, HyperRNN
from mane.neat import NEAT
from mane.novelty import NoveltyArchive, NoveltySearch
from mane.policy import Policy
from mane.robots import MazeRobot, OctopusArm, PlanarWalker
from mane.strategies import CMAES, OpenAIES, SimpleGA, SNES, Strategy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CartPole",
    "CMAES",
    "CPPN",
    "DCTEncoder",
    "DPPN",
    "ESHyperNEAT",
    "HyperNEAT",
    "HyperNetwork",
    "HyperRNN",
    "MazeRobot",
    "MultiAgentHyperNEAT",
    "MultiAgentSubstrate",
    "NEAT",
    "NoveltyArchive",
    "NoveltySearch",
    "OctopusArm",
    "OpenAIES",
    "PlanarWalker",
    "Policy",
    "SimpleGA",
    "SNES",
    "Strategy",
    "Substrate",
    "benchmarks",
    "functional",
    "rastrigin",
    "rosenbrock",
    "sphere",
    "viz",
]
