"""MANE: Minimal MLX-Accelerated NeuroEvolution library with a C++20/Metal core."""

from mane import benchmarks, functional, viz
from mane.adaptive_ntm import AdaptiveESHyperNEAT, EvolvedNTM, NeuralTuringMachine
from mane.benchmarks import CartPole, rastrigin, rosenbrock, sphere
from mane.codeepneat import CdnMLXModel, CoDeepNEAT
from mane.cppn import CPPN
from mane.dip import DIP
from mane.dppn import DPPN
from mane.enas import (
    AmoebaMLXModel,
    AmoebaNet,
    BackpropNEAT,
    BackpropNeatModule,
    EvolvedRecurrentCell,
    EvolvedSequenceModel,
    MultiObjectiveNAS,
    MultitaskNAS,
    RecurrentNAS,
    SoftOrderMLXModel,
)
from mane.es_hyperneat import ESHyperNEAT
from mane.es_maml import ESMAML, ESMAMLCartPole, ESMAMLNav
from mane.hyperneat import HyperNEAT, MultiAgentHyperNEAT, MultiAgentSubstrate, Substrate
from mane.hypernetwork import DCTEncoder, HyperNetwork, HyperRNN
from mane.interactive3d import InteractiveCPPN3D
from mane.lve import LatentVariableEvolution, PlatformerLevelVAE
from mane.map_elites import CMAMAE, CMAME, CMAMEGA, MAPElites, MEES
from mane.model_merge import DataFlowMergedModel, DataFlowModelMerge, EvolutionaryModelMerge, merge_mlx_models
from mane.metalearn import (
    EvolvedOptimizer,
    GLO,
    GLOLoss,
    HebbianMetaLearner,
    MetaLearnedOptimizer,
    PANGAEA,
    PBT,
    PangaeaActivation,
    TaylorGLO,
    TaylorGLOLoss,
)
from mane.nca import CANEAT, HyperNCA, NCA
from mane.ndp import GCA, LifelongNDP, NDP
from mane.neat import NEAT
from mane.novelty import NSLC, NoveltyArchive, NoveltySearch
from mane.policy import Policy
from mane.poet import EnhancedPOET, POET, PoetEnv, PoetNiche
from mane.poet_gym import BipedalWalkerPOET, GymPoetEnv, PoetGymConfig
from mane.robots import MazeRobot, OctopusArm, PlanarWalker
from mane.rtneat import RtNEAT, RtNeatArena
from mane.strategies import CMAES, OpenAIES, SimpleGA, SNES, Strategy
from mane.symbolic import (
    ARCTask,
    CoEvolvedNEATPruner,
    FixedMLPDagPruner,
    ObjectiveDagGP,
    QDDagSearch,
    RandomDagSearch,
    make_arc_benchmark,
)
from mane.world_model import MDNRNN, VisionVAE, VisualDodgeArena, WorldModel

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AdaptiveESHyperNEAT",
    "ARCTask",
    "AmoebaMLXModel",
    "AmoebaNet",
    "BackpropNEAT",
    "BackpropNeatModule",
    "BipedalWalkerPOET",
    "CANEAT",
    "CartPole",
    "CMAES",
    "CMAMAE",
    "CMAME",
    "CMAMEGA",
    "CdnMLXModel",
    "CoDeepNEAT",
    "CoEvolvedNEATPruner",
    "CPPN",
    "DCTEncoder",
    "DIP",
    "DPPN",
    "DataFlowMergedModel",
    "DataFlowModelMerge",
    "EnhancedPOET",
    "ESHyperNEAT",
    "ESMAML",
    "ESMAMLCartPole",
    "ESMAMLNav",
    "EvolutionaryModelMerge",
    "EvolvedNTM",
    "EvolvedOptimizer",
    "EvolvedRecurrentCell",
    "EvolvedSequenceModel",
    "FixedMLPDagPruner",
    "GCA",
    "GLO",
    "GLOLoss",
    "GymPoetEnv",
    "HebbianMetaLearner",
    "HyperNCA",
    "HyperNEAT",
    "HyperNetwork",
    "HyperRNN",
    "InteractiveCPPN3D",
    "LatentVariableEvolution",
    "LifelongNDP",
    "MAPElites",
    "MDNRNN",
    "MEES",
    "MazeRobot",
    "MetaLearnedOptimizer",
    "MultiAgentHyperNEAT",
    "MultiAgentSubstrate",
    "MultiObjectiveNAS",
    "MultitaskNAS",
    "NCA",
    "NDP",
    "NEAT",
    "NeuralTuringMachine",
    "NSLC",
    "NoveltyArchive",
    "NoveltySearch",
    "ObjectiveDagGP",
    "OctopusArm",
    "OpenAIES",
    "PANGAEA",
    "PBT",
    "PangaeaActivation",
    "PlanarWalker",
    "PlatformerLevelVAE",
    "POET",
    "PoetEnv",
    "PoetGymConfig",
    "PoetNiche",
    "Policy",
    "QDDagSearch",
    "RandomDagSearch",
    "RecurrentNAS",
    "RtNEAT",
    "RtNeatArena",
    "SimpleGA",
    "SNES",
    "SoftOrderMLXModel",
    "Strategy",
    "Substrate",
    "TaylorGLO",
    "TaylorGLOLoss",
    "VisionVAE",
    "VisualDodgeArena",
    "WorldModel",
    "benchmarks",
    "functional",
    "make_arc_benchmark",
    "merge_mlx_models",
    "rastrigin",
    "rosenbrock",
    "sphere",
    "viz",
]
