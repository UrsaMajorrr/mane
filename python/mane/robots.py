"""Fused C++20/Metal Robot Environments from Canonical Neuroevolution Papers.

Implements three classic zero-dependency robot benchmarks with single-dispatch Metal
GPU kernels supporting BOTH flat MLP populations (``CMAES``, ``OpenAIES``, ``SNES``,
``SimpleGA``, ``HyperNEAT``, ``HyperNetwork``, ``DCTEncoder``) and variable-topology
``NeatBatch`` populations (``NEAT``, ``ESHyperNEAT``):

  1. ``MazeRobot`` — Wheeled differential-drive robot with 6 laser rangefinders &
     4 pie-slice goal radar sensors in canonical open / medium / hard deceptive mazes
     (Lehman & Stanley, 2008 / 2011; Risi & Stanley, 2012 ES-HyperNEAT).
  2. ``PlanarWalker`` — Articulated 2D quadruped/HalfCheetah with rigid-body torso,
     rear & front 2-link legs, analytical Jacobian-transpose ``J^T F`` ground contacts,
     and Coulomb friction (Clune & Stanley, 2009 / 2011; Salimans et al., 2017).
  3. ``OctopusArm`` — Multi-segment (2..16 DOF) continuum tentacle arm with tapering
     inertia reaching spatial targets (Koutnik, Gomez & Schmidhuber, 2010 DCT).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx

from mane import _core
from mane.hyperneat import Substrate, _linspace_1d


class MazeRobot:
    """Wheeled rangefinder robot in 2D bounded mazes (Lehman & Stanley 2011; Risi & Stanley 2012).

    Observation (10D): 6 raycast rangefinders at ``[-90, -45, -15, +15, +45, +90]`` deg
    plus 4 pie-slice goal-radar sensors ``[front, left, back, right]``.
    Action (2D): ``[throttle, steer]`` passed through ``tanh``.
    """

    obs_dim: int = 10
    action_dim: int = 2

    def __init__(
        self,
        preset: str = "medium",
        *,
        maze: _core.MazeSpec | None = None,
        max_steps: int = 400,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("MazeRobot max_steps must be > 0")
        self.spec = maze if maze is not None else _core.maze_preset(preset)
        self.preset = preset if maze is None else "custom"
        self.max_steps = int(max_steps)

    @staticmethod
    def preset_spec(name: str) -> _core.MazeSpec:
        """Return a built-in ``MazeSpec`` ('open', 'medium', or 'hard')."""
        return _core.maze_preset(name)

    def evaluate_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        *,
        return_final_xy: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Run single-dispatch Metal rollouts for an MLP population ``(P, num_params)``."""
        fit, xy = _core.maze_robot_rollout_mlp(params, list(layer_sizes), self.spec, max_steps=self.max_steps)
        return (fit, xy) if return_final_xy else fit

    def evaluate_neat(
        self,
        batch: _core.NeatBatch,
        *,
        return_final_xy: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Run single-dispatch Metal rollouts for a ``NEAT`` / ``ESHyperNEAT`` ``NeatBatch``."""
        fit, xy = _core.maze_robot_rollout_neat(batch, self.spec, max_steps=self.max_steps)
        return (fit, xy) if return_final_xy else fit

    def record_mlp(self, params: mx.array, layer_sizes: Sequence[int]) -> _core.MazeTrajectory:
        """Record a full single-episode pose + laser-rangefinder trajectory for an MLP."""
        return _core.maze_robot_record_mlp(params, list(layer_sizes), self.spec, max_steps=self.max_steps)

    def record_neat(self, batch: _core.NeatBatch) -> _core.MazeTrajectory:
        """Record a full single-episode pose + laser-rangefinder trajectory for a NeatBatch."""
        return _core.maze_robot_record_neat(batch, self.spec, max_steps=self.max_steps)

    @staticmethod
    def sensor_coords() -> tuple[mx.array, mx.array]:
        """Return canonical 2D geometric coordinates ``(input_coords (10,2), output_coords (2,2))``
        for ``HyperNEAT`` / ``ESHyperNEAT`` (6 rangefinders on an arc + 4 pie-slice radars)."""
        ray_angles = [-math.pi / 2, -math.pi / 4, -math.pi / 12, math.pi / 12, math.pi / 4, math.pi / 2]
        in_pts = [[0.85 * math.sin(a), -0.95 + 0.35 * math.cos(a)] for a in ray_angles]
        # 4 pie-slice radar sensors (front, left, back, right) arranged symmetrically at y=-0.35
        in_pts += [[0.0, -0.20], [-0.45, -0.35], [0.0, -0.50], [0.45, -0.35]]
        out_pts = [[-0.4, 1.0], [0.4, 1.0]]
        return mx.array(in_pts, dtype=mx.float32), mx.array(out_pts, dtype=mx.float32)

    @classmethod
    def substrate(cls, hidden_size: int = 12, **kwargs) -> Substrate:
        """Build a geometrically structured HyperNEAT substrate for MazeRobot."""
        in_c, out_c = cls.sensor_coords()
        hid_c = mx.array([[x, 0.25] for x in _linspace_1d(hidden_size)], dtype=mx.float32)
        return Substrate([in_c, hid_c, out_c], **kwargs)


class PlanarWalker:
    """Articulated 2D quadruped / HalfCheetah locomotion robot (Clune & Stanley 2009; Salimans 2017).

    Observation (16D): torso height/orientation/velocities (6D) + rear leg joints/contact (5D)
    + front leg joints/contact (5D).
    Action (4D): ``[rear_hip, rear_knee, front_hip, front_knee]`` joint torques via ``tanh``.
    """

    obs_dim: int = 16
    action_dim: int = 4

    def __init__(self, max_steps: int = 400) -> None:
        if max_steps <= 0:
            raise ValueError("PlanarWalker max_steps must be > 0")
        self.max_steps = int(max_steps)

    def evaluate_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        rng_key: mx.array,
        *,
        num_episodes: int = 2,
    ) -> mx.array:
        """Run single-dispatch Metal physics rollouts for an MLP population ``(P, num_params)``."""
        return _core.planar_walker_rollout_mlp(
            params, list(layer_sizes), rng_key, num_episodes=num_episodes, max_steps=self.max_steps
        )

    def evaluate_neat(
        self,
        batch: _core.NeatBatch,
        rng_key: mx.array,
        *,
        num_episodes: int = 2,
    ) -> mx.array:
        """Run single-dispatch Metal physics rollouts for a ``NEAT`` / ``ESHyperNEAT`` batch."""
        return _core.planar_walker_rollout_neat(
            batch, rng_key, num_episodes=num_episodes, max_steps=self.max_steps
        )

    def record_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        rng_key: mx.array,
    ) -> _core.PlanarWalkerTrajectory:
        """Record a full single-episode joint & ground-contact trajectory for an MLP."""
        return _core.planar_walker_record_mlp(params, list(layer_sizes), rng_key, max_steps=self.max_steps)

    def record_neat(self, batch: _core.NeatBatch, rng_key: mx.array) -> _core.PlanarWalkerTrajectory:
        """Record a full single-episode joint & ground-contact trajectory for a NeatBatch."""
        return _core.planar_walker_record_neat(batch, rng_key, max_steps=self.max_steps)

    @staticmethod
    def sensor_coords() -> tuple[mx.array, mx.array]:
        """Return bilateral-symmetric 2D coordinates ``(input_coords (16,2), output_coords (4,2))``
        placing torso sensors centrally and rear/front legs symmetrically at ``x < 0`` and ``x > 0``."""
        in_pts = [
            # Torso (6): centered
            [-0.18, -0.95], [-0.06, -0.95], [0.06, -0.95], [0.18, -0.95], [-0.10, -0.75], [0.10, -0.75],
            # Rear leg (5): x in [-0.95, -0.45]
            [-0.95, -0.95], [-0.82, -0.95], [-0.70, -0.95], [-0.58, -0.95], [-0.45, -0.95],
            # Front leg (5): mirror at x in [+0.45, +0.95]
            [0.95, -0.95], [0.82, -0.95], [0.70, -0.95], [0.58, -0.95], [0.45, -0.95],
        ]
        out_pts = [[-0.75, 1.0], [-0.35, 1.0], [0.75, 1.0], [0.35, 1.0]]
        return mx.array(in_pts, dtype=mx.float32), mx.array(out_pts, dtype=mx.float32)

    @classmethod
    def substrate(cls, hidden_size: int = 16, **kwargs) -> Substrate:
        """Build a bilateral-symmetric HyperNEAT substrate for PlanarWalker gait evolution."""
        in_c, out_c = cls.sensor_coords()
        hid_c = mx.array([[x, 0.0] for x in _linspace_1d(hidden_size)], dtype=mx.float32)
        return Substrate([in_c, hid_c, out_c], **kwargs)


class OctopusArm:
    """Multi-segment articulated robotic arm / continuum tentacle (Koutnik et al., 2010 DCT).

    Observation (``2 * num_segments + 4``): joint angles ``q``, scaled angular velocities ``dq``,
    tip position ``(px, py)``, and relative vector to target ``(tx - px, ty - py)``.
    Action (``num_segments``): per-joint muscle torques via ``tanh``.
    """

    def __init__(self, num_segments: int = 8, max_steps: int = 200) -> None:
        if num_segments < 2 or num_segments > 16:
            raise ValueError("OctopusArm num_segments must be in [2, 16]")
        if max_steps <= 0:
            raise ValueError("OctopusArm max_steps must be > 0")
        self.num_segments = int(num_segments)
        self.max_steps = int(max_steps)
        self.obs_dim = 2 * self.num_segments + 4
        self.action_dim = self.num_segments

    def evaluate_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
    ) -> mx.array:
        """Run single-dispatch Metal tentacle rollouts for an MLP population ``(P, num_params)``."""
        return _core.octopus_arm_rollout_mlp(
            params,
            list(layer_sizes),
            rng_key,
            num_segments=self.num_segments,
            num_episodes=num_episodes,
            max_steps=self.max_steps,
        )

    def evaluate_neat(
        self,
        batch: _core.NeatBatch,
        rng_key: mx.array,
        *,
        num_episodes: int = 4,
    ) -> mx.array:
        """Run single-dispatch Metal tentacle rollouts for a ``NEAT`` / ``ESHyperNEAT`` batch."""
        return _core.octopus_arm_rollout_neat(
            batch,
            rng_key,
            num_segments=self.num_segments,
            num_episodes=num_episodes,
            max_steps=self.max_steps,
        )

    def record_mlp(
        self,
        params: mx.array,
        layer_sizes: Sequence[int],
        rng_key: mx.array,
    ) -> _core.OctopusArmTrajectory:
        """Record a full single-episode arm joint-chain trajectory for an MLP."""
        return _core.octopus_arm_record_mlp(
            params,
            list(layer_sizes),
            rng_key,
            num_segments=self.num_segments,
            max_steps=self.max_steps,
        )

    def record_neat(self, batch: _core.NeatBatch, rng_key: mx.array) -> _core.OctopusArmTrajectory:
        """Record a full single-episode arm joint-chain trajectory for a NeatBatch."""
        return _core.octopus_arm_record_neat(
            batch,
            rng_key,
            num_segments=self.num_segments,
            max_steps=self.max_steps,
        )

    def sensor_coords(self) -> tuple[mx.array, mx.array]:
        """Return spatially ordered 2D coordinates along the tentacle for HyperNEAT / ES-HyperNEAT."""
        seg_xs = _linspace_1d(self.num_segments)
        in_pts = [[x, -1.0] for x in seg_xs] + [[x, -0.75] for x in seg_xs]
        in_pts += [[-0.6, -0.45], [-0.2, -0.45], [0.2, -0.45], [0.6, -0.45]]
        out_pts = [[x, 1.0] for x in seg_xs]
        return mx.array(in_pts, dtype=mx.float32), mx.array(out_pts, dtype=mx.float32)

    def substrate(self, hidden_size: int = 16, **kwargs) -> Substrate:
        """Build a spatially ordered HyperNEAT substrate aligned with tentacle segments."""
        in_c, out_c = self.sensor_coords()
        hid_c = mx.array([[x, 0.15] for x in _linspace_1d(hidden_size)], dtype=mx.float32)
        return Substrate([in_c, hid_c, out_c], **kwargs)


__all__ = ["MazeRobot", "OctopusArm", "PlanarWalker"]
