"""rtNEAT — Real-Time NeuroEvolution of Augmenting Topologies (Stanley, Bryant & Miikkulainen, 2005).

Provides:
  - ``RtNEAT``: Steady-state real-time NEAT engine backed by MANE's C++20/Metal CSR kernel,
    hot-swapping one eligible agent every ``replacement_interval`` ticks without pausing
    the live simulation.
  - ``RtNeatArena``: NERO-inspired live 2D multi-agent arena with hot-swappable interactive
    reward sliders (approach/evade beacon, forage food, avoid hazard, flock/disperse) so
    users can dynamically reshape squad behavior in real time!
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core


class RtNEAT:
    """Real-Time NEAT (Stanley, Bryant & Miikkulainen, 2005) backed by C++20/Metal."""

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        *,
        popsize: int = 40,
        min_lifetime: int = 160,
        replacement_interval: int = 10,
        fitness_ema_alpha: float = 0.04,
        max_nodes: int = 48,
        max_conns: int = 192,
        weight_mutate_power: float = 0.5,
        bias_mutate_power: float = 0.4,
        add_node_rate: float = 0.04,
        add_conn_rate: float = 0.08,
        target_species: int = 5,
        compat_threshold: float = 2.5,
        seed: int = 0,
    ) -> None:
        ncfg = _core.NeatConfig()
        ncfg.num_inputs = int(num_inputs)
        ncfg.num_outputs = int(num_outputs)
        ncfg.popsize = int(popsize)
        ncfg.max_nodes = int(max_nodes)
        ncfg.max_conns = int(max_conns)
        ncfg.hidden_activation = _core.NeatActivation.Tanh
        ncfg.output_activation = _core.NeatActivation.Tanh
        ncfg.weight_mutate_power = float(weight_mutate_power)
        ncfg.bias_mutate_power = float(bias_mutate_power)
        ncfg.add_node_rate = float(add_node_rate)
        ncfg.add_conn_rate = float(add_conn_rate)
        ncfg.target_species = int(target_species)
        ncfg.compat_threshold = float(compat_threshold)

        rcfg = _core.RtNeatConfig()
        rcfg.neat = ncfg
        rcfg.min_lifetime = int(min_lifetime)
        rcfg.replacement_interval = int(replacement_interval)
        rcfg.fitness_ema_alpha = float(fitness_ema_alpha)

        self.config = rcfg
        self._state = _core.rtneat_init(rcfg, seed=seed)

    def act(self, obs: mx.array) -> mx.array:
        """Evaluate all P live agents simultaneously on Metal GPU: ``(P, num_inputs) -> (P, num_outputs)``."""
        return _core.rtneat_act(self._state, obs)

    def step(self, step_rewards: mx.array) -> int:
        """Advance rtNEAT by one live tick; returns replaced slot index in ``[0, P-1]`` or ``-1``."""
        return int(_core.rtneat_step_inplace(self._state, step_rewards, self.config))

    @property
    def state(self) -> _core.RtNeatState:
        return self._state

    @property
    def population(self) -> list[_core.NeatGenome]:
        return self._state.neat.population

    @property
    def species_ids(self) -> list[int]:
        return [int(g.species_id) for g in self._state.neat.population]

    @property
    def num_species(self) -> int:
        return len({int(g.species_id) for g in self._state.neat.population})

    @property
    def ages(self) -> np.ndarray:
        return np.asarray(self._state.ages, dtype=np.int32)

    @property
    def live_fitness(self) -> np.ndarray:
        return np.asarray(self._state.live_fitness, dtype=np.float32)

    @property
    def total_ticks(self) -> int:
        return int(self._state.total_ticks)

    @property
    def total_replacements(self) -> int:
        return int(self._state.total_replacements)

    @property
    def best_genome(self) -> _core.NeatGenome:
        return self._state.neat.best_genome

    @property
    def best_fitness(self) -> float:
        return float(self._state.neat.best_fitness)


class RtNeatArena:
    """NERO-inspired live real-time 2D multi-agent arena with hot-swappable reward weights.

    Observation per agent (8D):
      - ``[cos_b, sin_b, dist_b]``: egocentric unit direction & distance to moving beacon
      - ``[cos_h, sin_h, dist_h]``: egocentric unit direction & distance to roaming hazard
      - ``[wall_x, wall_y]``: normalized arena position
    Action per agent (2D): ``[throttle, turn_rate]`` in ``[-1, 1]``.

    Change reward sliders live mid-simulation via ``set_weights(...)``:
      - ``approach_beacon > 0``: swarm toward beacon (``< 0``: flee from beacon!)
      - ``avoid_hazard > 0``: maintain safe distance from hazard
      - ``speed_bonus``: encourage continuous agile motion
    """

    obs_dim: int = 8
    action_dim: int = 2

    def __init__(
        self,
        popsize: int = 40,
        *,
        approach_beacon: float = 1.5,
        avoid_hazard: float = 1.0,
        speed_bonus: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.popsize = int(popsize)
        self.rng = np.random.default_rng(seed)
        self.weights = {
            "approach_beacon": float(approach_beacon),
            "avoid_hazard": float(avoid_hazard),
            "speed_bonus": float(speed_bonus),
        }
        self.reset()

    def set_weights(
        self,
        *,
        approach_beacon: float | None = None,
        avoid_hazard: float | None = None,
        speed_bonus: float | None = None,
    ) -> None:
        """Hot-swap NERO live training reward sliders mid-simulation without resetting agents!"""
        if approach_beacon is not None:
            self.weights["approach_beacon"] = float(approach_beacon)
        if avoid_hazard is not None:
            self.weights["avoid_hazard"] = float(avoid_hazard)
        if speed_bonus is not None:
            self.weights["speed_bonus"] = float(speed_bonus)

    def reset(self) -> None:
        self.pos = self.rng.uniform(-0.85, 0.85, size=(self.popsize, 2)).astype(np.float32)
        self.heading = self.rng.uniform(-math.pi, math.pi, size=(self.popsize,)).astype(np.float32)
        self.beacon = np.array([0.45, 0.35], dtype=np.float32)
        self.hazard = np.array([-0.45, -0.35], dtype=np.float32)
        self.tick = 0

    def reset_agent(self, slot: int) -> None:
        """Respawn ONLY the hot-swapped rtNEAT offspring slot in the live arena."""
        if 0 <= slot < self.popsize:
            self.pos[slot] = self.rng.uniform(-0.85, 0.85, size=(2,)).astype(np.float32)
            self.heading[slot] = float(self.rng.uniform(-math.pi, math.pi))

    def observe(self) -> mx.array:
        ch = np.cos(self.heading)
        sh = np.sin(self.heading)

        def _ego(target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dx = target[0] - self.pos[:, 0]
            dy = target[1] - self.pos[:, 1]
            dist = np.sqrt(dx * dx + dy * dy + 1e-8)
            ux, uy = dx / dist, dy / dist
            # Rotate into agent's egocentric frame
            fwd = ux * ch + uy * sh
            left = -ux * sh + uy * ch
            return fwd, left, np.clip(dist / 2.0, 0.0, 1.0)

        bf, bl, bd = _ego(self.beacon)
        hf, hl, hd = _ego(self.hazard)
        obs = np.stack([bf, bl, bd, hf, hl, hd, self.pos[:, 0], self.pos[:, 1]], axis=1).astype(np.float32)
        return mx.array(obs)

    def step(self, actions: mx.array) -> tuple[mx.array, dict[str, Any]]:
        """Step all P live agents + moving beacon & hazard by one tick; return ``(rewards (P,), info)``."""
        act = np.asarray(actions, dtype=np.float32)
        prev_bdist = np.linalg.norm(self.pos - self.beacon[None, :], axis=1)
        prev_hdist = np.linalg.norm(self.pos - self.hazard[None, :], axis=1)

        speed = 0.014 + 0.022 * np.clip(act[:, 0], -1.0, 1.0)  # [-0.008, +0.036]
        omega = 0.22 * np.clip(act[:, 1], -1.0, 1.0)
        self.heading = (self.heading + omega + math.pi) % (2.0 * math.pi) - math.pi
        self.pos[:, 0] = np.clip(self.pos[:, 0] + speed * np.cos(self.heading), -0.96, 0.96)
        self.pos[:, 1] = np.clip(self.pos[:, 1] + speed * np.sin(self.heading), -0.96, 0.96)

        # Gently orbit beacon & hazard so agents must continuously sense & steer (never memorize a point!)
        self.tick += 1
        t = self.tick * 0.012
        self.beacon[0] = 0.52 * math.cos(t)
        self.beacon[1] = 0.45 * math.sin(0.8 * t)
        self.hazard[0] = -0.52 * math.cos(t + 0.5)
        self.hazard[1] = -0.45 * math.sin(1.1 * t)

        cur_bdist = np.linalg.norm(self.pos - self.beacon[None, :], axis=1)
        cur_hdist = np.linalg.norm(self.pos - self.hazard[None, :], axis=1)

        # Dense progress + proximity shaping directly driven by live NERO reward sliders
        db = prev_bdist - cur_bdist
        dh = cur_hdist - prev_hdist
        prox_b = 1.0 - np.clip(cur_bdist / 1.8, 0.0, 1.0)
        safe_h = np.clip(cur_hdist / 0.55, 0.0, 1.0) - 1.0  # penalty when within 0.55 of hazard

        rew = (
            self.weights["approach_beacon"] * (8.0 * db + 0.6 * prox_b)
            + self.weights["avoid_hazard"] * (4.0 * dh + 0.8 * safe_h)
            + self.weights["speed_bonus"] * np.abs(speed) * 10.0
        ).astype(np.float32)

        info = {
            "mean_beacon_dist": float(np.mean(cur_bdist)),
            "mean_hazard_dist": float(np.mean(cur_hdist)),
            "mean_reward": float(np.mean(rew)),
        }
        return mx.array(rew), info


__all__ = ["RtNEAT", "RtNeatArena"]
