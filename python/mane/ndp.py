"""Graph Cellular Automata (GCA), Neural Developmental Programs (NDP), and Lifelong NDP.

Implements:
  - ``GCA``: Graph Cellular Automata (Grattarola, Livi & Alippi, 2021) generalizing NCA
    to arbitrary graph topologies via batched local message passing & stochastic firing.
  - ``NDP``: Neural Developmental Programs (Najarro, Sudhakaran & Risi, 2023) that grow
    self-assembling neural network topologies & synaptic weights via local message passing
    and cellular mitosis (node division) starting from a tiny seed graph.
  - ``LifelongNDP``: Hebbian-plasticity-augmented NDP encoding per-synapse developmental
    ABCD + neuromodulated Hebbian learning rules for zero-shot online lifetime adaptation.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mane import _core


class GCA:
    """Graph Cellular Automata (Grattarola, Livi & Alippi, 2021)."""

    def __init__(
        self,
        node_dim: int = 8,
        hidden_dim: int = 32,
        *,
        agg_mode: str = "mean",
        fire_rate: float = 1.0,
        step_size: float = 0.5,
        state_clamp: float = 6.0,
    ) -> None:
        cfg = _core.GcaConfig()
        cfg.node_dim = int(node_dim)
        cfg.hidden_dim = int(hidden_dim)
        cfg.agg_mode = 0 if agg_mode.lower() == "mean" else 1
        cfg.fire_rate = float(fire_rate)
        cfg.step_size = float(step_size)
        cfg.state_clamp = float(state_clamp)
        self.config = cfg
        self.num_params = int(_core.gca_num_params(cfg))

    @staticmethod
    def ring_graph(num_nodes: int, k: int = 2) -> mx.array:
        """Build a symmetric k-nearest-neighbor ring graph adjacency ``(N, N)``."""
        a = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        for i in range(num_nodes):
            for d in range(1, k + 1):
                a[i, (i + d) % num_nodes] = 1.0
                a[i, (i - d) % num_nodes] = 1.0
        return mx.array(a)

    @staticmethod
    def grid_graph(height: int, width: int) -> mx.array:
        """Build a 4-connected 2D lattice graph adjacency ``(H*W, H*W)``."""
        n = height * width
        a = np.zeros((n, n), dtype=np.float32)
        for y in range(height):
            for x in range(width):
                u = y * width + x
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        a[u, ny * width + nx] = 1.0
        return mx.array(a)

    def step(
        self,
        node_states: mx.array,
        adj: mx.array,
        params: mx.array,
        rng_key: mx.array | None = None,
    ) -> mx.array:
        k = rng_key if rng_key is not None else mx.random.key(0)
        return _core.gca_step(node_states, adj, params, self.config, k)

    def rollout(
        self,
        node_states: mx.array,
        adj: mx.array,
        params: mx.array,
        steps: int,
        rng_key: mx.array | None = None,
    ) -> mx.array:
        k = rng_key if rng_key is not None else mx.random.key(0)
        return _core.gca_rollout(node_states, adj, params, int(steps), self.config, k)

    def rollout_trajectory(
        self,
        node_states: mx.array,
        adj: mx.array,
        params: mx.array,
        steps: int,
        rng_key: mx.array | None = None,
    ) -> list[mx.array]:
        cur = node_states
        traj = [cur]
        k = rng_key if rng_key is not None else mx.random.key(0)
        for _ in range(int(steps)):
            k, sk = mx.random.split(k)
            cur = self.step(cur, adj, params, sk)
            traj.append(cur)
        return traj


class NDP:
    """Neural Developmental Programs (Najarro, Sudhakaran & Risi, 2023).

    Evolves compact shared local developmental rules (message passing + mitosis cell
    division + edge weight decoding) that self-assemble a neural network's topology
    and synaptic weights from a tiny seed graph.
    """

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        *,
        init_nodes: int | None = None,
        max_nodes: int = 24,
        node_dim: int = 8,
        hidden_dim: int = 24,
        dev_steps: int = 6,
        mitosis_threshold: float = 0.0,
        max_divisions_per_step: int = 4,
        edge_threshold: float = 0.05,
        weight_scale: float = 1.5,
        recurrent_steps: int = 2,
        step_size: float = 0.5,
    ) -> None:
        n0 = int(init_nodes) if init_nodes is not None else int(num_inputs + num_outputs + 2)
        cfg = _core.NdpConfig()
        cfg.num_inputs = int(num_inputs)
        cfg.num_outputs = int(num_outputs)
        cfg.init_nodes = n0
        cfg.max_nodes = max(n0, int(max_nodes))
        cfg.node_dim = int(node_dim)
        cfg.hidden_dim = int(hidden_dim)
        cfg.dev_steps = int(dev_steps)
        cfg.mitosis_threshold = float(mitosis_threshold)
        cfg.max_divisions_per_step = int(max_divisions_per_step)
        cfg.edge_threshold = float(edge_threshold)
        cfg.weight_scale = float(weight_scale)
        cfg.recurrent_steps = int(recurrent_steps)
        cfg.step_size = float(step_size)

        self.config = cfg
        self.num_params = int(_core.ndp_num_params(cfg))

    def grow(self, params: mx.array, rng_key: mx.array | None = None) -> _core.NdpGrownGraph:
        """Grow a population of neural networks from seed graphs: ``(P, num_params) -> NdpGrownGraph``."""
        k = rng_key if rng_key is not None else mx.random.key(0)
        p = mx.expand_dims(params, 0) if params.ndim == 1 else params
        return _core.ndp_grow(p, self.config, k)

    def grow_trajectory(self, params: mx.array, rng_key: mx.array | None = None) -> list[_core.NdpGrownGraph]:
        """Return grown graph snapshots at developmental steps ``0, 1, ..., dev_steps`` for visualization."""
        k = rng_key if rng_key is not None else mx.random.key(0)
        p = mx.expand_dims(params, 0) if params.ndim == 1 else params
        snaps = []
        orig_steps = self.config.dev_steps
        try:
            for s in range(orig_steps + 1):
                self.config.dev_steps = s
                snaps.append(_core.ndp_grow(p, self.config, k))
        finally:
            self.config.dev_steps = orig_steps
        return snaps

    def forward(self, grown: _core.NdpGrownGraph, obs: mx.array) -> mx.array:
        """Evaluate grown NDP networks: ``obs (P, [B,] num_inputs) -> (P, [B,] num_outputs)``."""
        return _core.ndp_forward(grown, obs, self.config)


class LifelongNDP:
    """Lifelong Neural Developmental Programs (Hebbian-Plasticity-Augmented NDP).

    Grows BOTH the neural network topology/initial weights AND per-synapse developmental
    ABCD Hebbian plasticity coefficients ``(A, B, C, D, eta)`` so grown agents continuously
    adapt their own synaptic weights online during their lifetime without gradient descent!
    """

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        *,
        init_nodes: int | None = None,
        max_nodes: int = 20,
        node_dim: int = 8,
        hidden_dim: int = 20,
        plasticity_hidden: int = 16,
        dev_steps: int = 5,
        mitosis_threshold: float = 0.0,
        max_divisions_per_step: int = 3,
        edge_threshold: float = 0.05,
        weight_scale: float = 1.2,
        eta_scale: float = 0.18,
        weight_clamp: float = 4.0,
        recurrent_steps: int = 2,
        modulate_by_reward: bool = True,
    ) -> None:
        n0 = int(init_nodes) if init_nodes is not None else int(num_inputs + num_outputs + 2)
        ndp_cfg = _core.NdpConfig()
        ndp_cfg.num_inputs = int(num_inputs)
        ndp_cfg.num_outputs = int(num_outputs)
        ndp_cfg.init_nodes = n0
        ndp_cfg.max_nodes = max(n0, int(max_nodes))
        ndp_cfg.node_dim = int(node_dim)
        ndp_cfg.hidden_dim = int(hidden_dim)
        ndp_cfg.dev_steps = int(dev_steps)
        ndp_cfg.mitosis_threshold = float(mitosis_threshold)
        ndp_cfg.max_divisions_per_step = int(max_divisions_per_step)
        ndp_cfg.edge_threshold = float(edge_threshold)
        ndp_cfg.weight_scale = float(weight_scale)
        ndp_cfg.recurrent_steps = int(recurrent_steps)

        cfg = _core.LifelongNdpConfig()
        cfg.ndp = ndp_cfg
        cfg.plasticity_hidden = int(plasticity_hidden)
        cfg.eta_scale = float(eta_scale)
        cfg.weight_clamp = float(weight_clamp)
        cfg.modulate_by_reward = bool(modulate_by_reward)

        self.config = cfg
        self.num_params = int(_core.lifelong_ndp_num_params(cfg))

    def grow(self, params: mx.array, rng_key: mx.array | None = None) -> _core.LifelongNdpGrown:
        """Grow both initial synaptic weights/topology and per-synapse ABCD Hebbian plasticity rules."""
        k = rng_key if rng_key is not None else mx.random.key(0)
        p = mx.expand_dims(params, 0) if params.ndim == 1 else params
        return _core.lifelong_ndp_grow(p, self.config, k)

    def step(
        self,
        weights: mx.array,
        biases: mx.array,
        active_mask: mx.array,
        hebb_coeffs: mx.array,
        obs: mx.array,
        *,
        reward: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run one online lifetime tick: forward pass + local ABCD Hebbian weight update.

        Returns ``(motor_actions (P, num_outputs), updated_weights (P, N_max, N_max))``.
        """
        return _core.lifelong_ndp_step(
            weights, biases, active_mask, hebb_coeffs, obs, self.config, reward=reward
        )


__all__ = ["GCA", "LifelongNDP", "NDP"]
