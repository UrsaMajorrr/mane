"""Neural Cellular Automata (NCA), CA-NEAT, and HyperNCA on Metal GPU.

Implements:
  - ``NCA``: Growing Neural Cellular Automata (Mordvintsev et al., 2020 Distill) supporting
    BOTH differentiable sample-pool / self-repair training via ``mx.grad`` AND fused Metal
    population rollouts for black-box ES (``CMAES``, ``OpenAIES``, ``MAPElites``).
  - ``CANEAT``: Evolving variable-topology NEAT graphs as local cellular automaton update
    rules via fused Metal ``ca_neat_rollout``.
  - ``HyperNCA``: Growing Developmental Neural Networks (Najarro, Sudhakaran, Glanois &
    Risi, 2022) that grow a 2D morphogenetic substrate and decode target MLP policy weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
import numpy as np

from mane import _core
from mane.cppn import CPPN_BASIS_ACTIVATIONS
from mane.neat import NEAT


class NCA:
    """Growing Neural Cellular Automata (Mordvintsev et al., 2020 Distill)."""

    def __init__(
        self,
        channels: int = 16,
        hidden_dim: int = 64,
        *,
        fire_rate: float = 0.5,
        alive_threshold: float = 0.1,
        alpha_channel: int = 3,
        step_size: float = 1.0,
        use_laplacian: bool = False,
        wrap_boundary: bool = False,
        state_clamp: float = 10.0,
    ) -> None:
        cfg = _core.NcaConfig()
        cfg.channels = int(channels)
        cfg.hidden_dim = int(hidden_dim)
        cfg.fire_rate = float(fire_rate)
        cfg.alive_threshold = float(alive_threshold)
        cfg.alpha_channel = int(alpha_channel)
        cfg.step_size = float(step_size)
        cfg.use_laplacian = bool(use_laplacian)
        cfg.wrap_boundary = bool(wrap_boundary)
        cfg.state_clamp = float(state_clamp)
        self.config = cfg
        self.num_params = int(_core.nca_num_params(cfg))

    def init_params(self, rng_key: mx.array, *, init_std: float = 0.08, zero_output: bool = True) -> mx.array:
        """Initialize a single NCA genome (zeroing W2/b2 for Mordvintsev's do-nothing identity start!)."""
        perc = int(_core.nca_perception_dim(self.config))
        hid = self.config.hidden_dim
        c = self.config.channels
        w1 = mx.random.normal((perc * hid,), key=rng_key) * init_std
        b1 = mx.zeros((hid,), dtype=mx.float32)
        if zero_output:
            w2 = mx.zeros((hid * c,), dtype=mx.float32)
            b2 = mx.zeros((c,), dtype=mx.float32)
        else:
            w2 = mx.random.normal((hid * c,), key=mx.random.split(rng_key)[0]) * (init_std * 0.25)
            b2 = mx.zeros((c,), dtype=mx.float32)
        return mx.concatenate([w1, b1, w2, b2], axis=0)

    def seed(self, batch_size: int, height: int, width: int) -> mx.array:
        """Create canonical single-cell center seed grid ``(B, H, W, C)``."""
        return _core.nca_seed_grid(
            batch_size, height, width, self.config.channels, self.config.alpha_channel
        )

    @staticmethod
    def damage(grid: mx.array, cx: float, cy: float, radius: float) -> mx.array:
        """Punch a circular hole of zeros at ``(cx, cy, radius)`` to test regeneration."""
        return _core.nca_apply_damage(grid, float(cx), float(cy), float(radius))

    def step(self, grid: mx.array, params: mx.array, rng_key: mx.array) -> mx.array:
        """Advance NCA by one update step (1D params: differentiable; 2D params: fused Metal pop)."""
        return _core.nca_step(grid, params, self.config, rng_key)

    def rollout(self, grid: mx.array, params: mx.array, steps: int, rng_key: mx.array) -> mx.array:
        """Run ``steps`` iterations of the NCA update rule."""
        return _core.nca_rollout(grid, params, int(steps), self.config, rng_key)

    def rollout_trajectory(
        self,
        grid: mx.array,
        params: mx.array,
        steps: int,
        rng_key: mx.array,
        *,
        damage_step: int | None = None,
        damage_circle: tuple[float, float, float] | None = None,
    ) -> list[mx.array]:
        """Record every step of NCA morphogenesis (with optional mid-rollout circular damage!)."""
        cur = grid
        traj = [cur]
        k = rng_key
        for t in range(int(steps)):
            if damage_step is not None and t == damage_step and damage_circle is not None:
                cx, cy, rad = damage_circle
                cur = self.damage(cur, cx, cy, rad)
            k, sk = mx.random.split(k)
            cur = self.step(cur, params, sk)
            traj.append(cur)
        return traj

    def train_pool(
        self,
        target_rgba: mx.array,
        *,
        train_steps: int = 300,
        pool_size: int = 32,
        batch_size: int = 8,
        rollout_min: int = 24,
        rollout_max: int = 36,
        damage_count: int = 2,
        lr: float = 2e-3,
        seed: int = 0,
    ) -> tuple[mx.array, list[float]]:
        """Train a Growing & Self-Repairing NCA via Mordvintsev et al. (2020) sample-pool Adam + ``mx.grad``."""
        tgt = mx.astype(target_rgba, mx.float32)
        if tgt.ndim == 3:
            tgt = mx.expand_dims(tgt, 0)
        H, W, out_c = int(tgt.shape[1]), int(tgt.shape[2]), int(tgt.shape[3])

        rng_np = np.random.default_rng(seed)
        rk = mx.random.key(seed)
        rk, pk = mx.random.split(rk)
        params = self.init_params(pk, init_std=0.08, zero_output=True)
        m = mx.zeros_like(params)
        v = mx.zeros_like(params)

        seed_one = self.seed(1, H, W)
        pool = mx.repeat(seed_one, pool_size, axis=0)
        mx.eval(params, pool)

        losses: list[float] = []

        def loss_fn(p: mx.array, x0: mx.array, n_steps: int, step_key: mx.array) -> mx.array:
            y = self.rollout(x0, p, n_steps, step_key)
            return mx.mean(mx.square(y[:, :, :, :out_c] - tgt))

        val_and_grad = mx.value_and_grad(loss_fn)

        for step in range(1, int(train_steps) + 1):
            idxs = rng_np.choice(pool_size, size=batch_size, replace=False)
            x0 = pool[mx.array(idxs, dtype=mx.int32)]
            # Sort batch by current loss; replace worst slot with fresh seed (prevents pool drift!)
            cur_loss = mx.mean(mx.square(x0[:, :, :, :out_c] - tgt), axis=(1, 2, 3))
            mx.eval(cur_loss)
            order = np.ascontiguousarray(np.argsort(np.asarray(cur_loss))[::-1], dtype=np.int32)
            idxs = idxs[order]
            x0 = x0[mx.array(order)]

            # Always inject a clean seed at slot 0, and punch circular damage into slots 1..damage_count after warmup
            damage_warmup = max(25, int(train_steps) // 4)
            parts = [seed_one]
            for b in range(1, batch_size):
                cell = x0[b : b + 1]
                if b <= damage_count and step > damage_warmup:
                    cx = float(rng_np.uniform(W * 0.28, W * 0.72))
                    cy = float(rng_np.uniform(H * 0.28, H * 0.72))
                    rad = float(rng_np.uniform(min(H, W) * 0.14, min(H, W) * 0.26))
                    cell = self.damage(cell, cx, cy, rad)
                parts.append(cell)
            x_in = mx.concatenate(parts, axis=0)

            n_steps = int(rng_np.integers(rollout_min, rollout_max + 1))
            rk, sk = mx.random.split(rk)
            loss, grad = val_and_grad(params, x_in, n_steps, sk)
            # L2 gradient normalization (canonical Mordvintsev et al. 2020 stabilizer)
            g_norm = mx.sqrt(mx.sum(mx.square(grad)) + 1e-8)
            grad = grad / g_norm

            # Cosine-annealed Adam step
            lr_t = lr * (0.3 + 0.7 * 0.5 * (1.0 + np.cos(np.pi * step / train_steps)))
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * mx.square(grad)
            m_hat = m / (1.0 - 0.9**step)
            v_hat = v / (1.0 - 0.999**step)
            params = params - lr_t * m_hat / (mx.sqrt(v_hat) + 1e-8)

            # Write grown states back into sample pool
            grown_batch = self.rollout(x_in, params, n_steps, sk)
            mx.eval(params, m, v, loss, grown_batch)
            pool_np = np.asarray(pool)
            pool_np[idxs] = np.asarray(grown_batch)
            pool = mx.array(pool_np, dtype=mx.float32)
            losses.append(float(loss.item()))

        return params, losses


class CANEAT:
    """CA-NEAT: Evolving Variable-Topology NEAT Graphs as Local Cellular Automata Rules."""

    def __init__(
        self,
        channels: int = 4,
        popsize: int = 64,
        *,
        use_sobel: bool = True,
        fire_rate: float = 1.0,
        alive_threshold: float = 0.0,
        alpha_channel: int = 3,
        step_size: float = 0.25,
        wrap_boundary: bool = False,
        state_clamp: float = 4.0,
        allowed_activations: Sequence[str | _core.NeatActivation] = CPPN_BASIS_ACTIVATIONS,
        seed: int = 0,
        **neat_kwargs,
    ) -> None:
        cfg = _core.CaNeatConfig()
        cfg.channels = int(channels)
        cfg.use_sobel = bool(use_sobel)
        cfg.fire_rate = float(fire_rate)
        cfg.alive_threshold = float(alive_threshold)
        cfg.alpha_channel = int(alpha_channel)
        cfg.step_size = float(step_size)
        cfg.wrap_boundary = bool(wrap_boundary)
        cfg.state_clamp = float(state_clamp)
        self.config = cfg

        n_in = int(_core.ca_neat_input_dim(cfg))
        neat_kwargs.setdefault("hidden_activation", "tanh")
        neat_kwargs.setdefault("output_activation", "tanh")
        neat_kwargs.setdefault("activation_mutate_rate", 0.15)
        neat_kwargs.setdefault("add_node_rate", 0.08)
        neat_kwargs.setdefault("add_conn_rate", 0.12)
        self.neat = NEAT(
            num_inputs=n_in,
            num_outputs=cfg.channels,
            popsize=popsize,
            allowed_hidden_activations=allowed_activations,
            seed=seed,
            **neat_kwargs,
        )

    def ask(self) -> _core.NeatBatch:
        return self.neat.ask()

    def tell(self, fitness: mx.array) -> None:
        self.neat.tell(fitness)

    def seed(self, batch_size: int, height: int, width: int) -> mx.array:
        return _core.nca_seed_grid(
            batch_size, height, width, self.config.channels, self.config.alpha_channel
        )

    def step(self, grid: mx.array, batch: _core.NeatBatch, rng_key: mx.array) -> mx.array:
        return _core.ca_neat_step(grid, batch, self.config, rng_key)

    def rollout(self, grid: mx.array, batch: _core.NeatBatch, steps: int, rng_key: mx.array) -> mx.array:
        return _core.ca_neat_rollout(grid, batch, int(steps), self.config, rng_key)

    def rollout_genome(
        self,
        genome: _core.NeatGenome,
        height: int,
        width: int,
        steps: int,
        rng_key: mx.array,
    ) -> list[mx.array]:
        """Record developmental steps of a single evolved CA-NEAT genome."""
        batch = _core.neat_compile_batch([genome], self.neat.config)
        cur = self.seed(1, height, width)
        traj = [cur]
        k = rng_key
        for _ in range(int(steps)):
            k, sk = mx.random.split(k)
            cur = self.step(cur, batch, sk)
            traj.append(cur)
        return traj

    @property
    def best_genome(self) -> _core.NeatGenome:
        return self.neat.best_genome

    @property
    def best_fitness(self) -> float:
        return self.neat.best_fitness


class HyperNCA:
    """HyperNCA: Growing Developmental Neural Networks (Najarro, Sudhakaran, Glanois & Risi, 2022).

    Grows a 2D morphogenetic substrate ``(P, Gh, Gw, C)`` on Metal GPU via a shared NCA rule
    and decodes flat target MLP policy parameters ``(P, target_num_params)`` compatible with
    ``CartPole``, ``MazeRobot``, ``PlanarWalker``, ``OctopusArm``, ``CMAES``, ``OpenAIES``,
    and ``MAPElites``.
    """

    def __init__(
        self,
        target_layer_sizes: Sequence[int],
        *,
        grid_height: int = 8,
        grid_width: int = 8,
        channels: int = 8,
        hidden_dim: int = 24,
        dev_steps: int = 10,
        fire_rate: float = 1.0,
        alive_threshold: float = 0.0,
        step_size: float = 0.5,
        weight_scale: float = 1.2,
        coordinate_seed: bool = True,
    ) -> None:
        nca_cfg = _core.NcaConfig()
        nca_cfg.channels = int(channels)
        nca_cfg.hidden_dim = int(hidden_dim)
        nca_cfg.fire_rate = float(fire_rate)
        nca_cfg.alive_threshold = float(alive_threshold)
        nca_cfg.alpha_channel = -1 if alive_threshold <= 0.0 else min(3, int(channels) - 1)
        nca_cfg.step_size = float(step_size)
        nca_cfg.state_clamp = 6.0

        cfg = _core.HyperNcaConfig()
        cfg.nca = nca_cfg
        cfg.target_layer_sizes = [int(n) for n in target_layer_sizes]
        cfg.grid_height = int(grid_height)
        cfg.grid_width = int(grid_width)
        cfg.dev_steps = int(dev_steps)
        cfg.weight_scale = float(weight_scale)
        cfg.coordinate_seed = bool(coordinate_seed)

        self.config = cfg
        self.target_layer_sizes = list(cfg.target_layer_sizes)
        self.num_params = int(_core.hypernca_num_params(cfg))
        self.target_num_params = int(_core.mlp_num_params(cfg.target_layer_sizes))

    @property
    def compression_ratio(self) -> float:
        return float(self.target_num_params) / float(self.num_params)

    def decode(self, hyper_params: mx.array, rng_key: mx.array | None = None) -> mx.array:
        """Grow developmental substrates on Metal GPU and decode target MLP weights ``(P, target_num_params)``."""
        k = rng_key if rng_key is not None else mx.random.key(0)
        return _core.hypernca_decode(hyper_params, self.config, k)

    def develop_and_decode(
        self, hyper_params: mx.array, rng_key: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        """Return both decoded policy weights ``(P, target_num_params)`` and grown substrate ``(P, Gh, Gw, C)``."""
        k = rng_key if rng_key is not None else mx.random.key(0)
        return _core.hypernca_develop_and_decode(hyper_params, self.config, k)


__all__ = ["CANEAT", "HyperNCA", "NCA"]
