"""Adaptive ES-HyperNEAT (Risi & Stanley, 2012) & Evolvable Neural Turing Machines (2014/2016).

1. **AdaptiveESHyperNEAT** (Risi & Stanley, 2010 / 2012):
   Evolves a 7-output geometric CPPN via NEAT that simultaneously discovers:
   - Hidden neuron locations & sparse connectivity via adaptive quadtree subdivision
     (exact ES-HyperNEAT),
   - Per-synapse local ABCD Hebbian plasticity rules ``(A, B, C, D, eta)``, and
   - Spatially organized **neuromodulatory neurons** (`m_flag`) whose outputs gate
     synaptic plasticity in target regions of the substrate!

2. **EvolvedNTM & NeuralTuringMachine** (Graves et al., 2014; Greve, Jacobsen & Risi, 2016):
   Full external memory tape ``M_t (N x W)`` with exact Graves et al. content
   addressing, interpolation gating, 3-way circular shift convolution, sharpening,
   and erase/add memory updates — available both as:
   - **``EvolvedNTM``**: Neuroevolutionary controller trained on our fused single-dispatch
     Metal GPU NTM kernel via ``OpenAIES`` or ``CMAES``, and
   - **``NeuralTuringMachine(nn.Module)``**: Full differentiable MLX ``nn.Module`` NTM
     supporting both evolution AND ``nn.value_and_grad`` Adam training with full
     read/write head attention & memory tape traces!
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from mane import _core
from mane.strategies import CMAES, OpenAIES


# ============================================================================
# 1. Adaptive ES-HyperNEAT (Risi & Stanley, 2012)
# ============================================================================


class AdaptiveESHyperNEAT:
    """Adaptive ES-HyperNEAT: unified CPPN evolution of substrate geometry + neuromodulated plasticity."""

    def __init__(
        self,
        input_coords: mx.array | list[tuple[float, float]],
        output_coords: mx.array | list[tuple[float, float]],
        *,
        popsize: int = 64,
        initial_depth: int = 2,
        max_depth: int = 3,
        division_threshold: float = 0.04,
        variance_threshold: float = 0.04,
        band_threshold: float = 0.15,
        max_hidden_nodes: int = 20,
        max_conns: int = 180,
        mod_threshold: float = 0.20,
        lr_scale: float = 0.45,
        abcd_scale: float = 1.6,
        plasticity_enabled: bool = True,
        seed: int = 0,
    ) -> None:
        self.input_coords = mx.array(input_coords, dtype=mx.float32)
        self.output_coords = mx.array(output_coords, dtype=mx.float32)

        acfg = _core.AdaptiveESConfig()
        acfg.es.initial_depth = int(initial_depth)
        acfg.es.max_depth = int(max_depth)
        acfg.es.division_threshold = float(division_threshold)
        acfg.es.variance_threshold = float(variance_threshold)
        acfg.es.band_threshold = float(band_threshold)
        acfg.es.max_hidden_nodes = int(max_hidden_nodes)
        acfg.es.max_conns = int(max_conns)
        acfg.es.include_distance = True
        acfg.es.allow_direct_connections = False
        acfg.mod_threshold = float(mod_threshold)
        acfg.lr_scale = float(lr_scale) if plasticity_enabled else 0.0
        acfg.abcd_scale = float(abcd_scale) if plasticity_enabled else 0.0
        acfg.max_nodes = min(48, int(self.input_coords.shape[0] + self.output_coords.shape[0] + max_hidden_nodes))
        acfg.max_conns = int(max_conns)
        self.config = acfg

        # 5D geometric query (x1, y1, x2, y2, d) -> 7 outputs [w0, A, B, C, D, eta, mod_flag]
        ncfg = _core.NeatConfig()
        ncfg.num_inputs = 5
        ncfg.num_outputs = 7
        ncfg.popsize = int(popsize)
        ncfg.max_nodes = 48
        ncfg.max_conns = 192
        ncfg.hidden_activation = _core.NeatActivation.Tanh
        ncfg.output_activation = _core.NeatActivation.Tanh
        ncfg.allowed_hidden_activations = [
            _core.NeatActivation.Tanh,
            _core.NeatActivation.Gaussian,
            _core.NeatActivation.Sin,
            _core.NeatActivation.Abs,
            _core.NeatActivation.Identity,
        ]
        ncfg.activation_mutate_rate = 0.12
        ncfg.add_node_rate = 0.08
        ncfg.add_conn_rate = 0.12
        ncfg.target_species = max(3, min(8, popsize // 8))
        self.neat_config = ncfg
        self._state = _core.neat_init(ncfg, seed=int(seed))
        self._rng = mx.random.key(int(seed) + 404)

        self.best_cppn: _core.NeatGenome | None = None
        self.best_substrate: _core.AdaptiveESSubstrate | None = None
        self.best_fitness: float = -float("inf")
        self.history: list[dict[str, float]] = []

    @property
    def state(self) -> _core.NeatState:
        return self._state

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> tuple[_core.AdaptiveESBatch, list[_core.NeatGenome]]:
        cppns = list(self._state.population)
        batch = _core.adaptive_es_develop_batch(cppns, self.input_coords, self.output_coords, self.config)
        return batch, cppns

    def tell(self, fitness: mx.array) -> None:
        self._state = _core.neat_tell(self._state, mx.astype(fitness, mx.float32), self.neat_config)

    def develop(self, cppn: _core.NeatGenome, *, record_quadtree: bool = True) -> _core.AdaptiveESSubstrate:
        return _core.adaptive_es_develop_genome(
            cppn, self.input_coords, self.output_coords, self.config, record_quadtree=record_quadtree
        )

    def step_tmaze(
        self,
        *,
        num_lifetimes: int = 4,
        num_trials: int = 8,
        switch_trial: int = 4,
    ) -> dict[str, float]:
        self._rng, k = mx.random.split(self._rng)
        batch, cppns = self.ask()
        fits, sw_acc = _core.adaptive_es_tmaze_rollout(
            batch,
            k,
            num_lifetimes=int(num_lifetimes),
            num_trials=int(num_trials),
            switch_trial=int(switch_trial),
            weight_clamp=float(self.config.weight_clamp),
        )
        mx.eval(fits, sw_acc)
        idx = int(mx.argmax(fits).item())
        gen_best = float(fits[idx].item())
        gen_sw = float(sw_acc[idx].item())
        if gen_best > self.best_fitness:
            self.best_fitness = gen_best
            self.best_cppn = cppns[idx]
            self.best_substrate = self.develop(cppns[idx], record_quadtree=True)

        self.tell(fits)
        rec = {
            "generation": float(self.generation),
            "best_fitness": float(self.best_fitness),
            "gen_best_fitness": float(gen_best),
            "mean_fitness": float(mx.mean(fits).item()),
            "best_switch_acc": float(gen_sw),
            "best_hidden": float(self.best_substrate.num_hidden) if self.best_substrate else 0.0,
            "best_mod_neurons": float(sum(self.best_substrate.node_is_mod)) if self.best_substrate else 0.0,
            "best_edges": float(len(self.best_substrate.edges)) if self.best_substrate else 0.0,
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 2. Evolvable Neural Turing Machines (ENTM — Metal GPU + Differentiable MLX)
# ============================================================================


def make_copy_task_batch(
    batch_size: int,
    seq_len: int,
    bit_width: int = 3,
    *,
    seed: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Generate Graves et al. (2014) algorithmic Copy Task sequences.

    Format over ``T = 2 * seq_len + 1`` timesteps:
      - ``t = 0 .. seq_len - 1``: ``inputs[t] = [bits (bit_width), cue = 0.0]``, ``mask[t] = 0``
      - ``t = seq_len``:          ``inputs[t] = [zeros (bit_width), cue = 1.0]``, ``mask[t] = 0`` (recall delimiter!)
      - ``t = seq_len + 1 .. 2*seq_len``: ``inputs[t] = zeros``, ``targets[t] = bits[t - seq_len - 1]``, ``mask[t] = 1``
    """
    rng = np.random.default_rng(int(seed))
    T = 2 * int(seq_len) + 1
    I = int(bit_width) + 1
    O = int(bit_width)

    bits = rng.integers(0, 2, size=(batch_size, seq_len, O)).astype(np.float32)
    inputs = np.zeros((batch_size, T, I), dtype=np.float32)
    targets = np.zeros((batch_size, T, O), dtype=np.float32)
    mask = np.zeros((batch_size, T), dtype=np.float32)

    inputs[:, :seq_len, :O] = bits
    inputs[:, seq_len, O] = 1.0  # Delimiter / start-recall cue!
    targets[:, seq_len + 1 :, :] = bits
    mask[:, seq_len + 1 :] = 1.0
    return mx.array(inputs), mx.array(targets), mx.array(mask)


class EvolvedNTM:
    """Neuroevolutionary Neural Turing Machine backed by MANE's fused Metal GPU NTM kernel."""

    def __init__(
        self,
        *,
        bit_width: int = 3,
        hidden_dim: int = 16,
        mem_slots: int = 12,
        mem_width: int = 4,
        optimizer: str = "openai_es",
        popsize: int = 128,
        sigma: float = 0.18,
        lr: float = 0.04,
        seed: int = 0,
    ) -> None:
        cfg = _core.NtmConfig()
        cfg.input_dim = int(bit_width) + 1
        cfg.output_dim = int(bit_width)
        cfg.hidden_dim = int(hidden_dim)
        cfg.mem_slots = int(mem_slots)
        cfg.mem_width = int(mem_width)
        self.config = cfg
        self.num_params = int(_core.ntm_num_params(cfg))

        if optimizer == "cma_es":
            self.strategy = CMAES(num_dims=self.num_params, popsize=int(popsize), sigma=float(sigma), seed=int(seed))
        else:
            self.strategy = OpenAIES(
                num_dims=self.num_params, popsize=int(popsize), sigma=float(sigma), lr=float(lr), seed=int(seed)
            )
        self.best_params: mx.array = self.strategy.mean
        self.best_acc: float = 0.0
        self.history: list[dict[str, float]] = []

    @property
    def params(self) -> mx.array:
        return self.strategy.mean

    def step_copy(
        self,
        inputs: mx.array,
        targets: mx.array,
        mask: mx.array,
    ) -> dict[str, float]:
        pop = self.strategy.ask()
        fits, accs = _core.ntm_copy_rollout(pop, self.config, inputs, targets, mask)
        self.strategy.tell(pop, fits)
        mx.eval(self.strategy.state, fits, accs)
        idx = int(mx.argmax(fits).item())
        gen_acc = float(accs[idx].item())
        if gen_acc >= self.best_acc:
            self.best_acc = gen_acc
            self.best_params = mx.array(pop[idx])

        rec = {
            "generation": float(self.strategy.generation),
            "best_mse": float(-mx.max(fits).item()),
            "mean_mse": float(-mx.mean(fits).item()),
            "best_acc": float(gen_acc),
            "mean_acc": float(mx.mean(accs).item()),
        }
        self.history.append(rec)
        return rec

    def record(
        self,
        input_seq: mx.array,
        target_seq: mx.array,
        mask_seq: mx.array,
        *,
        use_mean: bool = True,
    ) -> _core.NtmEpisodeTrace:
        p = self.strategy.mean if use_mean else self.best_params
        return _core.ntm_copy_record(p, self.config, input_seq, target_seq, mask_seq)


class NeuralTuringMachine(nn.Module):
    """Differentiable MLX ``nn.Module`` Neural Turing Machine (Graves et al., 2014).

    Implements exact content similarity + interpolation gate + 3-way circular shift
    convolution + sharpening + erase/add external memory tape updates in pure MLX,
    trainable via ``nn.value_and_grad`` + Adam OR neuroevolution (``mane.Policy``)!
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 32,
        mem_slots: int = 12,
        mem_width: int = 6,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.mem_slots = int(mem_slots)
        self.mem_width = int(mem_width)

        self.ctrl = nn.Linear(self.input_dim + self.mem_width + self.hidden_dim, self.hidden_dim)
        self.read_head = nn.Linear(self.hidden_dim, self.mem_width + 6)
        self.write_head = nn.Linear(self.hidden_dim, 3 * self.mem_width + 6)
        self.out_head = nn.Linear(self.hidden_dim + self.mem_width, self.output_dim)

    def _address(self, raw: mx.array, mem: mx.array, w_prev: mx.array) -> mx.array:
        # raw: (B, W + 6), mem: (B, N, W), w_prev: (B, N)
        W = self.mem_width
        k = raw[:, :W]
        beta = nn.softplus(raw[:, W : W + 1])
        gate = mx.sigmoid(raw[:, W + 1 : W + 2])
        shift = mx.softmax(raw[:, W + 2 : W + 5], axis=-1)  # (B, 3) -> [-1, 0, +1]
        gamma = 1.0 + mx.minimum(nn.softplus(raw[:, W + 5 : W + 6]), 5.0)

        # 1. Cosine similarity content addressing
        k_norm = mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)  # (B, 1)
        m_norm = mx.sqrt(mx.sum(mem * mem, axis=-1) + 1e-6)  # (B, N)
        dot = mx.sum(mem * k[:, None, :], axis=-1)  # (B, N)
        sim = beta * (dot / (k_norm * m_norm + 1e-6))
        w_c = mx.softmax(mx.clip(sim, -20.0, 20.0), axis=-1)

        # 2. Interpolation gate
        w_g = gate * w_c + (1.0 - gate) * w_prev

        # 3. 3-way circular shift convolution
        w_left = mx.roll(w_g, shift=-1, axis=-1)
        w_right = mx.roll(w_g, shift=+1, axis=-1)
        w_tilde = shift[:, 0:1] * w_left + shift[:, 1:2] * w_g + shift[:, 2:3] * w_right

        # 4. Sharpening
        w_pow = mx.power(mx.maximum(w_tilde, 1e-7), gamma)
        return w_pow / (mx.sum(w_pow, axis=-1, keepdims=True) + 1e-8)

    def forward_with_trace(
        self, x_seq: mx.array
    ) -> tuple[mx.array, dict[str, mx.array]]:
        # x_seq: (B, T, input_dim)
        B, T, _ = x_seq.shape
        N, W, H = self.mem_slots, self.mem_width, self.hidden_dim

        mem = mx.zeros((B, N, W), dtype=x_seq.dtype)
        h = mx.zeros((B, H), dtype=x_seq.dtype)
        r = mx.zeros((B, W), dtype=x_seq.dtype)
        w0 = np.zeros((B, N), dtype=np.float32)
        w0[:, 0] = 1.0
        wr = mx.array(w0)
        ww = mx.array(w0)

        outs, wr_hist, ww_hist, mem_hist = [], [], [], [mem]
        for t in range(T):
            ctrl_in = mx.concatenate([x_seq[:, t, :], r, h], axis=-1)
            h = mx.tanh(self.ctrl(ctrl_in))

            # Write head
            w_raw = self.write_head(h)
            ww = self._address(w_raw[:, : W + 6], mem, ww)
            erase = mx.sigmoid(w_raw[:, W + 6 : 2 * W + 6])
            add = mx.tanh(w_raw[:, 2 * W + 6 : 3 * W + 6])
            mem = mem * (1.0 - ww[:, :, None] * erase[:, None, :]) + ww[:, :, None] * add[:, None, :]
            mem = mx.clip(mem, -4.0, 4.0)

            # Read head
            r_raw = self.read_head(h)
            wr = self._address(r_raw, mem, wr)
            r = mx.sum(wr[:, :, None] * mem, axis=1)

            logits = self.out_head(mx.concatenate([h, r], axis=-1))
            outs.append(logits)
            wr_hist.append(wr)
            ww_hist.append(ww)
            mem_hist.append(mem)

        return mx.stack(outs, axis=1), {
            "read_weights": mx.stack(wr_hist, axis=1),
            "write_weights": mx.stack(ww_hist, axis=1),
            "memory_hist": mx.stack(mem_hist, axis=1),
        }

    def __call__(self, x_seq: mx.array) -> mx.array:
        logits, _ = self.forward_with_trace(x_seq)
        return logits


def train_ntm_copy(
    model: NeuralTuringMachine,
    *,
    bit_width: int = 3,
    min_len: int = 2,
    max_len: int = 5,
    steps: int = 350,
    batch_size: int = 24,
    lr: float = 5e-3,
    seed: int = 0,
) -> list[dict[str, float]]:
    """Train a differentiable MLX ``NeuralTuringMachine`` on variable-length Copy tasks."""
    opt = optim.Adam(learning_rate=float(lr))
    rng = np.random.default_rng(int(seed))

    def _loss_fn(m: NeuralTuringMachine, x: mx.array, y: mx.array, msk: mx.array) -> mx.array:
        logits = m(x)
        bce = nn.losses.binary_cross_entropy(logits, y, with_logits=True, reduction="none")
        masked = mx.sum(bce * msk[:, :, None]) / mx.maximum(mx.sum(msk) * float(bit_width), 1.0)
        return masked

    vag = nn.value_and_grad(model, _loss_fn)
    hist: list[dict[str, float]] = []
    for st in range(1, int(steps) + 1):
        seq_len = int(rng.integers(min_len, max_len + 1))
        xb, yb, mb = make_copy_task_batch(batch_size, seq_len, bit_width=bit_width, seed=seed + st * 17)
        loss, grads = vag(model, xb, yb, mb)
        grads = optim.clip_grad_norm(grads, max_norm=3.0)[0]
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if st % 10 == 0 or st == 1 or st == steps:
            logits = model(xb)
            preds = (mx.sigmoid(logits) > 0.5).astype(mx.float32)
            acc = float((mx.sum((preds == yb).astype(mx.float32) * mb[:, :, None]) / (mx.sum(mb) * float(bit_width))).item())
            hist.append({"step": float(st), "loss": float(loss.item()), "acc": acc})
    return hist
