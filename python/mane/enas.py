"""Chapter 10 Evolutionary Neural Architecture Search (ENAS) suite for MANE.

Implements five publication-grade ENAS algorithms backed by MANE's C++20 core
and trained natively on Apple Silicon Metal GPU with MLX autodiff:

1. **BackpropNEAT** (`BackpropNEAT`, `BackpropNeatModule`):
   Combines NEAT structural speciation (`add_node`, `add_conn`, global innovations)
   with MLX ``mx.value_and_grad`` + Adam weight training (both **Lamarckian**
   and **Baldwinian** inheritance).
2. **Evolved RNNs & LSTMs** (`RecurrentNAS`, `EvolvedRecurrentCell`, `EvolvedSequenceModel`):
   Rawal & Miikkulainen (2018) / LSTM-NEAT — evolves gated recurrent computation
   DAGs over ``(x_t, h_{t-1}, c_{t-1})`` and trains them with BPTT in MLX.
3. **AmoebaNet** (`AmoebaNet`, `AmoebaMLXModel`):
   Real et al. (2019, AAAI) Regularized / Aging Evolution (FIFO queue evicting
   the oldest individual) searching NASNet-style Normal & Reduction 2D CNN cells.
4. **Multi-Objective NAS** (`MultiObjectiveNAS`):
   NSGA-Net style (Lu et al., 2019 GECCO) exact M-objective NSGA-II over
   AmoebaNet cells balancing ``(accuracy, -log10(params))`` with exact 2D Hypervolume.
5. **Multitask Soft-Ordering NAS** (`MultitaskNAS`, `SoftOrderMLXModel`):
   Meyerson & Miikkulainen (2018, ICLR) — evolves a shared pool of reusable
   modules and per-task depth-wise soft layer-ordering routing tensors ``S[t, d, m]``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from mane import _core


def _count_mlx_params(module: nn.Module) -> int:
    return sum(int(v.size) for _, v in tree_flatten(module.parameters()))


# ============================================================================
# 1. Backprop NEAT (Topology Evolution + MLX Autodiff Weight Training)
# ============================================================================


def _apply_neat_act(x: mx.array, act: _core.NeatActivation) -> mx.array:
    if act == _core.NeatActivation.Identity:
        return x
    if act == _core.NeatActivation.Tanh:
        return mx.tanh(x)
    if act == _core.NeatActivation.Sigmoid:
        return mx.sigmoid(4.9 * x)
    if act == _core.NeatActivation.ReLU:
        return nn.relu(x)
    if act == _core.NeatActivation.Sin:
        return mx.sin(math.pi * x)
    if act == _core.NeatActivation.Gaussian:
        return mx.exp(-(x * x))
    if act == _core.NeatActivation.Abs:
        return mx.abs(x)
    if act == _core.NeatActivation.Cos:
        return mx.cos(math.pi * x)
    if act == _core.NeatActivation.Square:
        return mx.clip(x * x, 0.0, 16.0)
    if act == _core.NeatActivation.Hat:
        return mx.maximum(0.0, 1.0 - mx.abs(x))
    return mx.tanh(x)


class BackpropNeatModule(nn.Module):
    """Differentiable MLX ``nn.Module`` compiled from any variable-topology ``NeatGenome``.

    Every enabled connection weight and non-input node bias becomes a trainable
    MLX parameter updated by ``nn.value_and_grad`` + Adam, and can be written
    back into the C++20 ``NeatGenome`` via :meth:`export_genome` (Lamarckian).
    """

    def __init__(self, genome: _core.NeatGenome) -> None:
        super().__init__()
        self.genome = genome
        nodes = list(genome.nodes)
        conns = list(genome.connections)

        self._input_ids = [n.id for n in nodes if n.type == _core.NeatNodeType.Input]
        self._output_ids = [n.id for n in nodes if n.type == _core.NeatNodeType.Output]
        self._node_map = {n.id: n for n in nodes}

        # Deterministic parameter indexing matching neat_get_trainable_params / neat_set_trainable_params
        enabled_conns = [c for c in conns if c.enabled]
        non_input_nodes = [n for n in nodes if n.type != _core.NeatNodeType.Input]
        self._bias_index = {n.id: i for i, n in enumerate(non_input_nodes)}

        # Build incoming adjacency with parameter index into self.edge_weights
        incoming: dict[int, list[tuple[int, int]]] = {n.id: [] for n in nodes}
        indeg: dict[int, int] = {n.id: 0 for n in nodes}
        adj: dict[int, list[int]] = {n.id: [] for n in nodes}
        for e_idx, c in enumerate(enabled_conns):
            if c.in_node in incoming and c.out_node in incoming:
                incoming[c.out_node].append((c.in_node, e_idx))
                adj[c.in_node].append(c.out_node)
                indeg[c.out_node] += 1

        # Kahn topological order over node IDs
        q = deque([nid for nid, d in indeg.items() if d == 0])
        order: list[int] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        seen = set(order)
        for n in nodes:
            if n.id not in seen:
                order.append(n.id)

        self._eval_order = [nid for nid in order if self._node_map[nid].type != _core.NeatNodeType.Input]
        self._incoming = incoming
        self._num_edges = len(enabled_conns)
        self._num_biases = len(non_input_nodes)

        w_init = [float(c.weight) for c in enabled_conns] if enabled_conns else [0.0]
        b_init = [float(n.bias) for n in non_input_nodes] if non_input_nodes else [0.0]
        self.edge_weights = mx.array(w_init, dtype=mx.float32)
        self.node_biases = mx.array(b_init, dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, num_inputs)
        vals: dict[int, mx.array] = {}
        for i, nid in enumerate(self._input_ids):
            vals[nid] = x[:, i]

        zeros = mx.zeros((x.shape[0],), dtype=x.dtype)
        for nid in self._eval_order:
            acc = zeros + self.node_biases[self._bias_index[nid]]
            for src_id, e_idx in self._incoming[nid]:
                if src_id in vals:
                    acc = acc + vals[src_id] * self.edge_weights[e_idx]
            vals[nid] = _apply_neat_act(acc, self._node_map[nid].activation)

        outs = [vals.get(nid, zeros) for nid in self._output_ids]
        return mx.stack(outs, axis=-1)

    def export_genome(self, clamp_val: float = 8.0) -> _core.NeatGenome:
        mx.eval(self.edge_weights, self.node_biases)
        w = [float(v) for v in np.asarray(self.edge_weights)[: self._num_edges]]
        b = [float(v) for v in np.asarray(self.node_biases)[: self._num_biases]]
        return _core.neat_set_trainable_params(self.genome, w, b, clamp_val=float(clamp_val))


class BackpropNEAT:
    """Backprop NEAT: NEAT structural evolution + MLX Adam inner-loop backpropagation.

    Supports both **Lamarckian** (trained weights inherited by offspring) and
    **Baldwinian** (trained weights used for fitness evaluation only) modes.
    """

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        *,
        popsize: int = 24,
        hidden_activation: _core.NeatActivation = _core.NeatActivation.Tanh,
        output_activation: _core.NeatActivation = _core.NeatActivation.Identity,
        allowed_hidden_activations: Sequence[_core.NeatActivation] | None = None,
        add_node_rate: float = 0.12,
        add_conn_rate: float = 0.18,
        lamarckian: bool = True,
        complexity_penalty: float = 0.0025,
        seed: int = 0,
    ) -> None:
        cfg = _core.NeatConfig()
        cfg.num_inputs = int(num_inputs)
        cfg.num_outputs = int(num_outputs)
        cfg.popsize = int(popsize)
        cfg.hidden_activation = hidden_activation
        cfg.output_activation = output_activation
        if allowed_hidden_activations is not None:
            cfg.allowed_hidden_activations = list(allowed_hidden_activations)
            cfg.activation_mutate_rate = 0.15
        cfg.add_node_rate = float(add_node_rate)
        cfg.add_conn_rate = float(add_conn_rate)
        cfg.weight_mutate_rate = 0.55 if lamarckian else 0.80
        cfg.weight_mutate_power = 0.25 if lamarckian else 0.45
        cfg.target_species = max(2, min(5, popsize // 5))
        self.config = cfg
        self.lamarckian = bool(lamarckian)
        self.complexity_penalty = float(complexity_penalty)
        self._state = _core.neat_init(cfg, seed=int(seed))
        self.best_genome: _core.NeatGenome | None = None
        self.best_module: BackpropNeatModule | None = None
        self.best_fitness: float = -float("inf")
        self.best_accuracy: float = 0.0
        self.history: list[dict[str, float]] = []

    @property
    def state(self) -> _core.NeatState:
        return self._state

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> list[_core.NeatGenome]:
        return list(self._state.population)

    def train_genome(
        self,
        genome: _core.NeatGenome,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        task: str = "classification",
        epochs: int = 25,
        lr: float = 0.06,
        weight_decay: float = 1e-4,
    ) -> tuple[BackpropNeatModule, float, float]:
        model = BackpropNeatModule(genome)
        opt = optim.Adam(learning_rate=float(lr))

        def loss_fn(m: BackpropNeatModule, x: mx.array, y: mx.array) -> mx.array:
            logits = m(x)
            if task == "regression":
                base = mx.mean((logits - y) ** 2)
            elif logits.shape[-1] == 1:
                base = mx.mean(nn.losses.binary_cross_entropy(logits.squeeze(-1), y.astype(mx.float32), with_logits=True))
            else:
                base = mx.mean(nn.losses.cross_entropy(logits, y.astype(mx.int32)))
            if weight_decay > 0.0:
                reg = weight_decay * (mx.mean(m.edge_weights ** 2) + mx.mean(m.node_biases ** 2))
                return base + reg
            return base

        value_and_grad = nn.value_and_grad(model, loss_fn)
        for _ in range(int(epochs)):
            loss, grads = value_and_grad(model, X_train, y_train)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)

        val_logits = model(X_val)
        if task == "regression":
            val_loss = float(mx.mean((val_logits - y_val) ** 2).item())
            metric = -val_loss
            fitness = metric - self.complexity_penalty * float(genome.num_enabled_connections)
        else:
            if val_logits.shape[-1] == 1:
                preds = (val_logits.squeeze(-1) > 0.0).astype(mx.int32)
            else:
                preds = mx.argmax(val_logits, axis=-1).astype(mx.int32)
            acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
            # Blend accuracy with smooth negative loss so evolution breaks ties cleanly
            vloss = float(loss_fn(model, X_val, y_val).item())
            metric = acc
            fitness = acc - 0.12 * min(3.0, vloss) - self.complexity_penalty * float(genome.num_enabled_connections)
        return model, float(fitness), float(metric)

    def step(
        self,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        task: str = "classification",
        epochs: int = 25,
        lr: float = 0.06,
    ) -> dict[str, float]:
        genomes = self.ask()
        trained_genomes: list[_core.NeatGenome] = []
        fitnesses: list[float] = []
        metrics: list[float] = []

        for g in genomes:
            mod, fit, met = self.train_genome(
                g, X_train, y_train, X_val, y_val, task=task, epochs=epochs, lr=lr
            )
            g_out = mod.export_genome() if self.lamarckian else g
            trained_genomes.append(g_out)
            fitnesses.append(fit)
            metrics.append(met)
            if fit > self.best_fitness:
                self.best_fitness = fit
                self.best_accuracy = met
                self.best_genome = mod.export_genome()
                self.best_module = mod

        if self.lamarckian:
            self._state = _core.neat_with_population(self._state, trained_genomes)
        self._state = _core.neat_tell(self._state, mx.array(fitnesses, dtype=mx.float32), self.config)

        rec = {
            "generation": float(self.generation),
            "best_fitness": float(self.best_fitness),
            "gen_best_fitness": float(max(fitnesses)),
            "best_accuracy": float(self.best_accuracy),
            "gen_best_accuracy": float(max(metrics)),
            "mean_hidden": float(np.mean([g.num_hidden for g in genomes])),
            "mean_conns": float(np.mean([g.num_enabled_connections for g in genomes])),
            "best_hidden": float(self.best_genome.num_hidden) if self.best_genome is not None else 0.0,
            "best_conns": float(self.best_genome.num_enabled_connections) if self.best_genome is not None else 0.0,
            "num_species": float(self._state.num_species),
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 2. Evolved RNNs & LSTMs (Rawal & Miikkulainen 2018 / LSTM-NEAT)
# ============================================================================


class EvolvedRecurrentCell(nn.Module):
    """Differentiable MLX recurrent cell compiled directly from an ``RnnCellGenome`` DAG.

    Each non-input node evaluates its evolved gating/activation operator over
    trainable linear projections of incoming edges, updating ``(h_t, c_t)`` at
    every sequence step with full MLX BPTT gradients.
    """

    def __init__(self, genome: _core.RnnCellGenome, input_dim: int) -> None:
        super().__init__()
        self.genome = genome
        self.hidden_size = int(genome.hidden_size)
        self.input_dim = int(input_dim)
        self.in_proj = nn.Linear(self.input_dim, self.hidden_size)

        nodes = list(genome.nodes)
        self._nodes = {n.id: n for n in nodes}
        topo_indices = list(_core.rnn_cell_topo_order(genome))
        self._eval_ids = [nodes[idx].id for idx in topo_indices if not nodes[idx].is_input]

        self._id_x = next((n.id for n in nodes if n.op == _core.RnnNodeOp.InputX), 0)
        self._id_h = next((n.id for n in nodes if n.op == _core.RnnNodeOp.InputH), 1)
        self._id_c = next((n.id for n in nodes if n.op == _core.RnnNodeOp.InputC), 2)
        self._out_h_id = next((n.id for n in nodes if n.is_output_h), self._eval_ids[-1])
        self._out_c_id = next((n.id for n in nodes if n.is_output_c), self._out_h_id)

        incoming: dict[int, list[int]] = {n.id: [] for n in nodes}
        for e in genome.edges:
            if e.enabled and e.in_node in incoming and e.out_node in incoming:
                incoming[e.out_node].append(e.in_node)
        self._incoming = incoming

        # Trainable projections per internal node (affine ops get Linear maps; pure Mul/Sub stay crisp gates!)
        projs: dict[str, nn.Module] = {}
        norms: dict[str, nn.Module] = {}
        blend_logits: dict[str, mx.array] = {}
        H = self.hidden_size
        for nid in self._eval_ids:
            op = self._nodes[nid].op
            srcs = incoming[nid]
            if op in (
                _core.RnnNodeOp.Tanh,
                _core.RnnNodeOp.Sigmoid,
                _core.RnnNodeOp.ReLU,
                _core.RnnNodeOp.SiLU,
                _core.RnnNodeOp.Add,
            ):
                k = max(1, len(srcs))
                projs[f"p_{nid}"] = nn.Linear(k * H, H)
            elif op == _core.RnnNodeOp.Blend:
                blend_logits[f"b_{nid}"] = mx.zeros((H,), dtype=mx.float32)
            norms[f"ln_{nid}"] = nn.LayerNorm(H)

        self.projs = projs
        self.norms = norms
        self.blend_logits = blend_logits

    def step(self, x_t: mx.array, h_prev: mx.array, c_prev: mx.array) -> tuple[mx.array, mx.array]:
        vals: dict[int, mx.array] = {
            self._id_x: self.in_proj(x_t),
            self._id_h: h_prev,
            self._id_c: c_prev,
        }
        for nid in self._eval_ids:
            op = self._nodes[nid].op
            srcs = [vals[s] for s in self._incoming[nid] if s in vals]
            if not srcs:
                srcs = [h_prev]

            if op == _core.RnnNodeOp.Mul:
                out = srcs[0]
                for s in srcs[1:]:
                    out = out * s
            elif op == _core.RnnNodeOp.Sub:
                out = srcs[0] - srcs[1] if len(srcs) >= 2 else (1.0 - srcs[0])
            elif op == _core.RnnNodeOp.Blend:
                if len(srcs) >= 3:
                    # 3-input GRU-style convex blend: g * a + (1 - g) * b
                    g = mx.sigmoid(srcs[0])
                    out = g * srcs[1] + (1.0 - g) * srcs[2]
                elif len(srcs) == 2:
                    g = mx.sigmoid(self.blend_logits[f"b_{nid}"])
                    out = g * srcs[0] + (1.0 - g) * srcs[1]
                else:
                    out = srcs[0]
            else:
                cat = mx.concatenate(srcs, axis=-1) if len(srcs) > 1 else srcs[0]
                z = self.projs[f"p_{nid}"](cat)
                if op == _core.RnnNodeOp.Add:
                    out = z
                elif op == _core.RnnNodeOp.Tanh:
                    out = mx.tanh(z)
                elif op == _core.RnnNodeOp.Sigmoid:
                    out = mx.sigmoid(z)
                elif op == _core.RnnNodeOp.ReLU:
                    out = nn.relu(z)
                elif op == _core.RnnNodeOp.SiLU:
                    out = nn.silu(z)
                else:
                    out = mx.tanh(z)

            # Stabilize deep evolved DAGs with mild clipping/norm
            vals[nid] = mx.clip(out, -8.0, 8.0)

        h_new = vals.get(self._out_h_id, h_prev)
        c_new = vals.get(self._out_c_id, c_prev)
        return h_new, c_new

    def __call__(self, x_seq: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        # x_seq: (B, T, input_dim) -> outputs (B, T, H), (h_T, c_T)
        B, T, _ = x_seq.shape
        h = mx.zeros((B, self.hidden_size), dtype=x_seq.dtype)
        c = mx.zeros((B, self.hidden_size), dtype=x_seq.dtype)
        outs: list[mx.array] = []
        for t in range(T):
            h, c = self.step(x_seq[:, t, :], h, c)
            outs.append(h)
        return mx.stack(outs, axis=1), (h, c)


class EvolvedSequenceModel(nn.Module):
    """Sequence-to-sequence or sequence-to-one predictor powered by an ``EvolvedRecurrentCell``."""

    def __init__(
        self,
        genome: _core.RnnCellGenome,
        input_dim: int,
        output_dim: int,
        *,
        seq_to_seq: bool = True,
    ) -> None:
        super().__init__()
        self.cell = EvolvedRecurrentCell(genome, input_dim)
        self.head = nn.Linear(int(genome.hidden_size), int(output_dim))
        self.seq_to_seq = bool(seq_to_seq)

    def __call__(self, x_seq: mx.array) -> mx.array:
        hs, (h_last, _) = self.cell(x_seq)
        return self.head(hs) if self.seq_to_seq else self.head(h_last)


class RecurrentNAS:
    """Evolutionary NAS for custom RNN / LSTM recurrent cell DAGs (Rawal & Miikkulainen, 2018)."""

    def __init__(
        self,
        *,
        popsize: int = 12,
        hidden_size: int = 24,
        max_nodes: int = 14,
        tournament_size: int = 3,
        elitism: int = 2,
        seed: int = 0,
    ) -> None:
        cfg = _core.RnnNasConfig()
        cfg.popsize = int(popsize)
        cfg.hidden_size = int(hidden_size)
        cfg.max_nodes = int(max_nodes)
        cfg.tournament_size = int(tournament_size)
        cfg.elitism = int(elitism)
        self.config = cfg
        self._state = _core.rnn_nas_init(cfg, seed=int(seed))
        self.best_model: EvolvedSequenceModel | None = None
        self.best_genome: _core.RnnCellGenome | None = None
        self.best_fitness: float = -float("inf")
        self.history: list[dict[str, float]] = []

    @property
    def state(self) -> _core.RnnNasState:
        return self._state

    @property
    def generation(self) -> int:
        return int(self._state.generation)

    def ask(self) -> list[_core.RnnCellGenome]:
        return list(_core.rnn_nas_ask(self._state))

    @staticmethod
    def train_cell(
        genome: _core.RnnCellGenome,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        seq_to_seq: bool = True,
        epochs: int = 30,
        lr_override: float | None = None,
    ) -> tuple[EvolvedSequenceModel, float]:
        input_dim = int(X_train.shape[-1])
        output_dim = int(y_train.shape[-1]) if y_train.ndim >= 2 else 1
        model = EvolvedSequenceModel(genome, input_dim, output_dim, seq_to_seq=seq_to_seq)
        lr = float(lr_override) if lr_override is not None else float(genome.learning_rate)
        opt = optim.Adam(learning_rate=lr)

        def loss_fn(m: EvolvedSequenceModel, x: mx.array, y: mx.array) -> mx.array:
            pred = m(x)
            if pred.shape != y.shape:
                pred = pred.reshape(y.shape)
            return mx.mean((pred - y) ** 2)

        vag = nn.value_and_grad(model, loss_fn)
        for _ in range(int(epochs)):
            loss, grads = vag(model, X_train, y_train)
            # Clip gradients for BPTT stability across arbitrary evolved DAGs
            grads = optim.clip_grad_norm(grads, max_norm=2.0)[0]
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)

        val_mse = float(loss_fn(model, X_val, y_val).item())
        if not math.isfinite(val_mse):
            val_mse = 1e3
        return model, float(val_mse)

    def step(
        self,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        seq_to_seq: bool = True,
        epochs: int = 30,
    ) -> dict[str, float]:
        genomes = self.ask()
        fitnesses: list[float] = []
        mses: list[float] = []
        for g in genomes:
            mod, mse = self.train_cell(
                g, X_train, y_train, X_val, y_val, seq_to_seq=seq_to_seq, epochs=epochs
            )
            fit = -mse
            fitnesses.append(fit)
            mses.append(mse)
            if fit > self.best_fitness:
                self.best_fitness = fit
                self.best_genome = g
                self.best_model = mod

        self._state = _core.rnn_nas_tell(self._state, fitnesses, self.config)
        rec = {
            "generation": float(self.generation),
            "best_mse": float(-self.best_fitness),
            "gen_best_mse": float(min(mses)),
            "mean_mse": float(np.mean(mses)),
            "best_nodes": float(len(self.best_genome.nodes)) if self.best_genome is not None else 0.0,
            "best_gates": float(self.best_genome.num_gates) if self.best_genome is not None else 0.0,
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 3. AmoebaNet — Regularized / Aging Evolution (Real et al., 2019 AAAI)
# ============================================================================


class _AmoebaOpModule(nn.Module):
    """Single NASNet / AmoebaNet cell primitive operating on NHWC feature maps."""

    def __init__(self, op: _core.AmoebaOp, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.op = op
        self.stride = int(stride)
        c = int(channels)
        if op == _core.AmoebaOp.SepConv3x3:
            self.dw = nn.Conv2d(c, c, kernel_size=3, stride=stride, padding=1, groups=c)
            self.pw = nn.Conv2d(c, c, kernel_size=1)
            self.norm = nn.LayerNorm(c)
        elif op == _core.AmoebaOp.SepConv5x5:
            self.dw = nn.Conv2d(c, c, kernel_size=5, stride=stride, padding=2, groups=c)
            self.pw = nn.Conv2d(c, c, kernel_size=1)
            self.norm = nn.LayerNorm(c)
        elif op == _core.AmoebaOp.DilConv3x3:
            self.dw = nn.Conv2d(c, c, kernel_size=3, stride=stride, padding=2, dilation=2, groups=c)
            self.pw = nn.Conv2d(c, c, kernel_size=1)
            self.norm = nn.LayerNorm(c)
        elif op == _core.AmoebaOp.Conv1x1:
            self.conv = nn.Conv2d(c, c, kernel_size=1, stride=stride)
            self.norm = nn.LayerNorm(c)
        elif op == _core.AmoebaOp.AvgPool3x3:
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        elif op == _core.AmoebaOp.MaxPool3x3:
            self.pool = nn.MaxPool2d(kernel_size=3, stride=stride, padding=1)
        elif op == _core.AmoebaOp.Identity and stride > 1:
            self.down = nn.Conv2d(c, c, kernel_size=1, stride=stride, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        op = self.op
        if op == _core.AmoebaOp.Zero:
            if self.stride > 1:
                return mx.zeros_like(x[:, :: self.stride, :: self.stride, :])
            return mx.zeros_like(x)
        if op == _core.AmoebaOp.Identity:
            return self.down(x) if self.stride > 1 else x
        if op in (_core.AmoebaOp.SepConv3x3, _core.AmoebaOp.SepConv5x5, _core.AmoebaOp.DilConv3x3):
            h = nn.silu(self.dw(x))
            return nn.silu(self.norm(self.pw(h)))
        if op == _core.AmoebaOp.Conv1x1:
            return nn.silu(self.norm(self.conv(x)))
        return self.pool(x)


class _AmoebaCell(nn.Module):
    """Normal or Reduction NASNet/AmoebaNet cell over ``B`` pairwise blocks."""

    def __init__(
        self,
        blocks: Sequence[_core.AmoebaBlock],
        c_prev_prev: int,
        c_prev: int,
        channels: int,
        *,
        reduction: bool = False,
        prev_was_reduction: bool = False,
    ) -> None:
        super().__init__()
        self.reduction = bool(reduction)
        self.blocks_meta = list(blocks)

        self.prep0 = nn.Conv2d(c_prev_prev, channels, kernel_size=1, stride=(2 if prev_was_reduction else 1))
        self.prep1 = nn.Conv2d(c_prev, channels, kernel_size=1, stride=1)

        ops: dict[str, nn.Module] = {}
        for bi, blk in enumerate(self.blocks_meta):
            s1 = 2 if (reduction and blk.in1 < 2) else 1
            s2 = 2 if (reduction and blk.in2 < 2) else 1
            ops[f"b{bi}_1"] = _AmoebaOpModule(blk.op1, channels, stride=s1)
            ops[f"b{bi}_2"] = _AmoebaOpModule(blk.op2, channels, stride=s2)
        self.ops = ops
        self.out_norm = nn.LayerNorm(channels)

    def __call__(self, s0: mx.array, s1: mx.array) -> mx.array:
        h0 = nn.silu(self.prep0(s0))
        h1 = nn.silu(self.prep1(s1))
        # Align spatial dims if needed
        if h0.shape[1] != h1.shape[1] or h0.shape[2] != h1.shape[2]:
            h0 = h0[:, : h1.shape[1], : h1.shape[2], :]
        states = [h0, h1]
        used = set()
        for bi, blk in enumerate(self.blocks_meta):
            i1 = min(int(blk.in1), len(states) - 1)
            i2 = min(int(blk.in2), len(states) - 1)
            used.add(i1)
            used.add(i2)
            a = self.ops[f"b{bi}_1"](states[i1])
            b = self.ops[f"b{bi}_2"](states[i2])
            states.append(a + b)
        # Sum all unused internal block outputs (or all block outputs if all were consumed)
        leaves = [states[i] for i in range(2, len(states)) if i not in used]
        if not leaves:
            leaves = states[2:]
        out = leaves[0]
        for lf in leaves[1:]:
            out = out + lf
        return self.out_norm(out / float(len(leaves)))


class AmoebaMLXModel(nn.Module):
    """Trainable NHWC MLX 2D CNN instantiated from any ``AmoebaCellGenome``.

    Stack layout: ``Stem -> Normal(C) -> Reduction(2C, stride=2) -> Normal(2C) -> GAP -> Linear``.
    """

    def __init__(
        self,
        genome: _core.AmoebaCellGenome,
        in_channels: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.genome = genome
        c = int(genome.base_channels)
        self.stem = nn.Conv2d(in_channels, c, kernel_size=3, padding=1)
        self.stem_norm = nn.LayerNorm(c)
        self.cell0 = _AmoebaCell(genome.normal_blocks, c, c, c, reduction=False, prev_was_reduction=False)
        self.cell1 = _AmoebaCell(genome.reduce_blocks, c, c, 2 * c, reduction=True, prev_was_reduction=False)
        self.cell2 = _AmoebaCell(genome.normal_blocks, c, 2 * c, 2 * c, reduction=False, prev_was_reduction=True)
        self.head = nn.Linear(2 * c, int(num_classes))

    def __call__(self, x: mx.array) -> mx.array:
        s0 = nn.silu(self.stem_norm(self.stem(x)))
        s1 = s0
        c0 = self.cell0(s0, s1)
        c1 = self.cell1(s1, c0)
        c2 = self.cell2(c0, c1)
        pooled = mx.mean(c2, axis=(1, 2))
        return self.head(pooled)

    @property
    def num_params(self) -> int:
        return _count_mlx_params(self)


def train_amoeba_genome(
    genome: _core.AmoebaCellGenome,
    X_train: mx.array,
    y_train: mx.array,
    X_val: mx.array,
    y_val: mx.array,
    *,
    num_classes: int,
    epochs: int = 14,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[AmoebaMLXModel, _core.AmoebaCellGenome]:
    """Instantiate, train via MLX Adam on Metal GPU, and annotate ``genome`` metrics."""
    mx.random.seed(int(seed) + int(genome.id) * 17)
    in_c = int(X_train.shape[-1])
    hw = int(X_train.shape[1])
    model = AmoebaMLXModel(genome, in_channels=in_c, num_classes=num_classes)
    opt = optim.Adam(learning_rate=float(genome.learning_rate))

    def loss_fn(m: AmoebaMLXModel, x: mx.array, y: mx.array) -> mx.array:
        return mx.mean(nn.losses.cross_entropy(m(x), y.astype(mx.int32)))

    vag = nn.value_and_grad(model, loss_fn)
    n = int(X_train.shape[0])
    for _ in range(int(epochs)):
        for start in range(0, n, int(batch_size)):
            xb = X_train[start : start + batch_size]
            yb = y_train[start : start + batch_size]
            loss, grads = vag(model, xb, yb)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)

    logits = model(X_val)
    preds = mx.argmax(logits, axis=-1).astype(mx.int32)
    acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
    vloss = float(loss_fn(model, X_val, y_val).item())
    exact_params = model.num_params
    _, est_flops = _core.amoeba_estimate_cost(genome, in_c, hw, num_classes)

    genome.accuracy = acc
    genome.fitness = float(acc - 0.08 * min(4.0, vloss))
    genome.param_count = int(exact_params)
    genome.flops_k = float(est_flops)
    return model, genome


class AmoebaNet:
    """AmoebaNet Regularized / Aging Evolution (Real et al., 2019 AAAI)."""

    def __init__(
        self,
        *,
        popsize: int = 16,
        sample_size: int = 4,
        num_blocks: int = 4,
        base_channels: int = 12,
        input_hw: int = 16,
        seed: int = 0,
    ) -> None:
        cfg = _core.AmoebaConfig()
        cfg.popsize = int(popsize)
        cfg.sample_size = int(sample_size)
        cfg.num_blocks = int(num_blocks)
        cfg.base_channels = int(base_channels)
        cfg.input_hw = int(input_hw)
        self.config = cfg
        self._state = _core.amoeba_init(cfg, seed=int(seed))
        self.best_model: AmoebaMLXModel | None = None
        self.history_snapshots: list[dict[str, object]] = []

    @property
    def state(self) -> _core.AmoebaState:
        return self._state

    def propose(self) -> _core.AmoebaCellGenome:
        child, self._state = _core.amoeba_propose(self._state, self.config)
        return child

    def tell_one(self, evaluated_child: _core.AmoebaCellGenome) -> None:
        self._state = _core.amoeba_tell_one(self._state, evaluated_child, self.config)

    def step_batch(
        self,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        num_classes: int,
        batch_size_eval: int = 4,
        epochs: int = 12,
        seed: int = 0,
    ) -> dict[str, object]:
        children, self._state = _core.amoeba_ask_batch(self._state, int(batch_size_eval), self.config)
        prev_best = float(self._state.best_fitness) if self._state.has_best else -float("inf")
        evaluated: list[_core.AmoebaCellGenome] = []
        for c in children:
            mod, c_eval = train_amoeba_genome(
                c, X_train, y_train, X_val, y_val, num_classes=num_classes, epochs=epochs, seed=seed
            )
            evaluated.append(c_eval)
            if c_eval.fitness > prev_best:
                prev_best = float(c_eval.fitness)
                self.best_model = mod

        self._state = _core.amoeba_tell_batch(self._state, evaluated, self.config)
        q = list(self._state.queue)
        snap = {
            "step": int(self._state.step),
            "best_accuracy": float(self._state.best_genome.accuracy) if self._state.has_best else 0.0,
            "best_fitness": float(self._state.best_fitness) if self._state.has_best else 0.0,
            "queue_birth_steps": [int(g.birth_step) for g in q],
            "queue_accuracies": [float(g.accuracy) for g in q],
            "queue_params": [int(g.param_count) for g in q],
            "best_genome": self._state.best_genome if self._state.has_best else None,
        }
        self.history_snapshots.append(snap)
        return snap


# ============================================================================
# 4. Multi-Objective NAS (NSGA-Net over AmoebaNet Cells)
# ============================================================================


class MultiObjectiveNAS:
    """NSGA-Net style Multi-Objective NAS optimizing ``(accuracy, -log10(params))``."""

    def __init__(
        self,
        *,
        popsize: int = 16,
        offspring_size: int = 8,
        num_blocks: int = 4,
        channel_choices: Sequence[int] = (6, 10, 14, 20),
        seed: int = 0,
    ) -> None:
        cfg = _core.MoNasConfig()
        cfg.popsize = int(popsize)
        cfg.offspring_size = int(offspring_size)
        cfg.num_blocks = int(num_blocks)
        cfg.channel_choices = [int(c) for c in channel_choices]
        cfg.base_channels = int(channel_choices[len(channel_choices) // 2])
        self.config = cfg
        self._state = _core.monas_init(cfg, seed=int(seed))
        self.history_snapshots: list[dict[str, object]] = []

    @property
    def state(self) -> _core.MoNasState:
        return self._state

    @property
    def pareto_front(self) -> list[_core.AmoebaCellGenome]:
        return list(self._state.pareto_front)

    @property
    def hypervolume(self) -> float:
        return float(self._state.hypervolume)

    def ask(self) -> list[_core.AmoebaCellGenome]:
        offspring, self._state = _core.monas_ask(self._state, self.config)
        return list(offspring)

    def tell(self, evaluated_offspring: Sequence[_core.AmoebaCellGenome]) -> None:
        self._state = _core.monas_tell(self._state, list(evaluated_offspring), self.config)

    def step(
        self,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        num_classes: int,
        epochs: int = 12,
        seed: int = 0,
    ) -> dict[str, object]:
        offspring = self.ask()
        evaluated: list[_core.AmoebaCellGenome] = []
        for g in offspring:
            _, g_eval = train_amoeba_genome(
                g, X_train, y_train, X_val, y_val, num_classes=num_classes, epochs=epochs, seed=seed
            )
            evaluated.append(g_eval)
        self.tell(evaluated)

        pop = list(self._state.population)
        pf = list(self._state.pareto_front)
        snap = {
            "generation": int(self._state.generation),
            "hypervolume": float(self._state.hypervolume),
            "pop_params": [int(g.param_count) for g in pop],
            "pop_accuracies": [float(g.accuracy) for g in pop],
            "pop_ranks": [int(r) for r in self._state.ranks],
            "pf_params": [int(g.param_count) for g in pf],
            "pf_accuracies": [float(g.accuracy) for g in pf],
            "pareto_front": pf,
        }
        self.history_snapshots.append(snap)
        return snap


# ============================================================================
# 5. Multitask Soft-Ordering NAS (Meyerson & Miikkulainen, 2018 ICLR)
# ============================================================================


def _apply_soft_act(x: mx.array, act_id: int) -> mx.array:
    if act_id == 0:
        return nn.relu(x)
    if act_id == 1:
        return nn.gelu(x)
    if act_id == 2:
        return nn.silu(x)
    return mx.tanh(x)


class _SoftModuleBlock(nn.Module):
    def __init__(self, hidden_dim: int, spec: _core.SoftModuleSpec) -> None:
        super().__init__()
        self.mtype = spec.type
        self.act_id = int(spec.activation)
        H = int(hidden_dim)
        self.norm = nn.LayerNorm(H)
        if self.mtype == _core.SoftModuleType.Linear:
            self.fc1 = nn.Linear(H, H)
        elif self.mtype == _core.SoftModuleType.Residual:
            self.fc1 = nn.Linear(H, H)
            self.fc2 = nn.Linear(H, H)
        elif self.mtype == _core.SoftModuleType.Bottleneck:
            mid = max(8, H // 2)
            self.fc1 = nn.Linear(H, mid)
            self.fc2 = nn.Linear(mid, H)
        else:  # Gated (GLU-style)
            self.fc1 = nn.Linear(H, H)
            self.gate = nn.Linear(H, H)

    def __call__(self, x: mx.array) -> mx.array:
        if self.mtype == _core.SoftModuleType.Linear:
            return _apply_soft_act(self.norm(self.fc1(x)), self.act_id)
        if self.mtype == _core.SoftModuleType.Residual:
            h = _apply_soft_act(self.fc1(x), self.act_id)
            return self.norm(x + self.fc2(h))
        if self.mtype == _core.SoftModuleType.Bottleneck:
            h = _apply_soft_act(self.fc1(x), self.act_id)
            return self.norm(x + self.fc2(h))
        return self.norm(x + _apply_soft_act(self.fc1(x), self.act_id) * mx.sigmoid(self.gate(x)))


class SoftOrderMLXModel(nn.Module):
    """Meyerson & Miikkulainen (2018) Soft-Ordering Multitask Network in MLX.

    A shared pool of ``M`` reusable modules is composed at every depth ``d`` via
    per-task softmax routing weights ``S[t, d, :]``::

        h_{d+1}^{(t)} = sum_{m=0}^{M-1} S[t, d, m] * Module_m(h_d^{(t)})

    Enabling different tasks to dynamically reuse the same modules in different
    depths, orders, or parallel mixtures!
    """

    def __init__(
        self,
        genome: _core.SoftOrderGenome,
        input_dims: Sequence[int],
        output_dims: Sequence[int],
    ) -> None:
        super().__init__()
        self.genome = genome
        self.num_tasks = int(genome.num_tasks)
        self.num_modules = int(genome.num_modules)
        self.depth = int(genome.depth)
        self.hidden_dim = int(genome.hidden_dim)
        self.temperature = float(genome.routing_temperature)

        self.stems = [nn.Linear(int(d), self.hidden_dim) for d in input_dims]
        self.shared_modules = [_SoftModuleBlock(self.hidden_dim, spec) for spec in genome.modules]
        self.heads = [nn.Linear(self.hidden_dim, int(o)) for o in output_dims]

        logits = np.asarray(genome.routing_logits, dtype=np.float32).reshape(
            self.num_tasks, self.depth, self.num_modules
        )
        self.routing_logits = mx.array(logits)

    def routing_probs(self) -> mx.array:
        return mx.softmax(self.routing_logits / max(0.15, self.temperature), axis=-1)

    def forward_task(self, task_idx: int, x: mx.array) -> mx.array:
        probs = self.routing_probs()
        h = nn.gelu(self.stems[task_idx](x))
        for d in range(self.depth):
            w = probs[task_idx, d]  # (M,)
            acc = w[0] * self.shared_modules[0](h)
            for m in range(1, self.num_modules):
                acc = acc + w[m] * self.shared_modules[m](h)
            h = acc
        return self.heads[task_idx](h)


class MultitaskNAS:
    """Evolutionary Multitask Soft-Ordering NAS across simultaneous MLX tasks."""

    def __init__(
        self,
        num_tasks: int,
        *,
        popsize: int = 12,
        num_modules: int = 4,
        depth: int = 4,
        hidden_dim: int = 32,
        seed: int = 0,
    ) -> None:
        cfg = _core.MultitaskNasConfig()
        cfg.popsize = int(popsize)
        cfg.num_tasks = int(num_tasks)
        cfg.num_modules = int(num_modules)
        cfg.depth = int(depth)
        cfg.hidden_dim = int(hidden_dim)
        self.config = cfg
        self._state = _core.mtnas_init(cfg, seed=int(seed))
        self.best_model: SoftOrderMLXModel | None = None
        self.best_routing: np.ndarray | None = None
        self.history: list[dict[str, object]] = []

    @property
    def state(self) -> _core.MultitaskNasState:
        return self._state

    def ask(self) -> list[_core.SoftOrderGenome]:
        return list(_core.mtnas_ask(self._state))

    @staticmethod
    def train_genome(
        genome: _core.SoftOrderGenome,
        tasks_train: Sequence[tuple[mx.array, mx.array]],
        tasks_val: Sequence[tuple[mx.array, mx.array]],
        output_dims: Sequence[int],
        *,
        epochs: int = 30,
        seed: int = 0,
    ) -> tuple[SoftOrderMLXModel, _core.SoftOrderGenome]:
        mx.random.seed(int(seed) + int(genome.id) * 31)
        in_dims = [int(x.shape[-1]) for x, _ in tasks_train]
        model = SoftOrderMLXModel(genome, in_dims, output_dims)
        opt = optim.Adam(learning_rate=float(genome.learning_rate))

        def loss_fn(m: SoftOrderMLXModel) -> mx.array:
            total = mx.array(0.0, dtype=mx.float32)
            for t, (xt, yt) in enumerate(tasks_train):
                logits = m.forward_task(t, xt)
                if logits.shape[-1] == 1:
                    lt = mx.mean(nn.losses.binary_cross_entropy(logits.squeeze(-1), yt.astype(mx.float32), with_logits=True))
                else:
                    lt = mx.mean(nn.losses.cross_entropy(logits, yt.astype(mx.int32)))
                total = total + lt
            return total / float(len(tasks_train))

        vag = nn.value_and_grad(model, loss_fn)
        for _ in range(int(epochs)):
            loss, grads = vag(model)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)

        accs: list[float] = []
        vlosses: list[float] = []
        for t, (xv, yv) in enumerate(tasks_val):
            logits = model.forward_task(t, xv)
            if logits.shape[-1] == 1:
                preds = (logits.squeeze(-1) > 0.0).astype(mx.int32)
                vl = float(mx.mean(nn.losses.binary_cross_entropy(logits.squeeze(-1), yv.astype(mx.float32), with_logits=True)).item())
            else:
                preds = mx.argmax(logits, axis=-1).astype(mx.int32)
                vl = float(mx.mean(nn.losses.cross_entropy(logits, yv.astype(mx.int32))).item())
            accs.append(float(mx.mean(preds == yv.astype(mx.int32)).item()))
            vlosses.append(vl)

        mean_acc = float(np.mean(accs))
        genome.task_accuracies = accs
        genome.mean_accuracy = mean_acc
        genome.fitness = float(mean_acc - 0.10 * float(np.mean(vlosses)))
        # Lamarckian routing writeback so evolved routing reflects joint training!
        mx.eval(model.routing_logits)
        genome.routing_logits = [float(v) for v in np.asarray(model.routing_logits).reshape(-1)]
        return model, genome

    def step(
        self,
        tasks_train: Sequence[tuple[mx.array, mx.array]],
        tasks_val: Sequence[tuple[mx.array, mx.array]],
        output_dims: Sequence[int],
        *,
        epochs: int = 30,
        seed: int = 0,
    ) -> dict[str, object]:
        genomes = self.ask()
        prev_best = float(self._state.best_fitness) if self._state.has_best else -float("inf")
        evaluated: list[_core.SoftOrderGenome] = []
        for g in genomes:
            mod, g_eval = self.train_genome(g, tasks_train, tasks_val, output_dims, epochs=epochs, seed=seed)
            evaluated.append(g_eval)
            if g_eval.fitness > prev_best:
                prev_best = float(g_eval.fitness)
                self.best_model = mod
                probs = mod.routing_probs()
                mx.eval(probs)
                self.best_routing = np.asarray(probs, dtype=np.float32)

        self._state = _core.mtnas_tell(self._state, evaluated, self.config)
        best_g = self._state.best_genome
        rec = {
            "generation": int(self._state.generation),
            "best_mean_accuracy": float(best_g.mean_accuracy),
            "best_task_accuracies": list(best_g.task_accuracies),
            "best_fitness": float(self._state.best_fitness),
            "best_routing": self.best_routing.copy() if self.best_routing is not None else None,
            "best_modules": [(m.type.name, int(m.activation)) for m in best_g.modules],
        }
        self.history.append(rec)
        return rec
