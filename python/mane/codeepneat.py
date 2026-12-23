"""CoDeepNEAT — Coevolutionary Deep NEAT (Miikkulainen et al., 2019).

Two-population cooperative coevolution for Deep Neural Architecture Search (NAS):
  - **Module Population** (C++20 speciated NEAT DAGs of deep layers)
  - **Blueprint Population** (C++20 speciated NEAT macro-DAGs referencing Module Species
    + global optimizer hyperparameters)
  - **MLX Metal Builder & Trainer** (`CdnMLXModel` + `CoDeepNEAT.evaluate_supervised`)
    instantiating evolved DAG plans directly as trainable `mlx.nn.Module` networks
    (supporting both tabular/MLP and 2D CNN/Residual/DepthwiseSep architectures!).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from mane import _core


def _apply_act(x: mx.array, act: _core.CdnActivation) -> mx.array:
    if act == _core.CdnActivation.ReLU:
        return nn.relu(x)
    if act == _core.CdnActivation.GELU:
        return nn.gelu(x)
    if act == _core.CdnActivation.SiLU:
        return nn.silu(x)
    return mx.tanh(x)


class _LinearBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, layer: _core.CdnAssembledLayer) -> None:
        super().__init__()
        self.act = layer.activation
        self.is_res = layer.layer_type == _core.CdnLayerType.Residual
        self.fc1 = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out) if layer.use_norm else None
        self.drop = nn.Dropout(p=float(layer.dropout)) if layer.dropout > 1e-4 else None
        if self.is_res:
            self.fc2 = nn.Linear(d_out, d_out)
            self.skip = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else None
        else:
            self.fc2 = None
            self.skip = None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.fc1(x)
        if self.norm is not None:
            h = self.norm(h)
        h = _apply_act(h, self.act)
        if self.drop is not None:
            h = self.drop(h)
        if self.is_res and self.fc2 is not None:
            h = self.fc2(h)
            res = self.skip(x) if self.skip is not None else x
            h = _apply_act(h + res, self.act)
        return h


class _Conv2dBlock(nn.Module):
    """NHWC 2D convolutional block supporting Conv2d, DepthwiseSep, and Residual."""

    def __init__(self, c_in: int, c_out: int, layer: _core.CdnAssembledLayer) -> None:
        super().__init__()
        self.act = layer.activation
        self.ltype = layer.layer_type
        k = int(layer.kernel_size)
        pad = k // 2
        if self.ltype == _core.CdnLayerType.DepthwiseSep:
            # Grouped depthwise spatial conv + 1x1 pointwise mixing
            self.dw = nn.Conv2d(c_in, c_in, kernel_size=k, padding=pad, groups=c_in)
            self.pw = nn.Conv2d(c_in, c_out, kernel_size=1)
            self.conv1 = None
            self.conv2 = None
            self.skip = None
        else:
            self.dw = None
            self.pw = None
            self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=k, padding=pad)
            if self.ltype == _core.CdnLayerType.Residual:
                self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=k, padding=pad)
                self.skip = nn.Conv2d(c_in, c_out, kernel_size=1, bias=False) if c_in != c_out else None
            else:
                self.conv2 = None
                self.skip = None
        self.norm = nn.LayerNorm(c_out) if layer.use_norm else None
        self.drop = nn.Dropout(p=float(layer.dropout)) if layer.dropout > 1e-4 else None

    def __call__(self, x: mx.array) -> mx.array:
        if self.ltype == _core.CdnLayerType.DepthwiseSep and self.dw is not None and self.pw is not None:
            h = _apply_act(self.dw(x), self.act)
            h = self.pw(h)
        else:
            h = self.conv1(x)
        if self.norm is not None:
            h = self.norm(h)
        h = _apply_act(h, self.act)
        if self.drop is not None:
            h = self.drop(h)
        if self.ltype == _core.CdnLayerType.Residual and self.conv2 is not None:
            h = self.conv2(h)
            res = self.skip(x) if self.skip is not None else x
            h = _apply_act(h + res, self.act)
        return h


class CdnMLXModel(nn.Module):
    """Instantiates any C++20 ``CdnAssembledNetwork`` DAG into a trainable MLX ``nn.Module``.

    Handles arbitrary multi-input skip merges by automatically projecting incoming edges
    to a matched feature/channel dimension before summation.
    """

    def __init__(
        self,
        plan: _core.CdnAssembledNetwork,
        input_dim: int,
        output_dim: int,
        *,
        spatial_mode: bool = False,
    ) -> None:
        super().__init__()
        self.plan = plan
        self.spatial_mode = bool(spatial_mode)
        n_layers = len(plan.layers)

        # Build incoming edge adjacency list
        incoming: list[list[int]] = [[] for _ in range(n_layers)]
        for u, v in plan.edges:
            incoming[v].append(u)
        self._incoming = incoming

        # Track output width/channels produced by each layer index
        out_widths: list[int] = [int(input_dim)] * n_layers
        blocks: dict[str, nn.Module] = {}
        adapters: dict[str, nn.Module] = {}

        for i in range(1, n_layers - 1):
            layer = plan.layers[i]
            srcs = incoming[i] if incoming[i] else [0]
            in_w = out_widths[srcs[0]]
            # Add projection adapters for any additional merged branch whose width differs
            for s in srcs[1:]:
                if out_widths[s] != in_w:
                    key = f"a_{s}_{i}"
                    adapters[key] = (
                        nn.Conv2d(out_widths[s], in_w, kernel_size=1, bias=False)
                        if self.spatial_mode
                        else nn.Linear(out_widths[s], in_w, bias=False)
                    )
            w_out = int(layer.width)
            blocks[f"b_{i}"] = (
                _Conv2dBlock(in_w, w_out, layer) if self.spatial_mode else _LinearBlock(in_w, w_out, layer)
            )
            out_widths[i] = w_out

        # Output head merges all incoming edges to the output node
        out_idx = n_layers - 1
        out_srcs = incoming[out_idx] if incoming[out_idx] else [max(0, out_idx - 1)]
        head_in = out_widths[out_srcs[0]]
        for s in out_srcs[1:]:
            if out_widths[s] != head_in:
                key = f"a_{s}_{out_idx}"
                adapters[key] = (
                    nn.Conv2d(out_widths[s], head_in, kernel_size=1, bias=False)
                    if self.spatial_mode
                    else nn.Linear(out_widths[s], head_in, bias=False)
                )

        self.blocks = blocks
        self.adapters = adapters
        self.head = nn.Linear(head_in, int(output_dim))

    @property
    def num_parameters(self) -> int:
        return sum(int(v.size) for _, v in tree_flatten(self.parameters()))

    def __call__(self, x: mx.array) -> mx.array:
        n_layers = len(self.plan.layers)
        feats: list[mx.array | None] = [None] * n_layers
        feats[0] = x

        for i in range(1, n_layers - 1):
            srcs = self._incoming[i] if self._incoming[i] else [0]
            h = feats[srcs[0]]
            for s in srcs[1:]:
                key = f"a_{s}_{i}"
                hs = feats[s]
                if key in self.adapters:
                    hs = self.adapters[key](hs)
                h = h + hs
            feats[i] = self.blocks[f"b_{i}"](h)

        out_idx = n_layers - 1
        out_srcs = self._incoming[out_idx] if self._incoming[out_idx] else [max(0, out_idx - 1)]
        h_out = feats[out_srcs[0]]
        for s in out_srcs[1:]:
            key = f"a_{s}_{out_idx}"
            hs = feats[s]
            if key in self.adapters:
                hs = self.adapters[key](hs)
            h_out = h_out + hs

        if self.spatial_mode:
            # Global average pooling over H, W (NHWC)
            h_out = mx.mean(h_out, axis=(1, 2))
        return self.head(h_out)


class CoDeepNEAT:
    """Coevolutionary Deep NEAT (Miikkulainen et al., 2019) on Metal GPU."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        spatial_mode: bool = False,
        module_popsize: int = 24,
        blueprint_popsize: int = 16,
        assemblies_per_gen: int = 16,
        target_module_species: int = 4,
        target_blueprint_species: int = 3,
        width_choices: Sequence[int] = (16, 32, 48, 64),
        kernel_choices: Sequence[int] = (1, 3, 5),
        max_dropout: float = 0.25,
        mod_add_node_rate: float = 0.22,
        mod_add_edge_rate: float = 0.25,
        mod_mutate_param_rate: float = 0.60,
        mod_max_hidden_layers: int = 4,
        bp_add_node_rate: float = 0.22,
        bp_add_edge_rate: float = 0.25,
        bp_mutate_ptr_rate: float = 0.35,
        bp_mutate_lr_rate: float = 0.50,
        bp_max_modules: int = 5,
        lr_min: float = 3e-4,
        lr_max: float = 3e-2,
        seed: int = 0,
    ) -> None:
        cfg = _core.CdnConfig()
        cfg.module_popsize = int(module_popsize)
        cfg.blueprint_popsize = int(blueprint_popsize)
        cfg.assemblies_per_gen = int(assemblies_per_gen)
        cfg.target_module_species = int(target_module_species)
        cfg.target_blueprint_species = int(target_blueprint_species)
        cfg.spatial_mode = bool(spatial_mode)
        cfg.width_choices = [int(w) for w in width_choices]
        cfg.kernel_choices = [int(k) for k in kernel_choices]
        cfg.max_dropout = float(max_dropout)
        cfg.mod_add_node_rate = float(mod_add_node_rate)
        cfg.mod_add_edge_rate = float(mod_add_edge_rate)
        cfg.mod_mutate_param_rate = float(mod_mutate_param_rate)
        cfg.mod_max_hidden_layers = int(mod_max_hidden_layers)
        cfg.bp_add_node_rate = float(bp_add_node_rate)
        cfg.bp_add_edge_rate = float(bp_add_edge_rate)
        cfg.bp_mutate_ptr_rate = float(bp_mutate_ptr_rate)
        cfg.bp_mutate_lr_rate = float(bp_mutate_lr_rate)
        cfg.bp_max_modules = int(bp_max_modules)
        cfg.lr_min = float(lr_min)
        cfg.lr_max = float(lr_max)

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.spatial_mode = bool(spatial_mode)
        self.config = cfg
        self._state = _core.codeepneat_init(cfg, seed=seed)

    def ask(self) -> list[_core.CdnAssembledNetwork]:
        """Assemble the next generation of deep neural network plans."""
        plans, self._state = _core.codeepneat_ask(self._state, self.config)
        return plans

    def build_model(self, plan: _core.CdnAssembledNetwork) -> CdnMLXModel:
        """Instantiate an evolved ``CdnAssembledNetwork`` plan as a trainable MLX ``nn.Module``."""
        return CdnMLXModel(plan, self.input_dim, self.output_dim, spatial_mode=self.spatial_mode)

    def evaluate_supervised(
        self,
        plan: _core.CdnAssembledNetwork,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        epochs: int = 12,
        batch_size: int = 64,
        task: str = "classification",
        complexity_penalty: float = 0.0,
        seed: int = 0,
    ) -> tuple[float, CdnMLXModel]:
        """Train an assembled MLX model on Metal GPU with its evolved learning rate & weight decay,
        and return ``(validation_fitness, trained_model)``."""
        mx.random.seed(seed)
        model = self.build_model(plan)
        optimizer = optim.AdamW(learning_rate=float(plan.learning_rate), weight_decay=float(plan.weight_decay))

        is_cls = task.strip().lower() == "classification"

        def loss_fn(m: CdnMLXModel, xb: mx.array, yb: mx.array) -> mx.array:
            logits = m(xb)
            if is_cls:
                return mx.mean(nn.losses.cross_entropy(logits, yb))
            return mx.mean(mx.square(logits - yb))

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        n_train = int(X_train.shape[0])

        model.train()
        for _ in range(int(epochs)):
            for s0 in range(0, n_train, int(batch_size)):
                s1 = min(n_train, s0 + int(batch_size))
                _, grads = loss_and_grad(model, X_train[s0:s1], y_train[s0:s1])
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)

        model.eval()
        val_out = model(X_val)
        if is_cls:
            acc = float(mx.mean(mx.argmax(val_out, axis=-1) == y_val).item())
            val_loss = float(mx.mean(nn.losses.cross_entropy(val_out, y_val)).item())
            # Smooth tie-breaker using -0.05*val_loss so CoDeepNEAT sees continuous progress
            fit = acc - 0.05 * min(val_loss, 10.0)
        else:
            mse = float(mx.mean(mx.square(val_out - y_val)).item())
            fit = -mse

        if complexity_penalty > 0.0:
            fit -= complexity_penalty * math.log1p(model.num_parameters)
        return fit, model

    def tell(self, fitnesses: Sequence[float] | mx.array) -> None:
        """Attribute fitnesses back to Blueprints & Modules and evolve both populations."""
        if isinstance(fitnesses, mx.array):
            mx.eval(fitnesses)
            fit_list = [float(x) for x in fitnesses.tolist()]
        else:
            fit_list = [float(x) for x in fitnesses]
        _core.codeepneat_tell_inplace(self._state, fit_list, self.config)

    @property
    def state(self) -> _core.CdnState:
        return self._state

    @property
    def modules(self) -> list[_core.CdnModuleGenome]:
        return self._state.modules

    @property
    def blueprints(self) -> list[_core.CdnBlueprintGenome]:
        return self._state.blueprints

    @property
    def best_plan(self) -> _core.CdnAssembledNetwork | None:
        return self._state.best_network if self._state.has_best else None

    @property
    def best_fitness(self) -> float:
        return float(self._state.best_fitness)

    @property
    def num_module_species(self) -> int:
        return int(self._state.num_module_species)

    @property
    def num_blueprint_species(self) -> int:
        return int(self._state.num_blueprint_species)

    @property
    def generation(self) -> int:
        return int(self._state.generation)


__all__ = ["CdnMLXModel", "CoDeepNEAT"]
