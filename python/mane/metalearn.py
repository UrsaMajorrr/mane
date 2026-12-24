"""Chapter 11: Evolutionary Meta-Learning suite for MANE.

Implements the core bilevel evolutionary meta-learning methods from Chapter 11
of *Neuroevolution: Harnessing Creativity in AI Agent Design* backed by MANE's
C++20 / Metal GPU core and MLX autodiff:

1. **Evolved Loss Functions** (`GLO`, `GLOLoss`, `TaylorGLO`, `TaylorGLOLoss`):
   Gonzalez & Miikkulainen (2020 ICML, 2021 AAAI) — GP symbolic loss trees
   and CMA-ES 3rd-order multivariate Taylor polynomial loss functions.
2. **Evolved Parametric Activation Functions** (`PANGAEA`, `PangaeaActivation`):
   Bingham & Miikkulainen (2022) — evolutionary search over compositional
   activation graphs whose per-node parameters adapt via MLX backprop.
3. **Population-Based Training + Evolved Data Augmentation** (`PBT`):
   Jaderberg et al. (2017) & Ho et al. (2019 PBA) — live co-evolution of
   MLX weights, learning rate / weight decay schedules, and augmentation policies.
4. **Meta-Learned Hebbian Plasticity** (`HebbianMetaLearner`):
   Najarro & Risi (2020 NeurIPS) — evolving per-synapse ABCD Hebbian rules on
   a fused Metal GPU CartPole kernel from **pure random birth weights**.
5. **Evolved Gradient Optimizer** (`EvolvedOptimizer`, `MetaLearnedOptimizer`):
   Bello et al. (2017) — CMA-ES outer loop discovering symbolic/parametric
   gradient update rules (blending Adam, Lion sign-momentum, and weight decay).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from mane import _core
from mane.strategies import CMAES, OpenAIES


def _clone_tree(tree: Any) -> Any:
    return tree_map(lambda a: mx.array(a), tree)


def _one_hot(y: mx.array, num_classes: int) -> mx.array:
    eye = mx.eye(int(num_classes), dtype=mx.float32)
    return eye[y.astype(mx.int32)]


# ============================================================================
# 1. Evolved Loss Functions: GLO (GP Trees) & TaylorGLO (CMA-ES Taylor Poly)
# ============================================================================


def eval_glo_tree(genome: _core.GloGenome, y_oh: mx.array, p: mx.array) -> mx.array:
    """Differentiably evaluate a C++20 ``GloGenome`` expression tree in MLX."""
    nodes = genome.nodes
    eps = 1e-5

    def _rec(idx: int) -> mx.array:
        n = nodes[idx]
        op = n.op
        if op == _core.GloOp.TargetY:
            return y_oh
        if op == _core.GloOp.PredP:
            return p
        if op == _core.GloOp.Const:
            return mx.full(p.shape, float(n.const_val), dtype=p.dtype)
        a = _rec(n.left)
        if op == _core.GloOp.Neg:
            return -a
        if op == _core.GloOp.Abs:
            return mx.abs(a)
        if op == _core.GloOp.Log:
            return mx.log(mx.abs(a) + eps)
        if op == _core.GloOp.Exp:
            return mx.exp(mx.clip(a, -4.0, 4.0))
        if op == _core.GloOp.Square:
            return a * a
        if op == _core.GloOp.Sqrt:
            return mx.sqrt(mx.abs(a) + eps)
        if op == _core.GloOp.Tanh:
            return mx.tanh(a)
        b = _rec(n.right)
        if op == _core.GloOp.Add:
            return a + b
        if op == _core.GloOp.Sub:
            return a - b
        if op == _core.GloOp.Mul:
            return a * b
        if op == _core.GloOp.Div:
            return a / (mx.abs(b) + 0.05)
        if op == _core.GloOp.Max:
            return mx.maximum(a, b)
        return mx.minimum(a, b)

    raw = _rec(0)
    return mx.mean(mx.clip(raw, -25.0, 25.0))


class GLOLoss:
    """Callable MLX loss compiled from a C++20 ``GloGenome`` expression tree."""

    def __init__(self, genome: _core.GloGenome, num_classes: int) -> None:
        self.genome = genome
        self.num_classes = int(num_classes)

    def __call__(self, logits: mx.array, targets: mx.array) -> mx.array:
        p = mx.clip(mx.softmax(logits, axis=-1), 1e-5, 1.0 - 1e-5)
        y_oh = _one_hot(targets, self.num_classes)
        return eval_glo_tree(self.genome, y_oh, p)


class GLO:
    """Genetic Loss-Function Optimization (Gonzalez & Miikkulainen, 2020 ICML)."""

    def __init__(
        self,
        num_classes: int,
        *,
        popsize: int = 12,
        max_depth: int = 4,
        tournament_size: int = 3,
        elitism: int = 2,
        seed: int = 0,
    ) -> None:
        cfg = _core.GloConfig()
        cfg.popsize = int(popsize)
        cfg.max_depth = int(max_depth)
        cfg.tournament_size = int(tournament_size)
        cfg.elitism = int(elitism)
        self.config = cfg
        self.num_classes = int(num_classes)
        self._state = _core.glo_init(cfg, seed=int(seed))
        self.history: list[dict[str, Any]] = []

    @property
    def state(self) -> _core.GloState:
        return self._state

    @property
    def best_genome(self) -> _core.GloGenome:
        return self._state.best_genome

    def ask(self) -> list[_core.GloGenome]:
        return list(_core.glo_ask(self._state))

    def step(
        self,
        model_fn: Callable[[], nn.Module],
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        epochs: int = 20,
        lr: float = 0.02,
        seed: int = 0,
    ) -> dict[str, Any]:
        genomes = self.ask()
        fitnesses: list[float] = []
        accs: list[float] = []
        for g in genomes:
            mx.random.seed(int(seed))
            model = model_fn()
            loss_obj = GLOLoss(g, self.num_classes)
            opt = optim.Adam(learning_rate=float(lr))

            def _loss(m: nn.Module, x: mx.array, y: mx.array) -> mx.array:
                return loss_obj(m(x), y)

            vag = nn.value_and_grad(model, _loss)
            ok = True
            for _ in range(int(epochs)):
                loss, grads = vag(model, X_train, y_train)
                grads = optim.clip_grad_norm(grads, max_norm=3.0)[0]
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                if not math.isfinite(float(loss.item())):
                    ok = False
                    break

            if not ok:
                fitnesses.append(-10.0)
                accs.append(0.0)
                continue

            logits = model(X_val)
            preds = mx.argmax(logits, axis=-1).astype(mx.int32)
            acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
            ce_val = float(mx.mean(nn.losses.cross_entropy(logits, y_val.astype(mx.int32))).item())
            if not math.isfinite(ce_val):
                ce_val = 10.0
            # Reward high validation accuracy + smooth negative CE tie-breaker
            fit = acc - 0.05 * min(5.0, ce_val)
            fitnesses.append(float(fit))
            accs.append(float(acc))

        self._state = _core.glo_tell(self._state, fitnesses, accs, self.config)
        best = self._state.best_genome
        rec = {
            "generation": int(self._state.generation),
            "best_accuracy": float(best.val_accuracy),
            "best_fitness": float(self._state.best_fitness),
            "best_expr": str(best.expr_str),
            "best_genome": best,
        }
        self.history.append(rec)
        return rec


class TaylorGLOLoss:
    """3rd-order multivariate Taylor polynomial loss function (Gonzalez & Miikkulainen, 2021)."""

    def __init__(self, theta: mx.array | Sequence[float], num_classes: int) -> None:
        self.theta = mx.array(theta, dtype=mx.float32).reshape(-1)
        self.num_classes = int(num_classes)

    def eval_surface(self, y: mx.array, p: mx.array) -> mx.array:
        # Center around (c_y=0.5, c_p=0.5) with 8 Taylor coefficients theta[0..7]
        dy = y - 0.5
        dp = p - 0.5
        t = self.theta
        # Canonical 3rd-order multivariate Taylor expansion in (dp, dy)
        val = (
            t[0] * dp
            + t[1] * dy
            + t[2] * (dp * dp)
            + t[3] * (dp * dy)
            + t[4] * (dy * dy)
            + t[5] * (dp * dp * dp)
            + t[6] * (dp * dp * dy)
            + t[7] * (dp * dy * dy)
        )
        return val

    def __call__(self, logits: mx.array, targets: mx.array) -> mx.array:
        p = mx.softmax(logits, axis=-1)
        y_oh = _one_hot(targets, self.num_classes)
        return mx.mean(self.eval_surface(y_oh, p))


class TaylorGLO:
    """TaylorGLO: CMA-ES over 8D 3rd-order multivariate Taylor polynomial loss functions."""

    def __init__(
        self,
        num_classes: int,
        *,
        popsize: int = 12,
        sigma: float = 0.45,
        seed: int = 0,
    ) -> None:
        self.num_classes = int(num_classes)
        # Initialize near quadratic MSE-like polynomial: (p - y)^2 = dp^2 - 2 dp dy + dy^2
        init_mean = mx.array([0.0, 0.0, 1.0, -2.0, 1.0, 0.0, 0.0, 0.0], dtype=mx.float32)
        self.cma = CMAES(num_dims=8, popsize=int(popsize), sigma=float(sigma), seed=int(seed), init_mean=init_mean)
        self.best_theta: mx.array = init_mean
        self.best_accuracy: float = 0.0
        self.best_fitness: float = -float("inf")
        self.history: list[dict[str, Any]] = []

    def step(
        self,
        model_fn: Callable[[], nn.Module],
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        epochs: int = 20,
        lr: float = 0.02,
        seed: int = 0,
    ) -> dict[str, Any]:
        pop = self.cma.ask()
        mx.eval(pop)
        fits: list[float] = []
        accs: list[float] = []
        for i in range(int(pop.shape[0])):
            theta = pop[i]
            mx.random.seed(int(seed))
            model = model_fn()
            loss_obj = TaylorGLOLoss(theta, self.num_classes)
            opt = optim.Adam(learning_rate=float(lr))

            def _loss(m: nn.Module, x: mx.array, y: mx.array) -> mx.array:
                return loss_obj(m(x), y)

            vag = nn.value_and_grad(model, _loss)
            ok = True
            for _ in range(int(epochs)):
                loss, grads = vag(model, X_train, y_train)
                grads = optim.clip_grad_norm(grads, max_norm=3.0)[0]
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                if not math.isfinite(float(loss.item())):
                    ok = False
                    break

            if not ok:
                fits.append(-10.0)
                accs.append(0.0)
                continue

            logits = model(X_val)
            preds = mx.argmax(logits, axis=-1).astype(mx.int32)
            acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
            ce_val = float(mx.mean(nn.losses.cross_entropy(logits, y_val.astype(mx.int32))).item())
            fit = acc - 0.05 * min(5.0, ce_val if math.isfinite(ce_val) else 5.0)
            fits.append(float(fit))
            accs.append(float(acc))
            if fit > self.best_fitness:
                self.best_fitness = float(fit)
                self.best_accuracy = float(acc)
                self.best_theta = mx.array(theta)

        self.cma.tell(pop, mx.array(fits, dtype=mx.float32))
        mx.eval(self.cma.state, self.best_theta)
        rec = {
            "generation": int(self.cma.generation),
            "best_accuracy": float(self.best_accuracy),
            "best_fitness": float(self.best_fitness),
            "gen_best_accuracy": float(max(accs)),
            "best_theta": np.asarray(self.best_theta, dtype=np.float32).copy(),
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 2. PANGAEA — Evolved Parametric Activation Functions (Bingham & Miikkulainen 2022)
# ============================================================================


class PangaeaActivation(nn.Module):
    """Differentiable MLX parametric activation module compiled from a ``PangaeaGenome``.

    Every node carries a learnable parameter ``alpha_i`` initialized from the
    evolved genome and co-adapted by MLX gradient descent during training!
    """

    def __init__(self, genome: _core.PangaeaGenome) -> None:
        super().__init__()
        self.genome = genome
        self._nodes = list(genome.nodes)
        self.alphas = mx.array([float(n.param) for n in self._nodes], dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        nodes = self._nodes

        def _rec(idx: int) -> mx.array:
            n = nodes[idx]
            op = n.op
            al = mx.clip(self.alphas[idx], 0.05, 4.0)
            if op == _core.PangaeaOp.InputX:
                return x
            a = _rec(n.left)
            if op == _core.PangaeaOp.Neg:
                return -a
            if op == _core.PangaeaOp.Abs:
                return mx.abs(a)
            if op == _core.PangaeaOp.Square:
                return mx.clip(a * a, 0.0, 16.0)
            if op == _core.PangaeaOp.ReLU:
                return nn.relu(a)
            if op == _core.PangaeaOp.Sigmoid:
                return mx.sigmoid(al * a)
            if op == _core.PangaeaOp.Tanh:
                return mx.tanh(al * a)
            if op == _core.PangaeaOp.Sin:
                return mx.sin(al * a)
            if op == _core.PangaeaOp.Softplus:
                return nn.softplus(mx.clip(a, -12.0, 12.0))
            if op == _core.PangaeaOp.Swish:
                return a * mx.sigmoid(al * a)
            if op == _core.PangaeaOp.ELU:
                return mx.where(a > 0.0, a, al * (mx.exp(mx.clip(a, -8.0, 0.0)) - 1.0))
            if op == _core.PangaeaOp.Erf:
                return mx.erf(al * a)
            b = _rec(n.right)
            if op == _core.PangaeaOp.Add:
                return a + b
            if op == _core.PangaeaOp.Sub:
                return a - b
            if op == _core.PangaeaOp.Mul:
                return mx.clip(a * b, -16.0, 16.0)
            if op == _core.PangaeaOp.Max:
                return mx.maximum(a, b)
            return mx.minimum(a, b)

        return mx.clip(_rec(0), -16.0, 16.0)


class PANGAEA:
    """Evolutionary search over parametric activation functions adapted during MLX training."""

    def __init__(
        self,
        *,
        popsize: int = 12,
        max_depth: int = 3,
        tournament_size: int = 3,
        elitism: int = 2,
        seed: int = 0,
    ) -> None:
        cfg = _core.PangaeaConfig()
        cfg.popsize = int(popsize)
        cfg.max_depth = int(max_depth)
        cfg.tournament_size = int(tournament_size)
        cfg.elitism = int(elitism)
        self.config = cfg
        self._state = _core.pangaea_init(cfg, seed=int(seed))
        self.best_activation: PangaeaActivation | None = None
        self.history: list[dict[str, Any]] = []

    @property
    def state(self) -> _core.PangaeaState:
        return self._state

    def ask(self) -> list[_core.PangaeaGenome]:
        return list(_core.pangaea_ask(self._state))

    def step(
        self,
        model_fn: Callable[[PangaeaActivation], nn.Module],
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        epochs: int = 22,
        lr: float = 0.02,
        seed: int = 0,
    ) -> dict[str, Any]:
        genomes = self.ask()
        fits: list[float] = []
        accs: list[float] = []
        best_prev = float(self._state.best_fitness) if self._state.has_best else -float("inf")

        for g in genomes:
            mx.random.seed(int(seed))
            act_mod = PangaeaActivation(g)
            model = model_fn(act_mod)
            opt = optim.Adam(learning_rate=float(lr))

            def _loss(m: nn.Module, x: mx.array, y: mx.array) -> mx.array:
                return mx.mean(nn.losses.cross_entropy(m(x), y.astype(mx.int32)))

            vag = nn.value_and_grad(model, _loss)
            ok = True
            for _ in range(int(epochs)):
                loss, grads = vag(model, X_train, y_train)
                grads = optim.clip_grad_norm(grads, max_norm=3.0)[0]
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                if not math.isfinite(float(loss.item())):
                    ok = False
                    break

            if not ok:
                fits.append(-10.0)
                accs.append(0.0)
                continue

            logits = model(X_val)
            preds = mx.argmax(logits, axis=-1).astype(mx.int32)
            acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
            vloss = float(_loss(model, X_val, y_val).item())
            fit = acc - 0.05 * min(5.0, vloss if math.isfinite(vloss) else 5.0)
            fits.append(float(fit))
            accs.append(float(acc))
            if fit > best_prev:
                best_prev = float(fit)
                self.best_activation = act_mod

        self._state = _core.pangaea_tell(self._state, fits, accs, self.config)
        best = self._state.best_genome
        rec = {
            "generation": int(self._state.generation),
            "best_accuracy": float(best.val_accuracy),
            "best_fitness": float(self._state.best_fitness),
            "best_expr": str(best.expr_str),
            "best_genome": best,
            "best_activation": self.best_activation,
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 3. Population-Based Training (PBT) + Evolved Data Augmentation Schedules
# ============================================================================


def apply_evolved_augmentation(
    x: mx.array,
    y_oh: mx.array,
    hp: _core.PbtHyperparams,
    rng_key: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply evolved stochastic augmentations (noise, cutout/feature-mask, shift, Mixup)."""
    k1, k2, k3, k4 = mx.random.split(rng_key, 4)
    out_x = x
    out_y = y_oh

    # 1. Gaussian noise injection
    if hp.aug_noise_std > 1e-4:
        out_x = out_x + mx.random.normal(out_x.shape, key=k1) * (0.5 * float(hp.aug_noise_std))

    # 2. Cutout / feature masking (only for spatial images or higher-dim feature vectors)
    if hp.aug_cutout_prob > 1e-4 and (out_x.ndim >= 4 or int(out_x.shape[-1]) >= 8):
        mask = (mx.random.uniform(shape=out_x.shape, key=k2) > float(hp.aug_cutout_prob)).astype(out_x.dtype)
        out_x = out_x * mask

    # 3. Spatial roll shift for 4D NHWC images (or feature jitter for 2D)
    if hp.aug_shift_frac > 1e-4 and out_x.ndim == 4:
        hw = int(out_x.shape[1])
        max_px = max(1, int(round(hw * float(hp.aug_shift_frac))))
        dx = int(mx.random.randint(-max_px, max_px + 1, key=k3).item())
        if dx != 0:
            out_x = mx.roll(out_x, shift=dx, axis=2)

    # 4. Mixup interpolation (Zhang et al., 2018)
    if hp.aug_mixup_alpha > 0.05:
        n = int(out_x.shape[0])
        perm = mx.argsort(mx.random.uniform(shape=(n,), key=k4))
        lam = float(max(0.55, 1.0 - 0.45 * float(hp.aug_mixup_alpha)))
        out_x = lam * out_x + (1.0 - lam) * out_x[perm]
        out_y = lam * out_y + (1.0 - lam) * out_y[perm]

    return out_x, out_y


class PBT:
    """Population-Based Training co-evolving live MLX weights, optimizer & augmentation schedules."""

    def __init__(
        self,
        model_fn: Callable[[], nn.Module],
        num_classes: int,
        *,
        popsize: int = 8,
        exploit_fraction: float = 0.25,
        seed: int = 0,
    ) -> None:
        cfg = _core.PbtConfig()
        cfg.popsize = int(popsize)
        cfg.exploit_fraction = float(exploit_fraction)
        self.config = cfg
        self.num_classes = int(num_classes)
        self._state = _core.pbt_init(cfg, seed=int(seed))
        self._rng = mx.random.key(int(seed) + 101)

        self.models: list[nn.Module] = []
        self.optimizers: list[optim.AdamW] = []
        for i in range(int(popsize)):
            mx.random.seed(int(seed) + i * 19)
            m = model_fn()
            hp = self._state.members[i].hparams
            self.models.append(m)
            self.optimizers.append(
                optim.AdamW(learning_rate=float(hp.learning_rate), weight_decay=float(hp.weight_decay))
            )
        self.history: list[dict[str, Any]] = []

    @property
    def state(self) -> _core.PbtState:
        return self._state

    @property
    def best_model(self) -> nn.Module:
        return self.models[int(self._state.best_idx)]

    def step_round(
        self,
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        train_steps: int = 10,
        batch_size: int = 64,
    ) -> dict[str, Any]:
        y_tr_oh = _one_hot(y_train, self.num_classes)
        n = int(X_train.shape[0])
        fits: list[float] = []
        accs: list[float] = []

        for i, (model, opt) in enumerate(zip(self.models, self.optimizers)):
            hp = self._state.members[i].hparams
            opt.learning_rate = float(hp.learning_rate)
            opt.weight_decay = float(hp.weight_decay)

            def _loss(m: nn.Module, xb: mx.array, yoh: mx.array) -> mx.array:
                log_p = nn.log_softmax(m(xb), axis=-1)
                return -mx.mean(mx.sum(yoh * log_p, axis=-1))

            vag = nn.value_and_grad(model, _loss)
            for s in range(int(train_steps)):
                self._rng, k_aug = mx.random.split(self._rng)
                start = (s * batch_size) % max(1, n)
                end = min(n, start + batch_size)
                xb, yoh = apply_evolved_augmentation(X_train[start:end], y_tr_oh[start:end], hp, k_aug)
                loss, grads = vag(model, xb, yoh)
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)

            logits = model(X_val)
            preds = mx.argmax(logits, axis=-1).astype(mx.int32)
            acc = float(mx.mean(preds == y_val.astype(mx.int32)).item())
            vloss = float(mx.mean(nn.losses.cross_entropy(logits, y_val.astype(mx.int32))).item())
            fits.append(float(acc - 0.06 * min(5.0, vloss if math.isfinite(vloss) else 5.0)))
            accs.append(float(acc))

        res, self._state = _core.pbt_exploit_and_explore(self._state, fits, accs, self.config)

        # Copy live MLX weights from top donors into bottom exploited workers!
        for victim_idx, was_exploited in enumerate(res.exploited):
            if was_exploited:
                donor_idx = int(res.donor_indices[victim_idx])
                cloned_params = _clone_tree(self.models[donor_idx].parameters())
                self.models[victim_idx].update(cloned_params)
                hp = self._state.members[victim_idx].hparams
                self.optimizers[victim_idx] = optim.AdamW(
                    learning_rate=float(hp.learning_rate), weight_decay=float(hp.weight_decay)
                )
                mx.eval(self.models[victim_idx].parameters())

        best_m = self._state.members[int(self._state.best_idx)]
        rec = {
            "round": int(self._state.round),
            "best_accuracy": float(max(accs)),
            "mean_accuracy": float(np.mean(accs)),
            "member_accuracies": list(accs),
            "member_lrs": [float(m.hparams.learning_rate) for m in self._state.members],
            "member_noise": [float(m.hparams.aug_noise_std) for m in self._state.members],
            "member_mixup": [float(m.hparams.aug_mixup_alpha) for m in self._state.members],
            "exploited_pairs": [(int(d), i) for i, (d, ex) in enumerate(zip(res.donor_indices, res.exploited)) if ex],
            "best_lr": float(best_m.hparams.learning_rate),
            "best_aug_noise": float(best_m.hparams.aug_noise_std),
            "best_aug_mixup": float(best_m.hparams.aug_mixup_alpha),
        }
        self.history.append(rec)
        return rec


# ============================================================================
# 4. Meta-Learned Hebbian Plasticity (Najarro & Risi, 2020 NeurIPS)
# ============================================================================


class HebbianMetaLearner:
    """Evolves per-synapse ABCD Hebbian plasticity rules on Metal GPU from random birth weights."""

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        popsize: int = 128,
        sigma: float = 0.25,
        lr: float = 0.06,
        flip_step: int = 0,
        max_steps: int = 500,
        num_episodes: int = 4,
        seed: int = 0,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_params = int(_core.hebbian_mlp_num_params(4, self.hidden_dim, 2))
        self.flip_step = int(flip_step)
        self.max_steps = int(max_steps)
        self.num_episodes = int(num_episodes)
        self.es = OpenAIES(
            num_dims=self.num_params,
            popsize=int(popsize),
            sigma=float(sigma),
            lr=float(lr),
            seed=int(seed),
        )
        self._rng = mx.random.key(int(seed) + 77)
        self.best_hebb_params: mx.array | None = None
        self.best_return: float = -float("inf")
        self.history: list[dict[str, float]] = []

    def step(self) -> dict[str, float]:
        self._rng, k = mx.random.split(self._rng)
        pop = self.es.ask()
        mean_ret, post_ret = _core.hebbian_cartpole_rollout(
            pop,
            self.hidden_dim,
            k,
            num_episodes=self.num_episodes,
            max_steps=self.max_steps,
            flip_step=self.flip_step,
        )
        # Bonus weight on post-flip survival when testing online re-adaptation!
        fitness = mean_ret + (0.5 * post_ret if self.flip_step > 0 else 0.0)
        self.es.tell(pop, fitness)
        mx.eval(self.es.state, mean_ret, post_ret)

        idx = int(mx.argmax(mean_ret).item())
        gen_best = float(mean_ret[idx].item())
        gen_post = float(post_ret[idx].item())
        if gen_best > self.best_return:
            self.best_return = gen_best
            self.best_hebb_params = mx.array(pop[idx])

        rec = {
            "generation": float(self.es.generation),
            "best_return": float(self.best_return),
            "gen_best_return": float(gen_best),
            "mean_return": float(mx.mean(mean_ret).item()),
            "gen_post_flip": float(gen_post),
        }
        self.history.append(rec)
        return rec

    def record_episode(self, seed: int = 0, *, use_mean: bool = True) -> _core.HebbianEpisodeTrace:
        params = self.es.mean if (use_mean or self.best_hebb_params is None) else self.best_hebb_params
        return _core.hebbian_cartpole_record(
            params,
            self.hidden_dim,
            seed=int(seed),
            max_steps=self.max_steps,
            flip_step=self.flip_step,
        )


# ============================================================================
# 5. Evolved Gradient Optimizer (Bello et al. 2017 / Symbolic Update Rule)
# ============================================================================


class MetaLearnedOptimizer:
    """Parametric symbolic gradient update rule combining Adam, Lion sign-momentum & decay.

    Parameterized by 7 real meta-parameters ``psi``:
      ``lr, beta1, beta2, w_adam, w_sign_m, w_raw_g, weight_decay``
    """

    def __init__(self, psi: Sequence[float] | mx.array) -> None:
        v = [float(x) for x in np.asarray(psi, dtype=np.float32).reshape(-1)]
        # Map unconstrained CMA-ES coordinates into valid optimizer ranges
        self.lr = float(10.0 ** np.clip(v[0], -3.5, -0.7))
        self.beta1 = float(1.0 / (1.0 + math.exp(-np.clip(v[1], -3.0, 4.0))))
        self.beta2 = float(0.80 + 0.199 / (1.0 + math.exp(-np.clip(v[2], -3.0, 4.0))))
        self.w_adam = float(np.clip(v[3], -0.5, 2.5))
        self.w_sign_m = float(np.clip(v[4], -0.5, 2.5))
        self.w_raw_g = float(np.clip(v[5], -0.5, 2.0))
        self.weight_decay = float(max(0.0, np.clip(v[6], -0.02, 0.08)))
        self._m: dict[str, mx.array] = {}
        self._v: dict[str, mx.array] = {}
        self._t = 0

    def update(self, model: nn.Module, grads: Any) -> None:
        self._t += 1
        flat_p = dict(tree_flatten(model.parameters()))
        flat_g = dict(tree_flatten(grads))
        new_flat: list[tuple[str, mx.array]] = []
        bc1 = 1.0 - (self.beta1 ** self._t)
        bc2 = 1.0 - (self.beta2 ** self._t)
        for k, p in flat_p.items():
            if k not in flat_g:
                new_flat.append((k, p))
                continue
            g = mx.clip(flat_g[k], -5.0, 5.0)
            m_prev = self._m.get(k, mx.zeros_like(p))
            v_prev = self._v.get(k, mx.zeros_like(p))
            m = self.beta1 * m_prev + (1.0 - self.beta1) * g
            v = self.beta2 * v_prev + (1.0 - self.beta2) * (g * g)
            self._m[k] = m
            self._v[k] = v

            m_hat = m / max(1e-6, bc1)
            v_hat = v / max(1e-6, bc2)
            adam_term = m_hat / (mx.sqrt(v_hat) + 1e-6)
            sign_term = mx.sign(m)
            step_dir = self.w_adam * adam_term + self.w_sign_m * sign_term + self.w_raw_g * g
            p_new = p - self.lr * (step_dir + self.weight_decay * p)
            new_flat.append((k, p_new))
        model.update(tree_unflatten(new_flat))

    def describe(self) -> str:
        return (
            f"lr={self.lr:.4f} β1={self.beta1:.2f} β2={self.beta2:.3f} "
            f"[{self.w_adam:.2f}·Adam + {self.w_sign_m:.2f}·SignM + {self.w_raw_g:.2f}·g]"
        )


class EvolvedOptimizer:
    """CMA-ES outer loop discovering high-speed MLX gradient update rules."""

    def __init__(self, *, popsize: int = 12, sigma: float = 0.45, seed: int = 0) -> None:
        # Center near classic Adam (lr=0.02 -> log10=-1.7, beta1~0.88, beta2~0.98, w_adam=1, w_sign=0, w_g=0)
        init_mean = mx.array([-1.7, 2.0, 2.2, 1.0, 0.2, 0.0, 0.002], dtype=mx.float32)
        self.cma = CMAES(num_dims=7, popsize=int(popsize), sigma=float(sigma), seed=int(seed), init_mean=init_mean)
        self.best_psi: mx.array = init_mean
        self.best_loss: float = float("inf")
        self.history: list[dict[str, Any]] = []

    def step(
        self,
        model_fn: Callable[[], nn.Module],
        X_train: mx.array,
        y_train: mx.array,
        X_val: mx.array,
        y_val: mx.array,
        *,
        inner_steps: int = 20,
        seed: int = 0,
    ) -> dict[str, Any]:
        pop = self.cma.ask()
        mx.eval(pop)
        fits: list[float] = []
        losses: list[float] = []
        for i in range(int(pop.shape[0])):
            psi = pop[i]
            mx.random.seed(int(seed))
            model = model_fn()
            opt = MetaLearnedOptimizer(psi)

            def _loss(m: nn.Module, x: mx.array, y: mx.array) -> mx.array:
                return mx.mean(nn.losses.cross_entropy(m(x), y.astype(mx.int32)))

            vag = nn.value_and_grad(model, _loss)
            ok = True
            for _ in range(int(inner_steps)):
                loss, grads = vag(model, X_train, y_train)
                opt.update(model, grads)
                mx.eval(model.parameters(), loss)
                if not math.isfinite(float(loss.item())):
                    ok = False
                    break

            if not ok:
                fits.append(-10.0)
                losses.append(10.0)
                continue

            vloss = float(_loss(model, X_val, y_val).item())
            if not math.isfinite(vloss):
                vloss = 10.0
            fits.append(-vloss)
            losses.append(vloss)
            if vloss < self.best_loss:
                self.best_loss = vloss
                self.best_psi = mx.array(psi)

        self.cma.tell(pop, mx.array(fits, dtype=mx.float32))
        mx.eval(self.cma.state, self.best_psi)
        best_opt = MetaLearnedOptimizer(self.best_psi)
        rec = {
            "generation": int(self.cma.generation),
            "best_val_loss": float(self.best_loss),
            "gen_best_val_loss": float(min(losses)),
            "best_desc": best_opt.describe(),
            "best_psi": np.asarray(self.best_psi, dtype=np.float32).copy(),
        }
        self.history.append(rec)
        return rec
