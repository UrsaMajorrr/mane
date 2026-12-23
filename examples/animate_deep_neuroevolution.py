"""Deep Neuroevolution Showcase: DIP (Risi & Stanley, 2021) & CoDeepNEAT (Miikkulainen et al., 2019).

Runs BOTH algorithms natively on Apple Silicon Metal GPU:
  1. **DIP vs. Standard GA** on a coupled heterogeneous Encoder -> Controller credit-assignment
     benchmark where upstream mutations temporarily break downstream alignment.
  2. **CoDeepNEAT 2D-CNN NAS** evolving two coevolving populations (Modules & Blueprints)
     of multi-layer Conv2d / DepthwiseSep / Residual MLX architectures on a noisy 4-class
     16x16 spatial texture classification benchmark.

Renders the 2x2 showcase animation to ``assets/deep_neuroevolution.gif``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def _pack_plan(plan, params: int) -> dict:
    return {
        "num_modules": int(plan.num_modules),
        "depth": int(plan.depth),
        "lr": float(plan.learning_rate),
        "params": int(params),
        "edges": [(int(u), int(v)) for u, v in plan.edges],
        "layers": [
            {
                "is_input": bool(l.is_input),
                "is_output": bool(l.is_output),
                "type": int(l.layer_type.value),
                "w": int(l.width),
                "k": int(l.kernel_size),
                "act": int(l.activation.value),
                "species": int(l.source_module_species),
            }
            for l in plan.layers
        ],
    }


def _make_hard_textures(n_per_class: int = 80, H: int = 16, seed: int = 7):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, H), indexing="ij")
    xs, ys = [], []
    for c in range(4):
        for _ in range(n_per_class):
            ph = rng.uniform(0, 2 * np.pi)
            freq = rng.uniform(2.0, 5.0)
            sx, sy = rng.uniform(-0.35, 0.35, size=2)
            rot = rng.uniform(-0.25, 0.25)
            xr = (xx - sx) * np.cos(rot) - (yy - sy) * np.sin(rot)
            yr = (xx - sx) * np.sin(rot) + (yy - sy) * np.cos(rot)
            if c == 0:
                img = np.sin(freq * xr * np.pi + ph)
            elif c == 1:
                img = np.sin(freq * yr * np.pi + ph)
            elif c == 2:
                img = np.sin(freq * np.hypot(xr, yr) * np.pi + ph)
            else:
                img = np.sin(freq * xr * np.pi + ph) * np.sin(freq * yr * np.pi + ph)
            # High noise so deeper multi-module conv + norm + skip nets genuinely win!
            img = img + rng.normal(0, 0.75, size=(H, H))
            xs.append(img[..., None].astype(np.float32))
            ys.append(c)
    perm = rng.permutation(len(ys))
    return mx.array(np.stack(xs)[perm]), mx.array(np.array(ys, dtype=np.int32)[perm])


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate DIP & CoDeepNEAT on Metal GPU.")
    parser.add_argument("--out", type=Path, default=Path("assets/deep_neuroevolution.gif"))
    parser.add_argument("--dip-gens", type=int, default=220)
    parser.add_argument("--cdn-gens", type=int, default=10)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    t0 = time.perf_counter()

    # 1. DIP vs Standard GA on Coupled Heterogeneous Encoder -> Controller task
    d_enc, d_ctrl = 8, 16
    M_coup = mx.random.normal((d_enc, d_ctrl), key=mx.random.key(0)) * 1.1
    e_true = mx.ones((d_enc,), dtype=mx.float32) * 2.5

    def eval_hetero(X: mx.array) -> mx.array:
        enc = X[:, :d_enc]
        ctrl = X[:, d_enc:]
        rep_q = mx.exp(-0.22 * mx.mean((enc - e_true) ** 2, axis=1))
        target_ctrl = 2.0 * mx.sin(2.5 * (enc @ M_coup))
        ctrl_align = mx.exp(-2.8 * mx.mean((ctrl - target_ctrl) ** 2, axis=1))
        return rep_q * ctrl_align

    ga = mane.SimpleGA(d_enc + d_ctrl, popsize=64, sigma=0.20, elite_ratio=0.25, seed=3)
    dip = mane.DIP(
        [d_enc, d_ctrl],
        protected_modules=[0],
        module_mutate_probs=[0.20, 0.90],
        module_mutate_sigmas=[0.35, 0.22],
        popsize=64,
        offspring_size=64,
        init_sigma=0.25,
        seed=3,
    )
    dip_hist: list[dict] = []
    snap_dip = set(range(1, 15)) | set(range(15, args.dip_gens + 1, 6)) | {args.dip_gens}
    for g in range(1, args.dip_gens + 1):
        sg = ga.ask()
        ga.tell(sg, eval_hetero(sg))
        sd = dip.ask()
        dip.tell(sd, eval_hetero(sd))
        if g in snap_dip:
            dip_hist.append(
                {
                    "gen": g,
                    "ages": np.asarray(dip.pop_ages[:, 0], dtype=np.float32).copy(),
                    "fits": np.asarray(dip.pop_fitness, dtype=np.float32).copy(),
                    "ranks": np.asarray(dip.pop_rank, dtype=np.int32).copy(),
                    "dip_best": dip.best_fitness,
                    "ga_best": float(ga.best_fitness.item()),
                    "innovs": dip.total_upstream_innovations,
                }
            )
    print(f"  [DIP vs GA] {args.dip_gens}g in {time.perf_counter()-t0:.2f}s | DIP={dip.best_fitness:.3f} vs GA={float(ga.best_fitness.item()):.3f}")

    # 2. CoDeepNEAT 2D CNN NAS on noisy 4-class 16x16 textures
    t1 = time.perf_counter()
    X_tr, y_tr = _make_hard_textures(80, 16, seed=7)
    X_va, y_va = _make_hard_textures(40, 16, seed=99)
    cdn = mane.CoDeepNEAT(
        input_dim=1,
        output_dim=4,
        spatial_mode=True,
        module_popsize=12,
        blueprint_popsize=8,
        assemblies_per_gen=8,
        width_choices=(8, 16, 24),
        kernel_choices=(3, 5),
        mod_add_node_rate=0.35,
        mod_add_edge_rate=0.35,
        bp_add_node_rate=0.40,
        bp_add_edge_rate=0.35,
        seed=42,
    )
    cdn_hist: list[dict] = []
    best_acc_so_far = 0.0
    best_plan_packed = None
    for g in range(1, args.cdn_gens + 1):
        plans = cdn.ask()
        fits = []
        accs = []
        for i, plan in enumerate(plans):
            fit, model = cdn.evaluate_supervised(
                plan, X_tr, y_tr, X_va, y_va, epochs=6, batch_size=64, seed=g * 100 + i
            )
            acc = float(mx.mean(mx.argmax(model(X_va), axis=-1) == y_va).item())
            fits.append(fit)
            accs.append(acc)
            if acc >= best_acc_so_far:
                best_acc_so_far = acc
                best_plan_packed = _pack_plan(plan, model.num_parameters)
        cdn.tell(fits)
        cdn_hist.append(
            {
                "gen": g,
                "val_acc": best_acc_so_far,
                "mean_acc": float(np.mean(accs)),
                "best_plan": best_plan_packed,
                "mod_sp": cdn.num_module_species,
                "bp_sp": cdn.num_blueprint_species,
            }
        )
        print(
            f"  [CoDeepNEAT] Gen {g:2d}/{args.cdn_gens} | best_acc={best_acc_so_far*100:5.1f}%, "
            f"mean_acc={np.mean(accs)*100:5.1f}% | depth={best_plan_packed['depth']}, "
            f"mods={best_plan_packed['num_modules']}, params={best_plan_packed['params']:,}"
        )
    print(f"CoDeepNEAT finished in {time.perf_counter()-t1:.2f}s!")

    out = viz.animate_deep_neuroevolution(dip_hist, cdn_hist, args.out)
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
