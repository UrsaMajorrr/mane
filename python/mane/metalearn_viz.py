"""Visualization & Animation Framework for Chapter 11 Evolutionary Meta-Learning.

Provides reusable Matplotlib primitives and 4-panel animated dashboards:
- :func:`animate_metalearn_loss_act_pbt` — GLO/TaylorGLO loss curves, PANGAEA
  parametric activations, and PBT + evolved augmentation schedule dynamics.
- :func:`animate_metalearn_hebbian_and_opt` — Live CartPole balancing from 100%
  random birth weights via Metal GPU ABCD Hebbian plasticity + live synaptic
  weight-matrix self-organization + Evolved Optimizer vs. Adam/SGD.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_BG = "#0b1120"
_PANEL = "#0f172a"
_GRID = "#1e293b"
_FG = "#e2e8f0"
_MUTED = "#94a3b8"
_CYAN = "#38bdf8"
_EMERALD = "#34d399"
_VIOLET = "#a78bfa"
_GOLD = "#fbbf24"
_CORAL = "#fb7185"


def _require_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    return plt, animation, patches


def animate_metalearn_loss_act_pbt(
    loss_snapshots: Sequence[dict[str, Any]],
    p_grid: np.ndarray,
    ce_curve: np.ndarray,
    act_snapshots: Sequence[dict[str, Any]],
    x_grid: np.ndarray,
    pbt_history: Sequence[dict[str, Any]],
    static_baseline_curve: Sequence[float],
    output_path: str | Path,
    *,
    fps: int = 3,
    hold_end: int = 8,
) -> Path:
    """Render 4-panel Chapter 11 showcase: GLO/TaylorGLO, PANGAEA, and PBT + Aug Schedules."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = max(len(loss_snapshots), len(act_snapshots), len(pbt_history))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end

    fig = plt.figure(figsize=(14.6, 8.4), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.31, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_act = fig.add_subplot(gs[0, 1])
    ax_pbt = fig.add_subplot(gs[1, 0])
    ax_sched = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Chapter 11 Meta-Learning (Part 1) — GLO/TaylorGLO Losses, PANGAEA Activations & PBT Augmentation",
        color=_FG,
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    relu_y = np.maximum(0.0, x_grid)
    swish_y = x_grid / (1.0 + np.exp(-x_grid))

    def _draw(fi: int):
        li = min(fi, len(loss_snapshots) - 1)
        ai = min(fi, len(act_snapshots) - 1)
        pi = min(fi, len(pbt_history) - 1)
        ls = loss_snapshots[li]
        asnap = act_snapshots[ai]
        ps = pbt_history[pi]

        sub.set_text(
            f"TaylorGLO Acc {ls['tglo_acc']*100:.1f}% / GLO Acc {ls['glo_acc']*100:.1f}% (CE {ls['ce_acc']*100:.1f}%)   •   "
            f"PANGAEA Acc {asnap['best_acc']*100:.1f}% (ReLU {asnap['relu_acc']*100:.1f}%)   •   "
            f"PBT Round {ps['round']} Best {ps['best_accuracy']*100:.1f}% (Static {static_baseline_curve[min(pi, len(static_baseline_curve)-1)]*100:.1f}%)"
        )

        # Panel 1: Evolved Loss Landscape L(y=1, p)
        ax_loss.clear()
        ax_loss.set_facecolor(_PANEL)
        # Normalize curves to [0, 1] scale for visual comparison of loss geometry
        def _norm01(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float32)
            lo, hi = float(np.min(a)), float(np.max(a))
            return (a - lo) / max(1e-5, hi - lo)

        ax_loss.plot(p_grid, _norm01(ce_curve), color=_MUTED, lw=1.7, ls=":", label=f"Cross-Entropy ({ls['ce_acc']*100:.1f}%)")
        ax_loss.plot(p_grid, _norm01(ls["glo_curve"]), color=_CYAN, lw=2.1, label=f"GLO GP Tree ({ls['glo_acc']*100:.1f}%)")
        ax_loss.plot(p_grid, _norm01(ls["tglo_curve"]), color=_GOLD, lw=2.3, label=f"TaylorGLO CMA-ES ({ls['tglo_acc']*100:.1f}%)")
        ax_loss.set_xlim(0.0, 1.0)
        ax_loss.set_ylim(-0.08, 1.12)
        ax_loss.set_xlabel("Predicted Probability p (for true class y = 1)", color=_MUTED, fontsize=8.3)
        ax_loss.set_ylabel("Normalized Loss Shape L(1, p)", color=_MUTED, fontsize=8.3)
        ax_loss.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_loss.tick_params(colors=_MUTED, labelsize=8.0)
        ax_loss.legend(loc="upper right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        expr_short = ls["glo_expr"][:34] + ("…" if len(ls["glo_expr"]) > 34 else "")
        ax_loss.set_title(
            f"11.3.1 Evolved Loss Functions (Gen {ls['gen']}) — GLO: {expr_short}",
            color=_GOLD,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_loss.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

        # Panel 2: PANGAEA Evolved Parametric Activation
        ax_act.clear()
        ax_act.set_facecolor(_PANEL)
        ax_act.axhline(0.0, color="#334155", lw=0.8)
        ax_act.axvline(0.0, color="#334155", lw=0.8)
        ax_act.plot(x_grid, relu_y, color=_MUTED, lw=1.5, ls=":", label=f"ReLU ({asnap['relu_acc']*100:.1f}%)")
        ax_act.plot(x_grid, swish_y, color=_CYAN, lw=1.6, ls="--", label="SiLU / Swish")
        ax_act.plot(x_grid, asnap["act_y"], color=_VIOLET, lw=2.5, label=f"PANGAEA ({asnap['best_acc']*100:.1f}%)")
        ax_act.set_xlim(float(x_grid.min()), float(x_grid.max()))
        ax_act.set_ylim(-2.2, 4.2)
        ax_act.set_xlabel("Pre-Activation x", color=_MUTED, fontsize=8.3)
        ax_act.set_ylabel("Activation φ(x)", color=_MUTED, fontsize=8.3)
        ax_act.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_act.tick_params(colors=_MUTED, labelsize=8.0)
        ax_act.legend(loc="upper left", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        pexpr = asnap["expr"][:34] + ("…" if len(asnap["expr"]) > 34 else "")
        ax_act.set_title(
            f"11.3.2 PANGAEA Parametric Activation (Gen {asnap['gen']}) — {pexpr}",
            color=_VIOLET,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_act.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.2)

        # Panel 3: PBT Population Accuracies & Exploit Jumps vs Static Adam
        ax_pbt.clear()
        ax_pbt.set_facecolor(_PANEL)
        rounds = [h["round"] for h in pbt_history[: pi + 1]]
        n_mem = len(pbt_history[0]["member_accuracies"])
        for m_i in range(n_mem):
            ys = [h["member_accuracies"][m_i] * 100.0 for h in pbt_history[: pi + 1]]
            ax_pbt.plot(rounds, ys, color=_CYAN, lw=1.0, alpha=0.35)
        best_pbt = [h["best_accuracy"] * 100.0 for h in pbt_history[: pi + 1]]
        ax_pbt.plot(rounds, best_pbt, color=_EMERALD, lw=2.4, label=f"PBT Best ({best_pbt[-1]:.1f}%)")
        stat_y = [static_baseline_curve[min(k, len(static_baseline_curve) - 1)] * 100.0 for k in range(pi + 1)]
        ax_pbt.plot(rounds, stat_y, color=_CORAL, lw=2.0, ls="--", label=f"Static Adam ({stat_y[-1]:.1f}%)")
        # Mark current exploit events
        if ps["exploited_pairs"]:
            ex_y = [ps["member_accuracies"][v] * 100.0 for _, v in ps["exploited_pairs"]]
            ax_pbt.scatter([ps["round"]] * len(ex_y), ex_y, s=42, color=_GOLD, zorder=5, label="Exploit+Explore copy")
        ax_pbt.set_xlim(0.7, len(pbt_history) + 0.3)
        ax_pbt.set_ylim(25.0, 102.0)
        ax_pbt.set_xlabel("PBT Round (Exploit & Explore)", color=_MUTED, fontsize=8.3)
        ax_pbt.set_ylabel("Validation Accuracy (%)", color=_MUTED, fontsize=8.3)
        ax_pbt.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_pbt.tick_params(colors=_MUTED, labelsize=8.0)
        ax_pbt.legend(loc="lower right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_pbt.set_title(
            f"11.3.3 Population-Based Training (Round {ps['round']}/{len(pbt_history)})",
            color=_EMERALD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_pbt.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: PBT Dynamic LR & Data Augmentation Schedules
        ax_sched.clear()
        ax_sched.set_facecolor(_PANEL)
        best_lr = [h["best_lr"] * 1000.0 for h in pbt_history[: pi + 1]]  # in 1e-3 units
        best_noise = [h["best_aug_noise"] for h in pbt_history[: pi + 1]]
        best_mixup = [h["best_aug_mixup"] for h in pbt_history[: pi + 1]]
        ax_sched.plot(rounds, best_noise, color=_CYAN, lw=2.1, marker="o", ms=3.5, label=f"Noise σ ({best_noise[-1]:.2f})")
        ax_sched.plot(rounds, best_mixup, color=_VIOLET, lw=2.1, marker="s", ms=3.5, label=f"Mixup α ({best_mixup[-1]:.2f})")
        ax_sched.plot(
            rounds,
            [v / 30.0 for v in best_lr],
            color=_GOLD,
            lw=2.1,
            marker="^",
            ms=3.8,
            label=f"LR ({best_lr[-1]:.1f}e-3, scaled)",
        )
        ax_sched.set_xlim(0.7, len(pbt_history) + 0.3)
        ax_sched.set_ylim(-0.02, 0.72)
        ax_sched.set_xlabel("PBT Round", color=_MUTED, fontsize=8.3)
        ax_sched.set_ylabel("Augmentation Intensity / Scaled LR", color=_MUTED, fontsize=8.3)
        ax_sched.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_sched.tick_params(colors=_MUTED, labelsize=8.0)
        ax_sched.legend(loc="upper right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_sched.set_title(
            "11.3.3 Evolved Online Augmentation & LR Schedule (Best Worker)",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_sched.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


def animate_metalearn_hebbian_and_opt(
    hebb_trace: Any,
    hebb_history: Sequence[dict[str, float]],
    opt_curves: dict[str, Sequence[float]],
    opt_desc: str,
    output_path: str | Path,
    *,
    fps: int = 18,
    hold_end: int = 18,
) -> Path:
    """Render 4-panel Chapter 11 Part 2: Metal GPU Hebbian Plasticity + Evolved Optimizer."""
    plt, animation, patches = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    states = np.asarray(hebb_trace.states, dtype=np.float32)  # (T, 4)
    norms = np.asarray(hebb_trace.weight_norms, dtype=np.float32)  # (T, 2)
    w1_snaps = np.asarray(hebb_trace.w1_snapshots, dtype=np.float32)  # (S, 4, H)
    T = len(states)
    stride = max(1, T // 80)
    t_indices = list(range(0, T, stride))
    if t_indices[-1] != T - 1:
        t_indices.append(T - 1)
    frame_ids = t_indices + [T - 1] * hold_end

    fig = plt.figure(figsize=(14.6, 8.4), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.31, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_cp = fig.add_subplot(gs[0, 0])
    ax_w1 = fig.add_subplot(gs[0, 1])
    ax_hebb = fig.add_subplot(gs[1, 0])
    ax_opt = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Chapter 11 Meta-Learning (Part 2) — Metal GPU ABCD Hebbian Plasticity & Evolved Gradient Optimizer",
        color=_FG,
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    gens = [h["generation"] for h in hebb_history]
    best_rets = [h["best_return"] for h in hebb_history]
    mean_rets = [h["mean_return"] for h in hebb_history]

    # Static panels (bottom row) drawn once or progressively revealed
    def _draw(step_t: int):
        x, _, theta, _ = states[step_t]
        frac = step_t / max(1, T - 1)
        snap_idx = min(len(w1_snaps) - 1, int(frac * (len(w1_snaps) - 1)))

        sub.set_text(
            f"Hebbian CartPole from 100% Random Birth Weights (t={step_t+1:3d}/{T}, Return={hebb_trace.total_return:.0f})   •   "
            f"Live ||W1||={norms[step_t, 0]:.2f}, ||W2||={norms[step_t, 1]:.2f}   •   "
            f"Evolved Optimizer: {opt_desc}"
        )

        # Panel 1: Live CartPole controlled by self-organizing random-weight Hebbian network
        ax_cp.clear()
        ax_cp.set_facecolor(_PANEL)
        ax_cp.axhline(0.0, color="#334155", lw=2.0)
        ax_cp.axvline(-2.4, color=_CORAL, lw=1.2, ls="--", alpha=0.6)
        ax_cp.axvline(2.4, color=_CORAL, lw=1.2, ls="--", alpha=0.6)
        cart_w, cart_h = 0.44, 0.24
        ax_cp.add_patch(
            patches.FancyBboxPatch(
                (x - cart_w / 2, 0.02),
                cart_w,
                cart_h,
                boxstyle="round,pad=0.02,rounding_size=0.04",
                facecolor=_CYAN,
                edgecolor=_FG,
                lw=1.3,
                zorder=4,
            )
        )
        pole_len = 1.15
        px = x + pole_len * math.sin(float(theta))
        py = cart_h + 0.02 + pole_len * math.cos(float(theta))
        ax_cp.plot([x, px], [cart_h + 0.02, py], color=_GOLD, lw=4.5, solid_capstyle="round", zorder=5)
        ax_cp.scatter([x], [cart_h + 0.02], s=36, color=_FG, zorder=6)
        ax_cp.scatter([px], [py], s=48, color=_EMERALD, edgecolors=_BG, lw=0.8, zorder=6)
        ax_cp.text(
            -2.25,
            1.42,
            f"Step t = {step_t+1}/{T}\nBirth W ~ U(-0.15, 0.15)\nZero Backprop Gradients!",
            color=_FG,
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", fc=_BG, ec=_CYAN, alpha=0.9),
        )
        ax_cp.set_xlim(-2.6, 2.6)
        ax_cp.set_ylim(-0.15, 1.75)
        ax_cp.set_xticks([])
        ax_cp.set_yticks([])
        ax_cp.set_title(
            f"11.3.4 Hebbian Plasticity (Najarro & Risi 2020) — Random Birth → Solved ({hebb_trace.total_return:.0f}/500)",
            color=_CYAN,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_cp.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.3)

        # Panel 2: Live Synaptic Self-Organization (W1 Heatmap + Norm Trajectory)
        ax_w1.clear()
        ax_w1.set_facecolor(_PANEL)
        w1 = w1_snaps[snap_idx]  # (4, H)
        ax_w1.imshow(w1, aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5, interpolation="nearest")
        ax_w1.set_yticks([0, 1, 2, 3])
        ax_w1.set_yticklabels(["x", "x_dot", "θ", "θ_dot"], color=_FG, fontsize=8.3, fontweight="bold")
        ax_w1.set_xlabel(
            f"Hidden Neuron j  (Live Lifetime Self-Organization: ||W1||_F = {norms[step_t,0]:.2f}, ||W2||_F = {norms[step_t,1]:.2f})",
            color=_MUTED,
            fontsize=8.0,
        )
        ax_w1.tick_params(colors=_MUTED, labelsize=8.0)
        ax_w1.set_title(
            f"Live Plastic Synaptic Matrix W1 (t={step_t+1} | Δw = η(A·pre·post + B·pre + C·post + D))",
            color=_VIOLET,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_w1.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.3)

        # Panel 3: Metal GPU Hebbian Meta-Learning Curve + Live Weight Norm Inset
        ax_hebb.clear()
        ax_hebb.set_facecolor(_PANEL)
        n_g = max(1, int(round((step_t + 1) / max(1, T) * len(gens))))
        ax_hebb.plot(gens[:n_g], best_rets[:n_g], color=_EMERALD, lw=2.3, label=f"Best Plastic Rule ({best_rets[n_g-1]:.0f})")
        ax_hebb.plot(gens[:n_g], mean_rets[:n_g], color=_CYAN, lw=1.7, alpha=0.80, label=f"Pop Mean ({mean_rets[n_g-1]:.0f})")
        ax_hebb.axhline(500.0, color=_GOLD, lw=1.0, ls="--", alpha=0.7)
        ax_hebb.set_xlim(0, max(5, gens[-1] + 1))
        ax_hebb.set_ylim(0, 530)
        ax_hebb.set_xlabel("OpenAI-ES Meta-Generation (Metal GPU Kernel)", color=_MUTED, fontsize=8.3)
        ax_hebb.set_ylabel("Episode Return (from Random Birth Weights)", color=_MUTED, fontsize=8.3)
        ax_hebb.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_hebb.tick_params(colors=_MUTED, labelsize=8.0)
        ax_hebb.legend(loc="lower right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_hebb.set_title(
            "Metal GPU Hebbian Meta-Evolution (Random Init Every Episode)",
            color=_EMERALD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_hebb.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: Evolved Gradient Optimizer vs SGD & Adam
        ax_opt.clear()
        ax_opt.set_facecolor(_PANEL)
        styles = {
            "SGD": (_MUTED, ":", 1.8),
            "Adam": (_CYAN, "--", 2.0),
            "Evolved Optimizer": (_GOLD, "-", 2.6),
        }
        max_steps = max(len(v) for v in opt_curves.values())
        reveal = max(2, int(round((step_t + 1) / max(1, T) * max_steps)))
        for name, vals in opt_curves.items():
            col, ls, lw = styles.get(name, (_VIOLET, "-", 2.0))
            k = min(reveal, len(vals))
            ax_opt.plot(range(1, k + 1), vals[:k], color=col, ls=ls, lw=lw, label=f"{name} ({vals[k-1]:.3f})")
        ax_opt.set_xlim(1, max_steps)
        ax_opt.set_ylim(0.0, max(1.0, max(max(v) for v in opt_curves.values()) * 1.08))
        ax_opt.set_xlabel("Inner-Loop Training Step", color=_MUTED, fontsize=8.3)
        ax_opt.set_ylabel("Validation Cross-Entropy Loss (↓)", color=_MUTED, fontsize=8.3)
        ax_opt.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_opt.tick_params(colors=_MUTED, labelsize=8.0)
        ax_opt.legend(loc="upper right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_opt.set_title(
            "11.3.4 CMA-ES Evolved Gradient Optimizer vs. SGD & Adam",
            color=_GOLD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_opt.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


__all__ = [
    "animate_metalearn_hebbian_and_opt",
    "animate_metalearn_loss_act_pbt",
]
