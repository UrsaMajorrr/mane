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


def animate_hebbian_ood_adaptation(
    static_lt_trace: Any,
    hebb_lt_trace: Any,
    flip_trial: int,
    ood_regime_names: Sequence[str],
    static_scores: Sequence[float],
    hebb_scores: Sequence[float],
    output_path: str | Path,
    *,
    fps: int = 18,
    hold_end: int = 22,
) -> Path:
    """Render 4-panel live Lifetime OOD Adaptation Showcase: Static MLP vs. Neuromodulated Hebbian Plasticity."""
    plt, animation, patches = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s_states = np.asarray(static_lt_trace.states, dtype=np.float32)
    s_tids = np.asarray(static_lt_trace.trial_ids, dtype=np.int32)
    s_trets = np.asarray(static_lt_trace.trial_returns, dtype=np.float32)

    h_states = np.asarray(hebb_lt_trace.states, dtype=np.float32)
    h_tids = np.asarray(hebb_lt_trace.trial_ids, dtype=np.int32)
    h_trets = np.asarray(hebb_lt_trace.trial_returns, dtype=np.float32)
    h_mod = np.asarray(hebb_lt_trace.neuromod, dtype=np.float32)
    h_norms = np.asarray(hebb_lt_trace.weight_norms, dtype=np.float32)
    h_w1 = np.asarray(hebb_lt_trace.w1_trial_end, dtype=np.float32)  # (K, 6, H)

    K = len(h_trets)
    T = len(h_states)
    stride = max(1, T // 110)
    t_ids = list(range(0, T, stride))
    if t_ids[-1] != T - 1:
        t_ids.append(T - 1)
    frame_ids = t_ids + [T - 1] * hold_end

    # Precompute trial start step indices in h_states
    trial_starts = []
    for k in range(K):
        m = np.where(h_tids == k)[0]
        trial_starts.append(int(m[0]) if len(m) > 0 else T - 1)
    flip_step_h = trial_starts[min(flip_trial, K - 1)] if flip_trial > 0 else -1

    fig = plt.figure(figsize=(15.0, 8.6), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.33, left=0.06, right=0.96, top=0.87, bottom=0.09)
    ax_live = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_w1 = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE OOD Lifetime Adaptation — Static Evolved MLP vs. Neuromodulated ABCD Hebbian Plasticity",
        color=_FG,
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    def _draw_cart(ax, x_pos, theta, y_off, cart_col, pole_col, label_txt, alive: bool):
        ax.axhline(y_off, color="#334155", lw=1.4)
        cw, ch = 0.42, 0.20
        alpha = 0.95 if alive else 0.40
        ax.add_patch(
            patches.FancyBboxPatch(
                (x_pos - cw / 2, y_off + 0.02),
                cw,
                ch,
                boxstyle="round,pad=0.015,rounding_size=0.04",
                facecolor=cart_col,
                edgecolor=_FG,
                lw=1.1,
                alpha=alpha,
                zorder=4,
            )
        )
        plen = 0.72
        px = x_pos + plen * math.sin(float(theta))
        py = y_off + ch + 0.02 + plen * math.cos(float(theta))
        ax.plot([x_pos, px], [y_off + ch + 0.02, py], color=pole_col, lw=3.8, alpha=alpha, solid_capstyle="round", zorder=5)
        ax.scatter([px], [py], s=32, color=pole_col, alpha=alpha, zorder=6)
        ax.text(-2.45, y_off + 0.78, label_txt, color=cart_col if alive else _CORAL, fontsize=8.0, fontweight="bold")

    def _draw(step_h: int):
        cur_tr = int(h_tids[step_h])
        in_flip = (flip_trial > 0) and (cur_tr >= flip_trial)
        step_in_tr = step_h - trial_starts[cur_tr]

        # Match Static MLP at the SAME trial & same step-within-trial!
        s_tr_idx = np.where(s_tids == cur_tr)[0]
        if len(s_tr_idx) > 0:
            s_alive = step_in_tr < len(s_tr_idx)
            s_i = int(s_tr_idx[min(step_in_tr, len(s_tr_idx) - 1)])
            s_step_disp = min(step_in_tr + 1, len(s_tr_idx))
        else:
            s_alive = False
            s_i = len(s_states) - 1
            s_step_disp = 0

        sub.set_text(
            f"6-Trial Lifetime (Random Birth W, Zero Gradients)  •  Trial {cur_tr+1}/{K} "
            f"({'⚡ INVERTED MOTORS (-1)' if in_flip else 'NORMAL MOTORS (+1)'})  •  "
            f"Trial Return: Static={s_trets[cur_tr]:.0f} vs Hebbian={h_trets[cur_tr]:.0f}"
        )

        # Panel 1: Side-by-Side Live CartPole at current Trial
        ax_live.clear()
        ax_live.set_facecolor("#1c0d1f" if in_flip else _PANEL)
        ax_live.axvline(-2.4, color=_CORAL, lw=1.0, ls="--", alpha=0.5)
        ax_live.axvline(2.4, color=_CORAL, lw=1.0, ls="--", alpha=0.5)

        h_lbl = f"Hebbian Plastic (Trial {cur_tr+1}): t={step_in_tr+1}  (End={h_trets[cur_tr]:.0f})"
        s_lbl = (
            f"Static MLP (Trial {cur_tr+1}): t={s_step_disp} "
            f"{'(BALANCING)' if s_alive else f'— COLLAPSED @ {s_trets[cur_tr]:.0f}!'}"
        )
        _draw_cart(ax_live, float(h_states[step_h, 0]), float(h_states[step_h, 2]), 1.15, _EMERALD, _GOLD, h_lbl, True)
        _draw_cart(ax_live, float(s_states[s_i, 0]), float(s_states[s_i, 2]), 0.0, _CORAL, _MUTED, s_lbl, s_alive)

        banner = (
            f"⚡ TRIAL {cur_tr+1}/{K}: OOD MOTOR POLARITY INVERTED! ⚡"
            if in_flip
            else f"TRIAL {cur_tr+1}/{K}: NOMINAL POLARITY (+1)"
        )
        ax_live.text(
            0.0,
            2.30,
            banner,
            ha="center",
            va="center",
            color=_GOLD if in_flip else _CYAN,
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#3b0764" if in_flip else _BG, ec=_GOLD if in_flip else _CYAN, lw=1.1),
        )
        ax_live.set_xlim(-2.6, 2.6)
        ax_live.set_ylim(-0.15, 2.52)
        ax_live.set_xticks([])
        ax_live.set_yticks([])
        ax_live.set_title(
            "Live Multi-Trial OOD Shock (Weights Persist Across Trials)",
            color=_GOLD if in_flip else _CYAN,
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_live.spines.values():
            sp.set_color(_GOLD if in_flip else _CYAN)
            sp.set_linewidth(1.5 if in_flip else 1.2)

        # Panel 2: Trial-by-Trial Recovery Curve Across Lifetime
        ax_tr.clear()
        ax_tr.set_facecolor(_PANEL)
        tr_xs = np.arange(1, K + 1)
        ax_tr.plot(tr_xs[: cur_tr + 1], s_trets[: cur_tr + 1], color=_CORAL, lw=2.3, marker="o", ms=6, label="Static Evolved MLP")
        ax_tr.plot(tr_xs[: cur_tr + 1], h_trets[: cur_tr + 1], color=_EMERALD, lw=2.6, marker="^", ms=6.5, label="Neuromodulated Hebbian")
        if flip_trial > 0:
            ax_tr.axvline(flip_trial + 0.5, color=_GOLD, lw=1.8, ls="--", label=f"Motors Flip @ Trial {flip_trial+1}")
            ax_tr.axvspan(flip_trial + 0.5, K + 0.4, color=_GOLD, alpha=0.08)
        ax_tr.set_xlim(0.7, K + 0.3)
        ax_tr.set_ylim(0, max(430.0, float(np.max(h_trets)) * 1.10))
        ax_tr.set_xticks(tr_xs)
        ax_tr.set_xticklabels([f"T{k}" for k in tr_xs], color=_FG, fontsize=8.3, fontweight="bold")
        ax_tr.set_xlabel("Consecutive Lifetime Trial (Zero Gradient Updates)", color=_MUTED, fontsize=8.2)
        ax_tr.set_ylabel("Episode Return (Max 400)", color=_MUTED, fontsize=8.2)
        ax_tr.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_tr.tick_params(colors=_MUTED, labelsize=8.0)
        ax_tr.legend(loc="lower left", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_tr.set_title(
            f"Online Lifetime Recovery Across Sudden Motor Inversion (||W1||={h_norms[step_h,0]:.1f}, m_t={h_mod[step_h]:+.2f})",
            color=_VIOLET,
            fontsize=9.1,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_tr.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.2)

        # Panel 3: Grouped Bar Chart Across All OOD Regimes (24 Fresh Random-Birth Lifetimes)
        ax_bar.clear()
        ax_bar.set_facecolor(_PANEL)
        xs = np.arange(len(ood_regime_names))
        w = 0.35
        ax_bar.bar(xs - w / 2, static_scores, width=w, color=_CORAL, alpha=0.90, label="Static Meta-Trained MLP")
        ax_bar.bar(xs + w / 2, hebb_scores, width=w, color=_EMERALD, alpha=0.95, label="Neuromodulated Hebbian")
        for i in range(len(xs)):
            ax_bar.text(xs[i] + w / 2, hebb_scores[i] + 8, f"{hebb_scores[i]:.0f}", ha="center", color=_EMERALD, fontsize=7.2, fontweight="bold")
            ax_bar.text(xs[i] - w / 2, static_scores[i] + 8, f"{static_scores[i]:.0f}", ha="center", color=_CORAL, fontsize=7.2)
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels(ood_regime_names, color=_FG, fontsize=7.3, fontweight="bold")
        ax_bar.set_ylim(0, 455)
        ax_bar.set_ylabel("Adapted Return (Late Trials, Max 400)", color=_MUTED, fontsize=8.2)
        ax_bar.grid(True, axis="y", color=_GRID, alpha=0.65, lw=0.7)
        ax_bar.tick_params(colors=_MUTED, labelsize=8.0)
        ax_bar.legend(loc="upper right", fontsize=7.4, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_bar.set_title(
            "Zero-Shot OOD Adaptation Suite (24 Lifetimes Each, Unseen Physics Combos)",
            color=_EMERALD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_bar.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: Live Plastic Weight Matrix W1 (6 x H) Rewiring Across Trials
        ax_w1.clear()
        ax_w1.set_facecolor(_PANEL)
        w_cur = h_w1[cur_tr]
        ax_w1.imshow(w_cur, aspect="auto", cmap="coolwarm", vmin=-3.5, vmax=3.5, interpolation="nearest")
        ax_w1.set_yticks(range(6))
        ax_w1.set_yticklabels(["x", "x_dot", "θ", "θ_dot", "a_{t-1}", "fail"], color=_FG, fontsize=8.0, fontweight="bold")
        diff_from_pre = (
            float(np.linalg.norm(w_cur - h_w1[max(0, flip_trial - 1)])) if (flip_trial > 0 and cur_tr >= flip_trial) else 0.0
        )
        ax_w1.set_xlabel(
            f"Hidden Neuron j  |  Synaptic Rewiring vs Pre-Flip: ||ΔW1||_F = {diff_from_pre:.2f}",
            color=_MUTED,
            fontsize=8.1,
        )
        ax_w1.tick_params(colors=_MUTED, labelsize=8.0)
        ax_w1.set_title(
            f"Self-Rewiring Synaptic Matrix W1 @ End of Trial {cur_tr+1} ({'Inverted' if in_flip else 'Normal'})",
            color=_GOLD,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_w1.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


def animate_es_maml_showcase(
    nav_snapshots: Sequence[dict[str, Any]],
    test_goals: np.ndarray,
    sine_snapshots: Sequence[dict[str, Any]],
    sine_x_grid: np.ndarray,
    sine_y_true: np.ndarray,
    sine_x_sup: np.ndarray,
    sine_y_sup: np.ndarray,
    adapt_steps_x: Sequence[int],
    adapt_curves_nav: dict[str, Sequence[float]],
    output_path: str | Path,
    *,
    fps: int = 3,
    hold_end: int = 10,
) -> Path:
    """Render 4-panel ES-MAML Showcase (Song et al., 2020 ICLR):
    1. Fused Metal GPU 2D Goal Navigation (Pre- vs 1-Step Zero-Order ES Adaptation)
    2. Few-Shot Sine-Wave Meta-Regression (ES-MAML vs Pretrained Baseline)
    3. Meta-Learning Adaptation Gap (Pre- vs Post-Adaptation Curves)
    4. Adaptation Speed on Held-Out OOD Goals (0, 1, 2, 3, 5 Inner Steps)
    """
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = max(len(nav_snapshots), len(sine_snapshots))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end

    fig = plt.figure(figsize=(14.8, 8.5), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.31, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_nav = fig.add_subplot(gs[0, 0])
    ax_sin = fig.add_subplot(gs[0, 1])
    ax_gap = fig.add_subplot(gs[1, 0])
    ax_spd = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE ES-MAML (Song et al., 2020 ICLR) — Simple Hessian-Free Meta-Learning on Metal GPU",
        color=_FG,
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    goal_colors = [_CYAN, _EMERALD, _GOLD, _VIOLET, _CORAL, "#60a5fa", "#f472b6", "#a3e635"]

    def _draw(fi: int):
        ni = min(fi, len(nav_snapshots) - 1)
        si = min(fi, len(sine_snapshots) - 1)
        ns = nav_snapshots[ni]
        ss = sine_snapshots[si]

        sub.set_text(
            f"2D Meta-RL Gen {ns['gen']:3d}: Pre={ns['pre_ret']:.2f} → 1-Step Post={ns['post_ret']:.2f}   •   "
            f"Few-Shot Sine Gen {ss['gen']:3d}: Pre MSE={ss['pre_mse']:.3f} → 5-Step Post MSE={ss['post_mse']:.3f} "
            f"(Pretrained Baseline={ss['base_mse']:.3f}, α={ss['inner_lr']:.3f})"
        )

        # Panel 1: 2D Goal Navigation (Pre-Adaptation vs 1-Step Zero-Order ES Adaptation)
        ax_nav.clear()
        ax_nav.set_facecolor(_PANEL)
        ax_nav.add_patch(plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#334155", lw=1.0, ls=":"))
        ax_nav.scatter([0.0], [0.0], s=55, color=_FG, marker="s", zorder=6, label="Start (0, 0)")

        for gi in range(len(test_goals)):
            col = goal_colors[gi % len(goal_colors)]
            gx, gy = test_goals[gi]
            pre_tr = np.asarray(ns["pre_trajs"][gi], dtype=np.float32)
            post_tr = np.asarray(ns["post_trajs"][gi], dtype=np.float32)
            ax_nav.scatter([gx], [gy], s=95, marker="*", color=col, edgecolors=_BG, lw=0.6, zorder=7)
            if gi == 0:
                ax_nav.plot(pre_tr[:, 0], pre_tr[:, 1], color="#64748b", lw=1.3, ls="--", alpha=0.65, label="Pre-Adapt (0 steps)")
                ax_nav.plot(post_tr[:, 0], post_tr[:, 1], color=col, lw=2.3, alpha=0.95, label="Post-Adapt (1 ES step!)")
            else:
                ax_nav.plot(pre_tr[:, 0], pre_tr[:, 1], color="#64748b", lw=1.0, ls="--", alpha=0.45)
                ax_nav.plot(post_tr[:, 0], post_tr[:, 1], color=col, lw=2.3, alpha=0.95)
            ax_nav.scatter([post_tr[-1, 0]], [post_tr[-1, 1]], s=28, color=col, edgecolors=_BG, lw=0.5, zorder=6)

        ax_nav.set_xlim(-1.45, 1.45)
        ax_nav.set_ylim(-1.45, 1.45)
        ax_nav.set_aspect("equal")
        ax_nav.set_xticks([])
        ax_nav.set_yticks([])
        ax_nav.legend(loc="lower right", fontsize=7.4, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_nav.set_title(
            f"Zero-Order ES-MAML 2D Navigation (Gen {ns['gen']} | 1-Step Return {ns['post_ret']:.2f})",
            color=_EMERALD,
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_nav.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.3)

        # Panel 2: Few-Shot Sine-Wave Meta-Regression (10 Support Points)
        ax_sin.clear()
        ax_sin.set_facecolor(_PANEL)
        ax_sin.plot(sine_x_grid, sine_y_true, color=_FG, lw=2.0, alpha=0.88, label="Unseen Target Sine")
        ax_sin.plot(sine_x_grid, ss["y_pre"], color="#64748b", lw=1.5, ls=":", label=f"ES-MAML 0-Step ({ss['pre_mse']:.2f})")
        ax_sin.plot(sine_x_grid, ss["y_base"], color=_CORAL, lw=1.7, ls="--", label=f"Pretrained 5-Step ({ss['base_mse']:.2f})")
        ax_sin.plot(sine_x_grid, ss["y_step1"], color=_GOLD, lw=1.8, alpha=0.9, label="ES-MAML 1-Step")
        ax_sin.plot(sine_x_grid, ss["y_step5"], color=_CYAN, lw=2.4, label=f"ES-MAML 5-Step ({ss['post_mse']:.3f})")
        ax_sin.scatter(sine_x_sup, sine_y_sup, s=46, color=_GOLD, edgecolors=_BG, lw=0.8, zorder=7, label="10 Support Pts")
        ax_sin.set_xlim(float(sine_x_grid.min()), float(sine_x_grid.max()))
        ax_sin.set_ylim(-5.2, 5.2)
        ax_sin.set_xlabel("Input x", color=_MUTED, fontsize=8.2)
        ax_sin.set_ylabel("Output y", color=_MUTED, fontsize=8.2)
        ax_sin.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_sin.tick_params(colors=_MUTED, labelsize=8.0)
        ax_sin.legend(loc="upper right", fontsize=7.0, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=2)
        ax_sin.set_title(
            f"Hybrid ES-MAML Few-Shot Sine Regression (Gen {ss['gen']} | Learned α={ss['inner_lr']:.3f})",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_sin.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.3)

        # Panel 3: Meta-Learning Adaptation Gap (Pre vs Post Return on 2D Navigation)
        ax_gap.clear()
        ax_gap.set_facecolor(_PANEL)
        gens = [s["gen"] for s in nav_snapshots[: ni + 1]]
        pre_c = [s["pre_ret"] for s in nav_snapshots[: ni + 1]]
        post_c = [s["post_ret"] for s in nav_snapshots[: ni + 1]]
        ax_gap.plot(gens, pre_c, color="#94a3b8", lw=1.9, ls="--", label=f"Pre-Adapt θ₀ ({pre_c[-1]:.2f})")
        ax_gap.plot(gens, post_c, color=_EMERALD, lw=2.5, label=f"Post-Adapt θ'₁ ({post_c[-1]:.2f})")
        ax_gap.fill_between(gens, pre_c, post_c, color=_EMERALD, alpha=0.14, label="Adaptation Gain")
        ax_gap.set_xlim(0, max(5, nav_snapshots[-1]["gen"] + 2))
        ax_gap.set_ylim(min(-1.3, min(pre_c) - 0.1), 0.0)
        ax_gap.set_xlabel("Outer ES-MAML Meta-Generation (Metal GPU)", color=_MUTED, fontsize=8.2)
        ax_gap.set_ylabel("Mean Navigation Return (-Dist, ↑)", color=_MUTED, fontsize=8.2)
        ax_gap.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_gap.tick_params(colors=_MUTED, labelsize=8.0)
        ax_gap.legend(loc="lower right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_gap.set_title(
            "Hessian-Free Outer ES Meta-Training Curve (Widening Adaptation Gap)",
            color=_VIOLET,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_gap.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.2)

        # Panel 4: Held-Out OOD Goal Adaptation Speed (0..5 Inner ES Steps)
        ax_spd.clear()
        ax_spd.set_facecolor(_PANEL)
        styles = {
            "ES-MAML (Meta-Init)": (_EMERALD, "-", "^", 2.5),
            "Pretrained Multi-Task ES": (_GOLD, "--", "s", 2.0),
            "Random Init (Scratch)": (_CORAL, ":", "o", 1.9),
        }
        for name, vals in adapt_curves_nav.items():
            col, ls, mk, lw = styles.get(name, (_CYAN, "-", "o", 2.0))
            ax_spd.plot(adapt_steps_x, vals, color=col, ls=ls, marker=mk, ms=5.5, lw=lw, label=f"{name} ({vals[-1]:.2f})")
        ax_spd.set_xticks(list(adapt_steps_x))
        ax_spd.set_xlabel("Inner Zero-Order ES Adaptation Steps (K)", color=_MUTED, fontsize=8.2)
        ax_spd.set_ylabel("Mean Return on Unseen OOD Outer-Ring Goals (↑)", color=_MUTED, fontsize=8.2)
        ax_spd.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_spd.tick_params(colors=_MUTED, labelsize=8.0)
        ax_spd.legend(loc="lower right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_spd.set_title(
            "Zero-Shot & Few-Shot OOD Adaptation Speed (Outer Ring r = 1.45)",
            color=_GOLD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_spd.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


def animate_adaptive_es_hyperneat(
    sub: Any,
    trace_left: Any,
    trace_right: Any,
    adaptive_history: Sequence[dict[str, float]],
    static_history: Sequence[dict[str, float]],
    switch_trial: int,
    output_path: str | Path,
    *,
    fps: int = 2,
    hold_end: int = 8,
) -> Path:
    """Render 4-panel Adaptive ES-HyperNEAT (Risi & Stanley 2012) Showcase on Dynamic T-Maze."""
    plt, animation, patches = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    choices = np.asarray(trace_left.trial_choices, dtype=np.int32)
    highs = np.asarray(trace_left.trial_high_arm, dtype=np.int32)
    rewards = np.asarray(trace_left.trial_rewards, dtype=np.float32)
    w_hist = np.asarray(trace_left.trial_weights, dtype=np.float32)  # (K+1, E)
    K = len(choices)
    frame_ids = list(range(K)) + [K - 1] * hold_end

    coords = list(sub.node_coords)
    ntypes = list(sub.node_types)
    is_mod = list(sub.node_is_mod)
    edges = list(sub.edges)

    fig = plt.figure(figsize=(14.8, 8.5), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.31, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_maze = fig.add_subplot(gs[0, 0])
    ax_sub = fig.add_subplot(gs[0, 1])
    ax_evo = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Adaptive ES-HyperNEAT (Risi & Stanley, 2012) — Unified CPPN Geometry + Neuromodulated Plasticity",
        color=_FG,
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    sub_txt = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    def _draw(tr: int):
        ch = int(choices[tr])
        hi = int(highs[tr])
        hit = ch == hi
        switched = tr >= switch_trial

        sub_txt.set_text(
            f"Dynamic Reward-Switching T-Maze  •  Trial {tr+1}/{K} "
            f"({'⚡ REWARD SWITCHED TO RIGHT!' if switched else 'HIGH REWARD ON LEFT'})  •  "
            f"Agent Chose {'RIGHT' if ch > 0 else 'LEFT'} → {'HIGH (+1.0) ✓' if hit else 'LOW (+0.2) ✗'}   •   "
            f"Substrate: {sub.num_hidden} Hidden ({sum(is_mod)} Modulatory), {len(edges)} Plastic Synapses"
        )

        # Panel 1: Dynamic T-Maze schematic + agent path
        ax_maze.clear()
        ax_maze.set_facecolor(_PANEL)
        # Draw T-Maze corridors
        ax_maze.add_patch(patches.Rectangle((-0.25, -1.0), 0.50, 1.55, facecolor="#1e293b", edgecolor="#475569", lw=1.4))
        ax_maze.add_patch(patches.Rectangle((-1.25, 0.45), 2.50, 0.50, facecolor="#1e293b", edgecolor="#475569", lw=1.4))
        # Reward beacons on Left (-1.05, 0.70) and Right (+1.05, 0.70)
        for arm_x, arm_s in [(-1.05, -1), (1.05, 1)]:
            is_hi = arm_s == hi
            col = _GOLD if is_hi else "#64748b"
            sz = 230 if is_hi else 95
            ax_maze.scatter([arm_x], [0.70], s=sz, marker="*" if is_hi else "o", color=col, edgecolors=_BG, lw=0.8, zorder=5)
            ax_maze.text(
                arm_x,
                1.08,
                "HIGH (+1.0)" if is_hi else "LOW (+0.2)",
                ha="center",
                color=col,
                fontsize=8.2,
                fontweight="bold",
            )
        # Agent path for current trial
        px = [0.0, 0.0, 0.0, 0.92 * ch]
        py = [-0.85, -0.15, 0.70, 0.70]
        pcol = _EMERALD if hit else _CORAL
        ax_maze.plot(px, py, color=pcol, lw=3.6, solid_capstyle="round", zorder=6)
        ax_maze.scatter([0.0], [-0.85], s=60, color=_CYAN, marker="s", zorder=7)
        ax_maze.scatter([0.92 * ch], [0.70], s=110, color=pcol, edgecolors=_FG, lw=1.2, zorder=8)
        ax_maze.text(0.0, -1.18, f"Trial {tr+1}: {'SWITCHED!' if switched else 'Phase 1'} | Reward = {rewards[tr]:.1f}", ha="center", color=pcol, fontsize=8.6, fontweight="bold")
        ax_maze.set_xlim(-1.55, 1.55)
        ax_maze.set_ylim(-1.35, 1.32)
        ax_maze.set_xticks([])
        ax_maze.set_yticks([])
        ax_maze.set_title(
            f"Dynamic T-Maze Navigation (Trial {tr+1}/{K} | Switch @ Trial {switch_trial+1})",
            color=_GOLD if switched else _CYAN,
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_maze.spines.values():
            sp.set_color(_GOLD if switched else _CYAN)
            sp.set_linewidth(1.4 if switched else 1.2)

        # Panel 2: CPPN-Discovered Adaptive Substrate Geometry + Live Plastic Weights
        ax_sub.clear()
        ax_sub.set_facecolor(_PANEL)
        # Draw quadtree cells faintly in background
        for qr in list(sub.quad_rects)[:160]:
            ax_sub.add_patch(
                patches.Rectangle(
                    (qr.cx - qr.half_width, qr.cy - qr.half_width),
                    2 * qr.half_width,
                    2 * qr.half_width,
                    fill=False,
                    edgecolor="#1e293b",
                    lw=0.6,
                    zorder=1,
                )
            )
        w_cur = w_hist[tr + 1] if len(edges) > 0 else np.zeros((1,), dtype=np.float32)
        w_init = w_hist[0] if len(edges) > 0 else np.zeros((1,), dtype=np.float32)
        for ei, ed in enumerate(edges):
            x0, y0 = coords[ed.src]
            x1, y1 = coords[ed.dst]
            wv = float(w_cur[ei])
            if abs(wv) < 0.05:
                continue
            col = _EMERALD if wv >= 0 else _CORAL
            lw = min(3.0, 0.4 + 0.55 * abs(wv))
            alpha = min(0.85, 0.20 + 0.18 * abs(wv))
            ax_sub.plot([x0, x1], [y0, y1], color=col, lw=lw, alpha=alpha, zorder=2)

        for ni, (x, y) in enumerate(coords):
            nt = ntypes[ni]
            if nt == 0:
                fc, ec, sz = "#1e3a5f", _CYAN, 75
            elif nt == 2:
                fc, ec, sz = "#14532d", _EMERALD, 85
            elif is_mod[ni]:
                fc, ec, sz = "#78350f", _GOLD, 95  # Modulatory neuron!
            else:
                fc, ec, sz = "#312e81", _VIOLET, 55
            ax_sub.scatter([x], [y], s=sz, color=fc, edgecolors=ec, linewidths=1.5, zorder=5)

        drift = float(np.linalg.norm(w_cur - w_init))
        ax_sub.scatter([], [], s=65, color="#78350f", edgecolors=_GOLD, lw=1.4, label=f"Modulatory ({sum(is_mod)})")
        ax_sub.scatter([], [], s=55, color="#312e81", edgecolors=_VIOLET, lw=1.4, label=f"Standard Hidden ({sub.num_hidden - sum(is_mod)})")
        ax_sub.set_xlim(-1.18, 1.18)
        ax_sub.set_ylim(-1.18, 1.18)
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        ax_sub.legend(loc="lower right", fontsize=7.2, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_sub.set_title(
            f"ES-HyperNEAT Substrate + Live Plastic Weights (||ΔW||={drift:.2f})",
            color=_VIOLET,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_sub.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.2)

        # Panel 3: Evolution Curve — Adaptive ES-HyperNEAT vs Static ES-HyperNEAT
        ax_evo.clear()
        ax_evo.set_facecolor(_PANEL)
        ag = [h["generation"] for h in adaptive_history]
        af = [h["best_fitness"] for h in adaptive_history]
        sg = [h["generation"] for h in static_history]
        sf = [h["best_fitness"] for h in static_history]
        ax_evo.plot(ag, af, color=_EMERALD, lw=2.4, label=f"Adaptive ES-HyperNEAT ({af[-1]:.2f})")
        ax_evo.plot(sg, sf, color=_CORAL, lw=2.0, ls="--", label=f"Static ES-HyperNEAT ({sf[-1]:.2f})")
        ax_evo.set_xlabel("CPPN-NEAT Generation (Fused Metal GPU T-Maze)", color=_MUTED, fontsize=8.2)
        ax_evo.set_ylabel("Lifetime Switching Fitness (↑)", color=_MUTED, fontsize=8.2)
        ax_evo.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_evo.tick_params(colors=_MUTED, labelsize=8.0)
        ax_evo.legend(loc="lower right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_evo.set_title(
            "Adaptive Plasticity vs. Static ES-HyperNEAT on Dynamic T-Maze",
            color=_EMERALD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_evo.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: Trial-by-Trial Reward & Live Synaptic Rewiring Across Trials 1..K
        ax_w.clear()
        ax_w.set_facecolor(_PANEL)
        tr_xs = np.arange(1, K + 1)
        r_left = np.asarray(trace_left.trial_rewards, dtype=np.float32)
        r_right = np.asarray(trace_right.trial_rewards, dtype=np.float32)
        ax_w.plot(tr_xs[: tr + 1], r_left[: tr + 1], color=_CYAN, lw=2.3, marker="o", ms=5.5, label="Lifetime A (Left→Right)")
        ax_w.plot(tr_xs[: tr + 1], r_right[: tr + 1], color=_GOLD, lw=2.3, marker="^", ms=5.5, ls="--", label="Lifetime B (Right→Left)")
        ax_w.axvline(switch_trial + 0.5, color=_CORAL, lw=1.7, ls=":", label=f"Arm Switch @ T{switch_trial+1}")
        ax_w.set_xlim(0.7, K + 0.3)
        ax_w.set_ylim(0.05, 1.18)
        ax_w.set_xticks(tr_xs)
        ax_w.set_xticklabels([f"T{k}" for k in tr_xs], color=_FG, fontsize=8.1, fontweight="bold")
        ax_w.set_xlabel("Consecutive T-Maze Deployment (Weights Persist)", color=_MUTED, fontsize=8.2)
        ax_w.set_ylabel("Collected Reward (+1.0 High / +0.2 Low)", color=_MUTED, fontsize=8.2)
        ax_w.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_w.tick_params(colors=_MUTED, labelsize=8.0)
        ax_w.legend(loc="lower left", fontsize=7.4, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_w.set_title(
            "Symmetric Online Adaptation in BOTH Left→Right & Right→Left Lifetimes",
            color=_GOLD,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_w.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


def animate_evolved_ntm(
    ntm_inputs: np.ndarray,
    ntm_targets: np.ndarray,
    ntm_outputs: np.ndarray,
    read_weights: np.ndarray,
    write_weights: np.ndarray,
    memory_hist: np.ndarray,
    seq_len: int,
    evo_history: Sequence[dict[str, float]],
    ood_lengths: Sequence[int],
    ood_ntm_acc: Sequence[float],
    ood_rnn_acc: Sequence[float],
    output_path: str | Path,
    *,
    fps: int = 4,
    hold_end: int = 10,
) -> Path:
    """Render 4-panel Neural Turing Machine Showcase (Graves et al. 2014 / Greve et al. 2016)."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    T = len(ntm_outputs)
    frame_ids = list(range(T)) + [T - 1] * hold_end

    fig = plt.figure(figsize=(14.8, 8.5), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.21, hspace=0.32, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_seq = fig.add_subplot(gs[0, 0])
    ax_mem = fig.add_subplot(gs[0, 1])
    ax_att = fig.add_subplot(gs[1, 0])
    ax_ood = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Neural Turing Machine (Graves et al. 2014 / Greve et al. 2016) — External Memory Tape & OOD Copy",
        color=_FG,
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    recall_start = seq_len + 1

    def _draw(step_t: int):
        phase = "WRITE TO TAPE" if step_t < seq_len else ("RECALL CUE" if step_t == seq_len else "READ & RECALL")
        pred_bits = (ntm_outputs[recall_start:] > 0.5).astype(np.float32)
        tgt_bits = ntm_targets[recall_start:]
        final_acc = float(np.mean(pred_bits == tgt_bits)) * 100.0
        sub.set_text(
            f"OOD Copy Task (L={seq_len}, trained on L≤5)  •  Timestep t={step_t+1:2d}/{T} [{phase}]  •  "
            f"OOD Recall Bit Accuracy = {final_acc:.1f}%  •  External Tape M ({memory_hist.shape[1]}×{memory_hist.shape[2]})"
        )

        # Panel 1: Target Sequence vs Live NTM Recalled Output (stacked binary strips)
        ax_seq.clear()
        ax_seq.set_facecolor(_PANEL)
        # Show input bits (top rows), target recall bits (middle), NTM live outputs (bottom)
        B_w = ntm_targets.shape[1]
        disp = np.zeros((3 * B_w + 2, T), dtype=np.float32)
        disp[:B_w, : step_t + 1] = ntm_inputs[: step_t + 1, :B_w].T
        disp[B_w + 1 : 2 * B_w + 1, :] = ntm_targets.T
        disp[2 * B_w + 2 :, : step_t + 1] = ntm_outputs[: step_t + 1, :].T
        ax_seq.imshow(disp, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_seq.axvline(step_t + 0.5, color=_GOLD, lw=2.0)
        ax_seq.axvline(seq_len - 0.5, color=_CORAL, lw=1.4, ls="--")
        ax_seq.axhline(B_w + 0.0, color=_BG, lw=3.0)
        ax_seq.axhline(2 * B_w + 1.0, color=_BG, lw=3.0)
        ax_seq.set_yticks([B_w / 2 - 0.5, B_w + 1 + B_w / 2 - 0.5, 2 * B_w + 2 + B_w / 2 - 0.5])
        ax_seq.set_yticklabels(["Input\nStream", "Target\nRecall", "NTM\nOutput"], color=_FG, fontsize=8.2, fontweight="bold")
        ax_seq.set_xlabel("Timestep t  (Write Phase → Cue → Recall Phase)", color=_MUTED, fontsize=8.2)
        ax_seq.tick_params(colors=_MUTED, labelsize=8.0)
        ax_seq.set_title(
            f"OOD Copy Task L={seq_len} — Live Recall ({final_acc:.1f}% Bit Acc)",
            color=_EMERALD,
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_seq.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.3)

        # Panel 2: Live External Memory Tape M_t (Slots x Width)
        ax_mem.clear()
        ax_mem.set_facecolor(_PANEL)
        mt = memory_hist[step_t + 1]  # (N, W)
        ax_mem.imshow(mt, aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5, interpolation="nearest")
        # Highlight current write slot (gold) and read slot (cyan)
        w_slot = int(np.argmax(write_weights[step_t]))
        r_slot = int(np.argmax(read_weights[step_t]))
        ax_mem.axhline(w_slot, color=_GOLD, lw=2.0, alpha=0.85, label=f"Write Head → Slot {w_slot}")
        ax_mem.axhline(r_slot, color=_CYAN, lw=1.8, ls="--", alpha=0.90, label=f"Read Head → Slot {r_slot}")
        ax_mem.set_xlabel("Memory Vector Dimension j", color=_MUTED, fontsize=8.2)
        ax_mem.set_ylabel("External Tape Slot i", color=_MUTED, fontsize=8.2)
        ax_mem.tick_params(colors=_MUTED, labelsize=8.0)
        ax_mem.legend(loc="lower right", fontsize=7.4, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_mem.set_title(
            f"Live External Memory Tape M_t (t={step_t+1} | {phase})",
            color=_VIOLET,
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_mem.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.3)

        # Panel 3: Read & Write Head Attention Trajectories (Classic Graves et al. Diagonal Stripes!)
        ax_att.clear()
        ax_att.set_facecolor(_PANEL)
        # Overlay Write weights (warm/red channel) and Read weights (cyan/green channel) across time
        N = read_weights.shape[1]
        rgb = np.zeros((N, T, 3), dtype=np.float32)
        ww_p = write_weights[: step_t + 1].T  # (N, t+1)
        wr_p = read_weights[: step_t + 1].T
        rgb[:, : step_t + 1, 0] = np.clip(ww_p * 1.15, 0.0, 1.0)
        rgb[:, : step_t + 1, 1] = np.clip(wr_p * 0.95 + ww_p * 0.45, 0.0, 1.0)
        rgb[:, : step_t + 1, 2] = np.clip(wr_p * 1.15, 0.0, 1.0)
        ax_att.imshow(rgb, aspect="auto", interpolation="nearest")
        ax_att.axvline(seq_len - 0.5, color=_CORAL, lw=1.5, ls="--")
        ax_att.axvline(step_t + 0.5, color=_FG, lw=1.3)
        ax_att.plot([], [], color=_GOLD, lw=3.0, label="Write Head w_t^w")
        ax_att.plot([], [], color=_CYAN, lw=3.0, label="Read Head w_t^r")
        ax_att.set_xlabel("Timestep t  (Gold = Write Marching, Cyan = Read Marching)", color=_MUTED, fontsize=8.2)
        ax_att.set_ylabel("Memory Tape Slot i", color=_MUTED, fontsize=8.2)
        ax_att.tick_params(colors=_MUTED, labelsize=8.0)
        ax_att.legend(loc="lower left", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_att.set_title(
            "Head Attention Trajectories (Content + Shift Location Addressing)",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_att.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.2)

        # Panel 4: OOD Sequence Length Generalization — NTM vs Standard RNN (No Tape)
        ax_ood.clear()
        ax_ood.set_facecolor(_PANEL)
        xs = np.arange(len(ood_lengths))
        w = 0.35
        ax_ood.bar(xs - w / 2, [a * 100 for a in ood_rnn_acc], width=w, color=_CORAL, alpha=0.90, label="Standard RNN (No Tape)")
        ax_ood.bar(xs + w / 2, [a * 100 for a in ood_ntm_acc], width=w, color=_EMERALD, alpha=0.95, label="Neural Turing Machine")
        for i in range(len(xs)):
            ax_ood.text(xs[i] + w / 2, ood_ntm_acc[i] * 100 + 2, f"{ood_ntm_acc[i]*100:.0f}%", ha="center", color=_EMERALD, fontsize=7.6, fontweight="bold")
            ax_ood.text(xs[i] - w / 2, ood_rnn_acc[i] * 100 + 2, f"{ood_rnn_acc[i]*100:.0f}%", ha="center", color=_CORAL, fontsize=7.6)
        ax_ood.axvline(1.5, color=_GOLD, lw=1.5, ls="--", label="Train / OOD Boundary (L ≤ 5)")
        ax_ood.set_xticks(xs)
        ax_ood.set_xticklabels([f"L={l}\n({'ID' if l <= 5 else 'OOD'})" for l in ood_lengths], color=_FG, fontsize=8.0, fontweight="bold")
        ax_ood.set_ylim(0, 114)
        ax_ood.set_ylabel("Copy Recall Bit Accuracy (%)", color=_MUTED, fontsize=8.2)
        ax_ood.grid(True, axis="y", color=_GRID, alpha=0.65, lw=0.7)
        ax_ood.tick_params(colors=_MUTED, labelsize=8.0)
        ax_ood.legend(loc="lower left", fontsize=7.3, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_ood.set_title(
            "Zero-Shot OOD Sequence-Length Generalization (External Tape Advantage)",
            color=_GOLD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_ood.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


__all__ = [
    "animate_adaptive_es_hyperneat",
    "animate_es_maml_showcase",
    "animate_evolved_ntm",
    "animate_hebbian_ood_adaptation",
    "animate_metalearn_hebbian_and_opt",
    "animate_metalearn_loss_act_pbt",
]
