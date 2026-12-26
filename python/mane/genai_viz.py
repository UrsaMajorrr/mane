"""Visualization & Animation Framework for Chapter 13 (Synergies with Generative AI).

Provides 4-panel animated dashboards for:
- :func:`animate_model_merging` — Evolutionary Model Merging (Task Arithmetic, SLERP,
  TIES, DARE-TIES, and Data-Flow Space Layer-Stacking).
- :func:`animate_world_model` — Ha & Schmidhuber (2018) V–M–C World Model (real pixels,
  VAE reconstruction, MDN-RNN dream hallucination, and CMA-ES zero-shot transfer).
- :func:`animate_latent_variable_evolution` — MarioGAN-style LVE (retro platformer tiles
  with live C++20 A* jump arcs + MAP-Elites QD illumination archive + elite gallery).
"""

from __future__ import annotations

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


# ============================================================================
# 1. Evolutionary Model Merging Animation (Akiba et al., 2024)
# ============================================================================


def animate_model_merging(
    method_names: Sequence[str],
    domain_a_accs: Sequence[float],
    domain_b_accs: Sequence[float],
    combined_accs: Sequence[float],
    ps_histories: dict[str, Sequence[dict[str, float]]],
    dfs_history: Sequence[dict[str, float]],
    dfs_best_genome: Any,
    ties_layer_weights: np.ndarray,
    layer_labels: Sequence[str],
    output_path: str | Path,
    *,
    fps: int = 3,
    hold_end: int = 10,
) -> Path:
    """Render 4-panel Evolutionary Model Merging Showcase (PS + DFS)."""
    plt, animation, patches = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = max(len(dfs_history), max(len(h) for h in ps_histories.values()))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end

    fig = plt.figure(figsize=(15.0, 8.6), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.33, left=0.06, right=0.96, top=0.87, bottom=0.09)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_dfs = fig.add_subplot(gs[0, 1])
    ax_evo = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Evolutionary Model Merging (Akiba et al., 2024) — Zero-Gradient Parameter-Space & Data-Flow Space Merging",
        color=_FG,
        fontsize=12.3,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    def _draw(fi: int):
        di = min(fi, len(dfs_history) - 1)
        best_overall = max(combined_accs) * 100.0
        naive_idx = method_names.index("Naive 50/50") if "Naive 50/50" in method_names else 2
        naive_val = combined_accs[naive_idx] * 100.0
        sub.set_text(
            f"Combining Disjoint Specialists A (Classes 0–2) & B (Classes 3–5) with ZERO Fine-Tuning   •   "
            f"Naive 50/50={naive_val:.1f}% → Best Evolved Merge={best_overall:.1f}%   •   Gen {fi+1}/{n_frames}"
        )

        # Panel 1: Grouped Bar Chart (Domain A, Domain B, Combined 6-Class Accuracy)
        ax_bar.clear()
        ax_bar.set_facecolor(_PANEL)
        xs = np.arange(len(method_names))
        w = 0.26
        ax_bar.bar(xs - w, [a * 100 for a in domain_a_accs], width=w, color=_CYAN, alpha=0.88, label="Domain A (0–2)")
        ax_bar.bar(xs, [b * 100 for b in domain_b_accs], width=w, color=_VIOLET, alpha=0.88, label="Domain B (3–5)")
        ax_bar.bar(xs + w, [c * 100 for c in combined_accs], width=w, color=_EMERALD, alpha=0.95, label="Combined (0–5)")
        for i, c in enumerate(combined_accs):
            ax_bar.text(xs[i] + w, c * 100 + 2, f"{c*100:.0f}%", ha="center", color=_EMERALD, fontsize=7.0, fontweight="bold")
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels(method_names, color=_FG, fontsize=7.1, fontweight="bold", rotation=14)
        ax_bar.set_ylim(0, 114)
        ax_bar.set_ylabel("Accuracy (% — Zero Gradient Steps)", color=_MUTED, fontsize=8.2)
        ax_bar.grid(True, axis="y", color=_GRID, alpha=0.65, lw=0.7)
        ax_bar.tick_params(colors=_MUTED, labelsize=8.0)
        ax_bar.legend(loc="upper left", fontsize=7.2, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=3)
        ax_bar.set_title(
            "Model Combination Benchmark — Specialists vs. Evolved Merges",
            color=_EMERALD,
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_bar.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 2: Evolved Data-Flow Space (DFS) Layer-Stacking Graph
        ax_dfs.clear()
        ax_dfs.set_facecolor(_PANEL)
        active_steps = [st for st in dfs_best_genome.steps if st.active]
        n_s = len(active_steps)
        xs_s = np.linspace(0.14, 0.86, max(1, n_s))
        ax_dfs.text(0.05, 0.50, "Stem", ha="center", va="center", color=_FG, fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#1e293b", ec=_FG, lw=1.2))
        ax_dfs.text(0.95, 0.50, "Head", ha="center", va="center", color=_FG, fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#14532d", ec=_EMERALD, lw=1.3))

        prev_xy = (0.08, 0.50)
        for si, st in enumerate(active_steps):
            x = float(xs_s[si])
            y = 0.72 if int(st.model_idx) == 0 else 0.28
            col = _CYAN if int(st.model_idx) == 0 else _VIOLET
            fc = "#0c4a6e" if int(st.model_idx) == 0 else "#3b0764"
            lbl = f"Model {'A' if st.model_idx == 0 else 'B'}\nBlk {st.layer_idx}\n×{st.scale:.2f}"
            ax_dfs.annotate("", xy=(x - 0.055, y), xytext=prev_xy,
                            arrowprops=dict(arrowstyle="-|>", color=_GOLD, lw=1.7, alpha=0.88))
            rect = patches.FancyBboxPatch(
                (x - 0.055, y - 0.14), 0.11, 0.28,
                boxstyle="round,pad=0.015,rounding_size=0.03",
                facecolor=fc, edgecolor=col, lw=1.7, zorder=4
            )
            ax_dfs.add_patch(rect)
            ax_dfs.text(x, y, lbl, ha="center", va="center", color=_FG, fontsize=7.2, fontweight="bold", zorder=5)
            prev_xy = (x + 0.055, y)
        ax_dfs.annotate("", xy=(0.91, 0.50), xytext=prev_xy,
                        arrowprops=dict(arrowstyle="-|>", color=_EMERALD, lw=1.8))

        ax_dfs.text(0.50, 0.93, "Specialist A Blocks (Domain 0–2)", ha="center", color=_CYAN, fontsize=8.0, fontweight="bold")
        ax_dfs.text(0.50, 0.07, "Specialist B Blocks (Domain 3–5)", ha="center", color=_VIOLET, fontsize=8.0, fontweight="bold")
        ax_dfs.set_xlim(0.0, 1.0)
        ax_dfs.set_ylim(0.0, 1.0)
        ax_dfs.set_xticks([])
        ax_dfs.set_yticks([])
        ax_dfs.set_title(
            f"Data-Flow Space (DFS) Evolved Layer-Stacking Route ({n_s} Interleaved Blocks)",
            color=_VIOLET,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_dfs.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.2)

        # Panel 3: Live CMA-ES & DFS Evolution Curves
        ax_evo.clear()
        ax_evo.set_facecolor(_PANEL)
        pstyles = {
            "Task Arithmetic": (_CYAN, "--", 1.9),
            "SLERP": (_BLUE := "#60a5fa", ":", 1.9),
            "TIES-Merging": (_GOLD, "-", 2.3),
            "DARE-TIES": (_EMERALD, "-", 2.3),
        }
        for nm, h in ps_histories.items():
            k = min(fi + 1, len(h))
            gs_v = [r["generation"] for r in h[:k]]
            bf = [r["best_fitness"] * 100.0 for r in h[:k]]
            col, ls, lw = pstyles.get(nm, (_FG, "-", 2.0))
            ax_evo.plot(gs_v, bf, color=col, ls=ls, lw=lw, label=f"{nm} ({bf[-1]:.1f}%)")
        dg = [r["generation"] for r in dfs_history[: di + 1]]
        df = [r["best_fitness"] * 100.0 for r in dfs_history[: di + 1]]
        ax_evo.plot(dg, df, color=_VIOLET, lw=2.3, label=f"Data-Flow Space ({df[-1]:.1f}%)")
        ax_evo.axhline(naive_val, color=_CORAL, lw=1.5, ls="--", label=f"Naive 50/50 Avg ({naive_val:.1f}%)")
        ax_evo.set_xlim(0.8, n_frames + 0.3)
        ax_evo.set_ylim(20.0, 102.0)
        ax_evo.set_xlabel("Evolutionary Merge Generation (CMA-ES / DFS-GA)", color=_MUTED, fontsize=8.2)
        ax_evo.set_ylabel("Combined 6-Class Validation Accuracy (%)", color=_MUTED, fontsize=8.2)
        ax_evo.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_evo.tick_params(colors=_MUTED, labelsize=8.0)
        ax_evo.legend(loc="lower right", fontsize=7.2, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=2)
        ax_evo.set_title(
            "Evolutionary Merge Recipe Convergence (PS vs. DFS)",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_evo.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.2)

        # Panel 4: Per-Layer Evolved TIES Weights & Densities Heatmap
        ax_w.clear()
        ax_w.set_facecolor(_PANEL)
        # ties_layer_weights: (G, 5) = [w_A, w_B, dens_A, dens_B, scale]
        ax_w.imshow(ties_layer_weights.T, aspect="auto", cmap="magma", vmin=0.0, vmax=1.8, interpolation="nearest")
        for r in range(ties_layer_weights.shape[1]):
            for c in range(ties_layer_weights.shape[0]):
                val = float(ties_layer_weights[c, r])
                ax_w.text(c, r, f"{val:.2f}", ha="center", va="center",
                          color=_BG if val > 1.0 else _FG, fontsize=7.6, fontweight="bold")
        ax_w.set_xticks(range(len(layer_labels)))
        ax_w.set_xticklabels(layer_labels, color=_FG, fontsize=8.0, fontweight="bold")
        ax_w.set_yticks(range(5))
        ax_w.set_yticklabels(["w_A", "w_B", "dens_A", "dens_B", "scale"], color=_GOLD, fontsize=8.1, fontweight="bold")
        ax_w.set_xlabel("Network Layer Group", color=_MUTED, fontsize=8.2)
        ax_w.set_title(
            "Evolved Per-Layer TIES-Merging Recipe Parameters (CMA-ES)",
            color=_GOLD,
            fontsize=9.3,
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


# ============================================================================
# 2. World Models Animation (Ha & Schmidhuber, 2018)
# ============================================================================


def animate_world_model(
    rec: dict[str, np.ndarray],
    evo_history: Sequence[dict[str, float]],
    random_real_score: float,
    output_path: str | Path,
    *,
    fps: int = 12,
    hold_end: int = 14,
) -> Path:
    """Render 4-panel Ha & Schmidhuber (2018) V–M–C World Model Showcase."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    real_f = rec["real_frames"]
    recon_f = rec["recon_frames"]
    dream_f = rec["dream_frames"]
    latents = rec["latents"]
    actions = rec["actions"]
    T = len(real_f)
    frame_ids = list(range(T)) + [T - 1] * hold_end

    fig = plt.figure(figsize=(14.8, 8.5), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.31, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_real = fig.add_subplot(gs[0, 0])
    ax_dream = fig.add_subplot(gs[0, 1])
    ax_evo = fig.add_subplot(gs[1, 0])
    ax_lat = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE World Models (Ha & Schmidhuber, 2018) — Vision VAE (V) + MDN-RNN (M) + CMA-ES Dream Controller (C)",
        color=_FG,
        fontsize=12.2,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    gens = [h["gen"] for h in evo_history]
    drm_b = [h["dream_best"] for h in evo_history]
    real_z = [h["real_zero_shot"] for h in evo_history]

    def _draw(t: int):
        sub.set_text(
            f"Zero-Shot Transfer from Latent Dream to Real 16×16 RGB Arena (t={t+1:3d}/{T})   •   "
            f"Random Policy={random_real_score:.1f} → Dream-Evolved Controller Real Return={real_z[-1]:.1f}"
        )

        # Panel 1: Real RGB Arena + VAE Reconstruction side-by-side strip
        ax_real.clear()
        ax_real.set_facecolor(_PANEL)
        sep = np.full((16, 1, 3), 0.35, dtype=np.float32)
        pair = np.concatenate([np.clip(real_f[t], 0, 1), sep, np.clip(recon_f[t], 0, 1)], axis=1)
        ax_real.imshow(pair, interpolation="nearest")
        ax_real.text(
            7.5, 0.9, "REAL PIXELS", ha="center", va="center", color=_CYAN, fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc=_BG, ec=_CYAN, alpha=0.82),
        )
        ax_real.text(
            24.5, 0.9, "VAE RECON V(z_t)", ha="center", va="center", color=_EMERALD, fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc=_BG, ec=_EMERALD, alpha=0.82),
        )
        ax_real.set_xticks([])
        ax_real.set_yticks([])
        ax_real.set_title(
            f"Real Environment vs. Vision VAE Reconstruction (t={t+1}, a={actions[t]:+.2f})",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_real.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.3)

        # Panel 2: Pure MDN-RNN Latent Dream Rollout Decoded by V!
        ax_dream.clear()
        ax_dream.set_facecolor(_PANEL)
        ax_dream.imshow(np.clip(dream_f[t], 0, 1), interpolation="nearest")
        ax_dream.set_xticks([])
        ax_dream.set_yticks([])
        ax_dream.set_title(
            f"Pure MDN-RNN Latent Dream V(z_dream[{t+1}]) — Zero Real Env Steps!",
            color=_VIOLET,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_dream.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.3)

        # Panel 3: CMA-ES Dream Evolution & Zero-Shot Real Transfer Curve
        ax_evo.clear()
        ax_evo.set_facecolor(_PANEL)
        n_g = max(1, int(round((t + 1) / max(1, T) * len(gens))))
        ax_evo.plot(gens[:n_g], drm_b[:n_g], color=_VIOLET, lw=2.2, label=f"Dream Survival ({drm_b[n_g-1]:.1f})")
        ax_evo.plot(gens[:n_g], real_z[:n_g], color=_EMERALD, lw=2.5, marker="o", ms=3.2, label=f"Real Zero-Shot ({real_z[n_g-1]:.1f})")
        ax_evo.axhline(random_real_score, color=_CORAL, lw=1.6, ls="--", label=f"Random Policy ({random_real_score:.1f})")
        ax_evo.set_xlim(0.5, gens[-1] + 0.5)
        ax_evo.set_ylim(0, max(125.0, max(real_z) * 1.15))
        ax_evo.set_xlabel("CMA-ES Dream Generation (Trained 100% Inside MDN-RNN!)", color=_MUTED, fontsize=8.2)
        ax_evo.set_ylabel("Episode Survival Return (↑)", color=_MUTED, fontsize=8.2)
        ax_evo.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_evo.tick_params(colors=_MUTED, labelsize=8.0)
        ax_evo.legend(loc="lower right", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_evo.set_title(
            "CMA-ES Controller Evolution in Dream → Zero-Shot Real Transfer",
            color=_EMERALD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_evo.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: Live Latent Space z_t & Continuous Steering Action a_t
        ax_lat.clear()
        ax_lat.set_facecolor(_PANEL)
        ts = np.arange(t + 1)
        for d in range(min(4, latents.shape[1])):
            ax_lat.plot(ts, latents[: t + 1, d], lw=1.2, alpha=0.55, label=f"z[{d}]")
        ax_lat.plot(ts, actions[: t + 1] * 2.0, color=_GOLD, lw=2.3, label=f"Action a_t×2 ({actions[t]:+.2f})")
        ax_lat.set_xlim(0, max(10, T))
        ax_lat.set_ylim(-3.2, 3.2)
        ax_lat.set_xlabel("Real Episode Timestep t", color=_MUTED, fontsize=8.2)
        ax_lat.set_ylabel("Latent z_t / Scaled Action", color=_MUTED, fontsize=8.2)
        ax_lat.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_lat.tick_params(colors=_MUTED, labelsize=8.0)
        ax_lat.legend(loc="upper right", fontsize=7.1, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=3)
        ax_lat.set_title(
            "Compact Linear Controller C([z_t, h_t]) Live Latent Dynamics",
            color=_GOLD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_lat.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


# ============================================================================
# 3. Latent Variable Evolution (MarioGAN) Animation
# ============================================================================


def _render_platformer_rgb(tiles: np.ndarray) -> np.ndarray:
    """Convert (H, W) tile IDs {0..4} into a crisp retro RGB tile image."""
    palette = np.array(
        [
            [0.09, 0.16, 0.30],  # 0: Night Sky
            [0.58, 0.36, 0.22],  # 1: Ground / Brick
            [0.16, 0.72, 0.42],  # 2: Pipe / Block
            [0.98, 0.80, 0.18],  # 3: Gold Coin
            [0.95, 0.28, 0.38],  # 4: Hazard / Enemy
        ],
        dtype=np.float32,
    )
    return palette[np.clip(tiles, 0, 4)]


def animate_latent_variable_evolution(
    cma_tiles: np.ndarray,
    cma_eval: Any,
    me_snapshots: Sequence[dict[str, Any]],
    gallery_elites: Sequence[tuple[str, np.ndarray, Any]],
    output_path: str | Path,
    *,
    fps: int = 3,
    hold_end: int = 10,
) -> Path:
    """Render 4-panel MarioGAN-style Latent Variable Evolution Showcase (CMA-ES + MAP-Elites)."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = len(me_snapshots)
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end
    cmap = plt.get_cmap("plasma").with_extremes(bad="#111827")

    fig = plt.figure(figsize=(15.0, 8.6), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.33, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_lvl = fig.add_subplot(gs[0, 0])
    ax_me = fig.add_subplot(gs[0, 1])
    ax_gal = fig.add_subplot(gs[1, 0])
    ax_qd = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Latent Variable Evolution (MarioGAN / Volz et al. 2018) — MLX Generator + C++20 A* + MAP-Elites",
        color=_FG,
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    path_xy = list(cma_eval.path_xy)

    def _draw(fi: int):
        sn = me_snapshots[fi]
        sub.set_text(
            f"MAP-Elites Latent Gen {sn['gen']:2d}/{n_frames}  •  Illuminated Playable Niches={sn['filled']}/100  •  "
            f"QD-Score={sn['qd_score']:.1f}  •  Batch Playability={sn['playable_rate']*100:.0f}%   •   "
            f"CMA-ES Champion: Playable={cma_eval.playable}, Jumps={cma_eval.num_jumps}, Coins={cma_eval.coins_collected}"
        )

        # Panel 1: CMA-ES Evolved Champion Level + Live Animated A* Mario Jump Path
        ax_lvl.clear()
        ax_lvl.set_facecolor(_PANEL)
        ax_lvl.imshow(_render_platformer_rgb(cma_tiles), interpolation="nearest")
        if path_xy:
            k_p = max(2, int(round((fi + 1) / max(1, n_frames) * len(path_xy))))
            px = [p[0] for p in path_xy[:k_p]]
            py = [p[1] for p in path_xy[:k_p]]
            ax_lvl.plot(px, py, color=_CYAN, lw=2.6, marker="o", ms=3.5, zorder=5, label="A* Winning Jump Path")
            ax_lvl.scatter([px[-1]], [py[-1]], s=65, color=_GOLD, edgecolors=_BG, lw=0.9, zorder=6)
        ax_lvl.set_xticks([])
        ax_lvl.set_yticks([])
        ax_lvl.legend(loc="upper left", fontsize=7.5, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_lvl.set_title(
            f"CMA-ES Latent Champion (Jumps={cma_eval.num_jumps}, Gaps={cma_eval.num_gaps}, Coins={cma_eval.coins_collected})",
            color=_CYAN,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_lvl.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.3)

        # Panel 2: MAP-Elites Illuminated Archive (Difficulty x Solid Density)
        ax_me.clear()
        ax_me.set_facecolor(_PANEL)
        grid = np.asarray(sn["fitness_grid"], dtype=np.float32)
        valid_vals = grid[np.isfinite(grid)]
        vmin_g = float(np.percentile(valid_vals, 5)) if len(valid_vals) > 3 else 0.6
        vmax_g = float(np.max(valid_vals)) if len(valid_vals) > 0 else 2.2
        if vmax_g <= vmin_g + 0.05:
            vmin_g, vmax_g = 0.6, 2.2
        ax_me.imshow(grid.T, origin="lower", extent=(0.10, 0.95, 0.08, 0.50), aspect="auto",
                     cmap=cmap, vmin=vmin_g, vmax=vmax_g, interpolation="nearest")
        ax_me.set_xlabel("Level Difficulty Descriptor (Jumps + Gaps + Hazards →)", color=_MUTED, fontsize=8.2)
        ax_me.set_ylabel("Solid / Pipe Tile Density", color=_MUTED, fontsize=8.2)
        ax_me.tick_params(colors=_MUTED, labelsize=8.0)
        ax_me.set_title(
            f"MAP-Elites Latent Archive ({sn['filled']}/100 Niches Illuminated, QD={sn['qd_score']:.1f})",
            color=_VIOLET,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_me.spines.values():
            sp.set_color(_VIOLET)
            sp.set_linewidth(1.3)

        # Panel 3: Stacked Gallery of 3 Diverse Archive Elites (Easy, Medium, Hardcore)
        ax_gal.clear()
        ax_gal.set_facecolor(_PANEL)
        if gallery_elites:
            strips = []
            sep = np.full((1, gallery_elites[0][1].shape[1], 3), 0.12, dtype=np.float32)
            for idx_e, (_, tiles_e, _) in enumerate(gallery_elites):
                strips.append(_render_platformer_rgb(tiles_e))
                if idx_e < len(gallery_elites) - 1:
                    strips.append(sep)
            mosaic = np.concatenate(strips, axis=0)
            ax_gal.imshow(mosaic, interpolation="nearest", aspect="auto")
            H_t = gallery_elites[0][1].shape[0]
            for idx_e, (lbl, _, ev) in enumerate(gallery_elites):
                y_off = idx_e * (H_t + 1)
                if ev.path_xy:
                    ax_gal.plot(
                        [p[0] for p in ev.path_xy],
                        [p[1] + y_off for p in ev.path_xy],
                        color=_CYAN, lw=1.6, alpha=0.90,
                    )
                ax_gal.text(
                    0.4, y_off + 1.4,
                    f"{lbl} (Diff={ev.difficulty:.2f}, J={ev.num_jumps}, C={ev.coins_collected})",
                    color=_FG, fontsize=7.3, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc=_BG, ec=_EMERALD, alpha=0.85),
                )
        ax_gal.set_xticks([])
        ax_gal.set_yticks([])
        ax_gal.set_title(
            "Diverse Playable Elites From ONE MLX Generator (Different Latent Vectors z)",
            color=_EMERALD,
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_gal.spines.values():
            sp.set_color(_EMERALD)
            sp.set_linewidth(1.2)

        # Panel 4: QD-Score & Niche Coverage Progression
        ax_qd.clear()
        ax_qd.set_facecolor(_PANEL)
        gs_v = [s["gen"] for s in me_snapshots[: fi + 1]]
        qds = [s["qd_score"] for s in me_snapshots[: fi + 1]]
        fills = [s["filled"] for s in me_snapshots[: fi + 1]]
        ax_qd.plot(gs_v, qds, color=_GOLD, lw=2.4, label=f"QD-Score ({qds[-1]:.1f})")
        ax_qd.plot(gs_v, fills, color=_EMERALD, lw=2.1, ls="--", label=f"Filled Playable Niches ({fills[-1]}/100)")
        ax_qd.set_xlim(0.5, n_frames + 0.5)
        ax_qd.set_ylim(0, max(105.0, max(s["qd_score"] for s in me_snapshots) * 1.12))
        ax_qd.set_xlabel("MAP-Elites Latent Generation", color=_MUTED, fontsize=8.2)
        ax_qd.set_ylabel("QD-Score / Illuminated Niches", color=_MUTED, fontsize=8.2)
        ax_qd.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_qd.tick_params(colors=_MUTED, labelsize=8.0)
        ax_qd.legend(loc="lower right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_qd.set_title(
            "Latent Space Quality-Diversity Illumination Curve",
            color=_GOLD,
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_qd.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.2)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


__all__ = [
    "animate_latent_variable_evolution",
    "animate_model_merging",
    "animate_world_model",
]
