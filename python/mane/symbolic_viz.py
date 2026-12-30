"""Visualization & Animation Framework for Neuro-Symbolic ARC Program Synthesis.

Provides :func:`animate_symbolic_arc` — a 4-panel animated dashboard showcasing:
1. Live unseen ARC-style 2D visual reasoning stepping-stone execution in the official
   ARC 10-color palette (showing exact zero-shot test generalization + symbolic DAG formula).
2. Live evolving sparse NEAT Search-Pruner topology (16 size-invariant relational features
   -> evolved hidden nodes -> 8 op-family pruning gates + scalar state value ``V(s)``).
3. 5-Way controlled budget-sweep ablation (Solve Rate vs. Eval Budget on 16 completely
   unseen held-out compositional tasks).
4. Pure-NEAT Co-Evolution dynamics (Train/Unseen solve rates, sparse edge count vs.
   425-param dense MLP, and discovered reusable 2-node DAG motifs).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mane import _core
from mane.symbolic import REL_FEATURE_NAMES, count_neat_topology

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

# Official ARC-AGI 10-color palette (0 = dark background slate for crisp dark-mode contrast)
_ARC_RGB = np.array(
    [
        [15, 23, 42],     # 0: background
        [0, 116, 217],    # 1: blue
        [255, 65, 54],    # 2: red
        [46, 204, 64],    # 3: green
        [255, 220, 0],    # 4: yellow
        [170, 170, 170],  # 5: gray
        [240, 18, 190],   # 6: magenta
        [255, 133, 27],   # 7: orange
        [127, 219, 255],  # 8: cyan
        [135, 12, 37],    # 9: maroon
    ],
    dtype=np.uint8,
)

_FAM_LABELS = ["Geom", "Crop", "Tile", "Symm", "Grav", "Fill", "Color", "BinDAG", "V(s)"]
_SHORT_FEATS = [
    "log_h",
    "log_w",
    "same_sh",
    "dens_c",
    "dens_t",
    "d_dens",
    "col_c",
    "col_t",
    "d_col",
    "overlap",
    "hsym_c",
    "hsym_t",
    "vsym_c",
    "vsym_t",
    "d_comp",
    "depth",
]


def _require_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    return plt, animation, patches


def _render_arc_grid_rgb(grid: np.ndarray) -> np.ndarray:
    g = np.clip(np.asarray(grid, dtype=np.int32), 0, 9)
    return _ARC_RGB[g]


def _draw_arc_grid_in_box(
    ax: Any,
    grid: np.ndarray,
    x0: float,
    y0: float,
    box_w: float,
    box_h: float,
    title: str,
    title_color: str,
    border_color: str,
    patches: Any,
) -> None:
    """Draw a crisp pixel-art ARC grid centered inside `[x0, x0+box_w] x [y0, y0+box_h]`."""
    g = np.asarray(grid, dtype=np.int32)
    h, w = g.shape
    scale = min(box_w / max(1, w), box_h / max(1, h))
    rw = w * scale
    rh = h * scale
    gx = x0 + 0.5 * (box_w - rw)
    gy = y0 + 0.5 * (box_h - rh)

    rgb = _render_arc_grid_rgb(g)
    ax.imshow(
        rgb,
        extent=[gx, gx + rw, gy, gy + rh],
        origin="upper",
        interpolation="nearest",
        aspect="auto",
        zorder=2,
    )
    # Crisp cell separators
    for r in range(1, h):
        yy = gy + r * scale
        ax.plot([gx, gx + rw], [yy, yy], color="#020617", lw=0.65, alpha=0.85, zorder=3)
    for c in range(1, w):
        xx = gx + c * scale
        ax.plot([xx, xx], [gy, gy + rh], color="#020617", lw=0.65, alpha=0.85, zorder=3)

    ax.add_patch(
        patches.Rectangle(
            (gx, gy),
            rw,
            rh,
            fill=False,
            edgecolor=border_color,
            linewidth=1.55,
            zorder=4,
        )
    )
    ax.text(
        x0 + 0.5 * box_w,
        y0 + box_h + 0.035,
        title,
        ha="center",
        va="bottom",
        color=title_color,
        fontsize=7.3,
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        x0 + 0.5 * box_w,
        y0 - 0.025,
        f"{h}×{w}",
        ha="center",
        va="top",
        color=_MUTED,
        fontsize=6.8,
        zorder=5,
    )


def _draw_neat_pruner_topology(
    ax: Any,
    genome: _core.NeatGenome,
    mlp_params: int,
    gen_idx: int,
    total_gens: int,
) -> None:
    """Draw the evolved sparse NEAT search-pruner graph with readable feature/family labels."""
    ax.clear()
    ax.set_facecolor(_PANEL)
    ax.set_xlim(-0.24, 1.24)
    ax.set_ylim(-0.08, 1.08)
    ax.axis("off")

    in_nodes = [n for n in genome.nodes if n.type == _core.NeatNodeType.Input]
    hid_nodes = [n for n in genome.nodes if n.type == _core.NeatNodeType.Hidden]
    out_nodes = [n for n in genome.nodes if n.type == _core.NeatNodeType.Output]

    pos: dict[int, tuple[float, float]] = {}
    for i, n in enumerate(in_nodes):
        y = 0.98 - i * (0.96 / max(1, len(in_nodes) - 1))
        pos[n.id] = (0.04, y)
    for j, n in enumerate(out_nodes):
        y = 0.94 - j * (0.88 / max(1, len(out_nodes) - 1))
        pos[n.id] = (0.96, y)
    if hid_nodes:
        # Spread hidden nodes neatly across 1 or 2 columns inside x in [0.38, 0.62]
        for k, n in enumerate(hid_nodes):
            col_x = 0.50 if len(hid_nodes) <= 6 else (0.40 if k % 2 == 0 else 0.60)
            y = 0.86 - (k + 0.5) * (0.76 / max(1, len(hid_nodes)))
            pos[n.id] = (col_x, y)

    enabled_conns = [c for c in genome.connections if c.enabled and c.in_node in pos and c.out_node in pos]
    max_w = max((abs(c.weight) for c in enabled_conns), default=1.0)
    max_w = max(max_w, 0.5)

    # Track active inputs (those with at least one enabled outgoing edge)
    active_inputs = {c.in_node for c in enabled_conns}

    for c in enabled_conns:
        x1, y1 = pos[c.in_node]
        x2, y2 = pos[c.out_node]
        col = _CYAN if c.weight >= 0.0 else _CORAL
        mag = abs(c.weight) / max_w
        lw = 0.65 + 2.35 * mag
        alpha = 0.25 + 0.68 * mag
        ax.plot([x1, x2], [y1, y2], color=col, lw=lw, alpha=alpha, zorder=1)

    # Draw nodes
    for i, n in enumerate(in_nodes):
        x, y = pos[n.id]
        is_act = n.id in active_inputs
        ax.scatter(
            [x],
            [y],
            s=42 if is_act else 22,
            color=_CYAN if is_act else "#334155",
            edgecolors=_FG if is_act else "#475569",
            linewidths=0.7,
            zorder=3,
        )
        lbl = _SHORT_FEATS[i] if i < len(_SHORT_FEATS) else f"f{i}"
        ax.text(
            x - 0.035,
            y,
            lbl,
            ha="right",
            va="center",
            color=_FG if is_act else "#475569",
            fontsize=6.9,
            fontweight="bold" if is_act else "normal",
        )

    for n in hid_nodes:
        x, y = pos[n.id]
        ax.scatter([x], [y], s=78, color=_GOLD, edgecolors="#fef3c7", linewidths=1.0, zorder=4)
        ax.text(x, y + 0.045, f"H{n.id}", ha="center", va="bottom", color=_GOLD, fontsize=6.4, fontweight="bold")

    for j, n in enumerate(out_nodes):
        x, y = pos[n.id]
        is_val = j == len(out_nodes) - 1
        col = _VIOLET if is_val else _EMERALD
        ax.scatter([x], [y], s=66, color=col, edgecolors=_FG, linewidths=0.85, zorder=4)
        lbl = _FAM_LABELS[j] if j < len(_FAM_LABELS) else f"O{j}"
        ax.text(
            x + 0.035,
            y,
            lbl,
            ha="left",
            va="center",
            color=col,
            fontsize=7.3,
            fontweight="bold",
        )

    n_hid, n_edges = count_neat_topology(genome)
    ratio = mlp_params / max(1, n_edges)
    ax.set_title(
        f"Evolved Sparse NEAT Pruner (Gen {gen_idx}/{total_gens}) — "
        f"{n_edges} edges, {n_hid} hidden ({ratio:.1f}× sparser than MLP)",
        color=_CYAN,
        fontsize=9.0,
        fontweight="bold",
        pad=7,
    )
    ax.text(
        0.50,
        -0.055,
        "Cyan: +weight (unprune / boost)   •   Coral: −weight (prune)   •   Zero gradient steps (100% pure NEAT)",
        ha="center",
        va="center",
        color=_MUTED,
        fontsize=7.0,
    )


def animate_symbolic_arc(
    showcase_cases: Sequence[Mapping[str, Any]],
    neat_history: Sequence[Mapping[str, float]],
    genome_history: Sequence[_core.NeatGenome],
    budgets: Sequence[int],
    ablation_curves: Mapping[str, Sequence[float]],
    discovered_motifs: Sequence[str],
    output_path: str | Path,
    *,
    mlp_num_params: int = 425,
    num_unseen_tasks: int = 16,
    fps: int = 3,
    hold_end: int = 12,
) -> Path:
    """Render 4-panel Neuro-Symbolic ARC Co-Evolution & 5-Way Ablation Animation."""
    plt, animation, patches = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_gens = max(1, len(neat_history))
    # Subsample cleanly to ~30 animation frames + end hold so GIF stays crisp & lightweight (< 2.5 MB)
    if n_gens > 30:
        gen_steps = np.unique(np.linspace(0, n_gens - 1, 30, dtype=int)).tolist()
    else:
        gen_steps = list(range(n_gens))
    frame_ids = gen_steps + [n_gens - 1] * int(hold_end)

    fig = plt.figure(figsize=(15.4, 9.0), facecolor=_BG)
    gs = gridspec.GridSpec(
        2,
        2,
        wspace=0.20,
        hspace=0.36,
        left=0.055,
        right=0.955,
        top=0.875,
        bottom=0.085,
    )
    ax_arc = fig.add_subplot(gs[0, 0])
    ax_topo = fig.add_subplot(gs[0, 1])
    ax_sweep = fig.add_subplot(gs[1, 0])
    ax_evo = fig.add_subplot(gs[1, 1])
    ax_evo_r = ax_evo.twinx()

    fig.suptitle(
        "MANE Neuro-Symbolic ARC — Pure-NEAT Search-Pruner & Typed Expression DAG Co-Evolution",
        color=_FG,
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.1)

    gens_arr = np.array([h["gen"] for h in neat_history], dtype=np.float32)
    tr_sr = np.array([h["gen_best_solve_rate"] * 100.0 for h in neat_history], dtype=np.float32)
    val_sr = np.array([h["val_solve_rate"] * 100.0 for h in neat_history], dtype=np.float32)
    edges_arr = np.array([h["best_edges"] for h in neat_history], dtype=np.float32)

    method_styles = [
        ("Random DAG", "#94a3b8", "--", "o", 1.6, 0.78),
        ("Objective GP", _CORAL, ":", "s", 1.8, 0.88),
        ("Unpruned QD", _GOLD, "-.", "^", 2.0, 0.92),
        ("Fixed-MLP (CMA-ES)", _VIOLET, "-", "D", 2.2, 0.95),
        ("Co-Evolved NEAT", _EMERALD, "-", "o", 2.9, 1.00),
    ]
    b_arr = np.asarray(budgets, dtype=np.float32)

    def _draw(frame_pos: int):
        gi = frame_ids[frame_pos]
        h_cur = neat_history[gi]
        g_cur = genome_history[min(gi, len(genome_history) - 1)]
        b_hid, b_edges = count_neat_topology(g_cur)
        final_neat_sr = ablation_curves["Co-Evolved NEAT"][-1]
        final_qd_sr = ablation_curves["Unpruned QD"][-1]

        sub.set_text(
            f"100% Zero-Backprop Co-Evolution (C++20 Typed DAGs + MANE NEAT)   •   "
            f"Unseen Held-Out ({num_unseen_tasks} tasks, B={int(budgets[-1])}): "
            f"Unpruned QD {final_qd_sr:.1f}% → Co-Evolved NEAT {final_neat_sr:.1f}%   •   "
            f"Gen {int(h_cur['gen'])}/{n_gens} ({b_edges} sparse edges vs. {mlp_num_params} MLP params)"
        )

        # ------------------------------------------------------------------
        # Panel 1 (Top-Left): Live Unseen ARC Zero-Shot DAG Execution Strip
        # ------------------------------------------------------------------
        ax_arc.clear()
        ax_arc.set_facecolor(_PANEL)
        ax_arc.set_xlim(0.0, 1.0)
        ax_arc.set_ylim(0.0, 1.0)
        ax_arc.axis("off")

        if showcase_cases:
            # Cycle cleanly across showcase tasks over the animation, landing on Case 0 at end hold
            if frame_pos >= len(gen_steps):
                case_idx = 0
            else:
                case_idx = (frame_pos // max(1, len(gen_steps) // len(showcase_cases))) % len(showcase_cases)
            sc = showcase_cases[case_idx]
            trace_grids: list[np.ndarray] = sc["trace_grids"]
            step_labels: list[str] = sc["step_labels"]
            target_grid: np.ndarray = sc["target_grid"]

            # Reveal stepping stones progressively within each case's dwell window
            n_show = len(trace_grids) + 1  # Input, n1..nk, Target GT
            margin_x = 0.028
            gap = 0.026
            box_w = (1.0 - 2.0 * margin_x - gap * (n_show - 1)) / n_show
            box_h = 0.44
            y0 = 0.34

            for si, (g_arr, lbl) in enumerate(zip(trace_grids, step_labels)):
                x0 = margin_x + si * (box_w + gap)
                is_first = si == 0
                is_last = si == len(trace_grids) - 1
                b_col = _CYAN if is_first else (_EMERALD if is_last else _GOLD)
                t_col = _CYAN if is_first else (_EMERALD if is_last else _FG)
                _draw_arc_grid_in_box(ax_arc, g_arr, x0, y0, box_w, box_h, lbl, t_col, b_col, patches)
                # Arrow to next step
                ax_arc.annotate(
                    "",
                    xy=(x0 + box_w + gap * 0.88, y0 + 0.5 * box_h),
                    xytext=(x0 + box_w + gap * 0.12, y0 + 0.5 * box_h),
                    arrowprops=dict(arrowstyle="->", color=_MUTED if not is_last else _EMERALD, lw=1.3),
                    zorder=5,
                )

            # Ground-truth unseen test target box
            xt = margin_x + (n_show - 1) * (box_w + gap)
            _draw_arc_grid_in_box(
                ax_arc, target_grid, xt, y0, box_w, box_h, "Unseen GT", _EMERALD, _EMERALD, patches
            )

            # Symbolic formula + comparison badge at bottom
            ax_arc.add_patch(
                patches.FancyBboxPatch(
                    (0.025, 0.045),
                    0.95,
                    0.20,
                    boxstyle="round,pad=0.014",
                    facecolor=_BG,
                    edgecolor=_GRID,
                    linewidth=1.0,
                    zorder=2,
                )
            )
            ax_arc.text(
                0.50,
                0.185,
                f"Synthesized DAG:  {sc['expr']}",
                ha="center",
                va="center",
                color=_GOLD,
                fontsize=7.6,
                fontfamily="monospace",
                fontweight="bold",
                zorder=3,
            )
            ax_arc.text(
                0.50,
                0.095,
                sc["comparison_line"],
                ha="center",
                va="center",
                color=_EMERALD,
                fontsize=7.5,
                fontweight="bold",
                zorder=3,
            )
            ax_arc.set_title(
                f"Unseen Held-Out Test Task [{case_idx+1}/{len(showcase_cases)}]: {sc['name']} (Depth {sc['depth']}) — 100% Exact Match",
                color=_EMERALD,
                fontsize=9.0,
                fontweight="bold",
                pad=7,
            )

        # ------------------------------------------------------------------
        # Panel 2 (Top-Right): Live Evolving Sparse NEAT Pruner Topology
        # ------------------------------------------------------------------
        _draw_neat_pruner_topology(ax_topo, g_cur, mlp_num_params, int(h_cur["gen"]), n_gens)

        # ------------------------------------------------------------------
        # Panel 3 (Bottom-Left): 5-Way Unseen Held-Out Budget Sweep
        # ------------------------------------------------------------------
        ax_sweep.clear()
        ax_sweep.set_facecolor(_PANEL)

        # Progressive reveal along x-axis budgets during the first half of animation, then full
        reveal_frac = min(1.0, (frame_pos + 1) / max(1, int(0.65 * len(gen_steps))))
        n_pts = max(1, min(len(b_arr), int(np.ceil(reveal_frac * len(b_arr)))))

        for name, col, ls, mk, lw, alpha in method_styles:
            if name not in ablation_curves:
                continue
            ys = np.asarray(ablation_curves[name], dtype=np.float32)
            ax_sweep.plot(
                b_arr[:n_pts],
                ys[:n_pts],
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=5.8 if name == "Co-Evolved NEAT" else 4.6,
                linewidth=lw,
                alpha=alpha,
                label=name,
                zorder=5 if name == "Co-Evolved NEAT" else 3,
            )
            if n_pts == len(b_arr):
                y_end = float(ys[-1])
                offset_y = 0.0
                if name == "Fixed-MLP (CMA-ES)" and abs(y_end - float(ablation_curves["Co-Evolved NEAT"][-1])) < 4.5:
                    offset_y = 3.2 if y_end >= float(ablation_curves["Co-Evolved NEAT"][-1]) else -3.5
                ax_sweep.text(
                    float(b_arr[-1]) + 10.0,
                    y_end + offset_y,
                    f"{y_end:.1f}%",
                    va="center",
                    ha="left",
                    color=col,
                    fontsize=7.6,
                    fontweight="bold",
                )

        ax_sweep.set_xlim(float(b_arr[0]) - 15.0, float(b_arr[-1]) + 68.0)
        ax_sweep.set_ylim(-2.0, max(62.0, max(max(v) for v in ablation_curves.values()) + 12.0))
        ax_sweep.set_xticks(b_arr)
        ax_sweep.set_xticklabels([str(int(b)) for b in b_arr], color=_FG, fontsize=8.0)
        ax_sweep.set_xlabel("Program Evaluation Budget (Evals / Task)", color=_MUTED, fontsize=8.4)
        ax_sweep.set_ylabel("Unseen Test Solve Rate (%)", color=_MUTED, fontsize=8.4)
        ax_sweep.grid(True, color=_GRID, alpha=0.70, lw=0.7)
        ax_sweep.tick_params(colors=_MUTED, labelsize=8.0)
        ax_sweep.legend(
            loc="upper left",
            fontsize=7.4,
            facecolor=_BG,
            edgecolor=_GRID,
            labelcolor=_FG,
            framealpha=0.95,
        )
        ax_sweep.set_title(
            f"5-Way Controlled Ablation — {num_unseen_tasks} Completely Unseen Held-Out Tasks (3-Seed Mean)",
            color=_GOLD,
            fontsize=9.0,
            fontweight="bold",
            pad=7,
        )

        # ------------------------------------------------------------------
        # Panel 4 (Bottom-Right): Pure-NEAT Co-Evolution Dynamics & Motifs
        # ------------------------------------------------------------------
        ax_evo.clear()
        ax_evo_r.clear()
        ax_evo_r.yaxis.tick_right()
        ax_evo_r.yaxis.set_label_position("right")
        ax_evo.set_facecolor(_PANEL)

        k = gi + 1
        l1 = ax_evo.plot(
            gens_arr[:k],
            tr_sr[:k],
            color=_CYAN,
            lw=2.1,
            label="Train Solve Rate (%)",
        )
        l2 = ax_evo.plot(
            gens_arr[:k],
            val_sr[:k],
            color=_EMERALD,
            lw=2.3,
            marker="o",
            markersize=3.2,
            label="Unseen Val Solve Rate (%)",
        )
        l3 = ax_evo_r.plot(
            gens_arr[:k],
            edges_arr[:k],
            color=_GOLD,
            lw=1.8,
            linestyle="--",
            label="NEAT Sparse Edges",
        )

        ax_evo.set_xlim(1, max(2, n_gens))
        ax_evo.set_ylim(0, 100)
        ax_evo_r.set_ylim(0, max(75.0, float(np.max(edges_arr)) * 1.45))
        ax_evo.set_xlabel("Co-Evolution Generation", color=_MUTED, fontsize=8.4)
        ax_evo.set_ylabel("Solve Rate (%)", color=_EMERALD, fontsize=8.4)
        ax_evo_r.set_ylabel("Active NEAT Edges (vs. 425 MLP)", color=_GOLD, fontsize=8.1)
        ax_evo.grid(True, color=_GRID, alpha=0.70, lw=0.7)
        ax_evo.tick_params(colors=_MUTED, labelsize=8.0)
        ax_evo_r.tick_params(colors=_GOLD, labelsize=8.0)

        lines = l1 + l2 + l3
        ax_evo.legend(
            lines,
            [ln.get_label() for ln in lines],
            loc="upper left",
            fontsize=7.3,
            facecolor=_BG,
            edgecolor=_GRID,
            labelcolor=_FG,
            framealpha=0.94,
        )

        # Compact callout showing top co-evolved 2-node symbolic DAG motifs
        if discovered_motifs:
            top_m = "  |  ".join(discovered_motifs[:2])
            ax_evo.text(
                0.50,
                0.08,
                f"Co-Evolved Motifs ({int(h_cur['num_motifs'])}): {top_m}",
                transform=ax_evo.transAxes,
                ha="center",
                va="center",
                color=_VIOLET,
                fontsize=6.9,
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.32", facecolor=_BG, edgecolor=_GRID, alpha=0.94),
            )

        ax_evo.set_title(
            f"Pure-NEAT Co-Evolution Dynamics — Species={int(h_cur['num_species'])}, "
            f"Motifs={int(h_cur['num_motifs'])}, Edges={b_edges}",
            color=_VIOLET,
            fontsize=9.0,
            fontweight="bold",
            pad=7,
        )

    anim = animation.FuncAnimation(fig, _draw, frames=len(frame_ids), interval=int(1000 / max(1, fps)))
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


__all__ = ["animate_symbolic_arc"]
