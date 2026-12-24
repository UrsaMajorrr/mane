"""Reusable Visualization & Animation Framework for Evolutionary NAS (Chapter 10).

Provides standalone Matplotlib primitives that compose cleanly into static figures,
notebooks, and multi-panel GIF/MP4 animations:

- :func:`draw_backprop_neat_topology` — layered DAG for Backprop NEAT genomes.
- :func:`draw_rnn_cell_dag` — recurrent cell computation DAG (inputs, gates, ops, states).
- :func:`draw_amoeba_cell_dag` — NASNet / AmoebaNet pairwise-block cell schematic.
- :func:`draw_amoeba_aging_window` — Regularized Evolution moving FIFO age window.
- :func:`draw_pareto_front` — Multi-Objective NAS Pareto frontier + dominated cloud + HV.
- :func:`draw_soft_order_routing` — Multitask Soft-Ordering routing matrix & module flow.
- :func:`animate_backprop_neat_and_rnn` — 4-panel Backprop NEAT + Evolved RNN/LSTM animation.
- :func:`animate_amoebanet_and_multiobjective_nas` — 4-panel AmoebaNet + NSGA-Net + Multitask NAS animation.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mane import _core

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
_BLUE = "#60a5fa"

_AMOEBA_OP_META: dict[_core.AmoebaOp, tuple[str, str]] = {
    _core.AmoebaOp.Identity: ("Id", "#94a3b8"),
    _core.AmoebaOp.Zero: ("0", "#475569"),
    _core.AmoebaOp.SepConv3x3: ("Sep3", "#38bdf8"),
    _core.AmoebaOp.SepConv5x5: ("Sep5", "#0ea5e9"),
    _core.AmoebaOp.DilConv3x3: ("Dil3", "#a78bfa"),
    _core.AmoebaOp.Conv1x1: ("1x1", "#34d399"),
    _core.AmoebaOp.AvgPool3x3: ("AvgP", "#fbbf24"),
    _core.AmoebaOp.MaxPool3x3: ("MaxP", "#fb7185"),
}

_RNN_OP_META: dict[_core.RnnNodeOp, tuple[str, str]] = {
    _core.RnnNodeOp.InputX: ("x_t", "#38bdf8"),
    _core.RnnNodeOp.InputH: ("h_{t-1}", "#60a5fa"),
    _core.RnnNodeOp.InputC: ("c_{t-1}", "#818cf8"),
    _core.RnnNodeOp.Add: ("+", "#34d399"),
    _core.RnnNodeOp.Mul: ("×", "#fbbf24"),
    _core.RnnNodeOp.Sub: ("−", "#fb7185"),
    _core.RnnNodeOp.Tanh: ("tanh", "#a78bfa"),
    _core.RnnNodeOp.Sigmoid: ("σ", "#f472b6"),
    _core.RnnNodeOp.ReLU: ("relu", "#2dd4bf"),
    _core.RnnNodeOp.SiLU: ("silu", "#38bdf8"),
    _core.RnnNodeOp.Blend: ("mix", "#f59e0b"),
}


def _require_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    return plt, animation, patches


# ============================================================================
# 1. Backprop NEAT Topology Renderer
# ============================================================================


def draw_backprop_neat_topology(
    ax: Any,
    genome: _core.NeatGenome,
    *,
    title: str = "Backprop NEAT Topology",
    accent: str = _CYAN,
) -> None:
    """Render a layered DAG of a Backprop NEAT genome with signed weight thickness."""
    _, _, patches = _require_mpl()
    ax.clear()
    ax.set_facecolor(_PANEL)

    nodes = list(genome.nodes)
    conns = [c for c in genome.connections if c.enabled]
    node_map = {n.id: n for n in nodes}

    # Compute topological depth for each node
    incoming: dict[int, list[int]] = {n.id: [] for n in nodes}
    adj: dict[int, list[int]] = {n.id: [] for n in nodes}
    indeg: dict[int, int] = {n.id: 0 for n in nodes}
    for c in conns:
        if c.in_node in incoming and c.out_node in incoming:
            incoming[c.out_node].append(c.in_node)
            adj[c.in_node].append(c.out_node)
            indeg[c.out_node] += 1

    q = deque([nid for nid, d in indeg.items() if d == 0])
    depth: dict[int, int] = {n.id: 0 for n in nodes}
    while q:
        u = q.popleft()
        for v in adj[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    max_d = max(1, max(depth.values(), default=1))
    for n in nodes:
        if n.type == _core.NeatNodeType.Input:
            depth[n.id] = 0
        elif n.type == _core.NeatNodeType.Output:
            depth[n.id] = max_d
        elif depth[n.id] == 0:
            depth[n.id] = 1
        elif depth[n.id] == max_d and max_d > 1:
            depth[n.id] = max_d - 1

    layers: dict[int, list[int]] = {}
    for n in nodes:
        layers.setdefault(depth[n.id], []).append(n.id)

    pos: dict[int, tuple[float, float]] = {}
    layer_keys = sorted(layers.keys())
    n_layers = max(1, len(layer_keys))
    for li, lk in enumerate(layer_keys):
        ids = sorted(layers[lk])
        x = 0.10 + 0.80 * (li / max(1, n_layers - 1))
        ys = np.linspace(0.84, 0.16, len(ids)) if len(ids) > 1 else [0.50]
        for nid, y in zip(ids, ys):
            pos[nid] = (float(x), float(y))

    # Draw weighted edges
    for c in conns:
        if c.in_node not in pos or c.out_node not in pos:
            continue
        x0, y0 = pos[c.in_node]
        x1, y1 = pos[c.out_node]
        w = float(c.weight)
        col = _EMERALD if w >= 0.0 else _CORAL
        lw = min(3.4, 0.55 + 0.55 * abs(w))
        alpha = min(0.92, 0.30 + 0.20 * abs(w))
        rad = 0.08 if abs(y1 - y0) < 0.05 and abs(x1 - x0) > 0.35 else 0.0
        arrow = patches.FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=lw,
            color=col,
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(arrow)

    # Draw nodes
    act_short = {
        _core.NeatActivation.Identity: "id",
        _core.NeatActivation.Tanh: "th",
        _core.NeatActivation.Sigmoid: "σ",
        _core.NeatActivation.ReLU: "re",
        _core.NeatActivation.Sin: "sin",
        _core.NeatActivation.Gaussian: "gs",
        _core.NeatActivation.Abs: "|x|",
        _core.NeatActivation.Cos: "cos",
    }
    for n in nodes:
        x, y = pos[n.id]
        if n.type == _core.NeatNodeType.Input:
            fc, ec, lbl = "#1e3a5f", _CYAN, f"x{n.id}"
        elif n.type == _core.NeatNodeType.Output:
            fc, ec, lbl = "#14532d", _EMERALD, f"y{n.id}"
        else:
            fc, ec, lbl = "#312e81", _VIOLET, act_short.get(n.activation, "h")
        ax.add_patch(patches.Circle((x, y), 0.048, facecolor=fc, edgecolor=ec, lw=1.6, zorder=4))
        ax.text(x, y, lbl, ha="center", va="center", color=_FG, fontsize=7.6, fontweight="bold", zorder=5)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=accent, fontsize=9.8, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(accent)
        sp.set_linewidth(1.3)


# ============================================================================
# 2. Evolved RNN / LSTM Cell DAG Renderer
# ============================================================================


def draw_rnn_cell_dag(
    ax: Any,
    genome: _core.RnnCellGenome,
    *,
    title: str = "Evolved Recurrent Cell DAG",
    accent: str = _VIOLET,
) -> None:
    """Render an evolved RNN/LSTM cell computation graph over (x_t, h_{t-1}, c_{t-1})."""
    _, _, patches = _require_mpl()
    ax.clear()
    ax.set_facecolor(_PANEL)

    nodes = list(genome.nodes)
    edges = [e for e in genome.edges if e.enabled]
    topo = list(_core.rnn_cell_topo_order(genome))

    depth: dict[int, int] = {n.id: 0 for n in nodes}
    for idx in topo:
        nid = nodes[idx].id
        if nodes[idx].is_input:
            depth[nid] = 0
            continue
        d = 1
        for e in edges:
            if e.out_node == nid:
                d = max(d, depth.get(e.in_node, 0) + 1)
        depth[nid] = d

    layers: dict[int, list[_core.RnnCellNode]] = {}
    for n in nodes:
        layers.setdefault(depth[n.id], []).append(n)

    pos: dict[int, tuple[float, float]] = {}
    lkeys = sorted(layers.keys())
    for li, lk in enumerate(lkeys):
        grp = layers[lk]
        x = 0.09 + 0.82 * (li / max(1, len(lkeys) - 1))
        ys = np.linspace(0.83, 0.17, len(grp)) if len(grp) > 1 else [0.50]
        for n, y in zip(grp, ys):
            pos[n.id] = (float(x), float(y))

    for e in edges:
        if e.in_node not in pos or e.out_node not in pos:
            continue
        x0, y0 = pos[e.in_node]
        x1, y1 = pos[e.out_node]
        rad = 0.12 if abs(y1 - y0) < 0.04 and abs(x1 - x0) > 0.3 else 0.04
        ax.add_patch(
            patches.FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>",
                mutation_scale=8.5,
                lw=1.35,
                color="#64748b",
                alpha=0.85,
                zorder=2,
            )
        )

    for n in nodes:
        x, y = pos[n.id]
        lbl, col = _RNN_OP_META.get(n.op, ("op", _CYAN))
        if n.is_output_h:
            lbl = f"{lbl}→h"
        elif n.is_output_c:
            lbl = f"{lbl}→c"
        box_w = 0.125 if ("→" in lbl or len(lbl) >= 4) else 0.088
        box_h = 0.105
        ec = _EMERALD if (n.is_output_h or n.is_output_c) else col
        lw = 2.0 if (n.is_output_h or n.is_output_c) else 1.4
        rect = patches.FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#111c33",
            edgecolor=ec,
            linewidth=lw,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(x, y, lbl, ha="center", va="center", color=_FG, fontsize=7.6, fontweight="bold", zorder=5)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=accent, fontsize=9.8, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(accent)
        sp.set_linewidth(1.3)


# ============================================================================
# 3. AmoebaNet Cell Schematic & Regularized Evolution Aging Window
# ============================================================================


def draw_amoeba_cell_dag(
    ax: Any,
    blocks: Sequence[_core.AmoebaBlock],
    *,
    title: str = "AmoebaNet Evolved Cell",
    accent: str = _CYAN,
) -> None:
    """Render a NASNet / AmoebaNet pairwise-block cell DAG with op-colored edges."""
    _, _, patches = _require_mpl()
    ax.clear()
    ax.set_facecolor(_PANEL)

    n_blocks = len(blocks)
    # Node positions: 0=h_{k-2}, 1=h_{k-1}, 2..2+B-1=blocks, out=concat/sum
    pos: dict[int, tuple[float, float]] = {
        0: (0.09, 0.72),
        1: (0.09, 0.28),
    }
    xs = np.linspace(0.32, 0.76, max(1, n_blocks))
    for bi in range(n_blocks):
        y = 0.74 if bi % 2 == 0 else 0.26
        pos[2 + bi] = (float(xs[bi]), float(y))
    out_pos = (0.91, 0.50)

    used: set[int] = set()
    for bi, blk in enumerate(blocks):
        dst = 2 + bi
        x1, y1 = pos[dst]
        for branch_i, (src_i, op) in enumerate([(int(blk.in1), blk.op1), (int(blk.in2), blk.op2)]):
            src_clamped = min(src_i, dst - 1)
            used.add(src_clamped)
            x0, y0 = pos[src_clamped]
            lbl, col = _AMOEBA_OP_META.get(op, ("Op", _CYAN))
            rad = 0.14 if branch_i == 0 else -0.14
            ls = "--" if op == _core.AmoebaOp.Zero else "-"
            ax.add_patch(
                patches.FancyArrowPatch(
                    (x0, y0),
                    (x1, y1),
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>",
                    mutation_scale=8.0,
                    lw=1.6,
                    linestyle=ls,
                    color=col,
                    alpha=0.90 if op != _core.AmoebaOp.Zero else 0.35,
                    zorder=2,
                )
            )
            mx_p = 0.5 * (x0 + x1)
            my_p = 0.5 * (y0 + y1) + (0.075 if branch_i == 0 else -0.075)
            ax.text(
                mx_p,
                my_p,
                lbl,
                ha="center",
                va="center",
                color=col,
                fontsize=6.9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc=_BG, ec=col, lw=0.7, alpha=0.92),
                zorder=5,
            )

    leaves = [2 + bi for bi in range(n_blocks) if (2 + bi) not in used] or [2 + bi for bi in range(n_blocks)]
    for lf in leaves:
        x0, y0 = pos[lf]
        ax.add_patch(
            patches.FancyArrowPatch(
                (x0, y0),
                out_pos,
                arrowstyle="-|>",
                mutation_scale=8.5,
                lw=1.4,
                color=_EMERALD,
                alpha=0.80,
                zorder=2,
            )
        )

    # Draw node badges
    for nid, (x, y) in pos.items():
        if nid < 2:
            txt = "h_k-2" if nid == 0 else "h_k-1"
            fc, ec = "#1e3a5f", _CYAN
        else:
            txt = f"B{nid - 2} (+)"
            fc, ec = "#1e293b", _GOLD
        rect = patches.FancyBboxPatch(
            (x - 0.062, y - 0.068),
            0.124,
            0.136,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor=fc,
            edgecolor=ec,
            lw=1.5,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(x, y, txt, ha="center", va="center", color=_FG, fontsize=7.4, fontweight="bold", zorder=6)

    ox, oy = out_pos
    ax.add_patch(
        patches.FancyBboxPatch(
            (ox - 0.060, oy - 0.085),
            0.120,
            0.170,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor="#14532d",
            edgecolor=_EMERALD,
            lw=1.7,
            zorder=4,
        )
    )
    ax.text(ox, oy, "Out", ha="center", va="center", color=_FG, fontsize=8.0, fontweight="bold", zorder=6)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=accent, fontsize=9.6, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(accent)
        sp.set_linewidth(1.3)


def draw_amoeba_aging_window(
    ax: Any,
    all_steps: Sequence[int],
    all_accs: Sequence[float],
    active_steps: Sequence[int],
    active_accs: Sequence[float],
    *,
    max_step: int,
    title: str = "AmoebaNet Regularized Evolution (Aging Window)",
) -> None:
    """Plot chronological model accuracies highlighting the active FIFO aging window."""
    ax.clear()
    ax.set_facecolor(_PANEL)

    if len(all_steps) > 0:
        steps_arr = np.asarray(all_steps, dtype=np.float32)
        accs_arr = np.asarray(all_accs, dtype=np.float32) * 100.0
        # Evicted older models faded out
        min_active = min(active_steps) if active_steps else 0
        evicted_mask = steps_arr < min_active
        if np.any(evicted_mask):
            ax.scatter(
                steps_arr[evicted_mask],
                accs_arr[evicted_mask],
                s=22,
                color="#475569",
                alpha=0.55,
                label="Evicted (aged out)",
                zorder=2,
            )
        # Shaded moving FIFO aging window
        if active_steps:
            ax.axvspan(min_active - 0.4, max(active_steps) + 0.4, color=_CYAN, alpha=0.10, zorder=1)
            ax.scatter(
                np.asarray(active_steps, dtype=np.float32),
                np.asarray(active_accs, dtype=np.float32) * 100.0,
                s=34,
                color=_CYAN,
                edgecolors=_BG,
                linewidths=0.6,
                label="Active aging queue",
                zorder=4,
            )
        best_curve = np.maximum.accumulate(accs_arr)
        ax.plot(steps_arr, best_curve, color=_EMERALD, lw=2.2, label=f"Best ({best_curve[-1]:.1f}%)", zorder=5)

    ax.set_xlim(-1, max(4, max_step + 1))
    ax.set_ylim(20.0, 103.0)
    ax.set_xlabel("Evaluated Architecture Step (Birth Age →)", color=_MUTED, fontsize=8.4)
    ax.set_ylabel("Validation Accuracy (%)", color=_MUTED, fontsize=8.4)
    ax.grid(True, color=_GRID, alpha=0.65, lw=0.7)
    ax.tick_params(colors=_MUTED, labelsize=8.0)
    ax.legend(loc="lower right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
    ax.set_title(title, color=_CYAN, fontsize=9.6, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(_CYAN)
        sp.set_linewidth(1.2)


# ============================================================================
# 4. Multi-Objective NAS Pareto Front Renderer
# ============================================================================


def draw_pareto_front(
    ax: Any,
    pop_params: Sequence[int],
    pop_accs: Sequence[float],
    pf_params: Sequence[int],
    pf_accs: Sequence[float],
    *,
    hypervolume: float = 0.0,
    x_limits: tuple[float, float] | None = None,
    title: str = "Multi-Objective NSGA-Net Pareto Front",
) -> None:
    """Plot dominated population vs. non-dominated Pareto staircase (Accuracy vs. Params)."""
    ax.clear()
    ax.set_facecolor(_PANEL)

    pp = np.asarray(pop_params, dtype=np.float32) / 1000.0
    pa = np.asarray(pop_accs, dtype=np.float32) * 100.0
    if len(pp) > 0:
        ax.scatter(pp, pa, s=30, color="#64748b", alpha=0.65, label="Population", zorder=2)

    fp = np.asarray(pf_params, dtype=np.float32) / 1000.0
    fa = np.asarray(pf_accs, dtype=np.float32) * 100.0
    if len(fp) > 0:
        order = np.argsort(fp)
        fp, fa = fp[order], fa[order]
        ax.step(fp, fa, where="post", color=_GOLD, lw=2.3, alpha=0.95, zorder=4)
        ax.fill_between(fp, 0.0, fa, step="post", color=_GOLD, alpha=0.10, zorder=1)
        ax.scatter(
            fp,
            fa,
            s=62,
            color=_GOLD,
            edgecolors=_BG,
            linewidths=0.9,
            label=f"Pareto Front ({len(fp)} models, HV={hypervolume:.2f})",
            zorder=5,
        )
        # Highlight knee point (best normalized tradeoff)
        if len(fp) >= 2:
            norm_p = (fp - fp.min()) / max(1e-5, fp.max() - fp.min())
            norm_a = (fa - fa.min()) / max(1e-5, fa.max() - fa.min())
            knee = int(np.argmax(norm_a - 0.65 * norm_p))
            ax.scatter([fp[knee]], [fa[knee]], s=110, facecolors="none", edgecolors=_EMERALD, lw=2.0, zorder=6)
            ax.annotate(
                f"Knee\n{fp[knee]:.1f}K / {fa[knee]:.0f}%",
                xy=(fp[knee], fa[knee]),
                xytext=(8, -18),
                textcoords="offset points",
                color=_EMERALD,
                fontsize=7.6,
                fontweight="bold",
            )

    if x_limits is not None:
        ax.set_xlim(x_limits)
    ax.set_ylim(20.0, 103.0)
    ax.set_xlabel("Model Parameters (Thousands — minimize ←)", color=_MUTED, fontsize=8.4)
    ax.set_ylabel("Validation Accuracy (% — maximize ↑)", color=_MUTED, fontsize=8.4)
    ax.grid(True, color=_GRID, alpha=0.65, lw=0.7)
    ax.tick_params(colors=_MUTED, labelsize=8.0)
    ax.legend(loc="lower right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
    ax.set_title(title, color=_GOLD, fontsize=9.6, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(_GOLD)
        sp.set_linewidth(1.2)


# ============================================================================
# 5. Multitask Soft-Ordering Routing Visualizer
# ============================================================================


def draw_soft_order_routing(
    ax: Any,
    routing_probs: np.ndarray,
    task_names: Sequence[str],
    module_labels: Sequence[str],
    task_accs: Sequence[float] | None = None,
    *,
    title: str = "Multitask Soft-Ordering Routing S[t, depth, module]",
) -> None:
    """Visualize per-task soft layer ordering across shared modules and depths.

    Renders a crisp stacked grid where each row is a Task, columns are grouped
    by ``(Depth d, Shared Module m)``, and cell intensity + text show ``S[t,d,m]``.
    """
    ax.clear()
    ax.set_facecolor(_PANEL)

    T, D, M = routing_probs.shape
    mat = routing_probs.reshape(T, D * M)
    ax.imshow(mat, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")

    # Depth group separators
    for d in range(1, D):
        ax.axvline(d * M - 0.5, color=_CYAN, lw=1.6, alpha=0.85)

    # Annotate dominant module per (task, depth)
    for t in range(T):
        for d in range(D):
            best_m = int(np.argmax(routing_probs[t, d]))
            val = float(routing_probs[t, d, best_m])
            col_idx = d * M + best_m
            ax.text(
                col_idx,
                t,
                f"M{best_m}\n{val:.2f}",
                ha="center",
                va="center",
                color=_BG if val > 0.55 else _FG,
                fontsize=6.8,
                fontweight="bold",
            )

    y_labels = []
    for t in range(T):
        nm = task_names[t] if t < len(task_names) else f"Task {t}"
        if task_accs is not None and t < len(task_accs):
            nm = f"{nm}\n({task_accs[t] * 100:.0f}%)"
        y_labels.append(nm)
    ax.set_yticks(range(T))
    ax.set_yticklabels(y_labels, color=_FG, fontsize=8.0, fontweight="bold")

    x_ticks = [d * M + (M - 1) / 2.0 for d in range(D)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"Depth {d}" for d in range(D)], color=_CYAN, fontsize=8.2, fontweight="bold")

    mod_str = "  |  ".join(f"M{i}:{lbl}" for i, lbl in enumerate(module_labels))
    ax.set_xlabel(f"Shared Pool → {mod_str}", color=_MUTED, fontsize=7.6)
    ax.set_title(title, color=_EMERALD, fontsize=9.6, fontweight="bold", pad=6)
    for sp in ax.spines.values():
        sp.set_color(_EMERALD)
        sp.set_linewidth(1.2)


# ============================================================================
# 6. Full 4-Panel Animations for Chapter 10 Showcase
# ============================================================================


def animate_backprop_neat_and_rnn(
    bp_snapshots: Sequence[dict[str, Any]],
    X_pts: np.ndarray,
    y_pts: np.ndarray,
    grid_xy: tuple[np.ndarray, np.ndarray],
    rnn_snapshots: Sequence[dict[str, Any]],
    seq_true: np.ndarray,
    baselines: dict[str, float],
    output_path: str | Path,
    *,
    fps: int = 4,
    hold_end: int = 8,
) -> Path:
    """Render 4-panel animated showcase of Backprop NEAT + Evolved RNN/LSTM Cells."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = max(len(bp_snapshots), len(rnn_snapshots))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end

    fig = plt.figure(figsize=(14.4, 8.2), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.18, hspace=0.28, left=0.05, right=0.96, top=0.87, bottom=0.07)
    ax_dec = fig.add_subplot(gs[0, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_rnn = fig.add_subplot(gs[1, 0])
    ax_seq = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Chapter 10 ENAS (Part 1) — Backprop NEAT & Evolved RNN / LSTM Cells on Metal GPU",
        color=_FG,
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.3)

    gx, gy = grid_xy
    bp_accs = [float(s["accuracy"]) * 100.0 for s in bp_snapshots]
    rnn_mses = [float(s["best_mse"]) for s in rnn_snapshots]

    def _draw(fi: int):
        bi = min(fi, len(bp_snapshots) - 1)
        ri = min(fi, len(rnn_snapshots) - 1)
        bs = bp_snapshots[bi]
        rs = rnn_snapshots[ri]

        sub.set_text(
            f"Backprop NEAT Gen {bs['gen']:2d}: Spiral Acc {bs['accuracy']*100:.1f}% "
            f"(Hidden={bs['genome'].num_hidden}, Conns={bs['genome'].num_enabled_connections})   •   "
            f"RecurrentNAS Gen {rs['gen']:2d}: Val MSE {rs['best_mse']:.4f} "
            f"(Vanilla RNN={baselines.get('rnn', 0.0):.4f}, LSTM={baselines.get('lstm', 0.0):.4f})"
        )

        # Panel 1: Backprop NEAT 2-Spiral Decision Boundary
        ax_dec.clear()
        ax_dec.set_facecolor(_PANEL)
        probs = np.asarray(bs["grid_probs"], dtype=np.float32)
        ax_dec.contourf(gx, gy, probs, levels=20, cmap="RdBu_r", alpha=0.82, vmin=0.0, vmax=1.0)
        ax_dec.contour(gx, gy, probs, levels=[0.5], colors=["#ffffff"], linewidths=1.5)
        c0 = y_pts == 0
        c1 = y_pts == 1
        ax_dec.scatter(X_pts[c0, 0], X_pts[c0, 1], s=14, color=_CYAN, edgecolors=_BG, lw=0.4, zorder=4)
        ax_dec.scatter(X_pts[c1, 0], X_pts[c1, 1], s=14, color=_CORAL, edgecolors=_BG, lw=0.4, zorder=4)
        ax_dec.set_xlim(float(gx.min()), float(gx.max()))
        ax_dec.set_ylim(float(gy.min()), float(gy.max()))
        ax_dec.set_xticks([])
        ax_dec.set_yticks([])
        ax_dec.set_title(
            f"Backprop NEAT (Lamarckian) — Gen {bs['gen']}  |  Acc {bs['accuracy']*100:.1f}% (Best {max(bp_accs[:bi+1]):.1f}%)",
            color=_CYAN,
            fontsize=9.6,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_dec.spines.values():
            sp.set_color(_CYAN)
            sp.set_linewidth(1.3)

        # Panel 2: Backprop NEAT Evolved Topology
        draw_backprop_neat_topology(
            ax_top,
            bs["genome"],
            title=f"Backprop NEAT Genome — {bs['genome'].num_hidden} Hidden, {bs['genome'].num_enabled_connections} Active Edges",
            accent=_EMERALD,
        )

        # Panel 3: Evolved RNN/LSTM Cell DAG
        draw_rnn_cell_dag(
            ax_rnn,
            rs["genome"],
            title=f"Evolved Recurrent Cell DAG (Gen {rs['gen']} | Nodes={len(rs['genome'].nodes)}, Gates={rs['genome'].num_gates})",
            accent=_VIOLET,
        )

        # Panel 4: Sequence Forecast + MSE Comparison
        ax_seq.clear()
        ax_seq.set_facecolor(_PANEL)
        pred = np.asarray(rs["seq_pred"], dtype=np.float32)
        ts = np.arange(len(seq_true))
        ax_seq.plot(ts, seq_true, color=_FG, lw=2.1, alpha=0.88, label="Ground Truth Multi-Freq Signal")
        ax_seq.plot(ts, pred, color=_GOLD, lw=2.0, ls="--", label=f"Evolved Cell Pred (MSE={rs['best_mse']:.4f})")
        ax_seq.fill_between(ts, seq_true, pred, color=_CORAL, alpha=0.18)
        ax_seq.set_xlabel("Timestep t", color=_MUTED, fontsize=8.4)
        ax_seq.set_ylabel("Signal Value", color=_MUTED, fontsize=8.4)
        ax_seq.set_ylim(-1.6, 1.6)
        ax_seq.grid(True, color=_GRID, alpha=0.65, lw=0.7)
        ax_seq.tick_params(colors=_MUTED, labelsize=8.0)
        ax_seq.legend(loc="upper right", fontsize=7.6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
        ax_seq.set_title(
            f"Sequence Modeling — Evolved MSE {rs['best_mse']:.4f} vs RNN {baselines.get('rnn', 0):.4f} / LSTM {baselines.get('lstm', 0):.4f}",
            color=_GOLD,
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_seq.spines.values():
            sp.set_color(_GOLD)
            sp.set_linewidth(1.3)

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


def animate_amoebanet_and_multiobjective_nas(
    amoeba_snapshots: Sequence[dict[str, Any]],
    amoeba_all_steps: Sequence[int],
    amoeba_all_accs: Sequence[float],
    monas_snapshots: Sequence[dict[str, Any]],
    mtnas_snapshots: Sequence[dict[str, Any]],
    task_names: Sequence[str],
    output_path: str | Path,
    *,
    fps: int = 3,
    hold_end: int = 8,
) -> Path:
    """Render 4-panel animated NAS dashboard: AmoebaNet + NSGA-Net Pareto + Multitask Soft-Ordering."""
    plt, animation, _ = _require_mpl()
    import matplotlib.gridspec as gridspec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = max(len(amoeba_snapshots), len(monas_snapshots), len(mtnas_snapshots))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end

    max_amoeba_step = max(amoeba_all_steps) if amoeba_all_steps else 10
    all_mo_p = [p / 1000.0 for s in monas_snapshots for p in s["pop_params"]]
    x_lim = (0.0, max(5.0, max(all_mo_p) * 1.10)) if all_mo_p else (0.0, 50.0)

    fig = plt.figure(figsize=(14.6, 8.4), facecolor=_BG)
    gs = gridspec.GridSpec(2, 2, wspace=0.19, hspace=0.30, left=0.06, right=0.96, top=0.87, bottom=0.08)
    ax_age = fig.add_subplot(gs[0, 0])
    ax_cell = fig.add_subplot(gs[0, 1])
    ax_pf = fig.add_subplot(gs[1, 0])
    ax_mt = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Chapter 10 ENAS (Part 2) — AmoebaNet, Multi-Objective NSGA-Net & Multitask Soft-Ordering NAS",
        color=_FG,
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )
    sub = fig.text(0.5, 0.922, "", ha="center", va="center", color=_MUTED, fontsize=9.2)

    def _draw(fi: int):
        ai = min(fi, len(amoeba_snapshots) - 1)
        mi = min(fi, len(monas_snapshots) - 1)
        ti = min(fi, len(mtnas_snapshots) - 1)

        asnap = amoeba_snapshots[ai]
        msnap = monas_snapshots[mi]
        tsnap = mtnas_snapshots[ti]

        cur_step = int(asnap["step"])
        sub.set_text(
            f"AmoebaNet Step {cur_step} (Best {asnap['best_accuracy']*100:.1f}%)   •   "
            f"NSGA-Net Gen {msnap['generation']} (Pareto={len(msnap['pf_params'])}, HV={msnap['hypervolume']:.2f})   •   "
            f"Multitask Soft-Ordering Gen {tsnap['generation']} (4-Task Mean Acc={tsnap['best_mean_accuracy']*100:.1f}%)"
        )

        # Panel 1: AmoebaNet Regularized Evolution Aging Window
        draw_amoeba_aging_window(
            ax_age,
            amoeba_all_steps[:cur_step],
            amoeba_all_accs[:cur_step],
            asnap["queue_birth_steps"],
            asnap["queue_accuracies"],
            max_step=max_amoeba_step,
            title=f"AmoebaNet Aging Evolution — Step {cur_step} (FIFO Evicts Oldest)",
        )

        # Panel 2: Best AmoebaNet Normal Cell DAG
        best_g = asnap["best_genome"]
        if best_g is not None:
            draw_amoeba_cell_dag(
                ax_cell,
                best_g.normal_blocks,
                title=f"AmoebaNet Best Normal Cell (#{best_g.id} | {best_g.accuracy*100:.1f}%, {best_g.param_count/1000:.1f}K params)",
                accent=_VIOLET,
            )

        # Panel 3: Multi-Objective NSGA-Net Pareto Front
        draw_pareto_front(
            ax_pf,
            msnap["pop_params"],
            msnap["pop_accuracies"],
            msnap["pf_params"],
            msnap["pf_accs"] if "pf_accs" in msnap else msnap["pf_accuracies"],
            hypervolume=float(msnap["hypervolume"]),
            x_limits=x_lim,
            title=f"Multi-Objective NSGA-Net (Gen {msnap['generation']}) — Accuracy vs. Parameters",
        )

        # Panel 4: Multitask Soft-Ordering Routing Matrix
        routing = tsnap["best_routing"]
        if routing is not None:
            mod_lbls = [f"{m[0][:3]}" for m in tsnap["best_modules"]]
            draw_soft_order_routing(
                ax_mt,
                routing,
                task_names=task_names,
                module_labels=mod_lbls,
                task_accs=tsnap["best_task_accuracies"],
                title=f"Multitask Soft-Ordering (Gen {tsnap['generation']}) — Mean {tsnap['best_mean_accuracy']*100:.1f}%",
            )

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, interval=1000 // fps)
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=110)
    plt.close(fig)
    return out_path


__all__ = [
    "animate_amoebanet_and_multiobjective_nas",
    "animate_backprop_neat_and_rnn",
    "draw_amoeba_aging_window",
    "draw_amoeba_cell_dag",
    "draw_backprop_neat_topology",
    "draw_pareto_front",
    "draw_rnn_cell_dag",
    "draw_soft_order_routing",
]
