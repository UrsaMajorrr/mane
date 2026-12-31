"""Visualization & GIF animation utilities for MANE Sodarace simulations.

Requires optional visualization dependencies: ``pip install 'mane[viz]'``
(``matplotlib``, ``numpy``, ``pillow``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mane.sodarace import SodaraceRaceResult
from mane.sodarace_invention import InventionPatent


_PALETTE = ["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185", "#2dd4bf"]


def _require_viz():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "mane.sodarace_viz requires matplotlib, numpy, and pillow. "
            "Install them with: pip install 'mane[viz]'"
        ) from exc
    return plt, Image


def _draw_race_frame(
    ax: Any,
    race: SodaraceRaceResult,
    step_idx: int,
    *,
    view_width: float = 11.0,
    title: str | None = None,
) -> None:
    ax.clear()
    ax.set_facecolor("#090e19")

    # Determine leader x at this frame for smooth camera tracking
    com_xs = []
    com_ys = []
    for e in race.entries:
        cxy = np.asarray(e.trajectory.com_xy, dtype=np.float32)
        idx = min(step_idx, cxy.shape[0] - 1)
        com_xs.append(float(cxy[idx, 0]))
        com_ys.append(float(cxy[idx, 1]))
    lead_x = max(com_xs) if com_xs else 0.0
    cam_x = max(0.5, lead_x - view_width * 0.22)
    x_lo = cam_x - view_width * 0.45
    x_hi = cam_x + view_width * 0.55

    # Draw terrain profile (breaking lines across bottomless pits!)
    heights = np.asarray(race.terrain.heights, dtype=np.float32)
    pits = np.asarray(race.terrain.pit_mask, dtype=np.float32)
    xs_t = race.terrain.x_start + np.arange(heights.shape[0], dtype=np.float32) * race.terrain.dx
    mask = (xs_t >= x_lo - 1.0) & (xs_t <= x_hi + 1.0)
    if np.any(mask):
        tx = xs_t[mask]
        ty = heights[mask]
        tp = pits[mask]
    else:
        tx, ty, tp = xs_t, heights, pits

    y_min = float(np.min(ty)) - 0.8
    y_max = max(float(np.max(ty)) + 3.0, max(com_ys, default=1.0) + 1.8)
    solid_y = np.where(tp > 0.5, np.nan, ty)
    ax.fill_between(tx, y_min - 1.5, solid_y, color="#152540", alpha=0.88, zorder=1)
    ax.plot(tx, solid_y, color="#38bdf8", lw=2.0, zorder=2)
    if np.any(tp > 0.5):
        ax.fill_between(tx, y_min - 1.5, np.where(tp > 0.5, 0.0, np.nan), color="#3b0a18", alpha=0.38, zorder=0)
    if bool(race.terrain.use_ceiling):
        cy = float(race.terrain.ceiling_y)
        ax.axhline(cy, color="#f87171", lw=2.0, ls="--", alpha=0.75, zorder=2)
        ax.fill_between(tx, cy, max(y_max, cy + 0.5), color="#2a121b", alpha=0.45, zorder=1)

    # Start & Finish flags
    for fx, lbl, col in ((0.0, "START", "#34d399"), (float(race.terrain.finish_x), "FINISH", "#fbbf24")):
        if x_lo - 0.5 <= fx <= x_hi + 0.5:
            ax.axvline(fx, color=col, ls="--", lw=1.2, alpha=0.7, zorder=2)
            ax.text(fx + 0.1, y_max - 0.35, lbl, color=col, fontsize=8, fontweight="bold", zorder=6)

    # Draw each racer (back-to-front so leader renders crisply on top)
    n_entries = len(race.entries)
    for r_i in range(n_entries - 1, -1, -1):
        entry = race.entries[r_i]
        col = _PALETTE[r_i % len(_PALETTE)]
        mxy = np.asarray(entry.trajectory.mass_xy, dtype=np.float32)
        cxy = np.asarray(entry.trajectory.com_xy, dtype=np.float32)
        contacts = np.asarray(entry.trajectory.contacts, dtype=np.float32)
        thetas = np.asarray(entry.trajectory.wave_theta, dtype=np.float32)
        idx = min(step_idx, mxy.shape[0] - 1)
        pts = mxy[idx]
        theta = float(thetas[idx])

        # CoM trail
        t0 = max(0, idx - 80)
        ax.plot(cxy[t0 : idx + 1, 0], cxy[t0 : idx + 1, 1], color=col, lw=1.3, alpha=0.35, zorder=3)

        # Springs and pulsing muscles
        for sp in entry.creature.springs:
            x1, y1 = pts[sp.a, 0], pts[sp.a, 1]
            x2, y2 = pts[sp.b, 0], pts[sp.b, 1]
            if sp.is_muscle:
                act = math.sin(theta + sp.phase) * sp.amplitude
                mcol = "#38bdf8" if act >= 0 else "#f472b6"
                lw = 1.6 + min(2.2, abs(act) * 6.0)
                ax.plot([x1, x2], [y1, y2], color=mcol, lw=lw, alpha=0.88 if r_i == 0 else 0.55, zorder=4)
            else:
                ax.plot([x1, x2], [y1, y2], color=col, lw=1.4, alpha=0.75 if r_i == 0 else 0.42, zorder=4)

        # Masses (glow yellow when in ground contact)
        in_c = contacts[idx] > 0.5
        if np.any(~in_c):
            ax.scatter(pts[~in_c, 0], pts[~in_c, 1], s=26 if r_i == 0 else 18, color=col, edgecolors="#06101f", lw=0.7, zorder=5)
        if np.any(in_c):
            ax.scatter(pts[in_c, 0], pts[in_c, 1], s=32 if r_i == 0 else 22, color="#fbbf24", edgecolors="#06101f", lw=0.7, zorder=5)

        dist_now = float(cxy[idx, 0] - entry.trajectory.start_com_x)
        ax.text(
            float(cxy[idx, 0]),
            float(np.max(pts[:, 1])) + 0.18,
            f"{entry.name} ({dist_now:.1f}m)",
            color=col,
            fontsize=7.5,
            fontweight="bold" if r_i == 0 else "normal",
            ha="center",
            zorder=6,
        )

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#1f2e4a", alpha=0.4, lw=0.6)
    ax.tick_params(colors="#8ea2c8", labelsize=8)
    for sp_name in ("top", "right"):
        ax.spines[sp_name].set_visible(False)
    for sp_name in ("left", "bottom"):
        ax.spines[sp_name].set_color("#263552")

    t_sec = step_idx * float(race.config.dt)
    hdr = title or f"Sodarace — Track: {race.track_name}"
    ax.set_title(f"{hdr}   |   t = {t_sec:.2f}s", color="#e6eefc", fontsize=10.5, fontweight="bold", pad=6)


def _save_gif(frames: list[Any], out_path: Path, fps: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def animate_sodarace_race(
    race: SodaraceRaceResult,
    out_path: str | Path,
    *,
    num_frames: int = 72,
    fps: int = 18,
    dpi: int = 100,
    title: str | None = None,
) -> Path:
    """Render a head-to-head Sodarace race animation GIF."""
    plt, Image = _require_viz()
    total_steps = int(race.entries[0].trajectory.mass_xy.shape[0])
    idxs = np.linspace(0, total_steps - 1, max(2, int(num_frames)), dtype=int)

    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=dpi)
    fig.patch.set_facecolor("#0b101b")
    frames = []

    for s_idx in idxs:
        _draw_race_frame(ax, race, int(s_idx), title=title)
        fig.tight_layout(pad=0.8)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[:, :, :3].copy()))

    plt.close(fig)
    return _save_gif(frames, Path(out_path), fps=fps)


def animate_sodarace_showcase(
    race: SodaraceRaceResult,
    evo_curves: Mapping[str, Sequence[float]],
    qd_fitness_grid: np.ndarray,
    qd_bounds: tuple[tuple[float, float], tuple[float, float]],
    out_path: str | Path,
    *,
    num_frames: int = 72,
    fps: int = 18,
    dpi: int = 100,
    throughput_label: str = "",
) -> Path:
    """Render a 3-panel MANE Sodarace showcase GIF (Live Race + Evolution Curves + MAP-Elites QD)."""
    plt, Image = _require_viz()
    total_steps = int(race.entries[0].trajectory.mass_xy.shape[0])
    idxs = np.linspace(0, total_steps - 1, max(2, int(num_frames)), dtype=int)

    fig = plt.figure(figsize=(11.2, 6.6), dpi=dpi)
    fig.patch.set_facecolor("#0b101b")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.24)
    ax_race = fig.add_subplot(gs[0, :])
    ax_evo = fig.add_subplot(gs[1, 0])
    ax_qd = fig.add_subplot(gs[1, 1])

    # Static bottom-left: Evolution curves
    ax_evo.set_facecolor("#090e19")
    for idx_c, (label, vals) in enumerate(evo_curves.items()):
        col = _PALETTE[idx_c % len(_PALETTE)]
        xs = np.arange(len(vals))
        ax_evo.plot(xs, vals, color=col, lw=2.0, label=f"{label} ({vals[-1]:.1f}m)")
    ax_evo.set_title("Metal GPU Neuroevolution Progress", color="#e6eefc", fontsize=10, fontweight="bold")
    ax_evo.set_xlabel("Generation", color="#8ea2c8", fontsize=8.5)
    ax_evo.set_ylabel("Best Distance (m)", color="#8ea2c8", fontsize=8.5)
    ax_evo.grid(True, color="#1f2e4a", alpha=0.45, lw=0.6)
    ax_evo.tick_params(colors="#8ea2c8", labelsize=8)
    for sp in ("top", "right"):
        ax_evo.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_evo.spines[sp].set_color("#263552")
    ax_evo.legend(loc="lower right", frameon=True, facecolor="#121a2b", edgecolor="#263552", labelcolor="#e6eefc", fontsize=8)

    # Static bottom-right: MAP-Elites Gait Illumination Heatmap
    ax_qd.set_facecolor("#090e19")
    grid = np.asarray(qd_fitness_grid, dtype=np.float32)
    masked = np.ma.masked_where(~np.isfinite(grid) | (grid <= -1e8), grid)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#0d1424")
    (b0_lo, b0_hi), (b1_lo, b1_hi) = qd_bounds
    im = ax_qd.imshow(
        masked.T,
        origin="lower",
        aspect="auto",
        extent=[b0_lo, b0_hi, b1_lo, b1_hi],
        cmap=cmap,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax_qd, fraction=0.046, pad=0.03)
    cbar.set_label("Distance (m)", color="#8ea2c8", fontsize=8)
    cbar.ax.tick_params(colors="#8ea2c8", labelsize=7.5)
    cov_pct = 100.0 * float(np.sum(np.isfinite(grid) & (grid > -1e8))) / max(1, grid.size)
    ax_qd.set_title(f"MAP-Elites Gait Illumination ({cov_pct:.0f}% niches)", color="#e6eefc", fontsize=10, fontweight="bold")
    ax_qd.set_xlabel("Mean CoM Height (m)", color="#8ea2c8", fontsize=8.5)
    ax_qd.set_ylabel("Vertical Bounce Std (m)", color="#8ea2c8", fontsize=8.5)
    ax_qd.tick_params(colors="#8ea2c8", labelsize=8)
    for sp in ("top", "right"):
        ax_qd.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_qd.spines[sp].set_color("#263552")

    title_hdr = f"MANE Sodarace ({race.track_name})"
    if throughput_label:
        title_hdr += f" — {throughput_label}"

    frames = []
    for s_idx in idxs:
        _draw_race_frame(ax_race, race, int(s_idx), view_width=13.5, title=title_hdr)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[:, :, :3].copy()))

    plt.close(fig)
    return _save_gif(frames, Path(out_path), fps=fps)


def animate_inventions_gallery(
    panels: list[tuple[str, InventionPatent, SodaraceRaceResult]],
    out_path: str | Path,
    *,
    num_frames: int = 72,
    fps: int = 18,
    dpi: int = 100,
    suptitle: str = "MANE De Novo AI Hardware Inventions (Zero Human Templates)",
) -> Path:
    """Render a 2x2 animated GIF comparing 4 tabula-rasa AI-invented technologies across challenges."""
    plt, Image = _require_viz()
    n = len(panels)
    rows = 2 if n > 2 else 1
    cols = 2 if n > 1 else 1
    max_t = min(int(r.entries[0].trajectory.mass_xy.shape[0]) for _, _, r in panels)
    idxs = np.linspace(0, max_t - 1, max(2, int(num_frames)), dtype=int)

    fig, axes = plt.subplots(rows, cols, figsize=(12.2, 3.9 * rows + 0.7), dpi=dpi)
    fig.patch.set_facecolor("#0b101b")
    axes_flat = np.atleast_1d(axes).ravel()

    frames = []
    for s_idx in idxs:
        for i, (label, patent, race) in enumerate(panels):
            ax = axes_flat[i]
            hdr = f"{label}: {patent.archetype} ({patent.fitness:.1f}m)"
            _draw_race_frame(ax, race, int(s_idx), view_width=10.5, title=hdr)
            ax.title.set_fontsize(9.2)
            principle_short = patent.principles[0] if patent.principles else ""
            ax.text(
                0.02, 0.05, principle_short,
                transform=ax.transAxes, color="#fbbf24", fontsize=7.5,
                bbox={"facecolor": "#0b101b", "edgecolor": "#263552", "alpha": 0.85, "pad": 2.5},
                zorder=8,
            )
        fig.suptitle(suptitle, color="#e6eefc", fontsize=12, fontweight="bold", y=0.985)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.06, hspace=0.36, wspace=0.14)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[:, :, :3].copy()))

    plt.close(fig)
    return _save_gif(frames, Path(out_path), fps=fps)


__all__ = ["animate_inventions_gallery", "animate_sodarace_race", "animate_sodarace_showcase"]
