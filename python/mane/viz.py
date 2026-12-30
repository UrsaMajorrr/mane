"""Visualization and animation utilities for MANE optimizations.

Requires optional visualization dependencies: ``pip install mane[viz]``
(``matplotlib``, ``numpy``, ``pillow``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from mane import _core
from mane.strategies import CMAES, OpenAIES, SimpleGA, SNES, Strategy


def _require_viz_deps():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.animation as animation
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "mane.viz requires matplotlib, numpy, and pillow. "
            "Install them with: pip install 'mane[viz]'"
        ) from exc
    return plt, animation, patches, np


@dataclass
class OptimizationHistory2D:
    """Recorded per-generation snapshots of a 2D evolutionary optimization."""

    name: str
    populations: Any  # (G, popsize, 2) float32 ndarray
    fitnesses: Any  # (G, popsize) float32 ndarray
    means: Any  # (G, 2) float32 ndarray
    best_params: Any  # (G, 2) float32 ndarray
    best_fitness: Any  # (G,) float32 ndarray
    mean_fitness: Any  # (G,) float32 ndarray
    covariances: Any  # (G, 2, 2) float32 ndarray (effective sampling covariance sigma^2 * C)


def _extract_mean_and_cov_2d(strategy: Strategy, pop_np: Any, np: Any) -> tuple[Any, Any]:
    """Extract current 2D distribution mean and effective sampling covariance (2, 2)."""
    if isinstance(strategy, CMAES):
        mean = np.asarray(strategy.mean, dtype=np.float32)
        sigma = float(strategy.sigma.item())
        cov = (sigma * sigma) * np.asarray(strategy.covariance, dtype=np.float32)
        return mean, cov
    if isinstance(strategy, SNES):
        mean = np.asarray(strategy.mean, dtype=np.float32)
        sig = np.asarray(strategy.sigma, dtype=np.float32)
        cov = np.diag(sig * sig)
        return mean, cov
    if isinstance(strategy, OpenAIES):
        mean = np.asarray(strategy.mean, dtype=np.float32)
        sigma = float(strategy.sigma.item())
        cov = (sigma * sigma) * np.eye(2, dtype=np.float32)
        return mean, cov
    if isinstance(strategy, SimpleGA):
        mean = pop_np.mean(axis=0)
        cov = np.cov(pop_np.T) if pop_np.shape[0] > 1 else np.eye(2, dtype=np.float32) * 0.01
        return mean.astype(np.float32), np.asarray(cov, dtype=np.float32)
    mean = pop_np.mean(axis=0)
    cov = np.cov(pop_np.T) if pop_np.shape[0] > 1 else np.eye(2, dtype=np.float32) * 0.01
    return mean.astype(np.float32), np.asarray(cov, dtype=np.float32)


def record_2d_optimization(
    strategy: Strategy,
    fitness_fn: Callable[[mx.array], mx.array],
    generations: int,
    *,
    name: str | None = None,
) -> OptimizationHistory2D:
    """Run ``strategy`` on a 2D ``fitness_fn`` and record full per-generation trajectories."""
    if generations <= 0:
        raise ValueError("generations must be > 0")
    _, _, _, np = _require_viz_deps()

    pops, fits, means, best_ps, best_fs, mean_fs, covs = [], [], [], [], [], [], []
    for _ in range(generations):
        pop = strategy.ask()
        fit = fitness_fn(pop)
        mx.eval(pop, fit)
        pop_np = np.asarray(pop, dtype=np.float32)
        fit_np = np.asarray(fit, dtype=np.float32)

        # Capture pre-update distribution matching the sampled population
        mean_np, cov_np = _extract_mean_and_cov_2d(strategy, pop_np, np)

        strategy.tell(pop, fit)
        mx.eval(strategy.state)

        pops.append(pop_np)
        fits.append(fit_np)
        means.append(mean_np)
        covs.append(cov_np)
        best_ps.append(np.asarray(strategy.best_params, dtype=np.float32))
        best_fs.append(float(strategy.best_fitness.item()))
        mean_fs.append(float(fit_np.mean()))

    return OptimizationHistory2D(
        name=name or strategy.__class__.__name__,
        populations=np.stack(pops, axis=0),
        fitnesses=np.stack(fits, axis=0),
        means=np.stack(means, axis=0),
        best_params=np.stack(best_ps, axis=0),
        best_fitness=np.asarray(best_fs, dtype=np.float32),
        mean_fitness=np.asarray(mean_fs, dtype=np.float32),
        covariances=np.stack(covs, axis=0),
    )


def _eval_landscape_grid(
    fitness_fn: Callable[[mx.array], mx.array],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    resolution: int,
    np: Any,
) -> tuple[Any, Any, Any]:
    xs = np.linspace(xlim[0], xlim[1], resolution, dtype=np.float32)
    ys = np.linspace(ylim[0], ylim[1], resolution, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    grid = mx.array(np.stack([xx.ravel(), yy.ravel()], axis=-1))
    vals = fitness_fn(grid)
    mx.eval(vals)
    zz = np.asarray(vals, dtype=np.float32).reshape(resolution, resolution)
    # Convert fitness (<= 0) to log1p(loss) for crisp contour visibility across scales
    loss = np.maximum(0.0, np.max(zz) - zz)
    zz_vis = np.log1p(loss)
    return xx, yy, zz_vis


def _ellipse_params(cov: Any, n_std: float, np: Any) -> tuple[float, float, float]:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-10)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    width = 2.0 * n_std * float(np.sqrt(eigvals[0]))
    height = 2.0 * n_std * float(np.sqrt(eigvals[1]))
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    return width, height, angle


def _save_animation(anim: Any, output_path: str | Path, fps: int, dpi: int) -> Path:
    _, animation, _, _ = _require_viz_deps()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".mp4":
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    else:
        writer = animation.PillowWriter(fps=fps)
    anim.save(str(out), writer=writer, dpi=dpi)
    return out


def animate_2d_landscape(
    history: OptimizationHistory2D,
    fitness_fn: Callable[[mx.array], mx.array],
    output_path: str | Path,
    *,
    xlim: tuple[float, float] = (-3.0, 3.0),
    ylim: tuple[float, float] = (-3.0, 3.0),
    optimum: tuple[float, float] | None = None,
    title: str | None = None,
    fps: int = 18,
    dpi: int = 120,
    stride: int = 1,
    grid_resolution: int = 160,
) -> Path:
    """Render a 2-panel dark-theme animation: 2D landscape + covariance ellipse & fitness curve."""
    plt, animation, patches, np = _require_viz_deps()
    if history.populations.shape[0] == 0:
        raise ValueError("history must contain at least one generation")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    accent = "#38bdf8"
    gold = "#facc15"
    coral = "#fb7185"

    xx, yy, zz_vis = _eval_landscape_grid(fitness_fn, xlim, ylim, grid_resolution, np)
    frames = list(range(0, history.populations.shape[0], max(1, stride)))
    if frames[-1] != history.populations.shape[0] - 1:
        frames.append(history.populations.shape[0] - 1)

    fig, (ax_map, ax_fit) = plt.subplots(
        1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.11, wspace=0.22)

    # --- Left panel: 2D landscape ---
    ax_map.set_facecolor(panel_bg)
    ax_map.contourf(xx, yy, zz_vis, levels=36, cmap="magma_r", alpha=0.88)
    ax_map.contour(xx, yy, zz_vis, levels=16, colors="#ffffff", linewidths=0.35, alpha=0.18)
    ax_map.set_xlim(*xlim)
    ax_map.set_ylim(*ylim)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("$x_1$", color=muted)
    ax_map.set_ylabel("$x_2$", color=muted)
    ax_map.tick_params(colors=muted, labelsize=9)
    for spine in ax_map.spines.values():
        spine.set_color("#334155")

    if optimum is not None:
        ax_map.scatter(
            [optimum[0]],
            [optimum[1]],
            marker="*",
            s=220,
            color=gold,
            edgecolors="#0b1120",
            linewidths=0.9,
            zorder=8,
            label="Optimum",
        )

    trail_line, = ax_map.plot([], [], color=accent, lw=2.0, alpha=0.85, zorder=5, label="Mean path")
    pop_scatter = ax_map.scatter(
        [], [], s=24, c=coral, edgecolors="#0b1120", linewidths=0.4, alpha=0.82, zorder=6, label="Population"
    )
    mean_dot, = ax_map.plot([], [], "o", color="#ffffff", markersize=6.5, markeredgecolor=accent, mew=1.6, zorder=7)
    best_dot, = ax_map.plot([], [], "D", color=gold, markersize=6.0, markeredgecolor="#0b1120", mew=0.8, zorder=7, label="Best")

    ell_1 = patches.Ellipse((0, 0), 0, 0, angle=0, fill=False, edgecolor=accent, lw=1.8, alpha=0.9, zorder=6)
    ell_2 = patches.Ellipse((0, 0), 0, 0, angle=0, fill=False, edgecolor=accent, lw=1.0, ls="--", alpha=0.55, zorder=6)
    ax_map.add_patch(ell_1)
    ax_map.add_patch(ell_2)
    ax_map.legend(loc="upper right", facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=8.5, framealpha=0.85)

    hud = ax_map.text(
        0.025,
        0.96,
        "",
        transform=ax_map.transAxes,
        va="top",
        ha="left",
        color=fg,
        fontsize=9.5,
        family="monospace",
        bbox={"facecolor": bg, "edgecolor": "#334155", "alpha": 0.85, "pad": 4},
        zorder=10,
    )

    # --- Right panel: fitness convergence ---
    ax_fit.set_facecolor(panel_bg)
    ax_fit.set_title("Fitness Convergence", color=fg, fontsize=11, pad=8)
    ax_fit.set_xlabel("Generation", color=muted)
    ax_fit.set_ylabel("Fitness (higher is better)", color=muted)
    ax_fit.tick_params(colors=muted, labelsize=9)
    ax_fit.grid(True, color="#1e293b", lw=0.8)
    for spine in ax_fit.spines.values():
        spine.set_color("#334155")

    total_gens = history.populations.shape[0]
    ax_fit.set_xlim(0, max(1, total_gens - 1))
    f_min = float(np.percentile(history.mean_fitness, 2))
    f_max = float(np.max(history.best_fitness))
    pad = max(0.5, 0.08 * (f_max - f_min))
    ax_fit.set_ylim(f_min - pad, f_max + pad)

    best_curve, = ax_fit.plot([], [], color=gold, lw=2.2, label="Best fitness")
    mean_curve, = ax_fit.plot([], [], color=accent, lw=1.5, alpha=0.85, label="Mean fitness")
    ax_fit.legend(loc="lower right", facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=9)

    suptitle = title or f"MANE — {history.name} Optimization"
    fig.suptitle(suptitle, color=fg, fontsize=13.5, fontweight="bold", y=0.96)

    def _update(frame_idx: int):
        pop = history.populations[frame_idx]
        mean = history.means[frame_idx]
        cov = history.covariances[frame_idx]
        best_p = history.best_params[frame_idx]

        pop_scatter.set_offsets(pop)
        trail_line.set_data(history.means[: frame_idx + 1, 0], history.means[: frame_idx + 1, 1])
        mean_dot.set_data([mean[0]], [mean[1]])
        best_dot.set_data([best_p[0]], [best_p[1]])

        w1, h1, ang = _ellipse_params(cov, 1.0, np)
        w2, h2, _ = _ellipse_params(cov, 2.0, np)
        ell_1.set_center((float(mean[0]), float(mean[1])))
        ell_1.width, ell_1.height, ell_1.angle = w1, h1, ang
        ell_2.set_center((float(mean[0]), float(mean[1])))
        ell_2.width, ell_2.height, ell_2.angle = w2, h2, ang

        gens = np.arange(frame_idx + 1)
        best_curve.set_data(gens, history.best_fitness[: frame_idx + 1])
        mean_curve.set_data(gens, history.mean_fitness[: frame_idx + 1])

        hud.set_text(
            f"gen {frame_idx + 1:3d}/{total_gens}\n"
            f"best {history.best_fitness[frame_idx]:8.4f}\n"
            f"mean {history.mean_fitness[frame_idx]:8.4f}"
        )
        return pop_scatter, trail_line, mean_dot, best_dot, ell_1, ell_2, best_curve, mean_curve, hud

    anim = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_2d_comparison(
    histories: Sequence[OptimizationHistory2D] | Mapping[str, OptimizationHistory2D],
    fitness_fn: Callable[[mx.array], mx.array],
    output_path: str | Path,
    *,
    xlim: tuple[float, float] = (-3.0, 3.0),
    ylim: tuple[float, float] = (-3.0, 3.0),
    optimum: tuple[float, float] | None = None,
    title: str = "MANE — Strategy Comparison",
    fps: int = 18,
    dpi: int = 115,
    stride: int = 1,
    grid_resolution: int = 140,
) -> Path:
    """Render a multi-panel side-by-side race comparing several strategies on the same 2D surface."""
    plt, animation, patches, np = _require_viz_deps()

    hist_list = list(histories.values()) if isinstance(histories, Mapping) else list(histories)
    if not hist_list:
        raise ValueError("histories must not be empty")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    gold = "#facc15"
    palette = ["#38bdf8", "#fb7185", "#34d399", "#a78bfa", "#fbbf24", "#f472b6"]

    n_panels = len(hist_list)
    ncols = 2 if n_panels > 1 else 1
    nrows = (n_panels + ncols - 1) // ncols

    xx, yy, zz_vis = _eval_landscape_grid(fitness_fn, xlim, ylim, grid_resolution, np)
    total_gens = min(h.populations.shape[0] for h in hist_list)
    frames = list(range(0, total_gens, max(1, stride)))
    if frames[-1] != total_gens - 1:
        frames.append(total_gens - 1)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.7 * nrows), facecolor=bg)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.07, wspace=0.18, hspace=0.24)
    fig.suptitle(title, color=fg, fontsize=14, fontweight="bold", y=0.965)

    artists = []
    for idx, (ax, hist) in enumerate(zip(axes_flat, hist_list)):
        color = palette[idx % len(palette)]
        ax.set_facecolor(panel_bg)
        ax.contourf(xx, yy, zz_vis, levels=32, cmap="magma_r", alpha=0.88)
        ax.contour(xx, yy, zz_vis, levels=14, colors="#ffffff", linewidths=0.35, alpha=0.18)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(hist.name, color=color, fontsize=11.5, fontweight="bold", pad=6)
        ax.tick_params(colors=muted, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        if optimum is not None:
            ax.scatter([optimum[0]], [optimum[1]], marker="*", s=190, color=gold, edgecolors="#0b1120", lw=0.8, zorder=8)

        trail, = ax.plot([], [], color=color, lw=1.9, alpha=0.85, zorder=5)
        scat = ax.scatter([], [], s=20, c=color, edgecolors="#0b1120", lw=0.35, alpha=0.78, zorder=6)
        mean_pt, = ax.plot([], [], "o", color="#ffffff", ms=5.5, mec=color, mew=1.4, zorder=7)
        ell = patches.Ellipse((0, 0), 0, 0, angle=0, fill=False, edgecolor="#ffffff", lw=1.3, alpha=0.75, zorder=6)
        ax.add_patch(ell)
        hud = ax.text(
            0.03,
            0.96,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            color=fg,
            fontsize=8.5,
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": "#334155", "alpha": 0.85, "pad": 3},
            zorder=10,
        )
        artists.append((hist, trail, scat, mean_pt, ell, hud))

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    def _update(frame_idx: int):
        changed = []
        for hist, trail, scat, mean_pt, ell, hud in artists:
            pop = hist.populations[frame_idx]
            mean = hist.means[frame_idx]
            cov = hist.covariances[frame_idx]

            scat.set_offsets(pop)
            trail.set_data(hist.means[: frame_idx + 1, 0], hist.means[: frame_idx + 1, 1])
            mean_pt.set_data([mean[0]], [mean[1]])

            w, h, ang = _ellipse_params(cov, 1.5, np)
            ell.set_center((float(mean[0]), float(mean[1])))
            ell.width, ell.height, ell.angle = w, h, ang

            hud.set_text(f"gen {frame_idx + 1:3d} | best {hist.best_fitness[frame_idx]:7.3f}")
            changed.extend([trail, scat, mean_pt, ell, hud])
        return changed

    anim = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


@dataclass
class CartPoleTrajectory:
    """Recorded single-episode CartPole rollout for animation."""

    label: str
    obs: Any  # (T, 4) float32 ndarray: [x, x_dot, theta, theta_dot]
    actions: Any  # (T,) int32 ndarray
    total_reward: float


def record_cartpole_episode(
    params: mx.array,
    layer_sizes: Sequence[int],
    rng_key: mx.array,
    *,
    max_steps: int = 500,
    label: str = "Policy",
) -> CartPoleTrajectory:
    """Roll out a single flat MLP genome in C++ CartPole and record every state frame."""
    _, _, _, np = _require_viz_deps()

    p_batch = mx.reshape(params.astype(mx.float32), (1, -1))
    env = _core.cartpole_reset(1, rng_key)
    mx.eval(env.obs, env.done, env.total_reward)

    obs_frames = [np.asarray(env.obs[0], dtype=np.float32)]
    act_frames: list[int] = []
    ls = list(layer_sizes)

    for _ in range(max_steps):
        logits = _core.batched_mlp_forward(p_batch, env.obs, ls)
        action = mx.argmax(logits, axis=-1)
        env = _core.cartpole_step(env, action)
        mx.eval(env.obs, env.done, env.total_reward, action)

        act_frames.append(int(action[0].item()))
        obs_frames.append(np.asarray(env.obs[0], dtype=np.float32))
        if bool(env.done[0].item()):
            break

    return CartPoleTrajectory(
        label=label,
        obs=np.stack(obs_frames, axis=0),
        actions=np.asarray(act_frames, dtype=np.int32),
        total_reward=float(env.total_reward[0].item()),
    )


def animate_cartpole_evolution(
    trajectories: Sequence[CartPoleTrajectory],
    output_path: str | Path,
    *,
    title: str = "MANE — CartPole-v1 Neuroevolution Progress",
    fps: int = 30,
    dpi: int = 110,
    step_stride: int = 2,
) -> Path:
    """Render side-by-side animated CartPole physics rollouts across milestone generations."""
    plt, animation, patches, np = _require_viz_deps()

    if not trajectories:
        raise ValueError("trajectories must not be empty")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"

    n = len(trajectories)
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    max_len = max(len(t.obs) for t in trajectories)
    frames = list(range(0, max_len, max(1, step_stride)))
    if frames[-1] != max_len - 1:
        frames.append(max_len - 1)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 3.6 * nrows), facecolor=bg)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(left=0.05, right=0.97, top=0.87, bottom=0.08, wspace=0.14, hspace=0.28)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.96)

    pole_len = 1.05
    cart_w = 0.52
    cart_h = 0.28

    panel_artists = []
    for ax, traj in zip(axes_flat, trajectories):
        ax.set_facecolor(panel_bg)
        ax.set_xlim(-2.75, 2.75)
        ax.set_ylim(-0.45, 1.85)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-2.4, -1.2, 0.0, 1.2, 2.4])
        ax.set_yticks([])
        ax.tick_params(colors=muted, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        # Track and failure boundaries
        ax.axhline(0.0, color="#475569", lw=2.2, zorder=1)
        ax.axvline(-2.4, color=coral, lw=1.0, ls="--", alpha=0.45, zorder=1)
        ax.axvline(2.4, color=coral, lw=1.0, ls="--", alpha=0.45, zorder=1)

        title_color = emerald if traj.total_reward >= 490.0 else fg
        ax.set_title(f"{traj.label}  (return: {traj.total_reward:.0f})", color=title_color, fontsize=10.5, fontweight="bold")

        cart_rect = patches.FancyBboxPatch(
            (-cart_w / 2, 0.0),
            cart_w,
            cart_h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=cyan,
            edgecolor="#e0f2fe",
            lw=1.1,
            zorder=4,
        )
        ax.add_patch(cart_rect)
        pole_line, = ax.plot([], [], color=gold, lw=4.5, solid_capstyle="round", zorder=5)
        pivot_dot, = ax.plot([], [], "o", color="#ffffff", ms=5.5, mec="#0b1120", mew=1.0, zorder=6)
        tip_dot, = ax.plot([], [], "o", color=coral, ms=7.0, mec="#0b1120", mew=0.8, zorder=6)
        force_line, = ax.plot([], [], color=emerald, lw=2.4, zorder=6)
        hud = ax.text(
            0.03,
            0.93,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            color=fg,
            fontsize=8.5,
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": "#334155", "alpha": 0.85, "pad": 3},
            zorder=10,
        )
        panel_artists.append((traj, cart_rect, pole_line, pivot_dot, tip_dot, force_line, hud))

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    def _update(frame_idx: int):
        changed = []
        for traj, cart_rect, pole_line, pivot_dot, tip_dot, force_line, hud in panel_artists:
            last_idx = len(traj.obs) - 1
            i = min(frame_idx, last_idx)
            ended = frame_idx >= last_idx and traj.total_reward < 500.0
            x, _, theta, _ = traj.obs[i]

            cart_rect.set_x(float(x) - cart_w / 2.0)
            cart_rect.set_facecolor(coral if ended else cyan)

            px0, py0 = float(x), cart_h
            px1 = px0 + pole_len * float(np.sin(theta))
            py1 = py0 + pole_len * float(np.cos(theta))
            pole_line.set_data([px0, px1], [py0, py1])
            pole_line.set_color(coral if ended else gold)
            pivot_dot.set_data([px0], [py0])
            tip_dot.set_data([px1], [py1])

            if i < len(traj.actions) and not ended:
                direction = 1.0 if int(traj.actions[i]) > 0 else -1.0
                fx0 = px0 + direction * (cart_w / 2.0 + 0.04)
                fx1 = fx0 + direction * 0.28
                force_line.set_data([fx0, fx1], [cart_h / 2.0, cart_h / 2.0])
            else:
                force_line.set_data([], [])

            status = "FELL" if ended else ("BALANCED" if i >= 499 else "ALIVE")
            deg = float(np.degrees(theta))
            hud.set_text(f"step {min(i, int(traj.total_reward)):3d} | θ={deg:+5.1f}° | {status}")
            changed.extend([cart_rect, pole_line, pivot_dot, tip_dot, force_line, hud])
        return changed

    anim = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def _neat_node_positions(genome: _core.NeatGenome) -> dict[int, tuple[float, float]]:
    """Compute layered DAG (x, y) coordinates for a NEAT genome."""
    inputs = sorted([n.id for n in genome.nodes if n.type == _core.NeatNodeType.Input])
    outputs = sorted([n.id for n in genome.nodes if n.type == _core.NeatNodeType.Output])
    hiddens = sorted([n.id for n in genome.nodes if n.type == _core.NeatNodeType.Hidden])
    hidden_set = set(hiddens)

    # Longest-path depth from inputs for hidden nodes
    depth: dict[int, int] = {nid: 0 for nid in inputs}
    for hid in hiddens:
        depth[hid] = 1

    enabled = [c for c in genome.connections if c.enabled]
    for _ in range(len(hiddens) + 2):
        changed = False
        for c in enabled:
            if c.in_node in depth and c.out_node in hidden_set:
                if depth[c.in_node] + 1 > depth[c.out_node]:
                    depth[c.out_node] = depth[c.in_node] + 1
                    changed = True
        if not changed:
            break

    max_hid_depth = max((depth[h] for h in hiddens), default=0)
    out_layer = max_hid_depth + 1
    for oid in outputs:
        depth[oid] = out_layer

    layers: dict[int, list[int]] = {}
    for nid, d in depth.items():
        layers.setdefault(d, []).append(nid)

    pos: dict[int, tuple[float, float]] = {}
    denom = float(max(1, out_layer))
    stagger = out_layer > 6
    for d, nids in layers.items():
        nids.sort()
        x = d / denom
        k = len(nids)
        is_hidden_col = 0 < d < out_layer
        for idx, nid in enumerate(nids):
            if k == 1:
                y = 0.5 + ((0.09 if (d % 2 == 1) else -0.09) if (stagger and is_hidden_col) else 0.0)
            else:
                lo, hi = (0.20, 0.80) if (stagger and is_hidden_col and d % 2 == 1) else (0.10, 0.90)
                y = lo + (hi - lo) * (1.0 - idx / float(k - 1))
            pos[nid] = (x, y)
    return pos


def animate_neat_evolution(
    genomes: Sequence[_core.NeatGenome],
    fitnesses: Sequence[float],
    output_path: str | Path,
    *,
    input_labels: Sequence[str] | None = None,
    output_labels: Sequence[str] | None = None,
    title: str = "MANE — NEAT Topology Evolution",
    fps: int = 8,
    dpi: int = 120,
) -> Path:
    """Animate structural complexification (nodes + weighted connections) alongside fitness."""
    plt, animation, _, np = _require_viz_deps()

    if not genomes:
        raise ValueError("genomes must not be empty")
    if len(fitnesses) != len(genomes):
        raise ValueError(f"fitnesses length ({len(fitnesses)}) must match genomes length ({len(genomes)})")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    violet = "#a78bfa"

    fig, (ax_net, ax_fit) = plt.subplots(
        1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.05, right=0.97, top=0.86, bottom=0.11, wspace=0.22)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.96)

    fit_arr = np.asarray(fitnesses, dtype=np.float32)
    total = len(genomes)

    def _draw_frame(idx: int):
        g = genomes[idx]
        ax_net.clear()
        ax_net.set_facecolor(panel_bg)
        ax_net.set_xlim(-0.14, 1.14)
        ax_net.set_ylim(-0.04, 1.04)
        ax_net.axis("off")
        ax_net.set_title(
            f"Gen {idx + 1}/{total}  |  hidden={g.num_hidden}  conns={g.num_enabled_connections}",
            color=fg,
            fontsize=11,
            pad=8,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_net.plot([x0, x1], [y0, y1], color="#475569", lw=0.7, ls=":", alpha=0.35, zorder=1)
                continue
            color = emerald if c.weight >= 0.0 else coral
            lw = 0.8 + min(3.2, abs(c.weight) * 0.65)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.2)
            ax_net.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=2)

        in_idx = 0
        out_idx = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            if n.type == _core.NeatNodeType.Input:
                color = cyan
                lbl = input_labels[in_idx] if input_labels and in_idx < len(input_labels) else f"I{in_idx}"
                in_idx += 1
            elif n.type == _core.NeatNodeType.Output:
                color = gold
                lbl = output_labels[out_idx] if output_labels and out_idx < len(output_labels) else f"O{out_idx}"
                out_idx += 1
            else:
                color = violet
                lbl = f"H{n.id}"
            ax_net.scatter([x], [y], s=320, color=color, edgecolors="#0b1120", linewidths=1.4, zorder=4)
            ax_net.text(x, y, lbl, color="#0b1120", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=5)

        ax_fit.clear()
        ax_fit.set_facecolor(panel_bg)
        ax_fit.set_title("Best Fitness", color=fg, fontsize=11, pad=8)
        ax_fit.set_xlabel("Generation", color=muted)
        ax_fit.set_ylabel("Fitness", color=muted)
        ax_fit.tick_params(colors=muted, labelsize=9)
        ax_fit.grid(True, color="#1e293b", lw=0.8)
        for spine in ax_fit.spines.values():
            spine.set_color("#334155")
        ax_fit.set_xlim(0, max(1, total - 1))
        lo, hi = float(np.min(fit_arr)), float(np.max(fit_arr))
        pad = max(0.1, 0.08 * (hi - lo))
        ax_fit.set_ylim(lo - pad, hi + pad)
        ax_fit.plot(np.arange(idx + 1), fit_arr[: idx + 1], color=gold, lw=2.3)
        ax_fit.scatter([idx], [fit_arr[idx]], color=gold, s=45, zorder=5)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=range(total), blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_neat_decision_evolution(
    genomes: Sequence[_core.NeatGenome],
    fitnesses: Sequence[float],
    species_counts: Sequence[int],
    config: _core.NeatConfig,
    x_data: mx.array,
    y_data: mx.array,
    output_path: str | Path,
    *,
    xlim: tuple[float, float] = (-1.35, 1.35),
    ylim: tuple[float, float] = (-1.35, 1.35),
    input_labels: Sequence[str] = ("x1", "x2"),
    output_labels: Sequence[str] = ("out",),
    title: str = "MANE — NEAT Structural & Decision-Boundary Evolution",
    fps: int = 10,
    dpi: int = 110,
    grid_resolution: int = 72,
    hold_end_frames: int = 12,
) -> Path:
    """Render a 3-panel animation: evolving NEAT DAG, live 2D decision boundary, and fitness/complexity."""
    plt, animation, _, np = _require_viz_deps()

    if not genomes:
        raise ValueError("genomes must not be empty")
    if len(fitnesses) != len(genomes):
        raise ValueError(f"fitnesses length ({len(fitnesses)}) must match genomes length ({len(genomes)})")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    violet = "#a78bfa"

    # Pre-evaluate every genome's decision surface in ONE batched Metal dispatch!
    xs = np.linspace(xlim[0], xlim[1], grid_resolution, dtype=np.float32)
    ys = np.linspace(ylim[0], ylim[1], grid_resolution, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    grid_mx = mx.array(np.stack([xx.ravel(), yy.ravel()], axis=-1))

    batch = _core.neat_compile_batch(list(genomes), config)
    preds_all = _core.neat_forward(batch, grid_mx)  # (G, R*R, 1)
    mx.eval(preds_all, x_data, y_data)
    preds_np = np.asarray(preds_all[:, :, 0], dtype=np.float32).reshape(
        len(genomes), grid_resolution, grid_resolution
    )
    x_np = np.asarray(x_data, dtype=np.float32)
    y_np = np.asarray(y_data, dtype=np.float32).reshape(-1)
    fit_arr = np.asarray(fitnesses, dtype=np.float32)
    hid_arr = np.asarray([g.num_hidden for g in genomes], dtype=np.int32)
    conn_arr = np.asarray([g.num_enabled_connections for g in genomes], dtype=np.int32)
    sp_arr = np.asarray(species_counts, dtype=np.int32)

    total = len(genomes)
    frame_indices = list(range(total)) + [total - 1] * max(0, hold_end_frames)

    fig, (ax_net, ax_dec, ax_fit) = plt.subplots(
        1, 3, figsize=(14.8, 4.9), gridspec_kw={"width_ratios": [1.3, 1.05, 1.0]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.03, right=0.95, top=0.84, bottom=0.12, wspace=0.22)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.955)

    # Track node birth generation so newly sprouted hidden nodes briefly glow gold
    first_seen: dict[int, int] = {}
    for g_idx, g in enumerate(genomes):
        for n in g.nodes:
            if n.id not in first_seen:
                first_seen[n.id] = g_idx

    ax_comp = ax_fit.twinx()

    def _draw_frame(idx: int):
        g = genomes[idx]
        # --- Panel 1: Network Topology ---
        ax_net.clear()
        ax_net.set_facecolor(panel_bg)
        ax_net.set_xlim(-0.14, 1.14)
        ax_net.set_ylim(-0.04, 1.04)
        ax_net.axis("off")
        ax_net.set_title(
            f"Topology — Gen {idx + 1}/{total}  (sp={sp_arr[idx]}, H={g.num_hidden}, E={g.num_enabled_connections})",
            color=fg,
            fontsize=10.2,
            pad=8,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_net.plot([x0, x1], [y0, y1], color="#475569", lw=0.75, ls=":", alpha=0.35, zorder=1)
                continue
            color = emerald if c.weight >= 0.0 else coral
            lw = 0.85 + min(3.4, abs(c.weight) * 0.55)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.18)
            ax_net.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=2)

        in_idx = 0
        out_idx = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            is_new = n.type == _core.NeatNodeType.Hidden and (idx - first_seen.get(n.id, 0) <= 2)
            if n.type == _core.NeatNodeType.Input:
                color = cyan
                lbl = input_labels[in_idx] if in_idx < len(input_labels) else f"I{in_idx}"
                in_idx += 1
            elif n.type == _core.NeatNodeType.Output:
                color = gold
                lbl = output_labels[out_idx] if out_idx < len(output_labels) else f"O{out_idx}"
                out_idx += 1
            else:
                color = violet
                lbl = f"H{n.id}"
            if is_new:
                ax_net.scatter([x], [y], s=560, color=gold, alpha=0.35, zorder=3)
            ax_net.scatter(
                [x],
                [y],
                s=310,
                color=color,
                edgecolors=gold if is_new else "#0b1120",
                linewidths=2.0 if is_new else 1.3,
                zorder=4,
            )
            ax_net.text(x, y, lbl, color="#0b1120", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=5)

        # --- Panel 2: Live 2D Decision Surface ---
        ax_dec.clear()
        ax_dec.set_facecolor(panel_bg)
        surf = preds_np[idx]
        ax_dec.contourf(xx, yy, surf, levels=np.linspace(0.0, 1.0, 21), cmap="coolwarm", alpha=0.82, extend="both")
        ax_dec.contour(xx, yy, surf, levels=[0.5], colors=["#ffffff"], linewidths=1.8, alpha=0.92)

        cls0 = y_np < 0.5
        cls1 = ~cls0
        ax_dec.scatter(x_np[cls0, 0], x_np[cls0, 1], s=26, color=cyan, edgecolors="#0b1120", lw=0.6, zorder=5)
        ax_dec.scatter(x_np[cls1, 0], x_np[cls1, 1], s=26, color=coral, edgecolors="#0b1120", lw=0.6, zorder=5)
        ax_dec.set_xlim(*xlim)
        ax_dec.set_ylim(*ylim)
        ax_dec.set_aspect("equal", adjustable="box")
        ax_dec.set_title("Learned Decision Boundary", color=fg, fontsize=10.2, pad=8)
        ax_dec.set_xlabel(input_labels[0], color=muted, fontsize=9)
        ax_dec.set_ylabel(input_labels[1], color=muted, fontsize=9)
        ax_dec.tick_params(colors=muted, labelsize=8)
        for spine in ax_dec.spines.values():
            spine.set_color("#334155")

        # --- Panel 3: Fitness & Structural Complexity ---
        ax_fit.clear()
        ax_comp.clear()
        ax_fit.set_facecolor(panel_bg)
        ax_fit.set_title("Fitness & Complexity", color=fg, fontsize=10.2, pad=8)
        ax_fit.set_xlabel("Generation", color=muted, fontsize=9)
        ax_fit.set_ylabel("Best Fitness", color=gold, fontsize=9)
        ax_fit.tick_params(axis="x", colors=muted, labelsize=8)
        ax_fit.tick_params(axis="y", colors=gold, labelsize=8)
        ax_fit.grid(True, color="#1e293b", lw=0.8)
        for spine in ax_fit.spines.values():
            spine.set_color("#334155")

        gens = np.arange(idx + 1)
        ax_fit.set_xlim(0, max(1, total - 1))
        lo, hi = float(np.min(fit_arr)), float(np.max(fit_arr))
        pad = max(0.05, 0.08 * (hi - lo))
        ax_fit.set_ylim(lo - pad, hi + pad)
        ax_fit.plot(gens, fit_arr[: idx + 1], color=gold, lw=2.3, label="Fitness")
        ax_fit.scatter([idx], [fit_arr[idx]], color=gold, s=42, zorder=6)

        ax_comp.yaxis.set_label_position("right")
        ax_comp.yaxis.tick_right()
        ax_comp.set_ylabel("Active Connections", color=violet, fontsize=9)
        ax_comp.tick_params(axis="y", colors=violet, labelsize=8)
        ax_comp.set_ylim(0, max(4, int(np.max(conn_arr)) + 2))
        ax_comp.step(gens, conn_arr[: idx + 1], where="post", color=violet, lw=1.6, alpha=0.85, ls="--")
        ax_comp.spines["right"].set_color(violet)
        ax_comp.spines["top"].set_visible(False)
        ax_comp.spines["left"].set_visible(False)
        ax_comp.spines["bottom"].set_visible(False)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


_ACT_SHORT = {
    _core.NeatActivation.Identity: ("id", "#94a3b8"),
    _core.NeatActivation.Tanh: ("tanh", "#a78bfa"),
    _core.NeatActivation.Sigmoid: ("sig", "#60a5fa"),
    _core.NeatActivation.ReLU: ("relu", "#38bdf8"),
    _core.NeatActivation.Sin: ("sin", "#34d399"),
    _core.NeatActivation.Gaussian: ("gaus", "#f472b6"),
    _core.NeatActivation.Abs: ("abs", "#fb923c"),
    _core.NeatActivation.Cos: ("cos", "#2dd4bf"),
    _core.NeatActivation.Square: ("x²", "#fbbf24"),
    _core.NeatActivation.Step: ("step", "#f87171"),
    _core.NeatActivation.Hat: ("hat", "#c084fc"),
}


def animate_hyperneat_evolution(
    genomes: Sequence[_core.NeatGenome],
    fitnesses: Sequence[float],
    cppn_config: _core.NeatConfig,
    substrate: Any,
    probe_input: mx.array,
    probe_grid_shape: tuple[int, int],
    output_path: str | Path,
    *,
    target_box: tuple[int, int, int] | None = None,
    distractor_box: tuple[int, int, int] | None = None,
    input_labels: Sequence[str] = ("x1", "y1", "x2", "y2", "d"),
    output_labels: Sequence[str] = ("w",),
    title: str = "MANE — HyperNEAT CPPN, Receptive Field & Zero-Shot Substrate",
    fps: int = 8,
    dpi: int = 110,
    hold_end_frames: int = 14,
) -> Path:
    """Render a 3-panel HyperNEAT animation:
    1) Compact evolving CPPN with activation-colored hidden nodes.
    2) Decoded 2D receptive field (incoming weights to center output neuron).
    3) Live substrate activation heatmap on a visual probe (e.g. 16x16 zero-shot!).
    """
    plt, animation, patches, np = _require_viz_deps()

    if not genomes:
        raise ValueError("genomes must not be empty")
    if len(fitnesses) != len(genomes):
        raise ValueError(f"fitnesses length ({len(fitnesses)}) must match genomes length ({len(genomes)})")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"

    raw_sub = substrate._raw if hasattr(substrate, "_raw") else substrate
    gh, gw = probe_grid_shape
    n_in = gh * gw

    # Decode EVERY generation's CPPN over the probe substrate in ONE Metal dispatch!
    cppn_batch = _core.neat_compile_batch(list(genomes), cppn_config)
    decoded_params = _core.hyperneat_decode(cppn_batch, raw_sub)  # (G, num_params)
    probe_x = mx.reshape(probe_input.astype(mx.float32), (1, n_in))
    probe_out = _core.hyperneat_substrate_forward(
        decoded_params, probe_x, list(raw_sub.layer_sizes), _core.NeatActivation.Identity
    )  # (G, 1, n_out)
    mx.eval(decoded_params, probe_out)

    params_np = np.asarray(decoded_params, dtype=np.float32)
    out_np = np.asarray(probe_out[:, 0, :], dtype=np.float32)
    fit_arr = np.asarray(fitnesses, dtype=np.float32)

    # Extract layer-0 weight matrix W_0 (G, n_in, n_next) and center neuron's receptive field
    n_next = int(raw_sub.layer_sizes[1])
    w0_all = params_np[:, : n_in * n_next].reshape(len(genomes), n_in, n_next)
    center_neuron = (gh // 2) * gw + (gw // 2) if n_next == n_in else (n_next // 2)
    rf_all = w0_all[:, :, center_neuron].reshape(len(genomes), gh, gw)
    rf_vlim = max(0.5, float(np.percentile(np.abs(rf_all), 98)))

    total = len(genomes)
    frame_indices = list(range(total)) + [total - 1] * max(0, hold_end_frames)

    first_seen: dict[int, int] = {}
    for g_idx, g in enumerate(genomes):
        for n in g.nodes:
            if n.id not in first_seen:
                first_seen[n.id] = g_idx

    fig, (ax_cppn, ax_rf, ax_pred) = plt.subplots(
        1, 3, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.11, wspace=0.20)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.955)

    def _draw_frame(idx: int):
        g = genomes[idx]

        # --- Panel 1: Compact CPPN with geometric activation badges ---
        ax_cppn.clear()
        ax_cppn.set_facecolor(panel_bg)
        ax_cppn.set_xlim(-0.14, 1.14)
        ax_cppn.set_ylim(-0.06, 1.06)
        ax_cppn.axis("off")
        ax_cppn.set_title(
            f"CPPN Genome — Gen {idx + 1}/{total}  (H={g.num_hidden}, E={g.num_enabled_connections}, fit={fit_arr[idx]:+.3f})",
            color=fg,
            fontsize=9.8,
            pad=8,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_cppn.plot([x0, x1], [y0, y1], color="#475569", lw=0.75, ls=":", alpha=0.35, zorder=1)
                continue
            color = emerald if c.weight >= 0.0 else coral
            lw = 0.85 + min(3.2, abs(c.weight) * 0.55)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.18)
            ax_cppn.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=2)

        in_idx = 0
        out_idx = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            is_new = n.type == _core.NeatNodeType.Hidden and (idx - first_seen.get(n.id, 0) <= 2)
            if n.type == _core.NeatNodeType.Input:
                color = cyan
                lbl = input_labels[in_idx] if in_idx < len(input_labels) else f"I{in_idx}"
                in_idx += 1
            elif n.type == _core.NeatNodeType.Output:
                color = gold
                lbl = output_labels[out_idx] if out_idx < len(output_labels) else f"O{out_idx}"
                out_idx += 1
            else:
                lbl, color = _ACT_SHORT.get(n.activation, ("h", "#a78bfa"))
            if is_new:
                ax_cppn.scatter([x], [y], s=600, color=gold, alpha=0.35, zorder=3)
            ax_cppn.scatter(
                [x],
                [y],
                s=340,
                color=color,
                edgecolors=gold if is_new else "#0b1120",
                linewidths=2.0 if is_new else 1.3,
                zorder=4,
            )
            ax_cppn.text(x, y, lbl, color="#0b1120", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)

        # --- Panel 2: Decoded 2D Receptive Field Kernel ---
        ax_rf.clear()
        ax_rf.set_facecolor(panel_bg)
        rf = rf_all[idx]
        vlim = max(0.25, float(np.max(np.abs(rf))))
        ax_rf.imshow(rf, cmap="coolwarm", vmin=-vlim, vmax=vlim, origin="upper", interpolation="nearest")
        ax_rf.scatter([gw // 2], [gh // 2], marker="+", s=90, color="#ffffff", linewidths=1.5, zorder=5)
        nnz_pct = 100.0 * float(np.mean(np.abs(w0_all[idx]) > 1e-6))
        ax_rf.set_title(
            f"Decoded {gh}×{gw} Receptive Field ({nnz_pct:.0f}% dense)",
            color=fg,
            fontsize=9.8,
            pad=8,
        )
        ax_rf.set_xticks([])
        ax_rf.set_yticks([])
        for spine in ax_rf.spines.values():
            spine.set_color("#334155")

        # --- Panel 3: Live Substrate Output on Probe Grid ---
        ax_pred.clear()
        ax_pred.set_facecolor(panel_bg)
        pred_map = out_np[idx].reshape(gh, gw)
        ax_pred.imshow(pred_map, cmap="magma", origin="upper", interpolation="nearest")

        if distractor_box is not None:
            dy, dx, dr = distractor_box
            rect_d = patches.Rectangle(
                (dx - dr - 0.5, dy - dr - 0.5),
                2 * dr + 1,
                2 * dr + 1,
                fill=False,
                edgecolor=cyan,
                lw=1.8,
                ls="--",
                zorder=6,
            )
            ax_pred.add_patch(rect_d)

        if target_box is not None:
            ty, tx, tr = target_box
            rect_t = patches.Rectangle(
                (tx - tr - 0.5, ty - tr - 0.5),
                2 * tr + 1,
                2 * tr + 1,
                fill=False,
                edgecolor=emerald,
                lw=2.0,
                zorder=6,
            )
            ax_pred.add_patch(rect_t)

        best_flat = int(np.argmax(out_np[idx]))
        py, px = divmod(best_flat, gw)
        ax_pred.scatter([px], [py], marker="*", s=210, color=gold, edgecolors="#0b1120", linewidths=0.9, zorder=8)

        hit = ""
        if target_box is not None:
            ty, tx, tr = target_box
            inside = abs(py - ty) <= tr and abs(px - tx) <= tr
            hit = "  [LOCKED]" if inside else "  [SEARCHING]"
        ax_pred.set_title(
            f"{raw_sub.num_params:,}-Weight Output ({gh}×{gw}){hit}",
            color=emerald if "LOCKED" in hit else fg,
            fontsize=9.8,
            pad=8,
        )
        ax_pred.set_xticks([])
        ax_pred.set_yticks([])
        for spine in ax_pred.spines.values():
            spine.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_cppn_evolution(
    genomes: Sequence[_core.NeatGenome],
    fitnesses: Sequence[float],
    cppn_config: _core.NeatConfig,
    output_path: str | Path,
    *,
    target_image: mx.array | None = None,
    gen_numbers: Sequence[int] | None = None,
    metric_fmt: str = "fit={:+.4f}",
    render_size: tuple[int, int] = (160, 160),
    include_radius: bool = True,
    include_time: bool = False,
    scale: float = 1.0,
    input_labels: Sequence[str] | None = None,
    output_labels: Sequence[str] | None = None,
    title: str = "MANE — CPPN Compositional Pattern Evolution",
    fps: int = 10,
    dpi: int = 108,
    hold_end_frames: int = 14,
) -> Path:
    """Render a 3-panel CPPN animation:
    1) Evolving CPPN topology with basis-function node badges.
    2) High-resolution RGB/grayscale pattern rendered directly on Metal GPU.
    3) Target image comparison (or fitness curve when target_image is None).
    """
    plt, animation, _, np = _require_viz_deps()

    if not genomes:
        raise ValueError("genomes must not be empty")
    if len(fitnesses) != len(genomes):
        raise ValueError(f"fitnesses length ({len(fitnesses)}) must match genomes length ({len(genomes)})")
    if gen_numbers is not None and len(gen_numbers) != len(genomes):
        raise ValueError(f"gen_numbers length ({len(gen_numbers)}) must match genomes length ({len(genomes)})")

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"

    rh, rw = render_size
    batch = _core.neat_compile_batch(list(genomes), cppn_config)
    rendered = _core.cppn_render_2d(
        batch,
        rh,
        rw,
        include_radius=include_radius,
        include_time=include_time,
        scale=scale,
    )
    mx.eval(rendered)
    imgs_np = np.clip(np.asarray(rendered, dtype=np.float32), 0.0, 1.0)
    fit_arr = np.asarray(fitnesses, dtype=np.float32)

    target_np = None
    if target_image is not None:
        mx.eval(target_image)
        target_np = np.clip(np.asarray(target_image, dtype=np.float32), 0.0, 1.0)

    if input_labels is None:
        lbls = ["x", "y"]
        if include_radius:
            lbls.append("r")
        if include_time:
            lbls.append("t")
        input_labels = tuple(lbls)

    n_out = int(cppn_config.num_outputs)
    if output_labels is None:
        output_labels = ("R", "G", "B") if n_out == 3 else (tuple(f"C{i}" for i in range(n_out)))

    total = len(genomes)
    gen_labels = list(gen_numbers) if gen_numbers is not None else list(range(1, total + 1))
    max_gen_lbl = gen_labels[-1]
    frame_indices = list(range(total)) + [total - 1] * max(0, hold_end_frames)

    first_seen: dict[int, int] = {}
    for g_idx, g in enumerate(genomes):
        for n in g.nodes:
            if n.id not in first_seen:
                first_seen[n.id] = g_idx

    fig, (ax_net, ax_img, ax_right) = plt.subplots(
        1, 3, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [1.35, 1.05, 1.0]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.11, wspace=0.20)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.955)

    def _show_img(ax, arr):
        if arr.ndim == 3 and arr.shape[2] == 1:
            ax.imshow(arr[:, :, 0], cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
        elif arr.ndim == 2:
            ax.imshow(arr, cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
        else:
            ax.imshow(arr, origin="upper")

    def _draw_frame(idx: int):
        g = genomes[idx]

        # --- Panel 1: CPPN Topology ---
        ax_net.clear()
        ax_net.set_facecolor(panel_bg)
        ax_net.set_xlim(-0.14, 1.14)
        ax_net.set_ylim(-0.06, 1.06)
        ax_net.axis("off")
        ax_net.set_title(
            f"CPPN — Gen {gen_labels[idx]}/{max_gen_lbl}  (H={g.num_hidden}, E={g.num_enabled_connections})",
            color=fg,
            fontsize=10.0,
            pad=8,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_net.plot([x0, x1], [y0, y1], color="#475569", lw=0.75, ls=":", alpha=0.35, zorder=1)
                continue
            color = emerald if c.weight >= 0.0 else coral
            lw = 0.85 + min(3.2, abs(c.weight) * 0.55)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.18)
            ax_net.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, zorder=2)

        n_hid = g.num_hidden
        node_s = max(175.0, 330.0 - max(0, n_hid - 14) * 4.5)
        halo_s = node_s * 1.75
        font_s = max(5.6, 7.0 - max(0, n_hid - 14) * 0.045)
        in_idx = 0
        out_idx = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            is_new = n.type == _core.NeatNodeType.Hidden and (idx - first_seen.get(n.id, 0) <= 2)
            if n.type == _core.NeatNodeType.Input:
                color = cyan
                lbl = input_labels[in_idx] if in_idx < len(input_labels) else f"I{in_idx}"
                in_idx += 1
            elif n.type == _core.NeatNodeType.Output:
                color = gold
                lbl = output_labels[out_idx] if out_idx < len(output_labels) else f"O{out_idx}"
                out_idx += 1
            else:
                lbl, color = _ACT_SHORT.get(n.activation, ("h", "#a78bfa"))
            if is_new:
                ax_net.scatter([x], [y], s=halo_s, color=gold, alpha=0.35, zorder=3)
            ax_net.scatter(
                [x],
                [y],
                s=node_s,
                color=color,
                edgecolors=gold if is_new else "#0b1120",
                linewidths=1.8 if is_new else 1.1,
                zorder=4,
            )
            ax_net.text(x, y, lbl, color="#0b1120", fontsize=font_s, fontweight="bold", ha="center", va="center", zorder=5)

        # --- Panel 2: High-Res Metal Rendered Pattern ---
        ax_img.clear()
        ax_img.set_facecolor(panel_bg)
        _show_img(ax_img, imgs_np[idx])
        ax_img.set_title(
            f"CPPN Output ({rh}×{rw})  |  {metric_fmt.format(fit_arr[idx])}",
            color=emerald if idx == total - 1 else fg,
            fontsize=10.0,
            pad=8,
        )
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_color("#334155")

        # --- Panel 3: Target Image (or Fitness Curve) ---
        ax_right.clear()
        ax_right.set_facecolor(panel_bg)
        if target_np is not None:
            _show_img(ax_right, target_np)
            ax_right.set_title("Target Pattern", color=fg, fontsize=10.0, pad=8)
            ax_right.set_xticks([])
            ax_right.set_yticks([])
            for spine in ax_right.spines.values():
                spine.set_color("#334155")
        else:
            ax_right.set_title("Best Fitness", color=fg, fontsize=10.0, pad=8)
            ax_right.set_xlabel("Generation", color=muted, fontsize=9)
            ax_right.set_ylabel("Fitness", color=gold, fontsize=9)
            ax_right.tick_params(colors=muted, labelsize=8)
            ax_right.grid(True, color="#1e293b", lw=0.8)
            for spine in ax_right.spines.values():
                spine.set_color("#334155")
            ax_right.set_xlim(0, max(1, total - 1))
            lo, hi = float(np.min(fit_arr)), float(np.max(fit_arr))
            pad = max(0.02, 0.08 * (hi - lo))
            ax_right.set_ylim(lo - pad, hi + pad)
            ax_right.plot(np.arange(idx + 1), fit_arr[: idx + 1], color=gold, lw=2.3)
            ax_right.scatter([idx], [fit_arr[idx]], color=gold, s=42, zorder=5)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_multiagent_hyperneat_evolution(
    milestone_genomes: Sequence[_core.NeatGenome],
    milestone_labels: Sequence[str],
    cppn_config: _core.NeatConfig,
    train_substrate: Any,
    scaled_substrate: Any,
    output_path: str | Path,
    *,
    eval_key: mx.array | None = None,
    max_steps: int = 160,
    step_stride: int = 3,
    hold_stage_frames: int = 10,
    hold_end_frames: int = 16,
    title: str = "MANE — Multiagent HyperNEAT: 3D (x, y, z) Team Substrate & Zero-Shot Scaling",
    fps: int = 14,
    dpi: int = 96,
) -> Path:
    """Render a 2x2 multi-stage animation for Multiagent HyperNEAT:
      Top-Left:     Single evolving Team CPPN (highlighting team-axis input z / ax,ay).
      Top-Right:    3D stacked (x, y, z) multi-agent substrate showing decoded weights along z.
      Bottom-Left:  Trained team (e.g. K=4) Cooperative Pursuit rollout in [-1, 1]^2.
      Bottom-Right: Zero-shot scaled team (e.g. K=8) decoded from the EXACT same CPPN!
    """
    plt, animation, patches, np = _require_viz_deps()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if not milestone_genomes:
        raise ValueError("milestone_genomes must not be empty")
    if len(milestone_labels) != len(milestone_genomes):
        raise ValueError(
            f"milestone_labels length ({len(milestone_labels)}) must match "
            f"milestone_genomes length ({len(milestone_genomes)})"
        )

    raw_train = train_substrate._raw if hasattr(train_substrate, "_raw") else train_substrate
    raw_scaled = scaled_substrate._raw if hasattr(scaled_substrate, "_raw") else scaled_substrate

    key = eval_key if eval_key is not None else mx.random.key(2026)

    # Extract per-layer (x, y) neuron coordinates and agent z-slice heights for the 3D substrate panel
    layer_sizes_tr = [int(n) for n in raw_train.layer_sizes]
    k_tr = int(raw_train.num_agents)
    k_sc = int(raw_scaled.num_agents)
    p_tr = int(raw_train.total_params)
    p_sc = int(raw_scaled.total_params)
    ac_np = np.asarray(raw_train.agent_coords, dtype=np.float32)
    if ac_np.ndim == 2 and ac_np.shape[1] >= 1:
        # Use z directly for 1D z-stack; project evenly to [-1, 1] for 2D geometries
        z_heights = (
            ac_np[:, 0].copy()
            if ac_np.shape[1] == 1
            else np.linspace(-1.0, 1.0, k_tr, dtype=np.float32)
        )
    else:
        z_heights = np.linspace(-1.0, 1.0, k_tr, dtype=np.float32)

    layer_ys = (
        np.array([0.0], dtype=np.float32)
        if len(layer_sizes_tr) == 1
        else np.linspace(-1.0, 1.0, len(layer_sizes_tr), dtype=np.float32)
    )
    layer_xs = [
        (np.array([0.0], dtype=np.float32) if n == 1 else np.linspace(-1.0, 1.0, n, dtype=np.float32))
        for n in layer_sizes_tr
    ]

    # Pre-decode and simulate every milestone on both train and zero-shot scaled substrates
    stages = []
    for g, lbl in zip(milestone_genomes, milestone_labels):
        batch = _core.neat_compile_batch([g], cppn_config)
        w_tr = _core.hyperneat_decode_multiagent(batch, raw_train)
        w_sc = _core.hyperneat_decode_multiagent(batch, raw_scaled)
        traj_tr = _core.multiagent_pursuit_record(w_tr, layer_sizes_tr, key, max_steps=max_steps)
        traj_sc = _core.multiagent_pursuit_record(w_sc, [int(n) for n in raw_scaled.layer_sizes], key, max_steps=max_steps)
        mx.eval(w_tr, w_sc, traj_tr.agent_positions, traj_tr.prey_positions, traj_sc.agent_positions, traj_sc.prey_positions)

        w_tr_np = np.asarray(w_tr[0], dtype=np.float32)
        role_std = float(np.mean(np.std(w_tr_np, axis=0))) if w_tr_np.shape[0] > 1 else 0.0

        stages.append(
            {
                "genome": g,
                "label": lbl,
                "weights_tr": w_tr_np,  # (K_tr, params_per_agent)
                "role_std": role_std,
                "tr_agents": np.asarray(traj_tr.agent_positions, dtype=np.float32),
                "tr_prey": np.asarray(traj_tr.prey_positions, dtype=np.float32),
                "tr_captured": bool(traj_tr.captured),
                "tr_cap_step": int(traj_tr.capture_step),
                "tr_ret": float(traj_tr.total_return),
                "sc_agents": np.asarray(traj_sc.agent_positions, dtype=np.float32),
                "sc_prey": np.asarray(traj_sc.prey_positions, dtype=np.float32),
                "sc_captured": bool(traj_sc.captured),
                "sc_cap_step": int(traj_sc.capture_step),
                "sc_ret": float(traj_sc.total_return),
            }
        )

    # Track first milestone where each hidden node appeared so newly sprouted nodes glow gold
    first_seen: dict[int, int] = {}
    for s_idx, st in enumerate(stages):
        for n in st["genome"].nodes:
            if n.id not in first_seen:
                first_seen[n.id] = s_idx

    # Build per-frame schedule: (stage_idx, sim_step, global_frame_idx)
    stride = max(1, step_stride)
    schedule: list[tuple[int, int, int]] = []
    gf = 0
    for s_idx, st in enumerate(stages):
        max_len = max(len(st["tr_prey"]), len(st["sc_prey"]))
        steps = list(range(0, max_len, stride))
        if steps[-1] != max_len - 1:
            steps.append(max_len - 1)
        for step in steps:
            schedule.append((s_idx, step, gf))
            gf += 1
        hold = hold_end_frames if s_idx == len(stages) - 1 else hold_stage_frames
        for _ in range(max(0, hold)):
            schedule.append((s_idx, max_len - 1, gf))
            gf += 1
    total_frames = max(1, gf)

    # Build informative CPPN input labels distinguishing neuron coords vs team z coordinate
    cd = int(raw_train.coord_dim)
    inc_d = bool(raw_train.include_distance)
    ad = int(raw_train.agent_coord_dim)
    input_labels: list[str] = []
    if cd == 2:
        input_labels.extend(["x1", "y1", "x2", "y2"])
    elif cd == 3:
        input_labels.extend(["x1", "y1", "z1", "x2", "y2", "z2"])
    else:
        input_labels.extend([f"s{i}" for i in range(cd)] + [f"t{i}" for i in range(cd)])
    if inc_d:
        input_labels.append("d")
    team_input_start = len(input_labels)
    if ad == 1:
        input_labels.append("z")
        team_legend_lbl = "z (team axis)"
    elif ad == 2:
        input_labels.extend(["zx", "zy"])
        team_legend_lbl = "zx, zy (team geometry)"
    else:
        input_labels.extend([f"z{i}" for i in range(ad)])
        team_legend_lbl = "z_i (team coords)"

    output_labels = ("w", "LEO") if bool(raw_train.use_leo) else ("w",)

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    amber = "#fb923c"

    agent_palette = [
        "#38bdf8",  # sky cyan
        "#fb7185",  # coral rose
        "#34d399",  # emerald
        "#c084fc",  # violet
        "#fbbf24",  # amber
        "#2dd4bf",  # teal
        "#f472b6",  # pink
        "#60a5fa",  # blue
        "#a3e635",  # lime
        "#fb923c",  # orange
        "#818cf8",  # indigo
        "#e879f9",  # fuchsia
    ]

    fig = plt.figure(figsize=(13.6, 8.6), facecolor=bg)
    gs = fig.add_gridspec(2, 2, left=0.04, right=0.97, top=0.87, bottom=0.05, wspace=0.14, hspace=0.22)
    ax_net = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")
    ax_tr = fig.add_subplot(gs[1, 0])
    ax_sc = fig.add_subplot(gs[1, 1])

    fig.suptitle(title, color=fg, fontsize=13.8, fontweight="bold", y=0.968)
    subtitle_obj = fig.text(0.5, 0.922, "", color=gold, fontsize=10.2, fontweight="bold", ha="center")

    def _draw_3d_z_stack(weights_k: Any, role_std: float, frame_frac: float):
        ax_3d.clear()
        ax_3d.set_facecolor(panel_bg)
        for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
            axis.pane.set_facecolor((0.067, 0.094, 0.153, 0.85))
            axis.pane.set_edgecolor("#1e293b")
            axis._axinfo["grid"]["color"] = (0.18, 0.24, 0.35, 0.45)

        w_scale = max(0.5, float(np.max(np.abs(weights_k))))
        # Draw each agent slice k at height z = z_heights[k]
        for k in range(k_tr):
            zk = float(z_heights[k])
            col = agent_palette[k % len(agent_palette)]
            # Translucent horizontal (x, y) sheet at z = zk
            sheet = [[(-1.08, -1.08, zk), (1.08, -1.08, zk), (1.08, 1.08, zk), (-1.08, 1.08, zk)]]
            poly = Poly3DCollection(sheet, facecolors=col, edgecolors=col, linewidths=1.1, alpha=0.09)
            ax_3d.add_collection3d(poly)

            # Unpack weights for agent k and draw top expressed synapses inside its z-slice
            vec = weights_k[k]
            offset = 0
            for l_idx in range(len(layer_sizes_tr) - 1):
                n_in_l = layer_sizes_tr[l_idx]
                n_out_l = layer_sizes_tr[l_idx + 1]
                w_mat = vec[offset : offset + n_in_l * n_out_l].reshape(n_in_l, n_out_l)
                offset += n_in_l * n_out_l + n_out_l  # skip bias slot

                y0, y1 = float(layer_ys[l_idx]), float(layer_ys[l_idx + 1])
                xs0, xs1 = layer_xs[l_idx], layer_xs[l_idx + 1]
                thresh = 0.22 * w_scale
                for i in range(n_in_l):
                    for j in range(n_out_l):
                        wv = float(w_mat[i, j])
                        if abs(wv) < thresh:
                            continue
                        ec = emerald if wv >= 0.0 else coral
                        mag = min(1.0, abs(wv) / w_scale)
                        ax_3d.plot(
                            [float(xs0[i]), float(xs1[j])],
                            [y0, y1],
                            [zk, zk],
                            color=ec,
                            lw=0.6 + 1.5 * mag,
                            alpha=0.25 + 0.55 * mag,
                        )

            # Draw neuron dots on the slice
            for l_idx, (yl, xsl) in enumerate(zip(layer_ys, layer_xs)):
                n_col = col if l_idx == len(layer_sizes_tr) - 1 else "#e2e8f0"
                ax_3d.scatter(
                    xsl,
                    np.full_like(xsl, float(yl)),
                    np.full_like(xsl, zk),
                    s=18 if l_idx == 1 else 26,
                    color=n_col,
                    edgecolors="#0b1120",
                    linewidths=0.4,
                    depthshade=False,
                )

            # Label each z-slice along the left amber z-axis spine (never collides with right z-axis label)
            ax_3d.text(
                -1.26,
                -1.08,
                zk,
                f"A{k} ({zk:+.2f})",
                color=col,
                fontsize=7.8,
                fontweight="bold",
                ha="right",
                va="center",
            )

        # Draw vertical amber z-axis spine showing continuous team-geometry axis
        ax_3d.plot([-1.12, -1.12], [-1.12, -1.12], [-1.15, 1.15], color=amber, lw=2.0, alpha=0.85)
        ax_3d.set_xlim(-1.32, 1.16)
        ax_3d.set_ylim(-1.18, 1.18)
        ax_3d.set_zlim(-1.2, 1.2)
        ax_3d.set_xticks([-1, 0, 1])
        ax_3d.set_yticks([-1, 0, 1])
        ax_3d.set_zticks([-1, 0, 1])
        ax_3d.tick_params(colors=muted, labelsize=7.2, pad=1)
        ax_3d.set_xlabel("x (neuron)", color=muted, fontsize=8.0, labelpad=2)
        ax_3d.set_ylabel("y (layer)", color=muted, fontsize=8.0, labelpad=2)
        ax_3d.set_zlabel("z (team axis)", color=amber, fontsize=8.5, fontweight="bold", labelpad=3)
        azim = -58.0 + 14.0 * float(np.sin(2.0 * np.pi * frame_frac))
        ax_3d.view_init(elev=22.0, azim=azim)
        ax_3d.set_title(
            f"3D (x, y, z) Multi-Agent Substrate  |  {k_tr} z-slices  (role σ={role_std:.2f})",
            color=fg,
            fontsize=9.8,
            fontweight="bold",
            pad=4,
        )

    def _draw_arena(ax, agents_seq, prey_seq, captured, cap_step, ret, step_idx, arena_title, k_count):
        ax.clear()
        ax.set_facecolor(panel_bg)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])

        last_t = len(prey_seq) - 1
        t = min(step_idx, last_t)
        is_cap_now = captured and (t >= last_t)
        is_esc_now = (not captured) and (t >= last_t)

        border_col = emerald if is_cap_now else (coral if is_esc_now else "#334155")
        border_lw = 2.0 if is_cap_now else 1.0
        for spine in ax.spines.values():
            spine.set_color(border_col)
            spine.set_linewidth(border_lw)

        ax.axhline(0.0, color="#1e293b", lw=0.75, zorder=1)
        ax.axvline(0.0, color="#1e293b", lw=0.75, zorder=1)
        ax.add_patch(
            patches.Circle((0.0, 0.0), 0.68, fill=False, edgecolor="#1e293b", lw=0.8, ls="--", zorder=1)
        )
        ax.add_patch(
            patches.Rectangle((-0.98, -0.98), 1.96, 1.96, fill=False, edgecolor="#334155", lw=0.9, zorder=1)
        )

        trail_start = max(0, t - 36)
        px_tr = prey_seq[trail_start : t + 1, 0]
        py_tr = prey_seq[trail_start : t + 1, 1]
        if len(px_tr) > 1:
            ax.plot(px_tr, py_tr, color=gold, lw=1.6, ls=":", alpha=0.55, zorder=3)
        prey_x, prey_y = float(prey_seq[t, 0]), float(prey_seq[t, 1])

        ax.add_patch(
            patches.Circle(
                (prey_x, prey_y),
                0.11,
                facecolor=emerald if is_cap_now else gold,
                edgecolor=emerald if is_cap_now else gold,
                alpha=0.22 if is_cap_now else 0.10,
                lw=1.2 if is_cap_now else 0.7,
                zorder=2,
            )
        )

        if k_count >= 3:
            pts = agents_seq[t]
            ring_x = np.append(pts[:, 0], pts[0, 0])
            ring_y = np.append(pts[:, 1], pts[0, 1])
            ax.plot(ring_x, ring_y, color="#94a3b8", lw=0.8, ls="--", alpha=0.25, zorder=2)

        for k in range(k_count):
            col = agent_palette[k % len(agent_palette)]
            ax_tr_pts = agents_seq[trail_start : t + 1, k, 0]
            ay_tr_pts = agents_seq[trail_start : t + 1, k, 1]
            if len(ax_tr_pts) > 1:
                ax.plot(ax_tr_pts, ay_tr_pts, color=col, lw=1.8, alpha=0.65, zorder=4)
            cx, cy = float(agents_seq[t, k, 0]), float(agents_seq[t, k, 1])
            ax.scatter([cx], [cy], s=95 if k_count <= 6 else 74, color=col, edgecolors="#0b1120", lw=1.0, zorder=6)

        ax.scatter(
            [prey_x],
            [prey_y],
            marker="*",
            s=235,
            color=emerald if is_cap_now else "#fef08a",
            edgecolors="#0b1120",
            lw=0.9,
            zorder=7,
        )

        if is_cap_now:
            status_txt = f"CAPTURED @ step {cap_step}  |  ret {ret:.1f}"
            status_col = emerald
        elif is_esc_now:
            status_txt = f"ESCAPED ({last_t} steps)  |  ret {ret:.1f}"
            status_col = coral
        else:
            status_txt = f"step {t:3d}/{max_steps}  |  PURSUING"
            status_col = fg

        ax.text(
            0.03,
            0.96,
            status_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            color=status_col,
            fontsize=8.5,
            fontweight="bold" if is_cap_now else "normal",
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": border_col, "alpha": 0.88, "pad": 3.5},
            zorder=10,
        )
        ax.set_title(arena_title, color=emerald if is_cap_now else fg, fontsize=10.0, fontweight="bold", pad=6)

    def _draw_frame(frame_spec: tuple[int, int, int]):
        s_idx, sim_step, g_frame = frame_spec
        st = stages[s_idx]
        g = st["genome"]

        subtitle_obj.set_text(
            f"Stage {s_idx + 1}/{len(stages)}: {st['label']}   •   "
            f"Single CPPN → {k_tr} z-slices ({p_tr:,} w) & Zero-Shot {k_sc} z-slices ({p_sc:,} w)"
        )

        # --- Top-Left: Single Team CPPN ---
        ax_net.clear()
        ax_net.set_facecolor(panel_bg)
        ax_net.set_xlim(-0.14, 1.14)
        ax_net.set_ylim(-0.08, 1.06)
        ax_net.axis("off")
        ax_net.set_title(
            f"Team CPPN (H={g.num_hidden}, E={g.num_enabled_connections})",
            color=fg,
            fontsize=9.8,
            fontweight="bold",
            pad=4,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_net.plot([x0, x1], [y0, y1], color="#475569", lw=0.7, ls=":", alpha=0.32, zorder=1)
                continue
            col = emerald if c.weight >= 0.0 else coral
            lw = 0.85 + min(3.0, abs(c.weight) * 0.55)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.20)
            ax_net.plot([x0, x1], [y0, y1], color=col, lw=lw, alpha=alpha, zorder=2)

        in_idx = 0
        out_idx = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            is_new = n.type == _core.NeatNodeType.Hidden and (first_seen.get(n.id, 0) == s_idx and s_idx > 0)
            if n.type == _core.NeatNodeType.Input:
                lbl = input_labels[in_idx] if in_idx < len(input_labels) else f"I{in_idx}"
                col = amber if in_idx >= team_input_start else cyan
                in_idx += 1
            elif n.type == _core.NeatNodeType.Output:
                col = gold
                lbl = output_labels[out_idx] if out_idx < len(output_labels) else f"O{out_idx}"
                out_idx += 1
            else:
                lbl, col = _ACT_SHORT.get(n.activation, ("h", "#a78bfa"))
            if is_new:
                ax_net.scatter([x], [y], s=580, color=gold, alpha=0.35, zorder=3)
            ax_net.scatter(
                [x],
                [y],
                s=320,
                color=col,
                edgecolors=gold if is_new else "#0b1120",
                linewidths=2.0 if is_new else 1.2,
                zorder=4,
            )
            ax_net.text(x, y, lbl, color="#0b1120", fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)

        ax_net.text(
            0.5,
            0.0,
            f"blue: neuron coords (x, y, d)   •   orange: {team_legend_lbl}",
            transform=ax_net.transAxes,
            ha="center",
            va="bottom",
            color=muted,
            fontsize=7.8,
        )

        # --- Top-Right: Live 3D Stacked (x, y, z) Multi-Agent Substrate ---
        _draw_3d_z_stack(st["weights_tr"], st["role_std"], g_frame / float(total_frames))

        # --- Bottom-Left: Trained Team Rollout ---
        _draw_arena(
            ax_tr,
            st["tr_agents"],
            st["tr_prey"],
            st["tr_captured"],
            st["tr_cap_step"],
            st["tr_ret"],
            sim_step,
            f"Trained Team (K={k_tr} z-slices, {p_tr:,} weights)",
            k_tr,
        )

        # --- Bottom-Right: Zero-Shot Scaled Team Rollout ---
        _draw_arena(
            ax_sc,
            st["sc_agents"],
            st["sc_prey"],
            st["sc_captured"],
            st["sc_cap_step"],
            st["sc_ret"],
            sim_step,
            f"Zero-Shot Scaled Team (K={k_sc} z-slices, {p_sc:,} weights)",
            k_sc,
        )

    anim = animation.FuncAnimation(fig, _draw_frame, frames=schedule, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_es_hyperneat_evolution(
    cppn_genomes: Sequence[_core.NeatGenome],
    accuracies: Sequence[float],
    input_coords: mx.array,
    output_coords: mx.array,
    es_config: _core.ESHyperNeatConfig,
    x_data: mx.array,
    y_data: mx.array,
    output_path: str | Path,
    *,
    gen_numbers: Sequence[int] | None = None,
    xlim: tuple[float, float] = (-1.25, 1.25),
    ylim: tuple[float, float] = (-1.25, 1.25),
    title: str = "MANE — ES-HyperNEAT: Adaptive Quadtree Hidden-Neuron Discovery",
    fps: int = 10,
    dpi: int = 98,
    grid_resolution: int = 72,
    hold_end_frames: int = 14,
) -> Path:
    """Render a 3-panel ES-HyperNEAT evolution animation:
      1) Evolving compact CPPN with geometric basis-function badges.
      2) Adaptive quadtree subdivision & automatically discovered hidden neurons in [-1, 1]^2.
      3) Live 2D decision boundary evaluated on Metal GPU.
    """
    plt, animation, patches, np = _require_viz_deps()

    if not cppn_genomes:
        raise ValueError("cppn_genomes must not be empty")
    if len(accuracies) != len(cppn_genomes):
        raise ValueError(
            f"accuracies length ({len(accuracies)}) must match cppn_genomes length ({len(cppn_genomes)})"
        )
    if gen_numbers is not None and len(gen_numbers) != len(cppn_genomes):
        raise ValueError(
            f"gen_numbers length ({len(gen_numbers)}) must match cppn_genomes length ({len(cppn_genomes)})"
        )

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    violet = "#a78bfa"

    in_c = mx.array(input_coords, dtype=mx.float32)
    out_c = mx.array(output_coords, dtype=mx.float32)

    # Develop every milestone CPPN (recording adaptive quadtree rects & discovered hidden coords)
    phenos = [
        _core.es_hyperneat_develop_genome(g, in_c, out_c, es_config, record_quadtree=True)
        for g in cppn_genomes
    ]

    # Pre-evaluate ALL developed variable-topology substrates across the 2D grid in ONE Metal dispatch!
    xs = np.linspace(xlim[0], xlim[1], grid_resolution, dtype=np.float32)
    ys = np.linspace(ylim[0], ylim[1], grid_resolution, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    grid_mx = mx.array(np.stack([xx.ravel(), yy.ravel()], axis=-1))

    batch = _core.es_hyperneat_develop_batch(list(cppn_genomes), in_c, out_c, es_config)
    preds_all = _core.neat_forward(batch, grid_mx)  # (G, R*R, 1)
    mx.eval(preds_all, x_data, y_data)
    preds_np = np.asarray(preds_all[:, :, 0], dtype=np.float32).reshape(
        len(cppn_genomes), grid_resolution, grid_resolution
    )
    x_np = np.asarray(x_data, dtype=np.float32)
    y_np = np.asarray(y_data, dtype=np.float32).reshape(-1)
    acc_arr = np.asarray(accuracies, dtype=np.float32)

    total = len(cppn_genomes)
    gen_labels = list(gen_numbers) if gen_numbers is not None else list(range(1, total + 1))
    max_gen_lbl = gen_labels[-1]
    frame_indices = list(range(total)) + [total - 1] * max(0, hold_end_frames)

    first_seen: dict[int, int] = {}
    for g_idx, g in enumerate(cppn_genomes):
        for n in g.nodes:
            if n.id not in first_seen:
                first_seen[n.id] = g_idx

    input_labels = ("x1", "y1", "x2", "y2", "d") if es_config.include_distance else ("x1", "y1", "x2", "y2")
    output_labels = ("w",)

    fig, (ax_cppn, ax_qt, ax_dec) = plt.subplots(
        1, 3, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.08, 1.05]}, facecolor=bg
    )
    fig.subplots_adjust(left=0.025, right=0.975, top=0.83, bottom=0.10, wspace=0.18)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.955)

    cmap_qt = plt.get_cmap("coolwarm")

    def _draw_frame(idx: int):
        g = cppn_genomes[idx]
        ph = phenos[idx]

        # --- Panel 1: Evolving CPPN ---
        ax_cppn.clear()
        ax_cppn.set_facecolor(panel_bg)
        ax_cppn.set_xlim(-0.14, 1.14)
        ax_cppn.set_ylim(-0.06, 1.06)
        ax_cppn.axis("off")
        ax_cppn.set_title(
            f"CPPN — Gen {gen_labels[idx]}/{max_gen_lbl}  (H={g.num_hidden}, E={g.num_enabled_connections})",
            color=fg,
            fontsize=10.0,
            fontweight="bold",
            pad=8,
        )

        pos = _neat_node_positions(g)
        for c in g.connections:
            if c.in_node not in pos or c.out_node not in pos:
                continue
            x0, y0 = pos[c.in_node]
            x1, y1 = pos[c.out_node]
            if not c.enabled:
                ax_cppn.plot([x0, x1], [y0, y1], color="#475569", lw=0.7, ls=":", alpha=0.35, zorder=1)
                continue
            col = emerald if c.weight >= 0.0 else coral
            lw = 0.85 + min(3.2, abs(c.weight) * 0.55)
            alpha = min(0.95, 0.35 + abs(c.weight) * 0.18)
            ax_cppn.plot([x0, x1], [y0, y1], color=col, lw=lw, alpha=alpha, zorder=2)

        in_i = 0
        out_i = 0
        for n in sorted(g.nodes, key=lambda nd: nd.id):
            if n.id not in pos:
                continue
            x, y = pos[n.id]
            is_new = n.type == _core.NeatNodeType.Hidden and (idx - first_seen.get(n.id, 0) <= 2)
            if n.type == _core.NeatNodeType.Input:
                col = cyan
                lbl = input_labels[in_i] if in_i < len(input_labels) else f"I{in_i}"
                in_i += 1
            elif n.type == _core.NeatNodeType.Output:
                col = gold
                lbl = output_labels[out_i] if out_i < len(output_labels) else f"O{out_i}"
                out_i += 1
            else:
                lbl, col = _ACT_SHORT.get(n.activation, ("h", violet))
            if is_new:
                ax_cppn.scatter([x], [y], s=580, color=gold, alpha=0.35, zorder=3)
            ax_cppn.scatter(
                [x],
                [y],
                s=320,
                color=col,
                edgecolors=gold if is_new else "#0b1120",
                linewidths=2.0 if is_new else 1.3,
                zorder=4,
            )
            ax_cppn.text(x, y, lbl, color="#0b1120", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=5)

        # --- Panel 2: Adaptive Quadtree & Discovered Hidden Substrate ---
        ax_qt.clear()
        ax_qt.set_facecolor(panel_bg)
        ax_qt.set_xlim(-1.12, 1.12)
        ax_qt.set_ylim(-1.15, 1.15)
        ax_qt.set_aspect("equal", adjustable="box")
        ax_qt.set_xticks([-1, 0, 1])
        ax_qt.set_yticks([-1, 0, 1])
        ax_qt.tick_params(colors=muted, labelsize=8)
        for spine in ax_qt.spines.values():
            spine.set_color("#334155")

        # Draw adaptive quadtree leaf rectangles shaded by CPPN weight field
        for r in ph.quad_rects:
            norm_v = 0.5 + 0.5 * float(np.clip(r.value, -1.0, 1.0))
            fc = cmap_qt(norm_v)
            rect = patches.Rectangle(
                (r.cx - r.half_width, r.cy - r.half_width),
                2.0 * r.half_width,
                2.0 * r.half_width,
                facecolor=(fc[0], fc[1], fc[2], 0.22),
                edgecolor="#475569",
                linewidth=0.75 if r.depth <= 2 else 0.95,
                zorder=1,
            )
            ax_qt.add_patch(rect)

        # Map phenotype node ID -> (x, y) coordinate
        n_in = len(ph.input_coords)
        n_out = len(ph.output_coords)
        node_xy: dict[int, tuple[float, float]] = {}
        for i, pt in enumerate(ph.input_coords):
            node_xy[i] = (float(pt[0]), float(pt[1]))
        for o, pt in enumerate(ph.output_coords):
            node_xy[n_in + o] = (float(pt[0]), float(pt[1]))
        for h, pt in enumerate(ph.hidden_coords):
            node_xy[n_in + n_out + h] = (float(pt[0]), float(pt[1]))

        # Draw discovered substrate connections
        for c in ph.genome.connections:
            if not c.enabled or c.in_node not in node_xy or c.out_node not in node_xy:
                continue
            x0, y0 = node_xy[c.in_node]
            x1, y1 = node_xy[c.out_node]
            col = emerald if c.weight >= 0.0 else coral
            lw = 0.65 + min(2.2, abs(c.weight) * 0.45)
            alpha = min(0.88, 0.28 + abs(c.weight) * 0.16)
            ax_qt.plot([x0, x1], [y0, y1], color=col, lw=lw, alpha=alpha, zorder=2)

        # Draw input, discovered hidden, and output neurons in substrate coordinates
        if ph.hidden_coords:
            hx = [float(p[0]) for p in ph.hidden_coords]
            hy = [float(p[1]) for p in ph.hidden_coords]
            ax_qt.scatter(hx, hy, s=165, color=violet, alpha=0.28, zorder=3)
            ax_qt.scatter(hx, hy, s=72, color=violet, edgecolors="#f8fafc", linewidths=0.9, zorder=4)

        ix = [float(p[0]) for p in ph.input_coords]
        iy = [float(p[1]) for p in ph.input_coords]
        ax_qt.scatter(ix, iy, s=170, color=cyan, edgecolors="#0b1120", linewidths=1.2, zorder=5)
        for i, (px, py) in enumerate(zip(ix, iy)):
            ax_qt.text(px, py, f"x{i + 1}", color="#0b1120", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=6)

        ox = [float(p[0]) for p in ph.output_coords]
        oy = [float(p[1]) for p in ph.output_coords]
        ax_qt.scatter(ox, oy, s=190, color=gold, edgecolors="#0b1120", linewidths=1.2, zorder=5)
        for o, (px, py) in enumerate(zip(ox, oy)):
            ax_qt.text(px, py, "out" if n_out == 1 else f"o{o + 1}", color="#0b1120", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=6)

        ax_qt.set_title(
            f"Quadtree Substrate (H={ph.num_hidden}, E={ph.num_connections}, quads={len(ph.quad_rects)})",
            color=fg,
            fontsize=9.6,
            fontweight="bold",
            pad=8,
        )

        # --- Panel 3: Live 2D Decision Surface ---
        ax_dec.clear()
        ax_dec.set_facecolor(panel_bg)
        surf = preds_np[idx]
        ax_dec.contourf(xx, yy, surf, levels=np.linspace(0.0, 1.0, 21), cmap="coolwarm", alpha=0.84, extend="both")
        ax_dec.contour(xx, yy, surf, levels=[0.5], colors=["#ffffff"], linewidths=1.8, alpha=0.92)

        cls0 = y_np < 0.5
        cls1 = ~cls0
        ax_dec.scatter(x_np[cls0, 0], x_np[cls0, 1], s=26, color=cyan, edgecolors="#0b1120", lw=0.6, zorder=5)
        ax_dec.scatter(x_np[cls1, 0], x_np[cls1, 1], s=26, color=coral, edgecolors="#0b1120", lw=0.6, zorder=5)
        ax_dec.set_xlim(*xlim)
        ax_dec.set_ylim(*ylim)
        ax_dec.set_aspect("equal", adjustable="box")
        ax_dec.tick_params(colors=muted, labelsize=8)
        for spine in ax_dec.spines.values():
            spine.set_color(emerald if acc_arr[idx] >= 98.0 else "#334155")
            spine.set_linewidth(1.8 if acc_arr[idx] >= 98.0 else 1.0)
        ax_dec.set_title(
            f"Decision Boundary  |  acc={acc_arr[idx]:5.1f}%",
            color=emerald if acc_arr[idx] >= 98.0 else fg,
            fontsize=10.0,
            fontweight="bold",
            pad=8,
        )

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_hypernetworks_showcase(
    hypernet_matrices: Sequence[Any],
    hypernet_returns: Sequence[float],
    hypernet_meta: str,
    dct_matrices: Sequence[Any],
    dct_spectra: Sequence[Any],
    dct_returns: Sequence[float],
    dct_meta: str,
    dppn_images: Sequence[Any],
    dppn_psnrs: Sequence[float],
    dppn_steps: Sequence[int],
    dppn_target: Any,
    hrnn_modulations: Sequence[Any],
    hrnn_outputs: Sequence[Any],
    hrnn_mses: Sequence[float],
    output_path: str | Path,
    *,
    title: str = "MANE — Indirect Encodings & HyperNetworks on Apple Silicon Metal",
    fps: int = 10,
    dpi: int = 92,
    hold_end_frames: int = 16,
) -> Path:
    """Render a synchronized 2x2 comparison animation of all 4 indirect-encoding paradigms:
      Top-Left:     Chunked HyperNetwork (Ha et al., 2016) generated 64x64 weight matrix.
      Top-Right:    DCT Compressed Network Search (Koutnik et al., 2010) 2D IDCT weight matrix + spectrum.
      Bottom-Left:  Differentiable PPN (Fernando et al., 2016) live RGB pattern synthesis via autodiff.
      Bottom-Right: Dynamic HyperRNN (Ha et al., 2016) per-step fast-weight modulation d_h(t) & recall.
    """
    plt, animation, _, np = _require_viz_deps()

    n_frames = len(dppn_images)
    if n_frames == 0:
        raise ValueError("Animation sequences must not be empty")

    def _pick(seq, frac: float):
        idx = min(len(seq) - 1, int(round(frac * (len(seq) - 1))))
        return seq[idx], idx

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e5e7eb"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    amber = "#fb923c"

    hnet_arrs = [np.asarray(m, dtype=np.float32) for m in hypernet_matrices]
    dct_arrs = [np.asarray(m, dtype=np.float32) for m in dct_matrices]
    dct_specs = [np.asarray(s, dtype=np.float32) for s in dct_spectra]
    dppn_arrs = [np.clip(np.asarray(im, dtype=np.float32), 0.0, 1.0) for im in dppn_images]
    target_np = np.clip(np.asarray(dppn_target, dtype=np.float32), 0.0, 1.0)
    mod_arrs = [np.asarray(m, dtype=np.float32) for m in hrnn_modulations]
    out_arrs = [np.asarray(o, dtype=np.float32) for o in hrnn_outputs]

    frame_indices = list(range(n_frames)) + [n_frames - 1] * max(0, hold_end_frames)

    fig = plt.figure(figsize=(14.2, 8.9), facecolor=bg)
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.97, top=0.89, bottom=0.06, wspace=0.16, hspace=0.26)
    ax_hn = fig.add_subplot(gs[0, 0])

    gs_tr = gs[0, 1].subgridspec(1, 2, width_ratios=[3.6, 1.0], wspace=0.08)
    ax_dct = fig.add_subplot(gs_tr[0, 0])
    ax_spec = fig.add_subplot(gs_tr[0, 1])

    gs_bl = gs[1, 0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.06)
    ax_dppn = fig.add_subplot(gs_bl[0, 0])
    ax_tgt = fig.add_subplot(gs_bl[0, 1])

    gs_br = gs[1, 1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.34)
    ax_mod = fig.add_subplot(gs_br[0, 0])
    ax_rec = fig.add_subplot(gs_br[1, 0])

    fig.suptitle(title, color=fg, fontsize=13.8, fontweight="bold", y=0.965)
    rec_ylim = max(1.65, max(float(np.max(np.abs(a))) for a in out_arrs) * 1.15)
    dppn_max_step = int(dppn_steps[-1]) if len(dppn_steps) else 0

    def _draw_frame(idx: int):
        frac = idx / float(max(1, n_frames - 1))

        # --- Top-Left: Static Chunked HyperNetwork ---
        w_hn, i_hn = _pick(hnet_arrs, frac)
        r_hn = float(hypernet_returns[i_hn])
        solved_hn = r_hn >= 495.0
        vmax_hn = max(0.25, float(np.percentile(np.abs(w_hn), 98)))

        ax_hn.clear()
        ax_hn.set_facecolor(panel_bg)
        ax_hn.imshow(w_hn, cmap="coolwarm", vmin=-vmax_hn, vmax=vmax_hn, aspect="auto", interpolation="nearest")
        ax_hn.set_title(
            f"1. Chunked HyperNetwork (Ha et al., 2016)  |  {hypernet_meta}",
            color=emerald if solved_hn else fg,
            fontsize=9.8,
            fontweight="bold",
            pad=7,
        )
        ax_hn.set_xlabel("Target Layer Output Neuron (64)", color=muted, fontsize=8.2)
        ax_hn.set_ylabel("Target Layer Input Neuron (64)", color=muted, fontsize=8.2)
        ax_hn.tick_params(colors=muted, labelsize=7.5)
        for sp in ax_hn.spines.values():
            sp.set_color(emerald if solved_hn else "#334155")
            sp.set_linewidth(1.8 if solved_hn else 1.0)
        ax_hn.text(
            0.03,
            0.95,
            f"Gen {i_hn + 1:2d}/{len(hnet_arrs)}  |  CartPole: {r_hn:5.1f}/500"
            + ("  SOLVED" if solved_hn else ""),
            transform=ax_hn.transAxes,
            va="top",
            ha="left",
            color=emerald if solved_hn else fg,
            fontsize=8.3,
            fontweight="bold" if solved_hn else "normal",
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": emerald if solved_hn else "#334155", "alpha": 0.88, "pad": 3.5},
        )

        # --- Top-Right: DCT Compressed Network Search ---
        w_dct, i_dct = _pick(dct_arrs, frac)
        spec_dct = dct_specs[i_dct]
        r_dct = float(dct_returns[i_dct])
        solved_dct = r_dct >= 495.0
        vmax_dct = max(0.25, float(np.percentile(np.abs(w_dct), 98)))

        ax_dct.clear()
        ax_dct.set_facecolor(panel_bg)
        ax_dct.imshow(w_dct, cmap="coolwarm", vmin=-vmax_dct, vmax=vmax_dct, aspect="auto", interpolation="nearest")
        ax_dct.set_title(
            f"2. Compressed Network Search — 2D DCT (Koutnik et al., 2010)  |  {dct_meta}",
            color=emerald if solved_dct else fg,
            fontsize=9.4,
            fontweight="bold",
            pad=7,
        )
        ax_dct.set_xlabel("Reconstructed Weight Col (64)", color=muted, fontsize=8.2)
        ax_dct.set_ylabel("Reconstructed Weight Row (64)", color=muted, fontsize=8.2)
        ax_dct.tick_params(colors=muted, labelsize=7.5)
        for sp in ax_dct.spines.values():
            sp.set_color(emerald if solved_dct else "#334155")
            sp.set_linewidth(1.8 if solved_dct else 1.0)
        ax_dct.text(
            0.03,
            0.95,
            f"Gen {i_dct + 1:2d}/{len(dct_arrs)}  |  CartPole: {r_dct:5.1f}/500"
            + ("  SOLVED" if solved_dct else ""),
            transform=ax_dct.transAxes,
            va="top",
            ha="left",
            color=emerald if solved_dct else fg,
            fontsize=8.3,
            fontweight="bold" if solved_dct else "normal",
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": emerald if solved_dct else "#334155", "alpha": 0.88, "pad": 3.5},
        )

        ax_spec.clear()
        ax_spec.set_facecolor(panel_bg)
        s_max = max(0.25, float(np.max(np.abs(spec_dct))))
        ax_spec.imshow(spec_dct, cmap="magma", vmin=-s_max, vmax=s_max, interpolation="nearest")
        ax_spec.set_xticks([])
        ax_spec.set_yticks([])
        ax_spec.set_title("3×3 DCT\nCoeffs", color=gold, fontsize=8.2, fontweight="bold", pad=5)
        for sp in ax_spec.spines.values():
            sp.set_color(gold)
            sp.set_linewidth(1.2)

        # --- Bottom-Left: Differentiable PPN (DPPN) vs Target ---
        img_d = dppn_arrs[idx]
        psnr_d = float(dppn_psnrs[idx])
        step_d = int(dppn_steps[idx])
        crisp_d = psnr_d >= 35.0

        ax_dppn.clear()
        ax_dppn.set_facecolor(panel_bg)
        ax_dppn.imshow(img_d, origin="upper")
        ax_dppn.set_xticks([])
        ax_dppn.set_yticks([])
        ax_dppn.set_title(
            f"3. DPPN (Fernando et al., 2016)  |  {psnr_d:5.2f} dB",
            color=emerald if crisp_d else fg,
            fontsize=9.2,
            fontweight="bold",
            pad=7,
        )
        for sp in ax_dppn.spines.values():
            sp.set_color(emerald if crisp_d else "#334155")
            sp.set_linewidth(1.8 if crisp_d else 1.0)
        ax_dppn.text(
            0.04,
            0.95,
            f"Step {step_d:3d}/{dppn_max_step}",
            transform=ax_dppn.transAxes,
            va="top",
            ha="left",
            color=emerald if crisp_d else fg,
            fontsize=8.3,
            fontweight="bold" if crisp_d else "normal",
            family="monospace",
            bbox={"facecolor": bg, "edgecolor": emerald if crisp_d else "#334155", "alpha": 0.88, "pad": 3.0},
        )

        ax_tgt.clear()
        ax_tgt.set_facecolor(panel_bg)
        ax_tgt.imshow(target_np, origin="upper")
        ax_tgt.set_xticks([])
        ax_tgt.set_yticks([])
        ax_tgt.set_title("Target Emblem", color=gold, fontsize=9.2, fontweight="bold", pad=7)
        for sp in ax_tgt.spines.values():
            sp.set_color("#334155")
            sp.set_linewidth(1.0)

        # --- Bottom-Right: Dynamic HyperRNN (Fast Weights d_h(t) + Delayed Recall) ---
        mod_m, i_hr = _pick(mod_arrs, frac)  # (H, T)
        out_m = out_arrs[i_hr]               # (T, 2): col 0 = +1 cue, col 1 = -1 cue
        mse_hr = float(hrnn_mses[i_hr])
        solved_hr = mse_hr < 0.005

        ax_mod.clear()
        ax_mod.set_facecolor(panel_bg)
        ax_mod.imshow(mod_m, cmap="plasma", vmin=0.0, vmax=2.0, aspect="auto", interpolation="nearest")
        ax_mod.set_title(
            f"4. Dynamic HyperRNN (Ha et al., 2016)  |  Fast-Weight Scale d_h(t)   MSE={mse_hr:.5f}",
            color=emerald if solved_hr else fg,
            fontsize=9.2,
            fontweight="bold",
            pad=5,
        )
        ax_mod.set_ylabel("Hidden Unit", color=muted, fontsize=7.8)
        ax_mod.set_xticks(range(mod_m.shape[1]))
        ax_mod.set_xticklabels([f"t={t}" for t in range(mod_m.shape[1])], fontsize=7.5)
        ax_mod.tick_params(colors=muted, labelsize=7.5)
        for sp in ax_mod.spines.values():
            sp.set_color(emerald if solved_hr else "#334155")
            sp.set_linewidth(1.5 if solved_hr else 1.0)

        ax_rec.clear()
        ax_rec.set_facecolor(panel_bg)
        ts = np.arange(out_m.shape[0])
        ax_rec.axhline(1.0, color=cyan, lw=1.0, ls="--", alpha=0.55)
        ax_rec.axhline(-1.0, color=coral, lw=1.0, ls="--", alpha=0.55)
        ax_rec.axhline(0.0, color="#334155", lw=0.7)
        ax_rec.plot(ts, out_m[:, 0], "-o", color=cyan, lw=2.0, ms=4.5, label="cue +1 → recall")
        ax_rec.plot(ts, out_m[:, 1], "-o", color=coral, lw=2.0, ms=4.5, label="cue -1 → recall")
        ax_rec.scatter([ts[-1]], [out_m[-1, 0]], s=55, color=emerald if solved_hr else cyan, zorder=6)
        ax_rec.scatter([ts[-1]], [out_m[-1, 1]], s=55, color=emerald if solved_hr else coral, zorder=6)
        ax_rec.set_ylim(-rec_ylim, rec_ylim)
        ax_rec.set_xlim(-0.2, ts[-1] + 0.35)
        ax_rec.set_xticks(ts)
        ax_rec.set_xticklabels(["cue"] + [f"hold {t}" for t in range(1, len(ts) - 1)] + ["recall"], fontsize=7.5)
        ax_rec.set_ylabel("RNN Output", color=muted, fontsize=7.8)
        ax_rec.tick_params(colors=muted, labelsize=7.5)
        ax_rec.grid(True, color="#1e293b", lw=0.7)
        ax_rec.legend(loc="center left", facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.5, framealpha=0.85)
        for sp in ax_rec.spines.values():
            sp.set_color(emerald if solved_hr else "#334155")
            sp.set_linewidth(1.5 if solved_hr else 1.0)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_robots_showcase(
    maze_spec,
    maze_traj,
    walker_traj,
    arm_traj,
    output_path: str | Path,
    *,
    maze_label: str = "CMA-ES / ES-HyperNEAT",
    walker_label: str = "OpenAI-ES",
    arm_label: str = "OpenAI-ES / DCT",
    title: str = "MANE — Metal-Accelerated Neuroevolution Robot Environments",
    num_frames: int = 70,
    fps: int = 16,
    dpi: int = 110,
    hold_end_frames: int = 12,
) -> Path:
    """Render a 1x3 side-by-side live rollout animation of MazeRobot, PlanarWalker & OctopusArm."""
    plt, animation, _, np = _require_viz_deps()

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#f8fafc"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#fbbf24"
    violet = "#a78bfa"

    walls = np.asarray(maze_spec.walls, dtype=np.float32)
    m_poses = np.asarray(maze_traj.poses, dtype=np.float32)
    m_rays = np.asarray(maze_traj.rangefinders, dtype=np.float32)
    m_T = len(m_poses)

    w_torso = np.asarray(walker_traj.torso, dtype=np.float32)
    w_kp = np.asarray(walker_traj.keypoints, dtype=np.float32)  # (T, 6, 2)
    w_con = np.asarray(walker_traj.contacts, dtype=np.float32)  # (T, 2)
    w_T = len(w_torso)

    a_links = np.asarray(arm_traj.links, dtype=np.float32)      # (T, N+1, 2)
    a_tgt = np.asarray(arm_traj.target, dtype=np.float32)       # (2,)
    a_T = len(a_links)

    ray_angles = np.array(
        [-math.pi / 2, -math.pi / 4, -math.pi / 12, math.pi / 12, math.pi / 4, math.pi / 2],
        dtype=np.float32,
    )

    n_frames = max(2, int(num_frames))
    frame_indices = list(range(n_frames)) + [n_frames - 1] * max(0, int(hold_end_frames))

    fig, (ax_m, ax_w, ax_a) = plt.subplots(1, 3, figsize=(15.0, 5.2), facecolor=bg)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.82, bottom=0.11, wspace=0.18)
    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.95)

    def _draw_frame(idx: int):
        frac = idx / float(max(1, n_frames - 1))
        im = min(m_T - 1, int(round(frac * (m_T - 1))))
        iw = min(w_T - 1, int(round(frac * (w_T - 1))))
        ia = min(a_T - 1, int(round(frac * (a_T - 1))))

        # --- Panel 1: MazeRobot ---
        ax_m.clear()
        ax_m.set_facecolor(panel_bg)
        for seg in walls:
            ax_m.plot([seg[0], seg[2]], [seg[1], seg[3]], color="#94a3b8", lw=2.4, solid_capstyle="round")

        # Breadcrumb path
        if im > 0:
            ax_m.plot(m_poses[: im + 1, 0], m_poses[: im + 1, 1], color=cyan, lw=1.8, alpha=0.75)

        rx, ry, rth = float(m_poses[im, 0]), float(m_poses[im, 1]), float(m_poses[im, 2])
        # Laser rangefinder rays
        for r in range(6):
            dist = float(m_rays[im, r]) * float(maze_spec.sensor_range)
            ang = rth + float(ray_angles[r])
            ax_m.plot([rx, rx + dist * math.cos(ang)], [ry, ry + dist * math.sin(ang)],
                      color=gold, lw=0.9, alpha=0.55)

        # Goal beacon & robot body
        gx, gy = float(maze_spec.goal_x), float(maze_spec.goal_y)
        goal_circ = plt.Circle((gx, gy), float(maze_spec.goal_radius), facecolor=emerald, edgecolor=emerald, alpha=0.22, lw=1.5)
        ax_m.add_patch(goal_circ)
        ax_m.scatter([gx], [gy], s=55, color=emerald, marker="*", zorder=6)

        reached_now = (math.hypot(gx - rx, gy - ry) <= float(maze_spec.goal_radius) + 1e-3)
        rob_circ = plt.Circle((rx, ry), float(maze_spec.robot_radius), facecolor=emerald if reached_now else cyan, edgecolor=fg, lw=1.2, zorder=7)
        ax_m.add_patch(rob_circ)
        ax_m.plot([rx, rx + 0.042 * math.cos(rth)], [ry, ry + 0.042 * math.sin(rth)], color=fg, lw=1.8, zorder=8)

        ax_m.set_xlim(-0.04, 1.04)
        ax_m.set_ylim(-0.04, 1.04)
        ax_m.set_aspect("equal")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        st_txt = "GOAL REACHED!" if reached_now else f"Step {im:3d}/{m_T - 1}"
        ax_m.set_title(f"1. MazeRobot ({maze_label})\n{st_txt}", color=emerald if reached_now else fg, fontsize=9.6, fontweight="bold", pad=7)
        for sp in ax_m.spines.values():
            sp.set_color(emerald if reached_now else "#334155")
            sp.set_linewidth(1.8 if reached_now else 1.0)

        # --- Panel 2: PlanarWalker (scrolling camera!) ---
        ax_w.clear()
        ax_w.set_facecolor(panel_bg)
        tx, ty, tth = float(w_torso[iw, 0]), float(w_torso[iw, 1]), float(w_torso[iw, 2])
        cam_lo, cam_hi = tx - 1.65, tx + 1.85

        # Ground & distance mileposts
        ax_w.axhline(0.0, color="#64748b", lw=2.0)
        ax_w.fill_between([cam_lo, cam_hi], -0.4, 0.0, color="#0f172a")
        m_start = int(math.floor(cam_lo))
        m_end = int(math.ceil(cam_hi)) + 1
        for xm in range(m_start, m_end):
            if cam_lo + 0.12 <= xm <= cam_hi - 0.12:
                ax_w.plot([xm, xm], [-0.08, 0.0], color="#475569", lw=1.2)
                ax_w.text(xm, -0.20, f"{xm}m", ha="center", va="top", color=muted, fontsize=7.5)

        # Torso trail
        trail_lo = max(0, iw - 25)
        ax_w.plot(w_torso[trail_lo : iw + 1, 0], w_torso[trail_lo : iw + 1, 1], color=cyan, lw=1.3, alpha=0.45)

        kp = w_kp[iw]  # [hip0, knee0, foot0, hip1, knee1, foot1]
        # Rear leg (violet) & Front leg (cyan)
        ax_w.plot([kp[0, 0], kp[1, 0], kp[2, 0]], [kp[0, 1], kp[1, 1], kp[2, 1]], color=violet, lw=4.0, solid_capstyle="round", zorder=5)
        ax_w.plot([kp[3, 0], kp[4, 0], kp[5, 0]], [kp[3, 1], kp[4, 1], kp[5, 1]], color=cyan, lw=4.0, solid_capstyle="round", zorder=6)
        # Torso bar
        ax_w.plot([kp[0, 0], kp[3, 0]], [kp[0, 1], kp[3, 1]], color=fg, lw=6.5, solid_capstyle="round", zorder=7)
        # Head dot at front hip
        ax_w.scatter([kp[3, 0] + 0.12 * math.cos(tth)], [kp[3, 1] + 0.12 * math.sin(tth)], s=65, color=gold, edgecolors=bg, zorder=8)
        # Joints & foot contact sparks
        ax_w.scatter([kp[0, 0], kp[1, 0], kp[3, 0], kp[4, 0]], [kp[0, 1], kp[1, 1], kp[3, 1], kp[4, 1]], s=28, color=fg, zorder=8)
        for l_idx, f_i in ((0, 2), (1, 5)):
            in_con = float(w_con[iw, l_idx]) > 0.5
            ax_w.scatter([kp[f_i, 0]], [kp[f_i, 1]], s=65 if in_con else 30, color=emerald if in_con else coral, zorder=9)

        ax_w.set_xlim(cam_lo, cam_hi)
        ax_w.set_ylim(-0.32, 1.85)
        ax_w.set_aspect("equal")
        ax_w.set_xticks([])
        ax_w.set_yticks([])
        ax_w.set_title(f"2. PlanarWalker ({walker_label})\nDistance: {tx:5.2f} m  |  Step {iw:3d}/{w_T - 1}", color=emerald if tx > 5.0 else fg, fontsize=9.6, fontweight="bold", pad=7)
        for sp in ax_w.spines.values():
            sp.set_color(emerald if tx > 5.0 else "#334155")
            sp.set_linewidth(1.8 if tx > 5.0 else 1.0)

        # --- Panel 3: OctopusArm ---
        ax_a.clear()
        ax_a.set_facecolor(panel_bg)
        # Reachable workspace ring
        ring = plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#1e293b", lw=1.2, ls="--")
        ax_a.add_patch(ring)

        # Tip trail
        if ia > 0:
            ax_a.plot(a_links[: ia + 1, -1, 0], a_links[: ia + 1, -1, 1], color=gold, lw=1.3, alpha=0.5)

        pts = a_links[ia]  # (N+1, 2)
        n_seg = len(pts) - 1
        # Tapered tentacle segments from thick base to nimble tip
        for s_i in range(n_seg):
            lw = 6.2 * (1.0 - 0.65 * s_i / max(1, n_seg - 1))
            ax_a.plot([pts[s_i, 0], pts[s_i + 1, 0]], [pts[s_i, 1], pts[s_i + 1, 1]],
                      color=violet if s_i % 2 == 0 else cyan, lw=lw, solid_capstyle="round", zorder=5)
        ax_a.scatter(pts[:, 0], pts[:, 1], s=18, color=fg, zorder=6)
        ax_a.scatter([0.0], [0.0], s=85, color=muted, edgecolors=fg, zorder=7)

        tip_d = float(math.hypot(a_tgt[0] - pts[-1, 0], a_tgt[1] - pts[-1, 1]))
        locked = tip_d < 0.08
        tgt_ring = plt.Circle((float(a_tgt[0]), float(a_tgt[1])), 0.07, facecolor=emerald if locked else coral, edgecolor=emerald if locked else coral, alpha=0.25, lw=1.6)
        ax_a.add_patch(tgt_ring)
        ax_a.scatter([a_tgt[0]], [a_tgt[1]], s=65, color=emerald if locked else coral, marker="X", zorder=8)

        ax_a.set_xlim(-1.12, 1.12)
        ax_a.set_ylim(-1.12, 1.12)
        ax_a.set_aspect("equal")
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        ax_a.set_title(f"3. OctopusArm {n_seg}-DOF ({arm_label})\nTip Dist: {tip_d:.3f}  |  Step {ia:3d}/{a_T - 1}", color=emerald if locked else fg, fontsize=9.6, fontweight="bold", pad=7)
        for sp in ax_a.spines.values():
            sp.set_color(emerald if locked else "#334155")
            sp.set_linewidth(1.8 if locked else 1.0)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_indices, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_novelty_search_maze(
    maze_spec: Any,
    obj_history: list[dict[str, Any]],
    nov_history: list[dict[str, Any]],
    obj_best_traj: Any,
    nov_best_traj: Any,
    output_path: str | Path,
    *,
    fps: int = 12,
    dpi: int = 125,
    rollout_frames: int = 44,
    hold_end_frames: int = 16,
) -> Path:
    """Render side-by-side Lehman & Stanley (2011) Objective-Based NEAT vs. Pure Novelty Search
    on the deceptive Hard Maze, followed by a live winning-champion laser-rangefinder rollout.

    Each entry in ``obj_history`` / ``nov_history`` is a dict with keys:
      - ``gen`` (int): generation index
      - ``pop_xy`` (np.ndarray, shape (P, 2)): final robot positions of that generation
      - ``archive_xy`` (np.ndarray, shape (A, 2)): novelty archive descriptors (empty for Objective)
      - ``best_dist`` (float): best Euclidean distance to goal so far
      - ``coverage`` (float): percentage [0, 100] of visited maze grid cells
      - ``solved`` (bool): whether the goal has been reached
    """
    plt, animation, _, np = _require_viz_deps()
    import matplotlib.gridspec as gridspec

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#fbbf24"
    violet = "#a78bfa"

    walls = np.asarray(maze_spec.walls, dtype=np.float32)
    sx, sy = float(maze_spec.start_x), float(maze_spec.start_y)
    gx, gy = float(maze_spec.goal_x), float(maze_spec.goal_y)
    gr = float(maze_spec.goal_radius)
    sr = float(maze_spec.sensor_range)

    obj_poses = np.asarray(obj_best_traj.poses, dtype=np.float32)
    obj_rays = np.asarray(obj_best_traj.rangefinders, dtype=np.float32)
    nov_poses = np.asarray(nov_best_traj.poses, dtype=np.float32)
    nov_rays = np.asarray(nov_best_traj.rangefinders, dtype=np.float32)
    ray_angles = np.array([-math.pi / 2, -math.pi / 4, -math.pi / 12, math.pi / 12, math.pi / 4, math.pi / 2])

    n_evo = min(len(obj_history), len(nov_history))
    if n_evo == 0:
        raise ValueError("animate_novelty_search_maze requires non-empty history")

    # Precompute cumulative explored endpoints for Objective Search
    obj_cum_xy: list[np.ndarray] = []
    acc_obj: list[np.ndarray] = []
    for h in obj_history[:n_evo]:
        acc_obj.append(np.asarray(h["pop_xy"], dtype=np.float32))
        pts = np.concatenate(acc_obj, axis=0)
        # Keep scatter fast while preserving dense trap cluster visibility
        if len(pts) > 1800:
            step = max(1, len(pts) // 1800)
            pts = pts[::step]
        obj_cum_xy.append(pts)

    gens = np.array([h["gen"] for h in nov_history[:n_evo]], dtype=np.int32)
    obj_dists = np.array([h["best_dist"] for h in obj_history[:n_evo]], dtype=np.float32)
    nov_dists = np.array([h["best_dist"] for h in nov_history[:n_evo]], dtype=np.float32)
    obj_covs = np.array([h["coverage"] for h in obj_history[:n_evo]], dtype=np.float32)
    nov_covs = np.array([h["coverage"] for h in nov_history[:n_evo]], dtype=np.float32)

    # Build frame schedule: ("evo", idx) then ("rollout", frac) then hold final frame
    frames: list[tuple[str, float]] = [("evo", float(i)) for i in range(n_evo)]
    for k in range(rollout_frames):
        frames.append(("rollout", k / max(1, rollout_frames - 1)))
    for _ in range(hold_end_frames):
        frames.append(("rollout", 1.0))

    fig = plt.figure(figsize=(13.6, 7.8), facecolor=bg)
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[3.35, 1.35],
        hspace=0.28,
        wspace=0.18,
        left=0.05,
        right=0.97,
        top=0.83,
        bottom=0.08,
    )
    ax_obj = fig.add_subplot(gs[0, 0])
    ax_nov = fig.add_subplot(gs[0, 1])
    ax_dist = fig.add_subplot(gs[1, 0])
    ax_cov = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Novelty Search vs. Objective-Based NEAT  —  Deceptive Hard Maze (Lehman & Stanley, 2011)",
        color=fg,
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )
    subtitle_txt = fig.text(
        0.5,
        0.915,
        "",
        ha="center",
        va="center",
        color=muted,
        fontsize=9.4,
    )

    def _draw_maze_base(ax, border_col: str, border_lw: float):
        ax.clear()
        ax.set_facecolor(panel_bg)
        # Subtle deceptive trap highlight right beneath the goal
        trap_rect = plt.Rectangle(
            (0.005, 0.22),
            0.17,
            0.59,
            facecolor=coral,
            alpha=0.06,
            edgecolor="none",
            zorder=1,
        )
        ax.add_patch(trap_rect)
        ax.text(
            0.09,
            0.52,
            "TRAP",
            ha="center",
            va="center",
            color=coral,
            alpha=0.35,
            fontsize=8.0,
            fontweight="bold",
            rotation=90,
            zorder=1,
        )
        for x1, y1, x2, y2 in walls:
            ax.plot([x1, x2], [y1, y2], color="#cbd5e1", lw=2.3, solid_capstyle="round", zorder=3)
        # Goal zone & start marker
        ax.add_patch(
            plt.Circle((gx, gy), gr, facecolor=emerald, edgecolor=emerald, alpha=0.22, lw=1.6, zorder=2)
        )
        ax.scatter([gx], [gy], s=175, marker="*", color=emerald, edgecolors=bg, lw=0.8, zorder=9)
        ax.scatter([sx], [sy], s=58, color=cyan, edgecolors=bg, lw=1.0, zorder=8)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(border_col)
            sp.set_linewidth(border_lw)

    def _draw_robot_with_rays(ax, poses, rays, idx, trail_col, body_col):
        if idx > 0:
            ax.plot(poses[: idx + 1, 0], poses[: idx + 1, 1], color=trail_col, lw=2.4, alpha=0.92, zorder=6)
        rx, ry, rth = float(poses[idx, 0]), float(poses[idx, 1]), float(poses[idx, 2])
        for r_i, ang_off in enumerate(ray_angles):
            dist_r = float(rays[idx, r_i]) * sr
            ex = rx + dist_r * math.cos(rth + ang_off)
            ey = ry + dist_r * math.sin(rth + ang_off)
            ax.plot([rx, ex], [ry, ey], color=gold, lw=1.1, alpha=0.55, zorder=7)
        ax.add_patch(plt.Circle((rx, ry), 0.026, facecolor=body_col, edgecolor=bg, lw=1.2, zorder=10))
        ax.plot(
            [rx, rx + 0.042 * math.cos(rth)],
            [ry, ry + 0.042 * math.sin(rth)],
            color=bg,
            lw=2.0,
            zorder=11,
        )

    def _draw_frame(frame_spec: tuple[str, float]):
        phase, val = frame_spec
        if phase == "evo":
            idx = int(val)
            h_o = obj_history[idx]
            h_n = nov_history[idx]
            cur_gen = int(h_n["gen"])
            n_solved = bool(h_n["solved"])
            o_solved = bool(h_o["solved"])
            subtitle_txt.set_text(
                f"Phase 1: Evolution (Gen {cur_gen:3d}/{int(gens[-1])})   •   "
                f"Metal k-NN Novelty Archive: {len(h_n['archive_xy'])} behaviors   •   "
                f"Zero goal fitness used on right!"
            )

            # Left: Objective-Based NEAT
            _draw_maze_base(ax_obj, coral if not o_solved else emerald, 1.5)
            cum_o = obj_cum_xy[idx]
            if len(cum_o) > 0:
                ax_obj.scatter(cum_o[:, 0], cum_o[:, 1], s=10, color=coral, alpha=0.22, edgecolors="none", zorder=4)
            pop_o = np.asarray(h_o["pop_xy"], dtype=np.float32)
            ax_obj.scatter(pop_o[:, 0], pop_o[:, 1], s=22, color="#fda4af", edgecolors=coral, lw=0.6, alpha=0.85, zorder=5)
            ax_obj.set_title(
                f"Objective-Based NEAT (Goal Proximity)\n"
                f"Best Dist: {h_o['best_dist']:.3f}  |  Coverage: {h_o['coverage']:.0f}%  |  "
                f"{'SOLVED' if o_solved else 'TRAPPED IN CUL-DE-SAC'}",
                color=emerald if o_solved else coral,
                fontsize=9.6,
                fontweight="bold",
                pad=7,
            )

            # Right: Pure Novelty Search (NEAT)
            _draw_maze_base(ax_nov, emerald if n_solved else cyan, 2.0 if n_solved else 1.4)
            arc_n = np.asarray(h_n["archive_xy"], dtype=np.float32)
            if len(arc_n) > 0:
                age = np.linspace(0.0, 1.0, len(arc_n))
                ax_nov.scatter(
                    arc_n[:, 0],
                    arc_n[:, 1],
                    c=age,
                    cmap="cool",
                    s=26,
                    alpha=0.82,
                    edgecolors=bg,
                    linewidths=0.35,
                    zorder=4,
                )
            pop_n = np.asarray(h_n["pop_xy"], dtype=np.float32)
            ax_nov.scatter(pop_n[:, 0], pop_n[:, 1], s=20, color="#ffffff", edgecolors=cyan, lw=0.7, alpha=0.85, zorder=5)
            ax_nov.set_title(
                f"Pure Novelty Search (NEAT, k=15 Archive)\n"
                f"Best Dist: {h_n['best_dist']:.3f}  |  Coverage: {h_n['coverage']:.0f}%  |  "
                f"{'GOAL REACHED!' if n_solved else 'EXPLORING MAZE'}",
                color=emerald if n_solved else cyan,
                fontsize=9.6,
                fontweight="bold",
                pad=7,
            )
            curve_end = idx + 1
        else:
            frac = float(val)
            io = min(len(obj_poses) - 1, int(round(frac * (len(obj_poses) - 1))))
            in_ = min(len(nov_poses) - 1, int(round(frac * (len(nov_poses) - 1))))
            h_o = obj_history[n_evo - 1]
            h_n = nov_history[n_evo - 1]
            n_reached_now = bool(nov_best_traj.reached_goal) and (in_ >= len(nov_poses) - 1)
            subtitle_txt.set_text(
                f"Phase 2: Champion Rollout Replay (Step {in_:3d}/{len(nov_poses) - 1})   •   "
                f"Objective Champion Stuck in Trap vs. Novelty Champion Solving Hard Maze!"
            )

            # Left: Objective Champion stuck in trap
            _draw_maze_base(ax_obj, coral, 1.6)
            cum_o = obj_cum_xy[n_evo - 1]
            if len(cum_o) > 0:
                ax_obj.scatter(cum_o[:, 0], cum_o[:, 1], s=8, color=coral, alpha=0.14, edgecolors="none", zorder=4)
            _draw_robot_with_rays(ax_obj, obj_poses, obj_rays, io, coral, coral)
            ax_obj.set_title(
                f"Objective Champion Replay  (Step {io:3d}/{len(obj_poses) - 1})\n"
                f"Final Dist: {obj_best_traj.final_dist:.3f}  |  PERMANENTLY TRAPPED",
                color=coral,
                fontsize=9.6,
                fontweight="bold",
                pad=7,
            )

            # Right: Novelty Champion solving the maze!
            _draw_maze_base(ax_nov, emerald if n_reached_now else cyan, 2.2 if n_reached_now else 1.5)
            arc_n = np.asarray(h_n["archive_xy"], dtype=np.float32)
            if len(arc_n) > 0:
                age = np.linspace(0.0, 1.0, len(arc_n))
                ax_nov.scatter(arc_n[:, 0], arc_n[:, 1], c=age, cmap="cool", s=16, alpha=0.35, edgecolors="none", zorder=4)
            _draw_robot_with_rays(ax_nov, nov_poses, nov_rays, in_, emerald, emerald if n_reached_now else cyan)
            ax_nov.set_title(
                f"Novelty Search Champion Replay  (Step {in_:3d}/{len(nov_poses) - 1})\n"
                f"{'GOAL REACHED!' if n_reached_now else 'NAVIGATING SWITCHBACKS'}  |  Archive: {len(arc_n)} behaviors",
                color=emerald if n_reached_now else cyan,
                fontsize=9.6,
                fontweight="bold",
                pad=7,
            )
            curve_end = n_evo

        # --- Bottom-Left: Best Distance to Goal ---
        ax_dist.clear()
        ax_dist.set_facecolor(panel_bg)
        ax_dist.axhline(gr, color=emerald, lw=1.1, ls="--", alpha=0.75, label="Goal Radius (0.05)")
        ax_dist.plot(gens[:curve_end], obj_dists[:curve_end], color=coral, lw=2.3, label="Objective NEAT (trapped @ 0.115)")
        ax_dist.plot(gens[:curve_end], nov_dists[:curve_end], color=emerald, lw=2.5, label="Pure Novelty Search")
        ax_dist.set_xlim(int(gens[0]), max(int(gens[-1]), int(gens[0]) + 1))
        y_hi = max(0.20, float(max(obj_dists.max(), nov_dists.max())) * 1.45)
        ax_dist.set_ylim(0.0, min(0.95, y_hi))
        ax_dist.set_xlabel("Generation", color=muted, fontsize=8.5)
        ax_dist.set_ylabel("Best Dist to Goal", color=muted, fontsize=8.5)
        ax_dist.set_title("Best Distance to Goal (Breaking the Deceptive Cul-de-Sac Barrier)", color=fg, fontsize=9.2, fontweight="bold", pad=5)
        ax_dist.tick_params(colors=muted, labelsize=8.0)
        ax_dist.grid(True, color="#1e293b", lw=0.7)
        ax_dist.legend(loc="upper right", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        for sp in ax_dist.spines.values():
            sp.set_color("#334155")

        # --- Bottom-Right: Spatial Coverage (%) ---
        ax_cov.clear()
        ax_cov.set_facecolor(panel_bg)
        ax_cov.plot(gens[:curve_end], obj_covs[:curve_end], color=coral, lw=2.2, label="Objective NEAT")
        ax_cov.plot(gens[:curve_end], nov_covs[:curve_end], color=cyan, lw=2.4, label="Pure Novelty Search")
        ax_cov.fill_between(gens[:curve_end], nov_covs[:curve_end], color=cyan, alpha=0.14)
        ax_cov.set_xlim(int(gens[0]), max(int(gens[-1]), int(gens[0]) + 1))
        ax_cov.set_ylim(0.0, 100.0)
        ax_cov.set_xlabel("Generation", color=muted, fontsize=8.5)
        ax_cov.set_ylabel("Maze Cells Visited (%)", color=muted, fontsize=8.5)
        ax_cov.set_title("Behavioral Diversity: Maze Coverage Over Generations", color=fg, fontsize=9.2, fontweight="bold", pad=5)
        ax_cov.tick_params(colors=muted, labelsize=8.0)
        ax_cov.grid(True, color="#1e293b", lw=0.7)
        ax_cov.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=8.0)
        for sp in ax_cov.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frames, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_qd_illumination(
    nslc_history: list[dict[str, Any]],
    grid_history: list[dict[str, Any]],
    cvt_history: list[dict[str, Any]],
    obj_history: list[dict[str, Any]],
    cvt_centroids: np.ndarray,
    output_path: str | Path,
    *,
    fps: int = 12,
    dpi: int = 120,
    hold_end_frames: int = 14,
) -> Path:
    """Render side-by-side Quality-Diversity illumination animation comparing:
      1. Pareto NSLC (Lehman & Stanley, 2011) — unstructured k-NN niche archive
      2. Grid MAP-Elites (Mouret & Clune, 2015) — structured 2D behavioral heatmap
      3. CVT-MAP-Elites (Vassiliades et al., 2018) — Voronoi tessellation mosaic

    Plus a bottom strip showing live 12-DOF kinematic arm elites untangling across
    compass targets and live QD-Score curves vs. Objective GA.
    """
    plt, animation, _, np = _require_viz_deps()
    import matplotlib.gridspec as gridspec

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#fbbf24"
    violet = "#a78bfa"

    n_frames = min(len(nslc_history), len(grid_history), len(cvt_history), len(obj_history))
    if n_frames == 0:
        raise ValueError("animate_qd_illumination requires non-empty history")

    # Precompute pixel-exact Voronoi cell map & borders for CVT-MAP-Elites (zero scipy dep!)
    cents = np.asarray(cvt_centroids, dtype=np.float32)  # (C, 2) in [-1, 1]^2
    res = 160
    lin = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    gx_m, gy_m = np.meshgrid(lin, lin)  # (res, res)
    pix = np.stack([gx_m.ravel(), gy_m.ravel()], axis=1)  # (res^2, 2)
    # Chunked nearest-centroid lookup so memory stays tiny
    pix_cell = np.empty(len(pix), dtype=np.int32)
    chunk = 4096
    for s0 in range(0, len(pix), chunk):
        sub = pix[s0 : s0 + chunk]
        d2 = np.sum((sub[:, None, :] - cents[None, :, :]) ** 2, axis=-1)
        pix_cell[s0 : s0 + chunk] = np.argmin(d2, axis=1)
    vor_id = pix_cell.reshape(res, res)
    # Voronoi edge mask where adjacent pixels belong to different cells
    vor_edge = np.zeros((res, res), dtype=bool)
    vor_edge[:-1, :] |= vor_id[:-1, :] != vor_id[1:, :]
    vor_edge[:, :-1] |= vor_id[:, :-1] != vor_id[:, 1:]

    gens = np.array([h["gen"] for h in grid_history[:n_frames]], dtype=np.int32)
    obj_qds = np.array([h["qd_score"] for h in obj_history[:n_frames]], dtype=np.float32)
    nslc_qds = np.array([h["qd_score"] for h in nslc_history[:n_frames]], dtype=np.float32)
    grid_qds = np.array([h["qd_score"] for h in grid_history[:n_frames]], dtype=np.float32)
    cvt_qds = np.array([h["qd_score"] for h in cvt_history[:n_frames]], dtype=np.float32)

    cmap = plt.get_cmap("plasma").with_extremes(bad="#111827")

    # 8 compass target points inside the unit disk to visualize evolving arm elites
    probe_angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    probe_targets = np.stack([0.68 * np.cos(probe_angles), 0.68 * np.sin(probe_angles)], axis=1)
    probe_colors = [cyan, emerald, gold, violet, coral, "#60a5fa", "#f472b6", "#a3e635"]

    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end_frames

    fig = plt.figure(figsize=(14.4, 8.2), facecolor=bg)
    gs_top = gridspec.GridSpec(
        1, 3, wspace=0.14, left=0.04, right=0.96, top=0.84, bottom=0.41
    )
    gs_bot = gridspec.GridSpec(
        1, 2, wspace=0.18, left=0.05, right=0.96, top=0.33, bottom=0.08
    )
    ax_nslc = fig.add_subplot(gs_top[0, 0])
    ax_grid = fig.add_subplot(gs_top[0, 1])
    ax_cvt = fig.add_subplot(gs_top[0, 2])
    ax_arms = fig.add_subplot(gs_bot[0, 0])
    ax_qd = fig.add_subplot(gs_bot[0, 1])

    fig.suptitle(
        "MANE Quality-Diversity Illumination  —  Pareto NSLC  vs.  Grid MAP-Elites  vs.  CVT-MAP-Elites",
        color=fg,
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )
    sub_txt = fig.text(0.5, 0.916, "", ha="center", va="center", color=muted, fontsize=9.4)

    def _draw_arm_kinematics(ax, theta_vec: np.ndarray, col: str, alpha: float = 0.92):
        L = len(theta_vec)
        ang = np.cumsum(theta_vec)
        xs = np.concatenate([[0.0], np.cumsum(np.cos(ang)) / float(L)])
        ys = np.concatenate([[0.0], np.cumsum(np.sin(ang)) / float(L)])
        ax.plot(xs, ys, color=col, lw=2.2, alpha=alpha, solid_capstyle="round", zorder=5)
        ax.scatter([xs[-1]], [ys[-1]], s=34, color=col, edgecolors=bg, lw=0.7, zorder=6)

    def _draw_frame(idx: int):
        hn = nslc_history[idx]
        hg = grid_history[idx]
        hc = cvt_history[idx]
        cur_gen = int(hg["gen"])

        sub_txt.set_text(
            f"12-DOF Redundant Kinematic Arm Illumination  •  Gen {cur_gen:3d}/{int(gens[-1])}  •  "
            f"Color = Posture Smoothness exp(-std(θ)) ∈ [0, 1]  (Iso+LineDD on Metal GPU)"
        )

        # --- 1. Pareto NSLC (Unstructured Archive) ---
        ax_nslc.clear()
        ax_nslc.set_facecolor(panel_bg)
        ax_nslc.add_patch(plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#334155", lw=1.1, ls="--"))
        nd = np.asarray(hn["descriptors"], dtype=np.float32)
        nf = np.asarray(hn["fitness"], dtype=np.float32)
        if len(nd) > 0:
            ax_nslc.scatter(
                nd[:, 0], nd[:, 1], c=nf, cmap=cmap, vmin=0.25, vmax=1.0,
                s=22, edgecolors=bg, linewidths=0.25, zorder=4
            )
        ax_nslc.set_xlim(-1.05, 1.05)
        ax_nslc.set_ylim(-1.05, 1.05)
        ax_nslc.set_aspect("equal")
        ax_nslc.set_xticks([])
        ax_nslc.set_yticks([])
        ax_nslc.set_title(
            f"1. Pareto NSLC (Lehman & Stanley, 2011)\n"
            f"Niches: {len(nd):3d}  |  Local Repl: {hn['replaced']:4d}  |  QD: {hn['qd_score']:.0f}",
            color=violet, fontsize=9.3, fontweight="bold", pad=6,
        )
        for sp in ax_nslc.spines.values():
            sp.set_color(violet)
            sp.set_linewidth(1.3)

        # --- 2. Grid MAP-Elites (25x25 Heatmap) ---
        ax_grid.clear()
        ax_grid.set_facecolor(panel_bg)
        grid_f = np.asarray(hg["fitness_grid"], dtype=np.float32)
        # Transpose so x is horizontal and y is vertical
        ax_grid.imshow(
            grid_f.T, origin="lower", extent=(-1.0, 1.0, -1.0, 1.0),
            cmap=cmap, vmin=0.25, vmax=1.0, interpolation="nearest", zorder=2
        )
        ax_grid.add_patch(plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#cbd5e1", lw=1.0, ls="--", alpha=0.5, zorder=3))
        ax_grid.set_xlim(-1.05, 1.05)
        ax_grid.set_ylim(-1.05, 1.05)
        ax_grid.set_aspect("equal")
        ax_grid.set_xticks([])
        ax_grid.set_yticks([])
        ax_grid.set_title(
            f"2. Grid MAP-Elites (Mouret & Clune, 2015)\n"
            f"Filled: {hg['filled']:3d}/625  |  Mean Q: {hg['mean_q']:.3f}  |  QD: {hg['qd_score']:.0f}",
            color=emerald, fontsize=9.3, fontweight="bold", pad=6,
        )
        for sp in ax_grid.spines.values():
            sp.set_color(emerald)
            sp.set_linewidth(1.5)

        # --- 3. CVT-MAP-Elites (Voronoi Mosaic) ---
        ax_cvt.clear()
        ax_cvt.set_facecolor(panel_bg)
        cf = np.asarray(hc["elite_fitness"], dtype=np.float32)
        cocc = np.asarray(hc["occupied"], dtype=bool)
        cell_val = np.where(cocc, cf, np.nan)
        vor_img = cell_val[vor_id]
        # Darken Voronoi borders cleanly via RGB compositing
        norm_v = np.clip((vor_img - 0.25) / 0.75, 0.0, 1.0)
        rgba = cmap(norm_v)
        empty_m = np.isnan(vor_img)
        rgba[empty_m] = [15 / 255.0, 23 / 255.0, 42 / 255.0, 1.0]
        rgba[vor_edge, :3] *= 0.55
        ax_cvt.imshow(rgba, origin="lower", extent=(-1.0, 1.0, -1.0, 1.0), interpolation="nearest", zorder=2)
        ax_cvt.add_patch(plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#cbd5e1", lw=1.0, ls="--", alpha=0.5, zorder=3))
        ax_cvt.set_xlim(-1.05, 1.05)
        ax_cvt.set_ylim(-1.05, 1.05)
        ax_cvt.set_aspect("equal")
        ax_cvt.set_xticks([])
        ax_cvt.set_yticks([])
        ax_cvt.set_title(
            f"3. CVT-MAP-Elites (Vassiliades et al., 2018)\n"
            f"Voronoi: {hc['filled']:3d}/{len(cents)}  |  Mean Q: {hc['mean_q']:.3f}  |  QD: {hc['qd_score']:.0f}",
            color=cyan, fontsize=9.3, fontweight="bold", pad=6,
        )
        for sp in ax_cvt.spines.values():
            sp.set_color(cyan)
            sp.set_linewidth(1.4)

        # --- Bottom-Left: Live 12-DOF Kinematic Arm Repertoire Showcase ---
        ax_arms.clear()
        ax_arms.set_facecolor(panel_bg)
        ax_arms.add_patch(plt.Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#334155", lw=1.0, ls="--"))
        ax_arms.add_patch(plt.Circle((0.0, 0.0), 0.68, fill=False, edgecolor="#1e293b", lw=0.8, ls=":"))
        ax_arms.scatter([0.0], [0.0], s=65, color=fg, edgecolors=bg, zorder=8)

        ep_g = np.asarray(hg["elite_params"], dtype=np.float32)
        ed_g = np.asarray(hg["elite_descriptors"], dtype=np.float32)
        ef_g = np.asarray(hg["elite_fitness"], dtype=np.float32)
        if len(ed_g) > 0:
            for t_xy, col in zip(probe_targets, probe_colors):
                d2 = np.sum((ed_g - t_xy[None, :]) ** 2, axis=1)
                best_i = int(np.argmin(d2))
                if d2[best_i] < 0.06:
                    _draw_arm_kinematics(ax_arms, ep_g[best_i], col)

        ax_arms.set_xlim(-1.08, 1.08)
        ax_arms.set_ylim(-1.08, 1.08)
        ax_arms.set_aspect("equal")
        ax_arms.set_xticks([])
        ax_arms.set_yticks([])
        ax_arms.set_title(
            "Evolved 12-DOF Arm Elites (8 Compass Niches Untangling to Smooth Arcs)",
            color=fg, fontsize=9.2, fontweight="bold", pad=5,
        )
        for sp in ax_arms.spines.values():
            sp.set_color("#334155")

        # --- Bottom-Right: QD-Score Comparison Curve ---
        ax_qd.clear()
        ax_qd.set_facecolor(panel_bg)
        end_i = idx + 1
        ax_qd.plot(gens[:end_i], grid_qds[:end_i], color=emerald, lw=2.4, label="Grid MAP-Elites")
        ax_qd.plot(gens[:end_i], cvt_qds[:end_i], color=cyan, lw=2.2, label="CVT-MAP-Elites")
        ax_qd.plot(gens[:end_i], nslc_qds[:end_i], color=violet, lw=2.2, label="Pareto NSLC")
        ax_qd.plot(gens[:end_i], obj_qds[:end_i], color=coral, lw=2.0, ls="--", label="Objective GA (baseline)")
        ax_qd.set_xlim(int(gens[0]), max(int(gens[-1]), int(gens[0]) + 1))
        ax_qd.set_ylim(0.0, max(100.0, float(max(grid_qds.max(), cvt_qds.max(), nslc_qds.max())) * 1.12))
        ax_qd.set_xlabel("Generation (128 evals/gen)", color=muted, fontsize=8.5)
        ax_qd.set_ylabel("QD-Score (25×25 Grid)", color=muted, fontsize=8.5)
        ax_qd.set_title("Quality-Diversity Illumination Progress (QD-Score)", color=fg, fontsize=9.2, fontweight="bold", pad=5)
        ax_qd.tick_params(colors=muted, labelsize=8.0)
        ax_qd.grid(True, color="#1e293b", lw=0.7)
        ax_qd.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.8)
        for sp in ax_qd.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_map_elites_lineage(
    methods: list[dict[str, Any]],
    output_path: str | Path,
    *,
    title: str = "MANE MAP-Elites Lineage  —  MAP-Elites → ME-ES → CMA-ME → CMA-MAE → CMA-MEGA",
    subtitle_prefix: str = "100-D Shifted Linear Projection Sphere (Fontaine & Nikolaidis 2021 / 2023)",
    vmin: float = 0.0,
    vmax: float = 100.0,
    fps: int = 12,
    dpi: int = 120,
    hold_end_frames: int = 14,
) -> Path:
    """Render a 5-panel historical MAP-Elites lineage illumination animation.

    Each entry in ``methods`` is a dict with:
      - ``name`` (str): e.g. ``"MAP-Elites (2015)"``
      - ``color`` (str): hex accent color
      - ``history`` (list[dict]): snapshots with keys ``gen``, ``evals``, ``fitness_grid``,
        ``coverage``, ``qd_score``, ``best``
    """
    plt, animation, _, np = _require_viz_deps()
    import matplotlib.gridspec as gridspec

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"

    k = len(methods)
    if k == 0:
        raise ValueError("animate_map_elites_lineage requires at least 1 method")
    n_frames = min(len(m["history"]) for m in methods)
    if n_frames == 0:
        raise ValueError("animate_map_elites_lineage requires non-empty histories")

    cmap = plt.get_cmap("inferno").with_extremes(bad="#111827")
    evals = np.array([h["evals"] for h in methods[0]["history"][:n_frames]], dtype=np.float32) / 1000.0
    qd_curves = [np.array([h["qd_score"] for h in m["history"][:n_frames]], dtype=np.float32) / 1000.0 for m in methods]
    cov_curves = [np.array([h["coverage"] * 100.0 for h in m["history"][:n_frames]], dtype=np.float32) for m in methods]
    max_qd = max(1.0, max(float(c.max()) for c in qd_curves))

    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end_frames

    fig = plt.figure(figsize=(15.4, 7.6), facecolor=bg)
    gs_top = gridspec.GridSpec(1, k, wspace=0.14, left=0.03, right=0.97, top=0.81, bottom=0.45)
    gs_bot = gridspec.GridSpec(1, 2, wspace=0.18, left=0.06, right=0.96, top=0.35, bottom=0.09)
    top_axes = [fig.add_subplot(gs_top[0, i]) for i in range(k)]
    ax_qd = fig.add_subplot(gs_bot[0, 0])
    ax_cov = fig.add_subplot(gs_bot[0, 1])

    fig.suptitle(title, color=fg, fontsize=13.0, fontweight="bold", y=0.962)
    sub_txt = fig.text(0.5, 0.910, "", ha="center", va="center", color=muted, fontsize=9.4)

    def _draw_frame(idx: int):
        cur_k_evals = float(evals[idx])
        cur_gen = int(methods[0]["history"][idx]["gen"])
        sub_txt.set_text(
            f"{subtitle_prefix}   •   Gen {cur_gen:3d}  ({cur_k_evals:4.1f}k evals / method on Metal GPU)"
        )

        for i, m in enumerate(methods):
            ax = top_axes[i]
            h = m["history"][idx]
            col = m["color"]
            ax.clear()
            ax.set_facecolor(panel_bg)
            grid = np.asarray(h["fitness_grid"], dtype=np.float32)
            ax.imshow(
                grid.T,
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{m['name']}\nCov: {h['coverage']*100:4.1f}%  |  QD: {h['qd_score']/1000.0:4.1f}k",
                color=col,
                fontsize=8.8,
                fontweight="bold",
                pad=6,
            )
            for sp in ax.spines.values():
                sp.set_color(col)
                sp.set_linewidth(1.5)

        end_i = idx + 1
        # Bottom-Left: QD-Score
        ax_qd.clear()
        ax_qd.set_facecolor(panel_bg)
        for i, m in enumerate(methods):
            ax_qd.plot(evals[:end_i], qd_curves[i][:end_i], color=m["color"], lw=2.3, label=m["name"])
        ax_qd.set_xlim(float(evals[0]), max(float(evals[-1]), float(evals[0]) + 0.1))
        ax_qd.set_ylim(0.0, max_qd * 1.10)
        ax_qd.set_xlabel("Evaluations (×1,000)", color=muted, fontsize=8.5)
        ax_qd.set_ylabel("QD-Score (×1,000)", color=muted, fontsize=8.5)
        ax_qd.set_title("QD-Score Illumination Speed (Higher = Better)", color=fg, fontsize=9.4, fontweight="bold", pad=5)
        ax_qd.tick_params(colors=muted, labelsize=8.0)
        ax_qd.grid(True, color="#1e293b", lw=0.7)
        ax_qd.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        for sp in ax_qd.spines.values():
            sp.set_color("#334155")

        # Bottom-Right: Archive Coverage
        ax_cov.clear()
        ax_cov.set_facecolor(panel_bg)
        for i, m in enumerate(methods):
            ax_cov.plot(evals[:end_i], cov_curves[i][:end_i], color=m["color"], lw=2.3, label=m["name"])
        ax_cov.set_xlim(float(evals[0]), max(float(evals[-1]), float(evals[0]) + 0.1))
        ax_cov.set_ylim(0.0, 104.0)
        ax_cov.set_xlabel("Evaluations (×1,000)", color=muted, fontsize=8.5)
        ax_cov.set_ylabel("Archive Coverage (%)", color=muted, fontsize=8.5)
        ax_cov.set_title("Behavioral Space Coverage (% of 30×30 Grid Filled)", color=fg, fontsize=9.4, fontweight="bold", pad=5)
        ax_cov.tick_params(colors=muted, labelsize=8.0)
        ax_cov.grid(True, color="#1e293b", lw=0.7)
        ax_cov.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        for sp in ax_cov.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_deep_neuroevolution(
    dip_history: list[dict[str, Any]],
    cdn_history: list[dict[str, Any]],
    output_path: str | Path,
    *,
    fps: int = 8,
    dpi: int = 120,
    hold_end_frames: int = 12,
) -> Path:
    """Render a 2x2 Deep Neuroevolution showcase pairing:
      - Left:  **DIP** (Risi & Stanley, 2021) — live (Age vs. Fitness) NSGA-II Pareto front
               protecting upstream innovations + DIP vs. Standard GA fitness curve.
      - Right: **CoDeepNEAT** (Miikkulainen et al., 2019) — live assembled 2D CNN macro-DAG
               colored by Module Species + Validation Accuracy & Complexity curve.
    """
    plt, animation, patches, np = _require_viz_deps()
    import matplotlib.gridspec as gridspec

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#fbbf24"
    violet = "#a78bfa"
    species_palette = [cyan, violet, gold, emerald, coral, "#60a5fa", "#f472b6", "#a3e635"]

    if not dip_history or not cdn_history:
        raise ValueError("animate_deep_neuroevolution requires non-empty dip_history and cdn_history")

    n_frames = len(dip_history)
    dip_gens = np.array([h["gen"] for h in dip_history], dtype=np.int32)
    dip_best = np.array([h["dip_best"] for h in dip_history], dtype=np.float32)
    ga_best = np.array([h["ga_best"] for h in dip_history], dtype=np.float32)
    max_age_all = max(12.0, max(float(np.max(h["ages"])) if len(h["ages"]) else 1.0 for h in dip_history) * 1.1)

    cdn_gens = np.array([h["gen"] for h in cdn_history], dtype=np.int32)
    cdn_accs = np.array([h["val_acc"] * 100.0 for h in cdn_history], dtype=np.float32)
    cdn_mean_accs = np.array([h["mean_acc"] * 100.0 for h in cdn_history], dtype=np.float32)

    layer_short = {0: "Lin", 1: "Conv", 2: "DWSep", 3: "Res"}
    act_short = {0: "ReLU", 1: "GELU", 2: "SiLU", 3: "Tanh"}

    frame_ids = list(range(n_frames)) + [n_frames - 1] * hold_end_frames

    fig = plt.figure(figsize=(14.6, 8.2), facecolor=bg)
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.55, 1.0], hspace=0.32, wspace=0.20,
        left=0.06, right=0.96, top=0.84, bottom=0.08
    )
    ax_pareto = fig.add_subplot(gs[0, 0])
    ax_dag = fig.add_subplot(gs[0, 1])
    ax_dip_c = fig.add_subplot(gs[1, 0])
    ax_cdn_c = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE Deep Neuroevolution  —  DIP (Risi & Stanley, 2021)  &  CoDeepNEAT (Miikkulainen et al., 2019)",
        color=fg, fontsize=12.8, fontweight="bold", y=0.964,
    )
    sub_txt = fig.text(0.5, 0.914, "", ha="center", va="center", color=muted, fontsize=9.3)

    def _draw_dag(ax, plan_dict: dict[str, Any], gen_c: int, val_acc: float):
        ax.clear()
        ax.set_facecolor(panel_bg)
        layers = plan_dict["layers"]
        edges = plan_dict["edges"]
        L = len(layers)

        # Assign topological depth column; wrap cleanly into 2 rows when depth > 4 so boxes never overlap!
        col = [0] * L
        for u, v in edges:
            col[v] = max(col[v], col[u] + 1)
        max_col = max(1, max(col))
        by_col: dict[int, list[int]] = {}
        for i in range(L):
            by_col.setdefault(col[i], []).append(i)

        n_cols_total = max_col + 1
        two_rows = n_cols_total > 5
        cols_per_row = (n_cols_total + 1) // 2 if two_rows else n_cols_total
        bw = min(0.155, 0.72 / max(1, cols_per_row))
        bh = 0.24 if two_rows else 0.28

        coords: dict[int, tuple[float, float]] = {}
        for c_idx, ids in by_col.items():
            if two_rows:
                row = 0 if c_idx < cols_per_row else 1
                rc = c_idx if row == 0 else (c_idx - cols_per_row)
                # Snake row 1 right-to-left so the transition from row 0's end flows naturally down!
                x = (rc / max(1, cols_per_row - 1)) if row == 0 else (1.0 - rc / max(1, cols_per_row - 1))
                base_y = 0.74 if row == 0 else 0.26
                spread = 0.14
            else:
                x = c_idx / float(max_col)
                base_y = 0.50
                spread = 0.30
            m = len(ids)
            for j, nid in enumerate(ids):
                y = base_y if m == 1 else (base_y - spread + 2.0 * spread * j / float(m - 1))
                coords[nid] = (x, y)

        # Draw directed edges (curve skip connections cleanly)
        for u, v in edges:
            x0, y0 = coords[u]
            x1, y1 = coords[v]
            is_skip = (col[v] - col[u]) > 1
            rad = 0.20 if is_skip else 0.0
            arr = patches.FancyArrowPatch(
                (x0, y0), (x1, y1),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>",
                mutation_scale=10,
                lw=1.7 if is_skip else 1.4,
                color=gold if is_skip else "#94a3b8",
                alpha=0.88 if is_skip else 0.75,
                shrinkA=16, shrinkB=16,
                zorder=2,
            )
            ax.add_patch(arr)

        # Draw layer boxes colored by CoDeepNEAT Module Species
        fs = 6.3 if two_rows else 7.0
        for i, lyr in enumerate(layers):
            x, y = coords[i]
            if lyr["is_input"]:
                fc, ec, lbl = "#1e293b", cyan, "IN\n16×16"
            elif lyr["is_output"]:
                fc, ec, lbl = "#1e293b", emerald, "GAP\nHead"
            else:
                sp = int(lyr["species"])
                ec = species_palette[sp % len(species_palette)]
                fc = "#162033"
                lt = layer_short.get(int(lyr["type"]), "Blk")
                ac = act_short.get(int(lyr["act"]), "")
                lbl = f"{lt} {lyr['k']}×{lyr['k']}\nC={lyr['w']} {ac}\n[Sp {sp}]"
            box = patches.FancyBboxPatch(
                (x - bw * 0.5, y - bh * 0.5), bw, bh,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                facecolor=fc, edgecolor=ec, lw=1.7, zorder=4,
            )
            ax.add_patch(box)
            ax.text(x, y, lbl, ha="center", va="center", color=fg, fontsize=fs, fontweight="bold", zorder=5)

        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.06, 1.08)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"CoDeepNEAT Evolved 2D CNN Macro-DAG (Gen {gen_c})\n"
            f"Val Acc: {val_acc*100:5.1f}%  |  Modules: {plan_dict['num_modules']}  |  Depth: {plan_dict['depth']}  |  "
            f"Params: {plan_dict['params']:,}  |  LR: {plan_dict['lr']:.4f}",
            color=emerald if val_acc >= 0.90 else cyan, fontsize=9.0, fontweight="bold", pad=6,
        )
        for sp in ax.spines.values():
            sp.set_color(emerald if val_acc >= 0.90 else cyan)
            sp.set_linewidth(1.5)

    def _draw_frame(idx: int):
        hd = dip_history[idx]
        c_idx = min(len(cdn_history) - 1, int(round(idx * (len(cdn_history) - 1) / max(1, n_frames - 1))))
        hc = cdn_history[c_idx]

        sub_txt.set_text(
            f"DIP Gen {hd['gen']:3d}/{int(dip_gens[-1])} (Upstream Innovations: {hd['innovs']})   •   "
            f"CoDeepNEAT Gen {hc['gen']:2d}/{int(cdn_gens[-1])} "
            f"(Module Species: {hc['mod_sp']}, Blueprint Species: {hc['bp_sp']}) on Metal GPU"
        )

        # --- Top-Left: DIP NSGA-II Pareto Front (Age vs. Fitness) ---
        ax_pareto.clear()
        ax_pareto.set_facecolor(panel_bg)
        ages = np.asarray(hd["ages"], dtype=np.float32)
        fits = np.asarray(hd["fits"], dtype=np.float32)
        ranks = np.asarray(hd["ranks"], dtype=np.int32)

        dom = ranks > 0
        f0 = ranks == 0
        if np.any(dom):
            ax_pareto.scatter(ages[dom], fits[dom], s=30, color="#475569", alpha=0.65, edgecolors="none", label="Dominated", zorder=3)
        if np.any(f0):
            ord0 = np.argsort(ages[f0])
            a0, y0 = ages[f0][ord0], fits[f0][ord0]
            ax_pareto.plot(a0, y0, color=emerald, lw=2.0, ls="--", alpha=0.8, zorder=4)
            ax_pareto.scatter(a0, y0, s=62, color=cyan, edgecolors=emerald, lw=1.2, label="NSGA-II Front 0 (Protected)", zorder=5)

        ax_pareto.axvspan(-0.8, 3.5, color=cyan, alpha=0.08, zorder=1)
        ax_pareto.text(1.3, 0.94, "Innovation\nShield Zone\n(Age 0–3)", ha="center", va="top", color=cyan, fontsize=7.6, alpha=0.85)
        ax_pareto.set_xlim(-1.0, max_age_all)
        ax_pareto.set_ylim(0.0, 1.02)
        ax_pareto.set_xlabel("Upstream Encoder Age (Generations Since Mutation)", color=muted, fontsize=8.3)
        ax_pareto.set_ylabel("Coupled Task Fitness", color=muted, fontsize=8.3)
        ax_pareto.set_title(
            f"DIP NSGA-II Pareto Front (Gen {hd['gen']})\n"
            f"Front-0 Size: {int(np.sum(f0))}  |  DIP Best: {hd['dip_best']:.3f} vs GA: {hd['ga_best']:.3f}",
            color=cyan, fontsize=9.2, fontweight="bold", pad=6,
        )
        ax_pareto.tick_params(colors=muted, labelsize=8.0)
        ax_pareto.grid(True, color="#1e293b", lw=0.7)
        ax_pareto.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        for sp in ax_pareto.spines.values():
            sp.set_color(cyan)
            sp.set_linewidth(1.4)

        # --- Top-Right: CoDeepNEAT Macro-DAG ---
        _draw_dag(ax_dag, hc["best_plan"], int(hc["gen"]), float(hc["val_acc"]))

        # --- Bottom-Left: DIP vs Standard GA Credit-Assignment Curve ---
        ax_dip_c.clear()
        ax_dip_c.set_facecolor(panel_bg)
        end_d = idx + 1
        ax_dip_c.plot(dip_gens[:end_d], dip_best[:end_d], color=emerald, lw=2.5, label="DIP (NSGA-II Age Protection)")
        ax_dip_c.plot(dip_gens[:end_d], ga_best[:end_d], color=coral, lw=2.2, ls="--", label="Standard GA (No Protection)")
        ax_dip_c.fill_between(dip_gens[:end_d], ga_best[:end_d], dip_best[:end_d], color=emerald, alpha=0.12)
        ax_dip_c.set_xlim(int(dip_gens[0]), max(int(dip_gens[-1]), int(dip_gens[0]) + 1))
        ax_dip_c.set_ylim(0.0, max(0.65, float(dip_best.max()) * 1.15))
        ax_dip_c.set_xlabel("Generation", color=muted, fontsize=8.3)
        ax_dip_c.set_ylabel("Best End-to-End Fitness", color=muted, fontsize=8.3)
        ax_dip_c.set_title("Coupled Encoder → Controller Credit Assignment", color=fg, fontsize=9.2, fontweight="bold", pad=5)
        ax_dip_c.tick_params(colors=muted, labelsize=8.0)
        ax_dip_c.grid(True, color="#1e293b", lw=0.7)
        ax_dip_c.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.8)
        for sp in ax_dip_c.spines.values():
            sp.set_color("#334155")

        # --- Bottom-Right: CoDeepNEAT 2D CNN NAS Progress ---
        ax_cdn_c.clear()
        ax_cdn_c.set_facecolor(panel_bg)
        end_c = c_idx + 1
        ax_cdn_c.plot(cdn_gens[:end_c], cdn_accs[:end_c], color=emerald, lw=2.5, marker="o", ms=4.5, label="Best Evolved CNN Val Acc (%)")
        ax_cdn_c.plot(cdn_gens[:end_c], cdn_mean_accs[:end_c], color=violet, lw=2.0, ls="--", marker="s", ms=3.5, label="Population Mean Val Acc (%)")
        ax_cdn_c.set_xlim(int(cdn_gens[0]), max(int(cdn_gens[-1]), int(cdn_gens[0]) + 1))
        ax_cdn_c.set_ylim(20.0, 105.0)
        ax_cdn_c.set_xlabel("CoDeepNEAT Generation", color=muted, fontsize=8.3)
        ax_cdn_c.set_ylabel("Validation Accuracy (%)", color=muted, fontsize=8.3)
        ax_cdn_c.set_title("CoDeepNEAT 2D CNN Architecture Search (4-Class Textures)", color=fg, fontsize=9.2, fontweight="bold", pad=5)
        ax_cdn_c.tick_params(colors=muted, labelsize=8.0)
        ax_cdn_c.grid(True, color="#1e293b", lw=0.7)
        ax_cdn_c.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.8)
        for sp in ax_cdn_c.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_rtneat_arena(
    history: list[dict[str, Any]],
    output_path: str | Path,
    *,
    flip_tick: int = 1500,
    fps: int = 16,
    dpi: int = 120,
    hold_end_frames: int = 12,
) -> Path:
    """Render a NERO-style live rtNEAT real-time evolution animation showing:
      - Left:  Live 2D arena with P agents colored by NEAT Species, moving Beacon & Hazard,
               and golden hot-swap birth rings whenever rtNEAT replaces 1 agent.
      - Right: Live Mean Distance to Beacon (showing continuous adaptation across a mid-run
               reward slider flip!) & cumulative single-agent replacements + species count.
    """
    plt, animation, _, np = _require_viz_deps()
    import matplotlib.gridspec as gridspec

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#fbbf24"
    violet = "#a78bfa"
    sp_pal = [cyan, emerald, violet, gold, "#60a5fa", "#f472b6", "#a3e635", "#fb923c"]

    if not history:
        raise ValueError("animate_rtneat_arena requires non-empty history")

    n_f = len(history)
    ticks = np.array([h["tick"] for h in history], dtype=np.int32)
    bdists = np.array([h["mean_beacon_dist"] for h in history], dtype=np.float32)
    reps = np.array([h["replacements"] for h in history], dtype=np.int32)
    nsps = np.array([h["num_species"] for h in history], dtype=np.int32)

    frame_ids = list(range(n_f)) + [n_f - 1] * hold_end_frames

    fig = plt.figure(figsize=(14.0, 6.8), facecolor=bg)
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.20,
        left=0.04, right=0.96, top=0.84, bottom=0.09
    )
    ax_ar = fig.add_subplot(gs[:, 0])
    ax_dist = fig.add_subplot(gs[0, 1])
    ax_rep = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "MANE rtNEAT  —  Real-Time Neuroevolution in a Live NERO Arena (Stanley et al., 2005)",
        color=fg, fontsize=12.8, fontweight="bold", y=0.962,
    )
    sub_txt = fig.text(0.5, 0.908, "", ha="center", va="center", color=muted, fontsize=9.3)

    def _draw_frame(idx: int):
        h = history[idx]
        cur_t = int(h["tick"])
        phase2 = cur_t >= flip_tick
        phase_lbl = "PHASE 2: EVADE BEACON (Reward Flipped Live!)" if phase2 else "PHASE 1: APPROACH & SWARM BEACON"
        phase_col = coral if phase2 else emerald

        sub_txt.set_text(
            f"Live Tick {cur_t:4d}/{int(ticks[-1])}   •   {phase_lbl}   •   "
            f"Single-Agent Hot-Swaps: {int(h['replacements'])}   •   Live Species: {int(h['num_species'])}"
        )

        # --- Left: Live Arena ---
        ax_ar.clear()
        ax_ar.set_facecolor(panel_bg)
        ax_ar.axhline(0.0, color="#1e293b", lw=0.7)
        ax_ar.axvline(0.0, color="#1e293b", lw=0.7)

        bx, by = float(h["beacon"][0]), float(h["beacon"][1])
        hx, hy = float(h["hazard"][0]), float(h["hazard"][1])

        # Hazard zone (coral) & Beacon zone (emerald or coral repel ring in phase 2)
        ax_ar.add_patch(plt.Circle((hx, hy), 0.22, facecolor=coral, edgecolor=coral, alpha=0.14, lw=1.2, ls="--", zorder=2))
        ax_ar.scatter([hx], [hy], s=140, marker="X", color=coral, edgecolors=bg, lw=0.9, zorder=7)
        ax_ar.add_patch(plt.Circle((bx, by), 0.24, facecolor=phase_col, edgecolor=phase_col, alpha=0.16, lw=1.4, zorder=2))
        ax_ar.scatter([bx], [by], s=210, marker="*", color=gold if not phase2 else coral, edgecolors=bg, lw=0.9, zorder=8)

        pos = np.asarray(h["pos"], dtype=np.float32)
        hdg = np.asarray(h["heading"], dtype=np.float32)
        sids = np.asarray(h["species_ids"], dtype=np.int32)
        ages = np.asarray(h["ages"], dtype=np.int32)

        for i in range(len(pos)):
            x, y, th = float(pos[i, 0]), float(pos[i, 1]), float(hdg[i])
            col = sp_pal[int(sids[i]) % len(sp_pal)]
            # Highlight freshly hot-swapped rtNEAT offspring (age < 35) with golden halo
            if int(ages[i]) < 35:
                ax_ar.add_patch(plt.Circle((x, y), 0.065, fill=False, edgecolor=gold, lw=1.6, alpha=0.85, zorder=5))
            ax_ar.scatter([x], [y], s=58, color=col, edgecolors=bg, lw=0.8, zorder=6)
            ax_ar.plot([x, x + 0.065 * math.cos(th)], [y, y + 0.065 * math.sin(th)], color=fg, lw=1.4, zorder=7)

        ax_ar.set_xlim(-1.04, 1.04)
        ax_ar.set_ylim(-1.04, 1.04)
        ax_ar.set_aspect("equal")
        ax_ar.set_xticks([])
        ax_ar.set_yticks([])
        ax_ar.set_title(
            f"Live Squad ({len(pos)} Agents, Colored by Species)\n{phase_lbl}",
            color=phase_col, fontsize=9.6, fontweight="bold", pad=6,
        )
        for sp in ax_ar.spines.values():
            sp.set_color(phase_col)
            sp.set_linewidth(1.6)

        # --- Top-Right: Mean Distance to Beacon ---
        end_i = idx + 1
        ax_dist.clear()
        ax_dist.set_facecolor(panel_bg)
        ax_dist.axvline(flip_tick, color=gold, lw=1.6, ls="--", alpha=0.85)
        ax_dist.text(flip_tick + 30, 1.38, "Live Flip:\nApproach → Evade", color=gold, fontsize=7.8, fontweight="bold", va="top")
        ax_dist.plot(ticks[:end_i], bdists[:end_i], color=cyan, lw=2.3)
        ax_dist.fill_between(ticks[:end_i], bdists[:end_i], color=cyan, alpha=0.14)
        ax_dist.set_xlim(int(ticks[0]), max(int(ticks[-1]), int(ticks[0]) + 1))
        ax_dist.set_ylim(0.0, 1.50)
        ax_dist.set_xlabel("Simulation Tick", color=muted, fontsize=8.3)
        ax_dist.set_ylabel("Mean Dist to Beacon", color=muted, fontsize=8.3)
        ax_dist.set_title("Real-Time Behavioral Adaptation (Zero Population Resets!)", color=fg, fontsize=9.3, fontweight="bold", pad=5)
        ax_dist.tick_params(colors=muted, labelsize=8.0)
        ax_dist.grid(True, color="#1e293b", lw=0.7)
        for sp in ax_dist.spines.values():
            sp.set_color("#334155")

        # --- Bottom-Right: Cumulative Replacements & Species ---
        ax_rep.clear()
        ax_rep.set_facecolor(panel_bg)
        ax_rep.axvline(flip_tick, color=gold, lw=1.4, ls="--", alpha=0.7)
        ax_rep.plot(ticks[:end_i], reps[:end_i], color=emerald, lw=2.2, label="Cumulative Hot-Swaps")
        ax_rep.set_xlim(int(ticks[0]), max(int(ticks[-1]), int(ticks[0]) + 1))
        ax_rep.set_ylim(0, max(10, int(reps.max()) * 1.12))
        ax_rep.set_xlabel("Simulation Tick", color=muted, fontsize=8.3)
        ax_rep.set_ylabel("Total Replacements", color=emerald, fontsize=8.3)
        ax_rep.set_title(f"Steady-State rtNEAT Turnover  (Active Species: {int(nsps[idx])})", color=fg, fontsize=9.3, fontweight="bold", pad=5)
        ax_rep.tick_params(colors=muted, labelsize=8.0)
        ax_rep.grid(True, color="#1e293b", lw=0.7)
        ax_rep.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.8)
        for sp in ax_rep.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw_frame, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_cppn_3d_gallery(
    meshes: list[Any],
    labels: list[str],
    output_path: str | Path,
    *,
    title: str = "MANE Interactive 3D CPPN Evolution — Evolved Watertight 3D Artifacts (EndlessForms)",
    num_frames: int = 36,
    fps: int = 12,
    dpi: int = 115,
) -> Path:
    """Render a rotating 2x3 Phong-shaded gallery of 3D CPPN ``Mesh3D`` artifacts."""
    plt, animation, _, np = _require_viz_deps()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    bg = "#0b1120"
    panel_bg = "#0f172a"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"

    k = min(6, len(meshes))
    if k == 0:
        raise ValueError("animate_cppn_3d_gallery requires at least 1 mesh")

    # Precompute ALL triangles, face normals, and vibrant base face colors (never drop faces!)
    precomp = []
    for i in range(k):
        m = meshes[i]
        v = np.asarray(m.vertices, dtype=np.float32)
        c = np.asarray(m.colors, dtype=np.float32)
        f = np.asarray(m.faces, dtype=np.int32)
        tris = v[f]  # (F, 3, 3)
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        fn = np.cross(e1, e2)
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        fcol = np.mean(c[f], axis=1)  # (F, 3)
        # Gently boost color vibrancy & lift very dark CPPN regions so 3D form pops cleanly
        fcol = np.clip(0.18 + 0.82 * fcol, 0.0, 1.0)
        precomp.append((tris, fn, fcol, int(m.num_faces)))

    rows = 1 if k <= 3 else 2
    cols = min(3, k)
    fig = plt.figure(figsize=(4.4 * cols, 4.1 * rows + 0.9), facecolor=bg)
    axes = [fig.add_subplot(rows, cols, i + 1, projection="3d") for i in range(k)]
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.08, hspace=0.18)
    fig.suptitle(title, color=fg, fontsize=12.4, fontweight="bold", y=0.955)
    fig.text(
        0.5, 0.902,
        "Single-Dispatch Metal 3D CPPN Volumetric Rendering + Watertight Marching Tetrahedra (.obj / .stl Export)",
        ha="center", va="center", color=muted, fontsize=9.2,
    )

    def _draw_frame(fi: int):
        azim = -60.0 + (360.0 * fi / float(max(1, num_frames)))
        rad = math.radians(azim)
        # Key directional light + soft cool rim light + subtle specular highlight
        key_l = np.array([math.cos(rad + 0.55) * 0.70, math.sin(rad + 0.55) * 0.70, 0.58], dtype=np.float32)
        key_l /= np.linalg.norm(key_l)
        rim_l = np.array([-math.cos(rad - 0.4) * 0.8, -math.sin(rad - 0.4) * 0.8, 0.35], dtype=np.float32)
        rim_l /= np.linalg.norm(rim_l)
        view_v = np.array([math.cos(rad) * 0.92, math.sin(rad) * 0.92, 0.38], dtype=np.float32)
        view_v /= np.linalg.norm(view_v)
        half_v = key_l + view_v
        half_v /= np.linalg.norm(half_v)

        for i, ax in enumerate(axes):
            tris, fn, fcol, n_faces = precomp[i]
            ax.clear()
            ax.set_facecolor(panel_bg)
            diff = np.clip(fn @ key_l, 0.0, 1.0)
            rim = np.clip(fn @ rim_l, 0.0, 1.0)
            spec = np.power(np.clip(fn @ half_v, 0.0, 1.0), 18.0) * 0.24
            lit_rgb = fcol * (0.28 + 0.72 * diff[:, None]) + rim[:, None] * np.array([0.07, 0.14, 0.22], dtype=np.float32) + spec[:, None]
            rgba = np.concatenate([np.clip(lit_rgb, 0.0, 1.0), np.ones((len(fcol), 1), dtype=np.float32)], axis=1)
            poly = Poly3DCollection(tris, facecolors=rgba, edgecolors=rgba, linewidths=0.14)
            ax.add_collection3d(poly)
            ax.set_xlim(-0.98, 0.98)
            ax.set_ylim(-0.98, 0.98)
            ax.set_zlim(-0.98, 0.98)
            ax.set_axis_off()
            ax.view_init(elev=22.0, azim=azim)
            ax.set_title(f"{labels[i]}\n({n_faces:,} tris)", color=cyan, fontsize=9.0, fontweight="bold", pad=2)

    anim = animation.FuncAnimation(fig, _draw_frame, frames=range(num_frames), blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_nca_family(
    nca_traj: list[np.ndarray],
    nca_target: np.ndarray,
    nca_damage_step: int,
    caneat_traj: list[np.ndarray],
    caneat_label: str,
    hypernca_grids: list[np.ndarray],
    hypernca_weights: list[np.ndarray],
    hypernca_fitness: float,
    output_path: str | Path,
    *,
    title: str = "MANE Cellular Morphogenesis — Growing NCA, CA-NEAT & HyperNCA on Metal GPU",
    fps: int = 10,
    dpi: int = 115,
) -> Path:
    """Render a 3-panel animation showcasing Growing Self-Repairing NCA, CA-NEAT, and HyperNCA."""
    plt, animation, _, np = _require_viz_deps()

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"

    n_frames = len(nca_traj)
    if n_frames == 0:
        raise ValueError("nca_traj must not be empty")

    # Precompute NCA MSE curve across growth -> circular damage -> self-repair
    nca_mses = [float(np.mean((g[:, :, :4] - nca_target) ** 2)) for g in nca_traj]

    fig = plt.figure(figsize=(15.4, 6.5), facecolor=bg)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.4, 1.0], left=0.04, right=0.97, top=0.79, bottom=0.08, wspace=0.18, hspace=0.30)
    ax_nca = fig.add_subplot(gs[0, 0])
    ax_nca_loss = fig.add_subplot(gs[1, 0])
    ax_ca = fig.add_subplot(gs[0, 1])
    ax_ca_info = fig.add_subplot(gs[1, 1])
    ax_hsub = fig.add_subplot(gs[0, 2])
    ax_hw = fig.add_subplot(gs[1, 2])

    fig.suptitle(title, color=fg, fontsize=13.2, fontweight="bold", y=0.955)
    sub_txt = fig.text(0.5, 0.902, "", ha="center", va="center", color=muted, fontsize=9.4)

    def _to_rgb(g: np.ndarray) -> np.ndarray:
        if g.shape[-1] >= 4:
            rgb = np.clip(g[:, :, :3], 0.0, 1.0)
            a = np.clip(g[:, :, 3:4], 0.0, 1.0)
            # Composite over dark slate background
            bg_col = np.array([[[15 / 255.0, 23 / 255.0, 42 / 255.0]]], dtype=np.float32)
            return rgb * a + bg_col * (1.0 - a)
        return np.clip(0.5 + 0.5 * np.tanh(g[:, :, :3]), 0.0, 1.0)

    frame_ids = list(range(n_frames)) + [n_frames - 1] * 10

    def _draw(fi: int):
        ca_i = min(len(caneat_traj) - 1, int(round(fi * (len(caneat_traj) - 1) / max(1, n_frames - 1))))
        hn_i = min(len(hypernca_grids) - 1, int(round(fi * (len(hypernca_grids) - 1) / max(1, n_frames - 1))))

        phase = "PHASE 1: GROWING FROM 1 SEED CELL" if fi < nca_damage_step else (
            "DAMAGE BLAST!" if fi == nca_damage_step else "PHASE 2: SELF-REPAIR REGENERATION"
        )
        sub_txt.set_text(f"Developmental Step {fi}/{n_frames - 1}  •  {phase}  •  HyperNCA CartPole Score: {hypernca_fitness:.0f}/500")

        # --- Panel 1: Growing & Self-Repairing NCA ---
        ax_nca.clear()
        ax_nca.imshow(_to_rgb(nca_traj[fi]), interpolation="nearest")
        ax_nca.set_xticks([]); ax_nca.set_yticks([])
        c_border = coral if nca_damage_step <= fi <= nca_damage_step + 2 else emerald
        ax_nca.set_title(
            f"Growing NCA (Mordvintsev et al., 2020)\nMSE = {nca_mses[fi]:.4f}",
            color=c_border, fontsize=9.8, fontweight="bold", pad=6,
        )
        for sp in ax_nca.spines.values():
            sp.set_color(c_border); sp.set_linewidth(1.8)

        ax_nca_loss.clear()
        ax_nca_loss.set_facecolor(panel_bg)
        ax_nca_loss.axvline(nca_damage_step, color=coral, ls="--", lw=1.4, alpha=0.9)
        ax_nca_loss.plot(range(fi + 1), nca_mses[: fi + 1], color=emerald, lw=2.0)
        ax_nca_loss.set_xlim(0, n_frames - 1)
        ax_nca_loss.set_ylim(0, max(0.05, max(nca_mses) * 1.15))
        ax_nca_loss.set_xlabel("NCA Step", color=muted, fontsize=8.0)
        ax_nca_loss.set_ylabel("RGBA MSE", color=muted, fontsize=8.0)
        ax_nca_loss.text(nca_damage_step + 0.8, max(nca_mses) * 0.92, "Damage!", color=coral, fontsize=7.6, fontweight="bold")
        ax_nca_loss.tick_params(colors=muted, labelsize=7.5)
        ax_nca_loss.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_nca_loss.spines.values(): sp.set_color("#334155")

        # --- Panel 2: CA-NEAT Evolved Cellular Automaton ---
        ax_ca.clear()
        ax_ca.imshow(_to_rgb(caneat_traj[ca_i]), interpolation="nearest")
        ax_ca.set_xticks([]); ax_ca.set_yticks([])
        ax_ca.set_title(f"CA-NEAT Evolved Local Rule\n{caneat_label}", color=cyan, fontsize=9.8, fontweight="bold", pad=6)
        for sp in ax_ca.spines.values():
            sp.set_color(cyan); sp.set_linewidth(1.5)

        ax_ca_info.clear()
        ax_ca_info.set_facecolor(panel_bg)
        # Plot per-channel mean activation over CA-NEAT steps
        ch_means = np.array([g.mean(axis=(0, 1))[:4] for g in caneat_traj[: ca_i + 1]])
        for ci, (col_c, lbl) in enumerate(zip([coral, emerald, cyan, gold], ["R", "G", "B", "A"])):
            if ci < ch_means.shape[1]:
                ax_ca_info.plot(range(ca_i + 1), ch_means[:, ci], color=col_c, lw=1.7, label=lbl)
        ax_ca_info.set_xlim(0, max(1, len(caneat_traj) - 1))
        ax_ca_info.set_ylim(-0.2, 1.2)
        ax_ca_info.set_xlabel("CA-NEAT Step", color=muted, fontsize=8.0)
        ax_ca_info.set_ylabel("Mean Ch", color=muted, fontsize=8.0)
        ax_ca_info.legend(loc="upper left", ncol=4, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.0, handlelength=1.0)
        ax_ca_info.tick_params(colors=muted, labelsize=7.5)
        ax_ca_info.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_ca_info.spines.values(): sp.set_color("#334155")

        # --- Panel 3: HyperNCA Developmental Substrate -> Policy Weights ---
        ax_hsub.clear()
        sg = hypernca_grids[hn_i]
        # Visualize first 3 morphogen channels smoothly mapped to RGB
        sub_rgb = np.clip(0.5 + 0.5 * np.tanh(sg[:, :, :3]), 0.0, 1.0)
        ax_hsub.imshow(sub_rgb, interpolation="nearest")
        ax_hsub.set_xticks([]); ax_hsub.set_yticks([])
        ax_hsub.set_title(
            f"HyperNCA Morphogenetic Substrate\nDev Step {hn_i}/{len(hypernca_grids) - 1} ({sg.shape[0]}x{sg.shape[1]}x{sg.shape[2]})",
            color=gold, fontsize=9.8, fontweight="bold", pad=6,
        )
        for sp in ax_hsub.spines.values():
            sp.set_color(gold); sp.set_linewidth(1.5)

        ax_hw.clear()
        w_vec = hypernca_weights[hn_i]
        cols_w = 16
        rows_w = max(1, (len(w_vec) + cols_w - 1) // cols_w)
        pad_w = np.zeros(rows_w * cols_w, dtype=np.float32)
        pad_w[: len(w_vec)] = w_vec
        w_mat = pad_w.reshape(rows_w, cols_w)
        vmax = max(0.5, float(np.percentile(np.abs(hypernca_weights[-1]), 98)))
        ax_hw.imshow(w_mat, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
        ax_hw.set_xticks([]); ax_hw.set_yticks([])
        ax_hw.set_xlabel(f"Decoded MLP Weights ({len(w_vec)} params)", color=muted, fontsize=8.0)
        for sp in ax_hw.spines.values(): sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_ndp_family(
    gca_traj: list[np.ndarray],
    gca_adj: np.ndarray,
    ndp_snaps: list[tuple[np.ndarray, np.ndarray, int]],
    ndp_io: tuple[int, int],
    lifelong_weights: list[np.ndarray],
    lifelong_acc: list[float],
    lifelong_flip_tick: int,
    output_path: str | Path,
    *,
    title: str = "MANE Developmental Graphs — GCA, NDP Mitosis & Lifelong Hebbian NDP",
    fps: int = 8,
    dpi: int = 115,
) -> Path:
    """Render a 3-panel animation showcasing GCA message passing, NDP cellular mitosis, and Lifelong NDP."""
    plt, animation, _, np = _require_viz_deps()

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    violet = "#a78bfa"

    n_frames = max(len(gca_traj), len(lifelong_weights))
    n_gca = gca_adj.shape[0]
    gca_ang = np.linspace(0, 2 * np.pi, n_gca, endpoint=False)
    gca_xy = np.stack([np.cos(gca_ang), np.sin(gca_ang)], axis=1)

    n_in, n_out = ndp_io
    n_max = ndp_snaps[-1][0].shape[0]
    # Fixed deterministic circular-layered layout for NDP nodes so mitosis spawns smoothly into place!
    ndp_xy = np.zeros((n_max, 2), dtype=np.float32)
    for i in range(n_max):
        if i < n_in:
            y = np.linspace(-0.6, 0.6, max(1, n_in))[i] if n_in > 1 else 0.0
            ndp_xy[i] = [-0.88, y]
        elif i < n_in + n_out:
            j = i - n_in
            y = np.linspace(-0.5, 0.5, max(1, n_out))[j] if n_out > 1 else 0.0
            ndp_xy[i] = [0.88, y]
        else:
            k = i - (n_in + n_out)
            m_hid = max(1, n_max - n_in - n_out)
            ang = 2 * np.pi * k / m_hid + 0.35
            rad = 0.42 + 0.16 * (k % 2)
            ndp_xy[i] = [rad * np.cos(ang) * 0.85, rad * np.sin(ang) * 1.15]

    fig = plt.figure(figsize=(15.4, 6.5), facecolor=bg)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.4, 1.0], left=0.04, right=0.97, top=0.79, bottom=0.08, wspace=0.20, hspace=0.30)
    ax_gca = fig.add_subplot(gs[0, 0])
    ax_gca_w = fig.add_subplot(gs[1, 0])
    ax_ndp = fig.add_subplot(gs[0, 1])
    ax_ndp_n = fig.add_subplot(gs[1, 1])
    ax_ln_w = fig.add_subplot(gs[0, 2])
    ax_ln_a = fig.add_subplot(gs[1, 2])

    fig.suptitle(title, color=fg, fontsize=13.2, fontweight="bold", y=0.955)
    sub_txt = fig.text(0.5, 0.902, "", ha="center", va="center", color=muted, fontsize=9.4)

    ndp_counts_curve = [s[2] for s in ndp_snaps]
    vmax_ln = max(0.5, max(float(np.max(np.abs(w))) for w in lifelong_weights))
    frame_ids = list(range(n_frames)) + [n_frames - 1] * 8

    def _draw(fi: int):
        gi = min(len(gca_traj) - 1, int(round(fi * (len(gca_traj) - 1) / max(1, n_frames - 1))))
        ni = min(len(ndp_snaps) - 1, int(round(fi * (len(ndp_snaps) - 1) / max(1, n_frames - 1))))
        li = min(len(lifelong_weights) - 1, fi)

        phase_l = "PHASE 1 (+cue)" if li < lifelong_flip_tick else "PHASE 2 (-cue INVERTED!)"
        sub_txt.set_text(
            f"GCA Step {gi}/{len(gca_traj)-1}  •  NDP Mitosis Step {ni}/{len(ndp_snaps)-1} ({ndp_snaps[ni][2]} live cells)  •  Lifelong Tick {li}/{len(lifelong_weights)-1} [{phase_l}]"
        )

        # --- Panel 1: GCA Ring Graph Message Passing ---
        ax_gca.clear()
        ax_gca.set_facecolor(panel_bg)
        for u in range(n_gca):
            for v in range(u + 1, n_gca):
                if gca_adj[u, v] > 0:
                    ax_gca.plot([gca_xy[u, 0], gca_xy[v, 0]], [gca_xy[u, 1], gca_xy[v, 1]], color="#334155", lw=1.1, zorder=1)
        st = gca_traj[gi]
        cols_g = np.clip(0.5 + 0.5 * st[:, :3], 0.0, 1.0)
        ax_gca.scatter(gca_xy[:, 0], gca_xy[:, 1], s=190, c=cols_g, edgecolors=fg, lw=1.2, zorder=3)
        ax_gca.set_xlim(-1.28, 1.28); ax_gca.set_ylim(-1.28, 1.28)
        ax_gca.set_aspect("equal"); ax_gca.set_xticks([]); ax_gca.set_yticks([])
        ax_gca.set_title("GCA (Grattarola et al., 2021)\nHarmonic Wave via Local Messages", color=cyan, fontsize=9.8, fontweight="bold", pad=6)
        for sp in ax_gca.spines.values(): sp.set_color(cyan); sp.set_linewidth(1.5)

        ax_gca_w.clear()
        ax_gca_w.set_facecolor(panel_bg)
        ax_gca_w.plot(range(n_gca), st[:, 0], color=cyan, lw=2.0, label="ch0 (cos)")
        ax_gca_w.plot(range(n_gca), st[:, 1], color=emerald, lw=2.0, label="ch1 (sin)")
        ax_gca_w.set_xlim(0, n_gca - 1); ax_gca_w.set_ylim(-1.35, 1.35)
        ax_gca_w.set_xlabel("Ring Node Index", color=muted, fontsize=8.0)
        ax_gca_w.set_ylabel("State", color=muted, fontsize=8.0)
        ax_gca_w.legend(loc="upper right", ncol=2, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.0)
        ax_gca_w.tick_params(colors=muted, labelsize=7.5)
        ax_gca_w.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_gca_w.spines.values(): sp.set_color("#334155")

        # --- Panel 2: NDP Cellular Mitosis Growth ---
        ax_ndp.clear()
        ax_ndp.set_facecolor(panel_bg)
        w_n, m_n, n_live = ndp_snaps[ni]
        live_idx = np.where(m_n > 0.5)[0]
        for u in live_idx:
            for v in live_idx:
                wv = float(w_n[u, v])
                if abs(wv) > 0.08:
                    ec = emerald if wv > 0 else coral
                    lw = min(2.4, 0.4 + 1.1 * abs(wv))
                    ax_ndp.plot([ndp_xy[u, 0], ndp_xy[v, 0]], [ndp_xy[u, 1], ndp_xy[v, 1]], color=ec, lw=lw, alpha=0.55, zorder=1)
        for u in live_idx:
            nc = cyan if u < n_in else (gold if u < n_in + n_out else violet)
            ax_ndp.scatter([ndp_xy[u, 0]], [ndp_xy[u, 1]], s=165, color=nc, edgecolors=fg, lw=1.2, zorder=3)
            lbl = f"I{u}" if u < n_in else (f"O{u-n_in}" if u < n_in + n_out else f"H{u-n_in-n_out}")
            ax_ndp.text(ndp_xy[u, 0], ndp_xy[u, 1], lbl, color=bg, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)
        ax_ndp.set_xlim(-1.12, 1.12); ax_ndp.set_ylim(-0.98, 0.98)
        ax_ndp.set_xticks([]); ax_ndp.set_yticks([])
        ax_ndp.set_title(f"NDP Mitosis (Najarro et al., 2023)\nSelf-Assembling Graph ({n_live} Cells)", color=violet, fontsize=9.8, fontweight="bold", pad=6)
        for sp in ax_ndp.spines.values(): sp.set_color(violet); sp.set_linewidth(1.5)

        ax_ndp_n.clear()
        ax_ndp_n.set_facecolor(panel_bg)
        ax_ndp_n.step(range(ni + 1), ndp_counts_curve[: ni + 1], where="post", color=violet, lw=2.2)
        ax_ndp_n.fill_between(range(ni + 1), ndp_counts_curve[: ni + 1], step="post", color=violet, alpha=0.18)
        ax_ndp_n.set_xlim(0, max(1, len(ndp_snaps) - 1))
        ax_ndp_n.set_ylim(0, n_max + 2)
        ax_ndp_n.set_xlabel("Developmental Cycle", color=muted, fontsize=8.0)
        ax_ndp_n.set_ylabel("Live Cells", color=muted, fontsize=8.0)
        ax_ndp_n.tick_params(colors=muted, labelsize=7.5)
        ax_ndp_n.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_ndp_n.spines.values(): sp.set_color("#334155")

        # --- Panel 3: Lifelong NDP Online Hebbian Weight Adaptation ---
        ax_ln_w.clear()
        ax_ln_w.imshow(lifelong_weights[li], cmap="coolwarm", vmin=-vmax_ln, vmax=vmax_ln, interpolation="nearest")
        ax_ln_w.set_xticks([]); ax_ln_w.set_yticks([])
        c_ln = emerald if li < lifelong_flip_tick else gold
        ax_ln_w.set_title(
            f"Lifelong NDP Plastic Synapses (W_t)\nOnline ABCD Hebbian — {phase_l}",
            color=c_ln, fontsize=9.8, fontweight="bold", pad=6,
        )
        for sp in ax_ln_w.spines.values(): sp.set_color(c_ln); sp.set_linewidth(1.6)

        ax_ln_a.clear()
        ax_ln_a.set_facecolor(panel_bg)
        ax_ln_a.axvline(lifelong_flip_tick, color=gold, ls="--", lw=1.5)
        ax_ln_a.plot(range(li + 1), lifelong_acc[: li + 1], color=emerald, lw=2.2)
        ax_ln_a.set_xlim(0, len(lifelong_weights) - 1)
        ax_ln_a.set_ylim(0.0, 1.12)
        ax_ln_a.set_xlabel("Lifetime Tick (Online Plasticity)", color=muted, fontsize=8.0)
        ax_ln_a.set_ylabel("Rolling Acc", color=muted, fontsize=8.0)
        ax_ln_a.text(lifelong_flip_tick + 0.5, 0.15, "Cue Flips!", color=gold, fontsize=7.6, fontweight="bold")
        ax_ln_a.tick_params(colors=muted, labelsize=7.5)
        ax_ln_a.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_ln_a.spines.values(): sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_poet_showcase(
    poet_traj: Any,
    poet_terrain: Any,
    poet_title: str,
    epoet_traj: Any,
    epoet_terrain: Any,
    epoet_title: str,
    poet_history: list[dict[str, Any]],
    epoet_history: list[dict[str, Any]],
    pata_ec_scores: np.ndarray,
    output_path: str | Path,
    *,
    title: str = "MANE POET (2019) & Enhanced POET (2020) — Open-Ended Terrain & Walker Coevolution",
    fps: int = 16,
    dpi: int = 115,
) -> Path:
    """Render a 4-panel POET vs Enhanced POET animation with live articulated walkers crossing invented terrains."""
    plt, animation, _, np = _require_viz_deps()

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    coral = "#fb7185"
    gold = "#facc15"
    violet = "#a78bfa"

    def _unpack_traj(tr):
        return (
            np.asarray(tr.torso_xyth, dtype=np.float32),
            np.asarray(tr.keypoints, dtype=np.float32),
            np.asarray(tr.contacts, dtype=np.float32),
        )

    def _unpack_terr(tf):
        h = np.asarray(tf.heights, dtype=np.float32)
        p = np.asarray(tf.pit_mask, dtype=np.float32)
        xs = float(tf.x_start) + np.arange(len(h), dtype=np.float32) * float(tf.dx)
        return xs, h, p

    p_xyth, p_kp, p_ct = _unpack_traj(poet_traj)
    e_xyth, e_kp, e_ct = _unpack_traj(epoet_traj)
    p_xs, p_h, p_pit = _unpack_terr(poet_terrain)
    e_xs, e_h, e_pit = _unpack_terr(epoet_terrain)

    max_t = max(len(p_xyth), len(e_xyth))
    stride = max(1, max_t // 72)
    step_ids = list(range(0, max_t, stride))
    if step_ids[-1] != max_t - 1:
        step_ids.append(max_t - 1)
    frame_ids = step_ids + [step_ids[-1]] * 10

    p_iters = [h["iteration"] for h in poet_history]
    p_annecs = [h["annecs"] for h in poet_history]
    e_iters = [h["iteration"] for h in epoet_history]
    e_annecs = [h["annecs"] for h in epoet_history]
    p_comp = [h["max_complexity"] for h in poet_history]
    e_comp = [h["max_complexity"] for h in epoet_history]

    fig = plt.figure(figsize=(15.4, 8.2), facecolor=bg)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], left=0.05, right=0.97, top=0.84, bottom=0.07, wspace=0.18, hspace=0.30)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_an = fig.add_subplot(gs[1, 0])
    ax_pm = fig.add_subplot(gs[1, 1])

    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.96)
    sub_txt = fig.text(0.5, 0.908, "", ha="center", va="center", color=muted, fontsize=9.6)

    def _draw_walker(ax, xs, h, pit, xyth, kp, ct, ti, accent, ttl):
        ax.clear()
        ax.set_facecolor(panel_bg)
        idx = min(len(xyth) - 1, ti)
        wx, wy, _ = float(xyth[idx, 0]), float(xyth[idx, 1]), float(xyth[idx, 2])
        cam_x0, cam_x1 = wx - 2.6, wx + 6.4

        # Draw terrain profile & crimson chasm pit cutouts
        vis = (xs >= cam_x0 - 0.5) & (xs <= cam_x1 + 0.5)
        vx, vh, vpit = xs[vis], h[vis], pit[vis]
        y_floor = float(np.min(vh)) - 1.4 if len(vh) > 0 else -1.5
        y_top = max(wy + 1.6, (float(np.max(vh)) + 1.9 if len(vh) > 0 else 2.2))

        eff_h = np.where(vpit > 0.5, y_floor - 0.5, vh)
        ax.fill_between(vx, y_floor - 0.5, eff_h, color="#1e293b", zorder=1)
        ax.plot(vx, eff_h, color=accent, lw=2.2, zorder=2)
        # Highlight bottomless pits in glowing coral
        if np.any(vpit > 0.5):
            ax.fill_between(vx, y_floor - 0.5, vh, where=(vpit > 0.5), color=coral, alpha=0.22, zorder=1)

        # Articulated torso & 2-link rear/front legs
        k = kp[idx]
        hx0, hy0, kx0, ky0, fx0, fy0 = k[0], k[1], k[2], k[3], k[4], k[5]
        hx1, hy1, kx1, ky1, fx1, fy1 = k[6], k[7], k[8], k[9], k[10], k[11]
        # Rear leg (cyan) & front leg (gold)
        ax.plot([hx0, kx0, fx0], [hy0, ky0, fy0], color=cyan, lw=3.0, solid_capstyle="round", zorder=4)
        ax.plot([hx1, kx1, fx1], [hy1, ky1, fy1], color=gold, lw=3.0, solid_capstyle="round", zorder=5)
        # Torso beam
        ax.plot([hx0, hx1], [hy0, hy1], color=fg, lw=5.2, solid_capstyle="round", zorder=6)
        ax.scatter([wx], [wy], s=55, color=accent, edgecolors=bg, lw=1.0, zorder=7)
        # Ground contact sparks on active feet
        if ct[idx, 0] > 0.5:
            ax.scatter([fx0], [fy0], s=48, color=emerald, zorder=8)
        if ct[idx, 1] > 0.5:
            ax.scatter([fx1], [fy1], s=48, color=emerald, zorder=8)

        ax.set_xlim(cam_x0, cam_x1)
        ax.set_ylim(y_floor, y_top)
        ax.set_xlabel("Course Distance x (m)", color=muted, fontsize=8.2)
        ax.set_ylabel("Elevation y (m)", color=muted, fontsize=8.2)
        ax.set_title(f"{ttl}  |  x = {wx:.1f}m", color=accent, fontsize=9.8, fontweight="bold", pad=6)
        ax.tick_params(colors=muted, labelsize=7.8)
        ax.grid(True, color="#1e293b", lw=0.6)
        for sp in ax.spines.values():
            sp.set_color(accent); sp.set_linewidth(1.5)

    # Static bottom-right PATA-EC matrix (highlighted subtly with live frame)
    ax_pm.set_facecolor(panel_bg)
    im_pm = ax_pm.imshow(pata_ec_scores, cmap="viridis", aspect="auto", interpolation="nearest")
    ax_pm.set_xlabel("Specialist Agent Index (Active + Archived)", color=muted, fontsize=8.4)
    ax_pm.set_ylabel("Invented CPPN Terrain Index", color=muted, fontsize=8.4)
    ax_pm.set_title("Enhanced POET — Cross-Terrain Transfer & PATA-EC Matrix", color=violet, fontsize=9.8, fontweight="bold", pad=6)
    ax_pm.tick_params(colors=muted, labelsize=7.8)
    for sp in ax_pm.spines.values():
        sp.set_color("#334155")
    cbar = fig.colorbar(im_pm, ax=ax_pm, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors=muted, labelsize=7.5)
    cbar.set_label("Walker Score", color=muted, fontsize=8.0)

    def _draw(fi: int):
        frac = fi / float(max(1, max_t - 1))
        sub_txt.set_text(
            f"Rollout Step {fi}/{max_t - 1}  •  POET ANNECS={p_annecs[-1]} (Direct)  •  Enhanced POET ANNECS={e_annecs[-1]} (Unbounded CPPN + PATA-EC)"
        )
        _draw_walker(ax_p, p_xs, p_h, p_pit, p_xyth, p_kp, p_ct, fi, cyan, poet_title)
        _draw_walker(ax_e, e_xs, e_h, e_pit, e_xyth, e_kp, e_ct, fi, emerald, epoet_title)

        # Bottom-Left: Live progressing ANNECS & Complexity curves
        ax_an.clear()
        ax_an.set_facecolor(panel_bg)
        pi = max(1, int(round(frac * len(p_iters))))
        ei = max(1, int(round(frac * len(e_iters))))
        ax_an.step(p_iters[:pi], p_annecs[:pi], where="post", color=cyan, lw=2.3, label=f"POET (2019) ANNECS ({p_annecs[-1]})")
        ax_an.step(e_iters[:ei], e_annecs[:ei], where="post", color=emerald, lw=2.5, label=f"Enhanced POET (2020) ANNECS ({e_annecs[-1]})")
        ax_an.plot(p_iters[:pi], p_comp[:pi], color=cyan, lw=1.3, ls="--", alpha=0.75, label="POET Max Terrain Complexity")
        ax_an.plot(e_iters[:ei], e_comp[:ei], color=emerald, lw=1.3, ls="--", alpha=0.75, label="Enhanced POET Max Complexity")
        ax_an.set_xlim(1, max(p_iters[-1], e_iters[-1]))
        ymax = max(4.0, max(max(p_annecs), max(e_annecs), max(p_comp), max(e_comp)) * 1.25)
        ax_an.set_ylim(0, ymax)
        ax_an.set_xlabel("Open-Ended Coevolution Iteration", color=muted, fontsize=8.4)
        ax_an.set_ylabel("ANNECS / Terrain Complexity", color=muted, fontsize=8.4)
        ax_an.set_title("Open-Ended Escalation: ANNECS & Terrain Complexity", color=fg, fontsize=9.8, fontweight="bold", pad=6)
        ax_an.legend(loc="upper left", ncol=2, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        ax_an.tick_params(colors=muted, labelsize=7.8)
        ax_an.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_an.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


def animate_poet_gym_showcase(
    poet_frames: list[np.ndarray],
    poet_title: str,
    epoet_frames: list[np.ndarray],
    epoet_title: str,
    poet_history: list[dict[str, Any]],
    epoet_history: list[dict[str, Any]],
    pata_ec_scores: np.ndarray,
    output_path: str | Path,
    *,
    title: str = "MANE POET (2019) & Enhanced POET (2020) — Box2D BipedalWalkerHardcore Coevolution",
    fps: int = 18,
    dpi: int = 112,
) -> Path:
    """Render a 4-panel POET vs Enhanced POET animation using REAL Box2D BipedalWalkerHardcore RGB frames!"""
    plt, animation, _, np = _require_viz_deps()

    bg = "#0b1120"
    panel_bg = "#111827"
    fg = "#e2e8f0"
    muted = "#94a3b8"
    cyan = "#38bdf8"
    emerald = "#34d399"
    violet = "#a78bfa"

    max_f = max(len(poet_frames), len(epoet_frames))
    if max_f == 0:
        raise ValueError("animate_poet_gym_showcase requires non-empty RGB frame lists")
    stride = max(1, max_f // 90)
    step_ids = list(range(0, max_f, stride))
    if step_ids[-1] != max_f - 1:
        step_ids.append(max_f - 1)
    frame_ids = step_ids + [step_ids[-1]] * 10

    p_iters = [h["iteration"] for h in poet_history]
    p_annecs = [h["annecs"] for h in poet_history]
    e_iters = [h["iteration"] for h in epoet_history]
    e_annecs = [h["annecs"] for h in epoet_history]
    p_comp = [h["max_complexity"] for h in poet_history]
    e_comp = [h["max_complexity"] for h in epoet_history]

    fig = plt.figure(figsize=(15.2, 8.6), facecolor=bg)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], left=0.04, right=0.97, top=0.86, bottom=0.07, wspace=0.14, hspace=0.28)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_an = fig.add_subplot(gs[1, 0])
    ax_pm = fig.add_subplot(gs[1, 1])

    fig.suptitle(title, color=fg, fontsize=13.5, fontweight="bold", y=0.965)
    sub_txt = fig.text(0.5, 0.918, "", ha="center", va="center", color=muted, fontsize=9.6)

    im_p = ax_p.imshow(poet_frames[0])
    ax_p.set_xticks([]); ax_p.set_yticks([])
    ax_p.set_title(poet_title, color=cyan, fontsize=10.2, fontweight="bold", pad=6)
    for sp in ax_p.spines.values():
        sp.set_color(cyan); sp.set_linewidth(1.8)

    im_e = ax_e.imshow(epoet_frames[0])
    ax_e.set_xticks([]); ax_e.set_yticks([])
    ax_e.set_title(epoet_title, color=emerald, fontsize=10.2, fontweight="bold", pad=6)
    for sp in ax_e.spines.values():
        sp.set_color(emerald); sp.set_linewidth(1.8)

    ax_pm.set_facecolor(panel_bg)
    im_pm = ax_pm.imshow(pata_ec_scores, cmap="viridis", aspect="auto", interpolation="nearest")
    ax_pm.set_xlabel("Specialist Agent Index (Active + Archived)", color=muted, fontsize=8.4)
    ax_pm.set_ylabel("Invented CPPN Terrain Index", color=muted, fontsize=8.4)
    ax_pm.set_title("Enhanced POET — Cross-Terrain Transfer & PATA-EC Matrix", color=violet, fontsize=9.8, fontweight="bold", pad=6)
    ax_pm.tick_params(colors=muted, labelsize=7.8)
    for sp in ax_pm.spines.values():
        sp.set_color("#334155")
    cbar = fig.colorbar(im_pm, ax=ax_pm, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors=muted, labelsize=7.5)
    cbar.set_label("Box2D Walker Score", color=muted, fontsize=8.0)

    def _draw(fi: int):
        frac = fi / float(max(1, max_f - 1))
        im_p.set_data(poet_frames[min(len(poet_frames) - 1, fi)])
        im_e.set_data(epoet_frames[min(len(epoet_frames) - 1, fi)])
        sub_txt.set_text(
            f"Box2D BipedalWalkerHardcore  •  POET ANNECS={p_annecs[-1]} (Direct Stumps/Pits/Stairs)  •  Enhanced POET ANNECS={e_annecs[-1]} (Unbounded CPPN + PATA-EC)"
        )

        ax_an.clear()
        ax_an.set_facecolor(panel_bg)
        pi = max(1, int(round(frac * len(p_iters))))
        ei = max(1, int(round(frac * len(e_iters))))
        ax_an.step(p_iters[:pi], p_annecs[:pi], where="post", color=cyan, lw=2.3, label=f"POET (2019) ANNECS ({p_annecs[-1]})")
        ax_an.step(e_iters[:ei], e_annecs[:ei], where="post", color=emerald, lw=2.5, label=f"Enhanced POET (2020) ANNECS ({e_annecs[-1]})")
        ax_an.plot(p_iters[:pi], p_comp[:pi], color=cyan, lw=1.3, ls="--", alpha=0.75, label="POET Max Terrain Complexity")
        ax_an.plot(e_iters[:ei], e_comp[:ei], color=emerald, lw=1.3, ls="--", alpha=0.75, label="Enhanced POET Max Complexity")
        ax_an.set_xlim(1, max(p_iters[-1], e_iters[-1]))
        ymax = max(4.0, max(max(p_annecs), max(e_annecs), max(p_comp), max(e_comp)) * 1.25)
        ax_an.set_ylim(0, ymax)
        ax_an.set_xlabel("Open-Ended Coevolution Iteration", color=muted, fontsize=8.4)
        ax_an.set_ylabel("ANNECS / Terrain Complexity", color=muted, fontsize=8.4)
        ax_an.set_title("Open-Ended Escalation: ANNECS & Terrain Complexity", color=fg, fontsize=9.8, fontweight="bold", pad=6)
        ax_an.legend(loc="upper left", ncol=2, facecolor=bg, edgecolor="#334155", labelcolor=fg, fontsize=7.6)
        ax_an.tick_params(colors=muted, labelsize=7.8)
        ax_an.grid(True, color="#1e293b", lw=0.6)
        for sp in ax_an.spines.values():
            sp.set_color("#334155")

    anim = animation.FuncAnimation(fig, _draw, frames=frame_ids, blit=False)
    try:
        return _save_animation(anim, output_path, fps=fps, dpi=dpi)
    finally:
        plt.close(fig)


from mane.genai_viz import (
    animate_latent_variable_evolution,
    animate_model_merging,
    animate_world_model,
)
from mane.metalearn_viz import (
    animate_adaptive_es_hyperneat,
    animate_es_maml_showcase,
    animate_evolved_ntm,
    animate_hebbian_ood_adaptation,
    animate_metalearn_hebbian_and_opt,
    animate_metalearn_loss_act_pbt,
)
from mane.nas_viz import (
    animate_amoebanet_and_multiobjective_nas,
    animate_backprop_neat_and_rnn,
    draw_amoeba_aging_window,
    draw_amoeba_cell_dag,
    draw_backprop_neat_topology,
    draw_pareto_front,
    draw_rnn_cell_dag,
    draw_soft_order_routing,
)

from mane.symbolic_viz import animate_symbolic_arc

__all__ = [
    "CartPoleTrajectory",
    "OptimizationHistory2D",
    "animate_2d_comparison",
    "animate_2d_landscape",
    "animate_adaptive_es_hyperneat",
    "animate_amoebanet_and_multiobjective_nas",
    "animate_backprop_neat_and_rnn",
    "animate_cartpole_evolution",
    "animate_cppn_3d_gallery",
    "animate_cppn_evolution",
    "animate_deep_neuroevolution",
    "animate_es_hyperneat_evolution",
    "animate_es_maml_showcase",
    "animate_evolved_ntm",
    "animate_hebbian_ood_adaptation",
    "animate_hyperneat_evolution",
    "animate_hypernetworks_showcase",
    "animate_latent_variable_evolution",
    "animate_map_elites_lineage",
    "animate_metalearn_hebbian_and_opt",
    "animate_metalearn_loss_act_pbt",
    "animate_model_merging",
    "animate_multiagent_hyperneat_evolution",
    "animate_nca_family",
    "animate_ndp_family",
    "animate_neat_decision_evolution",
    "animate_neat_evolution",
    "animate_novelty_search_maze",
    "animate_poet_gym_showcase",
    "animate_poet_showcase",
    "animate_qd_illumination",
    "animate_robots_showcase",
    "animate_rtneat_arena",
    "animate_symbolic_arc",
    "animate_world_model",
    "draw_amoeba_aging_window",
    "draw_amoeba_cell_dag",
    "draw_backprop_neat_topology",
    "draw_pareto_front",
    "draw_rnn_cell_dag",
    "draw_soft_order_routing",
    "record_2d_optimization",
    "record_cartpole_episode",
]
