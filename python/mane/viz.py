"""Visualization and animation utilities for MANE optimizations.

Requires optional visualization dependencies: ``pip install mane[viz]``
(``matplotlib``, ``numpy``, ``pillow``).
"""

from __future__ import annotations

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


__all__ = [
    "CartPoleTrajectory",
    "OptimizationHistory2D",
    "animate_2d_comparison",
    "animate_2d_landscape",
    "animate_cartpole_evolution",
    "record_2d_optimization",
    "record_cartpole_episode",
]
