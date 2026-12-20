import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import functional as F
from mane import viz


def test_cppn_metal_render_matches_cpu_and_neat_forward():
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    cppn = mane.CPPN(
        channels=3,
        popsize=16,
        include_radius=True,
        include_time=True,
        output_activation="sigmoid",
        add_node_rate=0.5,
        add_conn_rate=0.5,
        activation_mutate_rate=0.6,
        seed=19,
    )
    for _ in range(8):
        batch = cppn.ask()
        imgs = cppn.render(batch, 12, 12, scale=1.2, center=(0.1, -0.2), time=0.35)
        fit = -mx.mean(mx.square(imgs - 0.5), axis=(1, 2, 3))
        cppn.tell(fit)

    batch = cppn.ask()
    assert any(g.num_hidden >= 1 for g in cppn.population)

    # 1. GPU zero-coordinate-buffer fused Metal kernel
    gpu_imgs = cppn.render(batch, 16, 16, scale=1.2, center=(0.1, -0.2), time=0.35)
    # 2. Explicit coordinate grid + neat_forward on GPU
    grid = cppn.make_grid(16, 16, scale=1.2, center=(0.1, -0.2), time=0.35)
    grid_imgs = mx.reshape(F.neat_forward(batch, grid), (16, 16, 16, 3))
    mx.eval(gpu_imgs, grid_imgs)

    # 3. CPU fallback
    mx.set_default_device(mx.cpu)
    try:
        cpu_imgs = cppn.render(batch, 16, 16, scale=1.2, center=(0.1, -0.2), time=0.35)
        mx.eval(cpu_imgs)
    finally:
        mx.set_default_device(mx.gpu)

    assert float(mx.max(mx.abs(gpu_imgs - grid_imgs)).item()) == pytest.approx(0.0, abs=1e-4)
    assert float(mx.max(mx.abs(gpu_imgs - cpu_imgs)).item()) == pytest.approx(0.0, abs=1e-4)


def test_cppn_evolves_target_image_and_upscales():
    size = 24
    xs = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, xs)
    r = np.sqrt(xx * xx + yy * yy)
    target = mx.array(
        np.stack(
            [
                np.exp(-((r / 0.45) ** 2)),
                0.5 + 0.5 * np.sin(np.pi * r),
                np.clip(1.0 - np.abs(xx), 0.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
    )

    cppn = mane.CPPN(channels=3, popsize=96, output_activation="sigmoid", seed=7)
    init_fit = None
    for _ in range(30):
        batch = cppn.ask()
        imgs = cppn.render(batch, size, size)
        fit = 1.0 - mx.mean(mx.square(imgs - target[None, :, :, :]), axis=(1, 2, 3))
        cppn.tell(fit)
        if init_fit is None:
            init_fit = cppn.best_fitness

    assert cppn.best_fitness > init_fit + 0.03
    assert cppn.best_fitness > 0.90

    # Resolution-independent upscale to 128x128 with zero retraining
    hires = cppn.render_genome(cppn.best_genome, 128, 128)
    mx.eval(hires)
    assert hires.shape == (128, 128, 3)
    assert float(mx.min(hires).item()) >= 0.0
    assert float(mx.max(hires).item()) <= 1.0


def test_animate_cppn_evolution(tmp_path):
    cppn = mane.CPPN(channels=3, popsize=16, add_node_rate=0.3, seed=2)
    target = mx.full((16, 16, 3), 0.5, dtype=mx.float32)
    genomes, fits = [], []
    for _ in range(5):
        batch = cppn.ask()
        imgs = cppn.render(batch, 16, 16)
        fit = 1.0 - mx.mean(mx.square(imgs - target[None, :, :, :]), axis=(1, 2, 3))
        cppn.tell(fit)
        genomes.append(cppn.best_genome)
        fits.append(cppn.best_fitness)

    out = viz.animate_cppn_evolution(
        genomes,
        fits,
        cppn.config,
        tmp_path / "cppn.gif",
        target_image=target,
        render_size=(32, 32),
        hold_end_frames=1,
        dpi=72,
    )
    assert out.exists()
    assert out.stat().st_size > 1024
