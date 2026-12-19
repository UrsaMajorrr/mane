import mlx.core as mx

import mane
from mane import functional as F
from mane import viz


def test_animate_2d_landscape_and_comparison(tmp_path):
    cma = mane.CMAES(num_dims=2, popsize=16, sigma=0.5, seed=0, init_mean=mx.array([-1.2, 1.2]))
    hist_cma = viz.record_2d_optimization(cma, mane.rosenbrock, generations=10, name="CMA-ES")
    assert hist_cma.populations.shape == (10, 16, 2)
    assert hist_cma.covariances.shape == (10, 2, 2)

    solo_path = viz.animate_2d_landscape(
        hist_cma,
        mane.rosenbrock,
        tmp_path / "solo.gif",
        xlim=(-2.0, 2.0),
        ylim=(-1.0, 2.5),
        optimum=(1.0, 1.0),
        stride=2,
        grid_resolution=40,
        dpi=72,
    )
    assert solo_path.exists()
    assert solo_path.stat().st_size > 1024

    snes = mane.SNES(num_dims=2, popsize=16, sigma=0.5, seed=0, init_mean=mx.array([-1.2, 1.2]))
    hist_snes = viz.record_2d_optimization(snes, mane.rosenbrock, generations=10, name="SNES")

    race_path = viz.animate_2d_comparison(
        [hist_cma, hist_snes],
        mane.rosenbrock,
        tmp_path / "race.gif",
        xlim=(-2.0, 2.0),
        ylim=(-1.0, 2.5),
        optimum=(1.0, 1.0),
        stride=2,
        grid_resolution=40,
        dpi=72,
    )
    assert race_path.exists()
    assert race_path.stat().st_size > 1024


def test_animate_cartpole_evolution(tmp_path):
    layer_sizes = [4, 8, 2]
    num_params = F.mlp_num_params(layer_sizes)
    p1 = mx.random.normal((num_params,), key=mx.random.key(0)) * 0.2
    p2 = mx.random.normal((num_params,), key=mx.random.key(1)) * 0.2

    t1 = viz.record_cartpole_episode(p1, layer_sizes, mx.random.key(3), max_steps=60, label="Gen 1")
    t2 = viz.record_cartpole_episode(p2, layer_sizes, mx.random.key(3), max_steps=60, label="Gen 10")
    assert len(t1.obs) >= 2
    assert t1.total_reward >= 1.0

    out = viz.animate_cartpole_evolution(
        [t1, t2],
        tmp_path / "cartpole.gif",
        step_stride=2,
        dpi=72,
    )
    assert out.exists()
    assert out.stat().st_size > 1024
