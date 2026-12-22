"""Regression tests for code-review edge cases: contiguity, NaN safety, GPU parity, and validation."""

import math
import mlx.core as mx
import pytest

import mane
from mane import functional as F


def test_neat_tell_handles_nan_and_non_contiguous_fitness():
    """NaN/Inf or strided fitness slices must never trigger sort UB or poison speciation."""
    neat = mane.NEAT(num_inputs=2, num_outputs=1, popsize=16, seed=7)
    # Build a strided non-contiguous view (shape (16,)) with NaN and -inf entries
    raw = mx.arange(32, dtype=mx.float32)
    strided = raw[::2]  # non-contiguous stride-2 view
    neat.tell(strided)
    assert neat.generation == 1
    assert math.isfinite(neat.best_fitness)

    vals = [float(i) for i in range(16)]
    vals[0] = float("nan")
    vals[5] = float("inf")
    vals[9] = float("-inf")
    neat.tell(mx.array(vals, dtype=mx.float32))
    assert neat.generation == 2
    assert neat.num_species >= 1
    assert math.isfinite(neat.best_fitness)


def test_non_contiguous_inputs_match_contiguous_across_cpu_and_gpu():
    """Transposed/strided float32 arrays must produce identical results to contiguous arrays."""
    # 1. HyperNEAT Substrate from transposed layer coordinates
    c_in_T = mx.transpose(mx.array([[-1.0, 0.0, 1.0], [-0.5, 0.5, 0.25]], dtype=mx.float32))  # (3, 2) non-contiguous
    c_out_T = mx.transpose(mx.array([[-0.8, 0.8], [1.0, -1.0]], dtype=mx.float32))  # (2, 2) non-contiguous

    sub_noncontig = mane.Substrate([c_in_T, c_out_T])
    sub_contig = mane.Substrate([mx.contiguous(c_in_T), mx.contiguous(c_out_T)])
    mx.eval(sub_noncontig.queries, sub_contig.queries)
    assert mx.allclose(sub_noncontig.queries, sub_contig.queries, atol=1e-6).item()

    # 2. NEAT forward CPU fallback on transposed input x
    neat = mane.NEAT(num_inputs=3, num_outputs=2, popsize=8, seed=11)
    batch = neat.ask()
    x_T = mx.transpose(mx.arange(15, dtype=mx.float32).reshape(3, 5) * 0.1)  # (5, 3) non-contiguous
    x_C = mx.contiguous(x_T)

    orig_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        out_T = neat.forward(batch, x_T)
        out_C = neat.forward(batch, x_C)
        mx.eval(out_T, out_C)
        assert mx.allclose(out_T, out_C, atol=1e-6).item()
    finally:
        mx.set_default_device(orig_dev)


def test_neat_cartpole_zero_hidden_cppn_output_activation_gpu_matches_cpu():
    """0-hidden-node NEAT CartPole GPU fast path must honor CPPN output activations (4..10)."""
    neat = mane.NEAT(
        num_inputs=4,
        num_outputs=2,
        popsize=16,
        output_activation="sin",
        seed=5,
    )
    batch = neat.ask()
    key = mx.random.key(99)

    orig_dev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        r_gpu = neat.cartpole_rollout(batch, key, num_episodes=2, max_steps=100)
        mx.eval(r_gpu)

        mx.set_default_device(mx.cpu)
        r_cpu = neat.cartpole_rollout(batch, key, num_episodes=2, max_steps=100)
        mx.eval(r_cpu)

        assert mx.allclose(r_gpu, r_cpu, atol=1e-4).item()
    finally:
        mx.set_default_device(orig_dev)


def test_empty_batch_and_validation_guards():
    """Verify clean ValueError / RuntimeError on invalid configs and empty batches."""
    # Empty 2D benchmark inputs should return empty (0,) without GPU dispatch crash
    empty_x = mx.zeros((0, 4), dtype=mx.float32)
    for fn in (mane.sphere, mane.rosenbrock, mane.rastrigin):
        out = fn(empty_x)
        mx.eval(out)
        assert out.shape == (0,)

    # 0D scalar rejected cleanly
    with pytest.raises(ValueError):
        mane.sphere(mx.array(1.0))

    # Empty batch to neat_forward
    neat = mane.NEAT(num_inputs=2, num_outputs=1, popsize=4, seed=0)
    batch = neat.ask()
    out0 = neat.forward(batch, mx.zeros((0, 2), dtype=mx.float32))
    mx.eval(out0)
    assert out0.shape == (4, 0, 1)

    # NEAT validation
    with pytest.raises(ValueError):
        mane.NEAT(num_inputs=2, num_outputs=1, popsize=4, max_nodes=200)
    with pytest.raises(ValueError):
        F.neat_compile_batch([], neat.config)

    # Strategy validation
    with pytest.raises(ValueError):
        mane.OpenAIES(num_dims=4, popsize=8, sigma=0.0)
    with pytest.raises(ValueError):
        mane.OpenAIES(num_dims=4, popsize=8, beta1=1.0)
    with pytest.raises(ValueError):
        mane.SNES(num_dims=4, popsize=8, sigma_min=0.0)
    with pytest.raises(ValueError):
        mane.CMAES(num_dims=4, popsize=8, elite_ratio=0.0)
    with pytest.raises(ValueError):
        mane.SimpleGA(num_dims=4, popsize=8, crossover_rate=1.5)

    # Mismatched solutions shape in tell
    es = mane.OpenAIES(num_dims=4, popsize=8)
    with pytest.raises(ValueError):
        es.tell(mx.zeros((8, 5)), mx.zeros((8,)))

    # Substrate / CPPN / CartPole validation
    with pytest.raises(ValueError):
        mane.Substrate.layered_1d([4, 0, 2])
    with pytest.raises(ValueError):
        mane.Substrate.grid_2d([(0, 4), (4, 4)])
    with pytest.raises(ValueError):
        mane.CPPN(channels=3, allowed_activations=())
    with pytest.raises(ValueError):
        mane.CartPole(max_steps=0)


def test_neat_population_snapshot_is_not_aliased_after_tell():
    """Saving a genome from neat.population before tell() must remain an independent copy."""
    neat = mane.NEAT(
        num_inputs=3,
        num_outputs=1,
        popsize=16,
        add_node_rate=0.5,
        add_conn_rate=0.5,
        seed=42,
    )
    g0 = neat.population[0]
    init_hidden = g0.num_hidden
    init_conns = g0.num_enabled_connections
    assert init_hidden == 0

    for _ in range(15):
        neat.tell(mx.arange(16, dtype=mx.float32))

    assert g0.num_hidden == init_hidden
    assert g0.num_enabled_connections == init_conns
