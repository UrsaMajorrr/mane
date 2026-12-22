"""Tests for Evolvable Substrate HyperNEAT (Risi & Stanley, 2010 / 2012) on Metal GPU + CPU."""

import mlx.core as mx
import pytest

import mane


def test_es_hyperneat_quadtree_subdivision_and_gpu_cpu_parity():
    """Adaptive quadtree discovers hidden neurons, records valid rects, and matches GPU vs CPU."""
    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=3,
        num_outputs=2,
        popsize=16,
        initial_depth=2,
        max_depth=4,
        division_threshold=0.02,
        band_threshold=0.10,
        max_hidden_nodes=24,
        seed=11,
    )
    # Evolve a couple steps so CPPNs have diverse hidden activations
    x = mx.array([[-1.0, 0.5, 0.2], [0.4, -0.8, 0.9], [0.0, 0.1, -0.5]], dtype=mx.float32)
    for _ in range(3):
        batch = es_hn.ask()
        out = es_hn.forward(batch, x)
        es_hn.tell(mx.mean(mx.abs(out), axis=(1, 2)))

    batch = es_hn.ask()
    pheno = es_hn.develop_genome(es_hn.best_genome, record_quadtree=True)
    assert len(pheno.input_coords) == 3
    assert len(pheno.output_coords) == 2
    assert len(pheno.quad_rects) >= 4
    assert pheno.num_hidden <= 24
    for r in pheno.quad_rects:
        assert 1 <= r.depth <= 4
        assert -1.0 <= r.cx <= 1.0 and -1.0 <= r.cy <= 1.0
        assert r.half_width > 0.0

    # Verify Metal GPU vs CPU forward parity on the developed variable-topology batch
    orig_dev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        y_gpu = es_hn.forward(batch, x)
        mx.eval(y_gpu)

        mx.set_default_device(mx.cpu)
        y_cpu = es_hn.forward(batch, x)
        mx.eval(y_cpu)

        assert y_gpu.shape == (16, 3, 2)
        assert mx.allclose(y_gpu, y_cpu, atol=1e-4).item()
    finally:
        mx.set_default_device(orig_dev)


def test_es_hyperneat_iterative_depth_non_contiguous_and_validation():
    """Verify multi-hop iteration_level=2, transposed coords, and invalid config guards."""
    in_T = mx.transpose(mx.array([[-0.8, 0.8], [-1.0, -1.0]], dtype=mx.float32))  # (2, 2) non-contiguous
    out_T = mx.transpose(mx.array([[0.0], [1.0]], dtype=mx.float32))  # (1, 2) non-contiguous

    es_nc = mane.ESHyperNEAT(in_T, out_T, popsize=8, iteration_level=2, band_threshold=0.05, seed=7)
    es_c = mane.ESHyperNEAT(mx.contiguous(in_T), mx.contiguous(out_T), popsize=8, iteration_level=2, band_threshold=0.05, seed=7)
    x = mx.array([[0.5, -0.5], [-0.2, 0.9]], dtype=mx.float32)
    y_nc = es_nc.forward(es_nc.ask(), x)
    y_c = es_c.forward(es_c.ask(), x)
    mx.eval(y_nc, y_c)
    assert mx.allclose(y_nc, y_c, atol=1e-6).item()

    with pytest.raises(ValueError):
        mane.ESHyperNEAT.from_1d(2, 1, popsize=8, initial_depth=4, max_depth=2)
    with pytest.raises(ValueError):
        mane.ESHyperNEAT.from_1d(2, 1, popsize=8, max_hidden_nodes=200)
    with pytest.raises(ValueError):
        mane.ESHyperNEAT.from_1d(2, 1, popsize=8, allowed_activations=())
    with pytest.raises(ValueError):
        mane.ESHyperNEAT.from_1d(2, 1, popsize=8, weight_threshold=1.2)


def test_es_hyperneat_solves_xor_by_discovering_hidden_neurons():
    """With direct connections disabled, ES-HyperNEAT MUST discover hidden neurons via quadtree to solve XOR."""
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y = mx.array([[0.0], [1.0], [1.0], [0.0]], dtype=mx.float32)

    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=2,
        num_outputs=1,
        popsize=96,
        initial_depth=2,
        max_depth=3,
        division_threshold=0.03,
        band_threshold=0.10,
        allow_direct_connections=False,
        substrate_hidden_activation="tanh",
        substrate_output_activation="sigmoid",
        add_node_rate=0.06,
        add_conn_rate=0.10,
        seed=42,
    )

    solved = False
    for _ in range(80):
        batch = es_hn.ask()
        preds = es_hn.forward(batch, x)  # (96, 4, 1)
        err = mx.sum(mx.abs(preds - y), axis=(1, 2))
        fitness = mx.square(mx.maximum(0.0, 4.0 - err))
        es_hn.tell(fitness)
        if es_hn.best_fitness >= 15.0:
            solved = True
            break

    assert solved, f"ES-HyperNEAT did not solve XOR (best_fitness={es_hn.best_fitness:.3f})"
    pheno = es_hn.develop_genome(es_hn.best_genome, record_quadtree=True)
    assert pheno.num_hidden >= 1, "ES-HyperNEAT must discover at least one hidden neuron for XOR"
    assert pheno.num_connections >= 2


def test_es_hyperneat_solves_cartpole_on_metal():
    """ES-HyperNEAT discovers hidden topology from ONLY 4 input + 2 output coords and solves CartPole-v1."""
    es_hn = mane.ESHyperNEAT.from_1d(
        num_inputs=4,
        num_outputs=2,
        popsize=64,
        initial_depth=2,
        max_depth=3,
        division_threshold=0.03,
        band_threshold=0.15,
        max_hidden_nodes=32,
        seed=7,
    )
    rng = mx.random.key(0)

    solved = False
    for _ in range(30):
        rng, key = mx.random.split(rng)
        batch = es_hn.ask()
        returns = es_hn.cartpole_rollout(batch, key, num_episodes=4, max_steps=500)
        es_hn.tell(returns)
        if es_hn.best_fitness >= 475.0:
            solved = True
            break

    assert solved, f"ES-HyperNEAT did not solve CartPole (best={es_hn.best_fitness:.1f})"
    pheno = es_hn.develop_genome(es_hn.best_genome)
    assert pheno.num_hidden >= 1


def test_animate_es_hyperneat_evolution(tmp_path):
    """ES-HyperNEAT 3-panel quadtree + decision-boundary animation renders cleanly to GIF."""
    x = mx.array([[-0.8, -0.8], [0.8, 0.8], [0.0, 0.0], [0.1, -0.1]], dtype=mx.float32)
    y = mx.array([[0.0], [0.0], [1.0], [1.0]], dtype=mx.float32)
    es_hn = mane.ESHyperNEAT.from_1d(
        2, 1, popsize=12, initial_depth=2, max_depth=3, substrate_output_activation="sigmoid", seed=3
    )
    genomes = [es_hn.cppn.population[0]]
    accs = [50.0]
    for _ in range(3):
        preds = es_hn.forward(es_hn.ask(), x)
        es_hn.tell(-mx.mean(mx.square(preds - y[None]), axis=(1, 2)))
        genomes.append(es_hn.best_genome)
        accs.append(75.0)

    out = mane.viz.animate_es_hyperneat_evolution(
        genomes,
        accs,
        es_hn.input_coords,
        es_hn.output_coords,
        es_hn.es_config,
        x,
        y,
        tmp_path / "es_hn.gif",
        grid_resolution=24,
        hold_end_frames=1,
        fps=5,
        dpi=60,
    )
    assert out.exists() and out.stat().st_size > 1000
