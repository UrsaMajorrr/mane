import mlx.core as mx
import pytest

import mane
from mane import functional as F
from mane import viz


def test_neat_solves_xor_and_grows_topology():
    """Classic Stanley & Miikkulainen (2002) benchmark: XOR requires evolving hidden structure."""
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y = mx.array([[0.0], [1.0], [1.0], [0.0]], dtype=mx.float32)

    neat = mane.NEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=150,
        hidden_activation="sigmoid",
        output_activation="sigmoid",
        add_node_rate=0.05,
        add_conn_rate=0.08,
        compat_threshold=2.5,
        target_species=6,
        seed=42,
    )

    solved = False
    for _ in range(150):
        batch = neat.ask()
        preds = neat.forward(batch, x)  # (150, 4, 1)
        # Classic NEAT XOR fitness: (4 - sum(|y - pred|))^2, max = 16.0
        err = mx.sum(mx.abs(preds - y), axis=(1, 2))
        fitness = mx.square(mx.maximum(0.0, 4.0 - err))
        neat.tell(fitness)
        if neat.best_fitness >= 15.2:
            solved = True
            break

    assert solved, f"NEAT did not solve XOR (best_fitness={neat.best_fitness:.3f})"
    best = neat.best_genome
    assert best.num_hidden >= 1, "XOR requires at least 1 evolved hidden node!"

    # Verify single-genome inference matches all 4 XOR truth-table entries
    best_batch = neat.compile_genome(best)
    best_preds = neat.forward(best_batch, x)[0, :, 0]
    mx.eval(best_preds)
    rounded = [1 if float(best_preds[i].item()) > 0.5 else 0 for i in range(4)]
    assert rounded == [0, 1, 1, 0]


def test_neat_solves_cartpole_on_gpu():
    neat = mane.NEAT(
        num_inputs=4,
        num_outputs=2,
        popsize=128,
        hidden_activation="tanh",
        output_activation="identity",
        add_node_rate=0.04,
        add_conn_rate=0.06,
        target_species=6,
        seed=7,
    )
    rng = mx.random.key(0)
    solved = False
    for _ in range(30):
        rng, key = mx.random.split(rng)
        batch = neat.ask()
        fitness = neat.cartpole_rollout(batch, key, num_episodes=4, max_steps=500)
        neat.tell(fitness)
        if neat.best_fitness >= 490.0:
            solved = True
            break

    assert solved, f"NEAT failed to solve CartPole (best={neat.best_fitness})"


def test_neat_metal_matches_cpu_fallback():
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    # Evolve a few generations with high structural mutation rates so genomes have diverse topologies!
    neat = mane.NEAT(
        num_inputs=4,
        num_outputs=2,
        popsize=32,
        hidden_activation="tanh",
        output_activation="identity",
        add_node_rate=0.35,
        add_conn_rate=0.35,
        seed=12,
    )
    x = mx.random.normal((8, 4), key=mx.random.key(3))
    for g in range(6):
        batch = neat.ask()
        out = neat.forward(batch, x)
        fit = mx.mean(out, axis=(1, 2))
        neat.tell(fit)

    batch = neat.ask()
    assert any(g.num_hidden >= 1 for g in neat.population)

    key = mx.random.key(99)
    gpu_fwd = neat.forward(batch, x)
    gpu_cp = neat.cartpole_rollout(batch, key, num_episodes=4, max_steps=100)
    mx.eval(gpu_fwd, gpu_cp)

    mx.set_default_device(mx.cpu)
    try:
        cpu_fwd = neat.forward(batch, x)
        cpu_cp = neat.cartpole_rollout(batch, key, num_episodes=4, max_steps=100)
        mx.eval(cpu_fwd, cpu_cp)
    finally:
        mx.set_default_device(mx.gpu)

    assert float(mx.max(mx.abs(gpu_fwd - cpu_fwd)).item()) == pytest.approx(0.0, abs=1e-4)
    assert float(mx.max(mx.abs(gpu_cp - cpu_cp)).item()) == pytest.approx(0.0, abs=1e-4)


def test_neat_determinism_and_viz(tmp_path):
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    y = mx.array([[0.0], [1.0], [1.0], [0.0]], dtype=mx.float32)

    n1 = mane.NEAT(2, 1, popsize=32, hidden_activation="sigmoid", output_activation="sigmoid", seed=5)
    n2 = mane.NEAT(2, 1, popsize=32, hidden_activation="sigmoid", output_activation="sigmoid", seed=5)
    genomes, fits = [], []
    for _ in range(6):
        b1, b2 = n1.ask(), n2.ask()
        f1 = -mx.mean(mx.square(n1.forward(b1, x) - y), axis=(1, 2))
        f2 = -mx.mean(mx.square(n2.forward(b2, x) - y), axis=(1, 2))
        n1.tell(f1)
        n2.tell(f2)
        genomes.append(n1.best_genome)
        fits.append(n1.best_fitness)

    assert n1.best_fitness == pytest.approx(n2.best_fitness, abs=1e-6)
    # Regression check: saved best_genome snapshots must be independent copies (not aliased to latest)
    assert genomes[0].fitness == pytest.approx(fits[0], abs=1e-6)
    assert genomes[-1].fitness == pytest.approx(fits[-1], abs=1e-6)
    out = viz.animate_neat_evolution(
        genomes, fits, tmp_path / "neat.gif", input_labels=["x1", "x2"], output_labels=["xor"], dpi=72
    )
    assert out.exists()
    assert out.stat().st_size > 1024

    dec_out = viz.animate_neat_decision_evolution(
        genomes,
        fits,
        [1] * len(genomes),
        n1.config,
        x,
        y,
        tmp_path / "neat_dec.gif",
        grid_resolution=16,
        hold_end_frames=1,
        dpi=72,
    )
    assert dec_out.exists()
    assert dec_out.stat().st_size > 1024


def test_neat_nan_fitness_preserves_species_selection_and_equal_fit_crossover():
    """A single NaN fitness must not wipe out explicit fitness sharing, and equal-fit crossover stays DAG."""
    x = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    neat = mane.NEAT(
        num_inputs=2,
        num_outputs=1,
        popsize=24,
        add_node_rate=0.25,
        add_conn_rate=0.25,
        compat_threshold=1.5,
        species_elitism=2,
        seed=9,
    )
    # Run equal-fitness generations so equal-fitness crossover branch executes across diverse topologies
    for _ in range(5):
        batch = neat.ask()
        out = neat.forward(batch, x)
        mx.eval(out)
        assert not bool(mx.any(mx.isnan(out)).item())
        neat.tell(mx.ones((24,), dtype=mx.float32))

    # Inject a single NaN alongside valid distinct fitnesses; best_fitness must track finite max
    fit = mx.array([float("nan")] + [float(i) for i in range(1, 24)], dtype=mx.float32)
    neat.tell(fit)
    assert neat.best_fitness == pytest.approx(23.0, abs=1e-5)
    # Compiled batch after NaN generation must remain finite and valid
    out2 = neat.forward(neat.ask(), x)
    mx.eval(out2)
    assert not bool(mx.any(mx.isnan(out2)).item())
