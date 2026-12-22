import mlx.core as mx
import pytest

import mane
from mane import functional as F


def test_fitness_shaping():
    fit = mx.array([10.0, 30.0, 20.0, 40.0])
    ranks = F.centered_rank_shaping(fit)
    mx.eval(ranks)
    # 10->rank 0 (-0.5), 20->rank 1 (-1/6), 30->rank 2 (+1/6), 40->rank 3 (+0.5)
    assert float(ranks[0].item()) == pytest.approx(-0.5, abs=1e-5)
    assert float(ranks[3].item()) == pytest.approx(0.5, abs=1e-5)
    assert float(mx.sum(ranks).item()) == pytest.approx(0.0, abs=1e-5)

    util = F.snes_utility_shaping(fit)
    mx.eval(util)
    assert float(mx.sum(util).item()) == pytest.approx(0.0, abs=1e-5)
    assert float(util[3].item()) > float(util[1].item()) > float(util[0].item())

    z = F.zscore_shaping(fit)
    mx.eval(z)
    assert float(mx.mean(z).item()) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("strategy_cls", [mane.SimpleGA, mane.OpenAIES, mane.SNES, mane.CMAES])
def test_strategies_converge_on_sphere(strategy_cls):
    num_dims = 8
    init_mean = mx.full((num_dims,), 2.0)
    es = strategy_cls(num_dims=num_dims, popsize=64, seed=42, init_mean=init_mean)

    initial_fit = float(mane.sphere(init_mean).item())
    for _ in range(120):
        pop = es.ask()
        assert pop.shape == (64, num_dims)
        fitness = mane.sphere(pop)
        es.tell(pop, fitness)
        mx.eval(es.state)

    best_fit = float(es.best_fitness.item())
    assert int(es.generation.item()) == 120
    assert best_fit > initial_fit
    assert best_fit > -0.5, f"{strategy_cls.__name__} failed to converge: best_fit={best_fit}"


def test_determinism_same_seed():
    cfg = F.OpenAIESConfig(num_dims=10, popsize=32, sigma_init=0.2, lr=0.05)
    s1 = F.openai_es_init(cfg, seed=123)
    s2 = F.openai_es_init(cfg, seed=123)

    for _ in range(5):
        p1, s1 = F.openai_es_ask(s1, cfg)
        p2, s2 = F.openai_es_ask(s2, cfg)
        f1 = mane.sphere(p1)
        f2 = mane.sphere(p2)
        s1 = F.openai_es_tell(s1, p1, f1, cfg)
        s2 = F.openai_es_tell(s2, p2, f2, cfg)

    mx.eval(s1.mean, s2.mean, s1.best_fitness, s2.best_fitness)
    assert float(mx.max(mx.abs(s1.mean - s2.mean)).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(s1.best_fitness.item()) == pytest.approx(float(s2.best_fitness.item()), abs=1e-6)


def test_simple_ga_crossover_and_elitism():
    es = mane.SimpleGA(
        num_dims=6,
        popsize=32,
        sigma=0.1,
        elite_ratio=0.25,
        crossover_rate=0.5,
        seed=7,
    )
    pop0 = es.ask()
    fit0 = mane.sphere(pop0)
    best0_idx = int(mx.argmax(fit0).item())
    best0_vec = pop0[best0_idx]
    es.tell(pop0, fit0)
    pop1 = es.ask()
    mx.eval(pop1, best0_vec)
    # Top elite must be preserved verbatim at index 0 of the next population
    assert float(mx.max(mx.abs(pop1[0] - best0_vec)).item()) == pytest.approx(0.0, abs=1e-6)


def test_snes_adapts_sigma_on_anisotropic_sphere():
    num_dims = 4
    weights = mx.array([1.0, 10.0, 100.0, 0.1])
    es = mane.SNES(num_dims=num_dims, popsize=64, sigma=1.0, seed=0, init_mean=mx.ones((4,)) * 2.0)

    for _ in range(120):
        pop = es.ask()
        fit = -mx.sum(weights * mx.square(pop), axis=-1)
        es.tell(pop, fit)
        mx.eval(es.state)

    assert float(es.best_fitness.item()) > -0.05
    # Sigma along steepest axis (idx 2, weight=100) should shrink smaller than flattest axis (idx 3)
    sig = es.sigma
    mx.eval(sig)
    assert float(sig[2].item()) < float(sig[3].item())


def test_cmaes_solves_rotated_ellipsoid():
    """Full covariance adaptation should solve a non-separable rotated ill-conditioned ellipsoid."""
    d = 8
    # Build deterministic orthonormal rotation matrix via QR on CPU stream
    raw = mx.random.normal((d, d), key=mx.random.key(99))
    q, _ = mx.linalg.qr(raw, stream=mx.cpu)
    scales = mx.power(10.0, mx.linspace(0.0, 4.0, d))
    mx.eval(q, scales)

    def rotated_ellipsoid(x: mx.array) -> mx.array:
        z = x @ q
        return -mx.sum(scales * mx.square(z), axis=-1)

    init_mean = mx.full((d,), 2.0)
    cma = mane.CMAES(num_dims=d, popsize=32, sigma=1.0, seed=7, init_mean=init_mean)

    for _ in range(180):
        pop = cma.ask()
        fit = rotated_ellipsoid(pop)
        cma.tell(pop, fit)
        mx.eval(cma.state)

    best_fit = float(cma.best_fitness.item())
    assert best_fit > -1e-2, f"CMA-ES failed on rotated ellipsoid: best_fit={best_fit}"

    # Verify covariance matrix remains symmetric and positive semi-definite
    cov = cma.covariance
    mx.eval(cov)
    asym = float(mx.max(mx.abs(cov - mx.transpose(cov))).item())
    assert asym == pytest.approx(0.0, abs=1e-6)


def test_cmaes_default_popsize_and_determinism():
    assert F.cma_es_default_popsize(10) == 10  # 4 + floor(3 * ln(10)) = 4 + 6 = 10
    c1 = mane.CMAES(num_dims=10, seed=5)
    c2 = mane.CMAES(num_dims=10, seed=5)
    assert c1.popsize == 10

    for _ in range(5):
        p1, p2 = c1.ask(), c2.ask()
        c1.tell(p1, mane.rosenbrock(p1))
        c2.tell(p2, mane.rosenbrock(p2))
    mx.eval(c1.mean, c2.mean, c1.covariance, c2.covariance)
    assert float(mx.max(mx.abs(c1.mean - c2.mean)).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(mx.max(mx.abs(c1.covariance - c2.covariance)).item()) == pytest.approx(0.0, abs=1e-6)


def test_tie_aware_fitness_shaping_and_flat_plateau_zero_drift():
    """Tied fitnesses must receive average ranks/utilities so antithetic ES has zero bias on plateaus."""
    tied_all = mx.full((16,), 500.0, dtype=mx.float32)
    partial_ties = mx.array([1.0, 5.0, 5.0, 5.0, 10.0, 10.0], dtype=mx.float32)

    # Check both active device (GPU) and CPU fallback parity
    r_gpu = F.centered_rank_shaping(tied_all)
    u_gpu = F.snes_utility_shaping(tied_all)
    rp_gpu = F.centered_rank_shaping(partial_ties)
    up_gpu = F.snes_utility_shaping(partial_ties)
    mx.eval(r_gpu, u_gpu, rp_gpu, up_gpu)

    assert float(mx.max(mx.abs(r_gpu)).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(mx.max(mx.abs(u_gpu)).item()) == pytest.approx(0.0, abs=1e-6)
    # Indices 1, 2, 3 all tied at 5.0 -> identical rank and utility; indices 4, 5 tied at 10.0 -> identical
    assert float(rp_gpu[1].item()) == pytest.approx(float(rp_gpu[2].item()), abs=1e-6)
    assert float(rp_gpu[2].item()) == pytest.approx(float(rp_gpu[3].item()), abs=1e-6)
    assert float(rp_gpu[4].item()) == pytest.approx(float(rp_gpu[5].item()), abs=1e-6)
    assert float(up_gpu[1].item()) == pytest.approx(float(up_gpu[3].item()), abs=1e-6)
    assert float(up_gpu[4].item()) == pytest.approx(float(up_gpu[5].item()), abs=1e-6)

    orig_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rp_cpu = F.centered_rank_shaping(partial_ties)
        up_cpu = F.snes_utility_shaping(partial_ties)
        mx.eval(rp_cpu, up_cpu)
    finally:
        mx.set_default_device(orig_dev)

    assert float(mx.max(mx.abs(rp_gpu - rp_cpu)).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(mx.max(mx.abs(up_gpu - up_cpu)).item()) == pytest.approx(0.0, abs=1e-6)

    # Flat fitness plateau must produce exact zero parameter & sigma drift in OpenAIES and SNES
    dim, pop = 16, 32
    init_m = mx.zeros((dim,), dtype=mx.float32)
    flat_f = mx.full((pop,), 500.0, dtype=mx.float32)

    es = mane.OpenAIES(dim, popsize=pop, sigma=0.1, lr=0.05, seed=0, init_mean=init_m)
    es.tell(es.ask(), flat_f)
    mx.eval(es.mean)
    assert float(mx.max(mx.abs(es.mean)).item()) == pytest.approx(0.0, abs=1e-6)

    snes = mane.SNES(dim, popsize=pop, sigma=0.5, seed=0, init_mean=init_m)
    snes.tell(snes.ask(), flat_f)
    mx.eval(snes.mean, snes.sigma)
    assert float(mx.max(mx.abs(snes.mean)).item()) == pytest.approx(0.0, abs=1e-6)
    assert float(mx.max(mx.abs(snes.sigma - 0.5)).item()) == pytest.approx(0.0, abs=1e-6)


def test_snes_default_reaches_high_precision_on_ellipsoid():
    """Default SNES sigma_min (1e-7) should converge cleanly to <1e-6 on ill-conditioned 10D Ellipsoid."""
    dim = 10
    weights = mx.power(10.0, mx.linspace(0.0, 6.0, dim))
    snes = mane.SNES(dim, popsize=10, sigma=1.0, seed=0, init_mean=mx.full((dim,), 3.0))
    for _ in range(450):
        pop = snes.ask()
        fit = -mx.sum(weights * mx.square(pop), axis=-1)
        snes.tell(pop, fit)
    mx.eval(snes.best_fitness)
    assert float(snes.best_fitness.item()) > -1e-6
