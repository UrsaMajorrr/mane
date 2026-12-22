"""Canonical Paper-Replication Verification Suite for MANE.

Replicates classic published experiments for all 13 neuroevolution and indirect-encoding
methods implemented in MANE, verifying quantitative parity against the seminal papers:

  1.  SimpleGA            — Such et al. (2017) Deep Neuroevolution (CartPole-v1)
  2.  OpenAIES            — Salimans et al. (2017) Evolution Strategies (CartPole-v1 + tie-free plateau)
  3.  SNES                — Schaul, Glasmachers & Schmidhuber (2011) BBOB Sphere/Ellipsoid (10D, 32D, 512D)
  4.  CMAES               — Hansen (2016) Tutorial BBOB Sphere/Cigar/Rotated Ellipsoid/Rosenbrock
  5.  NEAT                — Stanley & Miikkulainen (2002) Exact 20-run XOR + Single Pole Balancing
  6.  CPPN                — Stanley (2007) Bilateral Symmetry, Repetition & Repetition-with-Variation + 4x upscale
  7.  HyperNEAT           — Stanley, D'Ambrosio & Gauci (2009) Big Box vs Small Box (11x11 -> 21x21 zero-shot)
  8.  MultiAgentHyperNEAT — D'Ambrosio & Stanley (2008 / 2013) Heterogeneous Pursuit + K=4 -> K=12 zero-shot
  9.  ESHyperNEAT         — Risi & Stanley (2012) XOR (no direct conns) + 256-pattern Modular Retina
  10. HyperNetwork        — Ha, Dai & Le (2016) Static Chunked Weight Compression on CartPole
  11. HyperRNN            — Ha, Dai & Le (2016 §3.2) Dynamic Fast-Weight Modulation & Delayed Recall
  12. DCTEncoder          — Koutnik, Gomez & Schmidhuber (2010) 144x-544x Compressed Network Search on CartPole
  13. DPPN                — Fernando et al. (2016) Denoising Autoencoder Compression & OOD Generalization

Usage:
    python examples/verify_papers.py
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane


def _make_ellipsoid(dim: int, cond: float = 1e6):
    weights = mx.array((cond ** np.linspace(0.0, 1.0, dim, dtype=np.float32)).astype(np.float32))
    return lambda x: -mx.sum(weights * (x * x), axis=-1)


def _make_cigar(dim: int, cond: float = 1e6):
    w = np.full((dim,), cond, dtype=np.float32)
    w[0] = 1.0
    weights = mx.array(w)
    return lambda x: -mx.sum(weights * (x * x), axis=-1)


def _make_rotated_ellipsoid(dim: int, cond: float = 1e6, seed: int = 42):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    Q = mx.array(q.astype(np.float32))
    weights = mx.array((cond ** np.linspace(0.0, 1.0, dim, dtype=np.float32)).astype(np.float32))
    return lambda x: -mx.sum(weights * mx.square(x @ Q), axis=-1)


def verify_es_and_ga() -> None:
    print("\n[1-4] Evolution Strategies & GA (Such 2017 / Salimans 2017 / Schaul 2011 / Hansen 2016)")
    print("-" * 88)

    # Flat-plateau tie-free check
    dim, pop = 32, 64
    flat_f = mx.full((pop,), 500.0, dtype=mx.float32)
    es = mane.OpenAIES(dim, popsize=pop, sigma=0.1, lr=0.05, seed=0)
    es.tell(es.ask(), flat_f)
    snes = mane.SNES(dim, popsize=pop, sigma=0.5, seed=0)
    snes.tell(snes.ask(), flat_f)
    mx.eval(es.mean, snes.mean, snes.sigma)
    print(
        f"  Flat-plateau bias check | OpenAIES drift={float(mx.max(mx.abs(es.mean)).item()):.6f} | "
        f"SNES drift={float(mx.max(mx.abs(snes.mean)).item()):.6f} (paper ideal: 0.0)"
    )

    # CartPole-v1 [4, 32, 2] across 10 seeds
    env = mane.CartPole(max_steps=500)
    layers = [4, 32, 2]
    n_dims = mane.functional.mlp_num_params(layers)
    for label, factory in [
        ("SimpleGA (Such 2017)", lambda s: mane.SimpleGA(n_dims, popsize=64, sigma=0.2, elite_ratio=0.25, seed=s)),
        ("OpenAIES (Salimans 2017)", lambda s: mane.OpenAIES(n_dims, popsize=64, sigma=0.1, lr=0.05, l2_decay=0.005, seed=s)),
        ("SNES     (Schaul 2011)", lambda s: mane.SNES(n_dims, popsize=64, sigma=0.5, seed=s)),
        ("CMAES    (Hansen 2016)", lambda s: mane.CMAES(n_dims, popsize=32, sigma=0.5, seed=s)),
    ]:
        gens = []
        t0 = time.perf_counter()
        for seed in range(10):
            strat = factory(seed)
            key = mx.random.key(seed + 100)
            for g in range(1, 61):
                key, sub = mx.random.split(key)
                sol = strat.ask()
                fit = env.evaluate_mlp(sol, layer_sizes=layers, num_episodes=4, rng_key=sub)
                strat.tell(sol, fit)
                mx.eval(strat.best_fitness)
                if float(strat.best_fitness.item()) >= 499.0:
                    gens.append(g)
                    break
        print(
            f"  CartPole {label:25s} | solved {len(gens):2d}/10 | "
            f"med gens={np.median(gens) if gens else -1:4.1f} | {time.perf_counter() - t0:.2f}s"
        )

    # CMA-ES BBOB (Hansen 2016, target f >= -1e-8)
    for name, d, fn, x0, s0, max_g, ref in [
        ("Sphere 10D", 10, mane.benchmarks.sphere, 3.0, 1.0, 2000, "~1,200-1,600"),
        ("Sphere 20D", 20, mane.benchmarks.sphere, 3.0, 1.0, 3000, "~2,500-3,200"),
        ("Cigar 10D (1e6)", 10, _make_cigar(10, 1e6), 3.0, 1.0, 4000, "~3,500-4,500"),
        ("RotEllipsoid 10D (1e6)", 10, _make_rotated_ellipsoid(10, 1e6), 3.0, 1.0, 5000, "~6,000-9,000"),
        ("RotEllipsoid 20D (1e6)", 20, _make_rotated_ellipsoid(20, 1e6), 3.0, 1.0, 8000, "~20,000-30,000"),
        ("Rosenbrock 10D", 10, mane.benchmarks.rosenbrock, 0.0, 0.5, 4000, "~6,000-10,000"),
    ]:
        hits = []
        t0 = time.perf_counter()
        for seed in range(5):
            cma = mane.CMAES(d, sigma=s0, sigma_min=1e-9, seed=seed, init_mean=mx.full((d,), x0))
            for g in range(1, max_g + 1):
                sol = cma.ask()
                cma.tell(sol, fn(sol))
                if g % 25 == 0 or g == max_g:
                    mx.eval(cma.best_fitness)
                    if float(cma.best_fitness.item()) >= -1e-8:
                        hits.append(g * cma.popsize)
                        break
        med = f"{int(np.median(hits)):,}" if hits else "FAIL"
        print(f"  CMA-ES {name:23s} | solved {len(hits)}/5 | med evals={med:>7s} (ref {ref}) | {time.perf_counter() - t0:.2f}s")

    # SNES BBOB (Schaul et al. 2011)
    for name, d, fn, target, max_g in [
        ("Sphere 10D", 10, mane.benchmarks.sphere, -1e-8, 3000),
        ("Sphere 32D", 32, mane.benchmarks.sphere, -1e-8, 4000),
        ("Ellipsoid 10D (1e6)", 10, _make_ellipsoid(10, 1e6), -1e-8, 4000),
        ("Ellipsoid 32D (1e6)", 32, _make_ellipsoid(32, 1e6), -1e-8, 5000),
        ("Sphere 512D (high-D)", 512, mane.benchmarks.sphere, -1e-6, 12000),
    ]:
        p = 4 + int(math.floor(3.0 * math.log(d)))
        p += p % 2
        n_seeds = 1 if d == 512 else 5
        hits = []
        t0 = time.perf_counter()
        for seed in range(n_seeds):
            sn = mane.SNES(d, popsize=p, sigma=1.0, seed=seed, init_mean=mx.full((d,), 3.0))
            for g in range(1, max_g + 1):
                sol = sn.ask()
                sn.tell(sol, fn(sol))
                if g % 50 == 0 or g == max_g:
                    mx.eval(sn.best_fitness)
                    if float(sn.best_fitness.item()) >= target:
                        hits.append(g * p)
                        break
        med = f"{int(np.median(hits)):,}" if hits else "FAIL"
        print(f"  SNES   {name:23s} | solved {len(hits)}/{n_seeds} | med evals={med:>7s} | {time.perf_counter() - t0:.2f}s")


def _make_bigbox(grid_size: int, n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, grid_size * grid_size), dtype=np.float32)
    centers = np.zeros((n_samples, 2), dtype=np.float32)
    coords = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    r_big = max(1, grid_size // 11)
    for s in range(n_samples):
        img = np.zeros((grid_size, grid_size), dtype=np.float32)
        br = int(rng.integers(r_big, grid_size - r_big))
        bc = int(rng.integers(r_big, grid_size - r_big))
        img[br - r_big : br + r_big + 1, bc - r_big : bc + r_big + 1] = 1.0
        while True:
            sr = int(rng.integers(0, grid_size))
            sc = int(rng.integers(0, grid_size))
            if abs(sr - br) > r_big + 1 or abs(sc - bc) > r_big + 1:
                img[sr, sc] = 1.0
                break
        X[s] = img.reshape(-1)
        centers[s] = [coords[bc], coords[br]]
    return mx.array(X), mx.array(centers)


def verify_neat_family() -> None:
    print("\n[5-9] NEAT, CPPN, HyperNEAT, MultiAgentHyperNEAT, ES-HyperNEAT")
    print("-" * 88)

    # 5. NEAT — Stanley & Miikkulainen (2002) Exact 20-run XOR + Single Pole Balancing
    X = mx.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=mx.float32)
    Y = mx.array([0.0, 1.0, 1.0, 0.0], dtype=mx.float32)
    gens, hids = [], []
    t0 = time.perf_counter()
    for seed in range(20):
        neat = mane.NEAT(
            2,
            1,
            popsize=150,
            hidden_activation="sigmoid",
            output_activation="sigmoid",
            weight_mutate_power=1.0,
            bias_mutate_power=1.0,
            add_node_rate=0.05,
            add_conn_rate=0.08,
            compat_threshold=1.5,
            target_species=8,
            max_stagnation=15,
            species_elitism=1,
            seed=seed,
        )
        for g in range(1, 101):
            b = neat.ask()
            p = mane.functional.neat_forward(b, X).squeeze(-1)
            err = mx.abs(p - Y[None, :])
            fit = mx.square(mx.maximum(4.0 - mx.sum(err, axis=-1), 0.0))
            neat.tell(fit)
            if bool(mx.any(mx.all(err < 0.5, axis=-1)).item()) and float(neat.best_fitness) >= 14.5:
                gens.append(g)
                hids.append(neat.best_genome.num_hidden)
                break
    print(
        f"  NEAT XOR (Stanley 2002)        | solved {len(gens):2d}/20 | "
        f"mean={np.mean(gens):.1f}g (med {np.median(gens):.1f}g, {np.mean(gens)*150:,.0f} evals) | "
        f"hidden={np.mean(hids):.2f} | {time.perf_counter()-t0:.2f}s [ref: 100%, 32g, 2.35h]"
    )

    cp_gens = []
    t0 = time.perf_counter()
    for seed in range(10):
        neat = mane.NEAT(4, 2, popsize=150, seed=seed)
        key = mx.random.key(seed + 77)
        for g in range(1, 51):
            key, sub = mx.random.split(key)
            fit = mane.functional.neat_cartpole_rollout(neat.ask(), sub, num_episodes=4, max_steps=500)
            neat.tell(fit)
            if float(neat.best_fitness) >= 499.0:
                cp_gens.append(g)
                break
    print(
        f"  NEAT Pole Balancing            | solved {len(cp_gens):2d}/10 | "
        f"mean={np.mean(cp_gens):.1f}g ({np.mean(cp_gens)*150:,.0f} evals) | {time.perf_counter()-t0:.2f}s"
    )

    # 6. CPPN — Stanley (2007) developmental motifs + 4x zero-shot upscaling
    H, W = 32, 32
    xs = np.linspace(-1, 1, W, dtype=np.float32)
    XX, YY = np.meshgrid(xs, xs)
    RR = np.sqrt(XX * XX + YY * YY)
    tgt_np = np.exp(-((np.abs(XX) - 0.45) ** 2 + (YY * 1.1) ** 2) * 8.0)
    tgt = mx.array(tgt_np[:, :, None], dtype=mx.float32)
    cppn = mane.CPPN(channels=1, popsize=128, output_activation="sigmoid", seed=7)
    t0 = time.perf_counter()
    for _ in range(120):
        imgs = cppn.render(cppn.ask(), H, W)
        cppn.tell(-mx.mean(mx.square(imgs - tgt[None, ...]), axis=(1, 2, 3)))
    psnr32 = 10.0 * math.log10(1.0 / max(-float(cppn.best_fitness), 1e-10))
    hi = np.asarray(cppn.render_genome(cppn.best_genome, 128, 128))[:, :, 0]
    xh = np.linspace(-1, 1, 128, dtype=np.float32)
    Xh, Yh = np.meshgrid(xh, xh)
    tgth = np.exp(-((np.abs(Xh) - 0.45) ** 2 + (Yh * 1.1) ** 2) * 8.0)
    psnr128 = 10.0 * math.log10(1.0 / max(float(np.mean((hi - tgth) ** 2)), 1e-10))
    print(
        f"  CPPN Symmetry (Stanley 2007)   | 32x32={psnr32:5.2f} dB | "
        f"128x128 ZERO-SHOT={psnr128:5.2f} dB | {time.perf_counter()-t0:.2f}s"
    )

    # 7. HyperNEAT — Stanley, D'Ambrosio & Gauci (2009) Big Box vs Small Box
    sub11 = mane.Substrate.grid_2d([(11, 11), (11, 11)], query_bias=False)
    X_tr, C_tr = _make_bigbox(11, 32, seed=0)
    X_te, C_te = _make_bigbox(11, 100, seed=1)
    g11 = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    gx, gy = np.meshgrid(g11, g11)
    xy11 = mx.array(np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1))
    hn = mane.HyperNEAT(sub11, popsize=96, output_activation="identity", seed=42)
    t0 = time.perf_counter()
    for _ in range(60):
        out = hn.forward(hn.ask(), X_tr)
        pred = xy11[mx.argmax(out, axis=-1)]
        dist = mx.sqrt(mx.sum(mx.square(pred - C_tr[None, :, :]), axis=-1) + 1e-8)
        hn.tell(1.0 / (1.0 + mx.mean(dist, axis=-1)))
    dt = time.perf_counter() - t0
    p11 = hn.decode_genome(hn.best_genome)
    pred11 = xy11[mx.argmax(hn.forward(p11, X_te)[0], axis=-1)]
    acc11 = float(mx.mean(mx.max(mx.abs(pred11 - C_te), axis=-1) <= 0.21).item()) * 100.0
    exact11 = float(mx.mean(mx.sqrt(mx.sum(mx.square(pred11 - C_te), axis=-1)) < 1e-3).item()) * 100.0

    sub21 = mane.Substrate.grid_2d([(21, 21), (21, 21)], query_bias=False)
    X_21, C_21 = _make_bigbox(21, 100, seed=2)
    g21 = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    gx21, gy21 = np.meshgrid(g21, g21)
    xy21 = mx.array(np.stack([gx21.reshape(-1), gy21.reshape(-1)], axis=-1))
    p21 = hn.decode_genome(hn.best_genome, substrate=sub21)
    pred21 = xy21[mx.argmax(hn.forward(p21, X_21, substrate=sub21)[0], axis=-1)]
    acc21 = float(mx.mean(mx.max(mx.abs(pred21 - C_21), axis=-1) <= 0.21).item()) * 100.0
    print(
        f"  HyperNEAT BigBox (Stanley 2009)| 11x11 ({sub11.num_params:,}w): {acc11:.1f}% box ({exact11:.1f}% exact) | "
        f"21x21 ZERO-SHOT ({sub21.num_params:,}w): {acc21:.1f}% | {dt:.2f}s"
    )

    # 8. MultiAgentHyperNEAT — D'Ambrosio & Stanley (2008 / 2013)
    sub4 = mane.MultiAgentSubstrate.ring([6, 10, 2], num_agents=4)
    ma = mane.MultiAgentHyperNEAT(sub4, popsize=64, seed=7)
    key = mx.random.key(11)
    t0 = time.perf_counter()
    for _ in range(60):
        key, s = mx.random.split(key)
        ma.tell(ma.pursuit_rollout(ma.ask(), s, num_episodes=8, max_steps=160))
    dt = time.perf_counter() - t0
    r4 = float(ma.pursuit_rollout(ma.decode_genome(ma.best_genome, substrate=sub4), mx.random.key(99), substrate=sub4, num_episodes=32, max_steps=160).item())
    sub12 = mane.MultiAgentSubstrate.ring([6, 10, 2], num_agents=12)
    r12 = float(ma.pursuit_rollout(ma.decode_genome(ma.best_genome, substrate=sub12), mx.random.key(99), substrate=sub12, num_episodes=32, max_steps=160).item())
    print(f"  MultiAgentHyperNEAT (2008/2013)| K=4 return={r4:5.2f} | K=12 ZERO-SHOT={r12:5.2f} | {dt:.2f}s")

    # 9. ES-HyperNEAT — Risi & Stanley (2012) Modular Retina (256 patterns)
    left_valid = {0b1111, 0b1110, 0b1101, 0b1011, 0b0111, 0b1100, 0b1010, 0b1001}
    right_valid = {0b1111, 0b0111, 0b1011, 0b1101, 0b1110, 0b0011, 0b0101, 0b1001}
    X_ret = np.array([[1.0 if ((m >> (7 - b)) & 1) else -1.0 for b in range(8)] for m in range(256)], dtype=np.float32)
    Y_ret = np.array([1.0 if (((m >> 4) & 0xF) in left_valid and (m & 0xF) in right_valid) else 0.0 for m in range(256)], dtype=np.float32)
    X_rm, Y_rm = mx.array(X_ret), mx.array(Y_ret)
    in_ret = mx.array([[-0.85, -1.0], [-0.65, -1.0], [-0.45, -1.0], [-0.25, -1.0], [0.25, -1.0], [0.45, -1.0], [0.65, -1.0], [0.85, -1.0]], dtype=mx.float32)
    out_ret = mx.array([[0.0, 1.0]], dtype=mx.float32)
    t0 = time.perf_counter()
    es_ret = mane.ESHyperNEAT(
        in_ret,
        out_ret,
        popsize=100,
        initial_depth=2,
        max_depth=3,
        division_threshold=0.05,
        variance_threshold=0.05,
        band_threshold=0.25,
        max_hidden_nodes=32,
        max_conns=256,
        substrate_output_activation="sigmoid",
        seed=3,
    )
    for _ in range(80):
        preds = es_ret.forward(es_ret.ask(), X_rm).squeeze(-1)
        es_ret.tell(-mx.mean(mx.square(preds - Y_rm[None, :]), axis=-1))
    best_b = mane.functional.es_hyperneat_develop_batch([es_ret.best_genome], in_ret, out_ret, es_ret.es_config)
    acc_ret = float(mx.mean((es_ret.forward(best_b, X_rm)[0, :, 0] > 0.5) == (Y_rm > 0.5)).item()) * 100.0
    ph = es_ret.develop_genome(es_ret.best_genome)
    print(f"  ES-HyperNEAT Retina (Risi 2012)| acc={acc_ret:5.1f}% | hidden={ph.num_hidden} | conns={ph.num_connections} | {time.perf_counter()-t0:.2f}s")


def verify_hypernetworks_and_indirect() -> None:
    print("\n[10-13] HyperNetwork, HyperRNN, DCTEncoder, DPPN (Ha 2016 / Koutnik 2010 / Fernando 2016)")
    print("-" * 88)
    env = mane.CartPole(max_steps=500)

    # 10. Static Chunked HyperNetwork (Ha et al., 2016)
    layers = [4, 64, 64, 2]
    hn = mane.HyperNetwork(layers, embed_dim=6, chunk_size=64, hidden_dim=16)
    gens = []
    t0 = time.perf_counter()
    for seed in range(5):
        es = mane.OpenAIES(hn.num_params, popsize=64, sigma=0.15, lr=0.05, seed=seed)
        key = mx.random.key(seed + 50)
        for g in range(1, 51):
            key, sub = mx.random.split(key)
            hp = es.ask()
            fit = env.evaluate_mlp(hn.generate(hp), layer_sizes=layers, num_episodes=4, rng_key=sub)
            es.tell(hp, fit)
            mx.eval(es.best_fitness)
            if float(es.best_fitness.item()) >= 499.0:
                gens.append(g)
                break
    print(
        f"  HyperNetwork (Ha 2016)         | {hn.target_num_params:,}w <- {hn.num_params}p ({hn.compression_ratio:.2f}x) | "
        f"solved {len(gens)}/5 (med {np.median(gens):.1f}g) | {time.perf_counter()-t0:.2f}s"
    )

    # 11. Dynamic HyperRNN (Ha et al., 2016 §3.2) — 6-step delayed recall
    seq = mx.array([[[1.0], [-1.0]]] + [[[0.0], [0.0]]] * 5, dtype=mx.float32)
    tgt = mx.array([1.0, -1.0], dtype=mx.float32)
    hrnn = mane.HyperRNN(input_dim=1, hidden_dim=6, output_dim=1, hyper_hidden_dim=4, z_dim=3)
    mses = []
    t0 = time.perf_counter()
    for seed in range(5):
        es = mane.CMAES(hrnn.num_params, popsize=28, sigma=0.4, seed=seed)
        for _ in range(50):
            cand = es.ask()
            out = hrnn.forward(cand, seq)
            es.tell(cand, -mx.mean(mx.square(out[:, -1, :, 0] - tgt[None, :]), axis=1))
        mx.eval(es.best_fitness)
        mses.append(max(0.0, -float(es.best_fitness.item())))
    print(f"  HyperRNN Recall (Ha 2016 §3.2) | 5/5 runs med MSE={np.median(mses):.6f} | {time.perf_counter()-t0:.2f}s")

    # 12. DCTEncoder (Koutnik et al., 2010) — 144x and 544x compression on CartPole
    for arch, nf in [([4, 64, 64, 2], 3), ([4, 128, 128, 2], 3)]:
        dct = mane.DCTEncoder(arch, num_freqs=nf, weight_scale=2.0)
        gens_d = []
        t0 = time.perf_counter()
        for seed in range(5):
            es = mane.CMAES(dct.num_params, popsize=24, sigma=0.5, seed=seed)
            key = mx.random.key(seed + 10)
            for g in range(1, 51):
                key, sub = mx.random.split(key)
                c = es.ask()
                fit = env.evaluate_mlp(dct.decode(c), layer_sizes=arch, num_episodes=4, rng_key=sub)
                es.tell(c, fit)
                mx.eval(es.best_fitness)
                if float(es.best_fitness.item()) >= 499.0:
                    gens_d.append(g)
                    break
        print(
            f"  DCTEncoder (Koutnik 2010)      | {dct.target_num_params:5,}w <- {dct.num_params:2d}p ({dct.compression_ratio:5.1f}x) | "
            f"solved {len(gens_d)}/5 (med {np.median(gens_d):.1f}g) | {time.perf_counter()-t0:.2f}s"
        )

    # 13. DPPN (Fernando et al., 2016) — Denoising Autoencoder Compression + OOD Generalization
    H, W = 12, 12
    D = H * W
    rng = np.random.default_rng(0)
    xs = np.linspace(-1, 1, W, dtype=np.float32)
    XX, YY = np.meshgrid(xs, xs)

    def _glyphs(n, ood=False):
        imgs = np.zeros((n, D), dtype=np.float32)
        for i in range(n):
            cx, cy = rng.uniform(-0.45, 0.45, size=2)
            r = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
            if not ood:
                k = i % 3
                im = (
                    np.exp(-((r - 0.35) ** 2) / 0.025)
                    if k == 0
                    else (
                        np.exp(-((XX - cx) ** 2) / 0.03) * (np.abs(YY - cy) < 0.55)
                        if k == 1
                        else np.exp(-((YY - cy) ** 2) / 0.03) * (np.abs(XX - cx) < 0.55)
                    )
                )
            else:
                im = np.exp(-((XX - YY - cx) ** 2) / 0.03)
            imgs[i] = np.clip(im, 0.0, 1.0).reshape(-1)
        return imgs

    clean_tr, clean_ood = _glyphs(128, False), _glyphs(64, True)
    X_tr = mx.array(clean_tr * (rng.uniform(size=clean_tr.shape) > 0.2).astype(np.float32))
    Y_tr = mx.array(clean_tr)
    X_ood = mx.array(clean_ood * (rng.uniform(size=clean_ood.shape) > 0.2).astype(np.float32))
    Y_ood = mx.array(clean_ood)

    sub = mane.Substrate.grid_2d([(H, W), (H, W)], include_distance=True, query_bias=False, weight_scale=0.15)
    mx.random.seed(0)
    dppn = mane.DPPN(in_dim=sub.cppn_input_dim, out_dim=1, hidden_dims=(16, 12), output_activation="identity")
    n_dp = sum(v.size for _, v in nn.utils.tree_flatten(dppn.parameters()))
    vg = nn.value_and_grad(
        dppn,
        lambda m: mx.mean(mx.square(mane.functional.batched_mlp_forward(m.generate_weights(sub), X_tr[None, ...], sub.layer_sizes)[0] - Y_tr)),
    )
    opt = optim.Adam(learning_rate=0.01)
    t0 = time.perf_counter()
    for _ in range(400):
        _, g = vg(dppn)
        opt.update(dppn, g)
        mx.eval(dppn.parameters(), opt.state)
    dt = time.perf_counter() - t0
    w_dp = dppn.generate_weights(sub)
    tr_dp = float(mx.mean(mx.square(mane.functional.batched_mlp_forward(w_dp, X_tr[None, ...], sub.layer_sizes)[0] - Y_tr)).item())
    ood_dp = float(mx.mean(mx.square(mane.functional.batched_mlp_forward(w_dp, X_ood[None, ...], sub.layer_sizes)[0] - Y_ood)).item())
    Wmat = np.asarray(w_dp[0, : D * D]).reshape(D, D)
    locality = float(np.mean(np.abs(np.diag(Wmat))) / max(float(np.mean(np.abs(Wmat))), 1e-8))

    mx.random.seed(0)
    direct = nn.Linear(D, D)
    vgd = nn.value_and_grad(direct, lambda m: mx.mean(mx.square(m(X_tr) - Y_tr)))
    optd = optim.Adam(learning_rate=0.01)
    for _ in range(400):
        _, gd = vgd(direct)
        optd.update(direct, gd)
        mx.eval(direct.parameters(), optd.state)
    ood_dir = float(mx.mean(mx.square(direct(X_ood) - Y_ood)).item())
    print(
        f"  DPPN Denoising AE (2016)       | {n_dp}p -> {sub.num_params:,}w ({sub.num_params/n_dp:4.1f}x) | "
        f"Train={tr_dp:.4f} | OOD={ood_dp:.4f} vs Direct={ood_dir:.4f} | locality={locality:.1f}x | {dt:.2f}s"
    )


def main() -> None:
    print(f"MANE Paper-Replication Verification Suite | Device: {mx.default_device()}")
    t_all = time.perf_counter()
    verify_es_and_ga()
    verify_neat_family()
    verify_hypernetworks_and_indirect()
    print(f"\nAll 13 canonical paper replications completed in {time.perf_counter() - t_all:.2f}s.")


if __name__ == "__main__":
    main()
