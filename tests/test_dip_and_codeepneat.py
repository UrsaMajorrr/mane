import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mane
from mane import functional as F


def test_nsga2_nd_3d_pareto_fronts_and_nan_safety():
    """Verify exact Deb et al. (2002) 3-objective NSGA-II non-dominated sorting & NaN handling."""
    objs = mx.array(
        [
            [1.0, 0.0, 0.0],  # Front 0
            [0.0, 1.0, 0.0],  # Front 0
            [0.0, 0.0, 1.0],  # Front 0
            [0.6, 0.6, 0.6],  # Front 0 (non-dominated!)
            [0.5, 0.5, 0.5],  # Front 1 (dominated by [0.6,0.6,0.6])
            [0.2, 0.2, 0.2],  # Front 2 (dominated by Front 1)
            [0.9, float("nan"), 0.9],  # Front 3 (non-finite row strictly dominated)
        ],
        dtype=mx.float32,
    )
    ranks, crowd, scores = F.nsga2_rank_and_crowding_nd(objs)
    mx.eval(ranks, crowd, scores)
    assert list(np.asarray(ranks)) == [0, 0, 0, 0, 1, 2, 3]
    s = np.asarray(scores)
    assert min(s[:4]) > s[4] > s[5] > s[6]


def test_dip_age_tracking_and_from_modules_world_model():
    """Verify DIP.from_modules builds a 3-component [Vision, Memory, Controller] 3-obj NSGA-II optimizer."""
    vision = nn.Sequential(nn.Linear(6, 4), nn.Tanh())
    memory = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    ctrl = nn.Linear(4, 2)

    dip = mane.DIP.from_modules(
        [vision, memory, ctrl],
        protected_modules=(0, 1),  # Protect BOTH vision & memory -> 3-objective NSGA-II!
        module_mutate_probs=(0.25, 0.25, 0.90),
        popsize=24,
        offspring_size=24,
        init_sigma=0.3,
        seed=11,
    )
    assert dip.num_dims == (6 * 4 + 4) + (4 * 4 + 4) + (4 * 2 + 2)

    for _ in range(12):
        sols = dip.ask()
        parts = dip.split_params(sols)
        assert len(parts) == 3
        assert parts[0].shape == (24, 28)
        assert parts[1].shape == (24, 20)
        assert parts[2].shape == (24, 10)
        fit = -mx.mean(sols * sols, axis=1)
        ranks, ages = dip.tell(sols, fit)
        mx.eval(ranks, ages)
        assert ages.shape == (24, 2)

    ages_np = np.asarray(dip.pop_ages)
    assert dip.total_upstream_innovations > 10
    assert dip.pareto_front_size >= 2
    # Both young (protected) innovations and older co-adapted lineages coexist in population
    assert int(ages_np.min()) == 0 and int(ages_np.max()) >= 2


def test_dip_beats_standard_ga_on_coupled_credit_assignment():
    """Canonical Risi & Stanley (2021, AAAI) test: DIP solves upstream-downstream credit assignment."""
    d_enc, d_ctrl = 8, 16
    M_coup = mx.random.normal((d_enc, d_ctrl), key=mx.random.key(0)) * 1.1
    e_true = mx.ones((d_enc,), dtype=mx.float32) * 2.5

    def eval_hetero(X: mx.array) -> mx.array:
        enc = X[:, :d_enc]
        ctrl = X[:, d_enc:]
        rep_q = mx.exp(-0.22 * mx.mean((enc - e_true) ** 2, axis=1))
        target_ctrl = 2.0 * mx.sin(2.5 * (enc @ M_coup))
        ctrl_align = mx.exp(-2.8 * mx.mean((ctrl - target_ctrl) ** 2, axis=1))
        return rep_q * ctrl_align

    ga = mane.SimpleGA(d_enc + d_ctrl, popsize=64, sigma=0.20, elite_ratio=0.25, seed=3)
    dip = mane.DIP(
        [d_enc, d_ctrl],
        protected_modules=[0],
        module_mutate_probs=[0.20, 0.90],
        module_mutate_sigmas=[0.35, 0.22],
        popsize=64,
        offspring_size=64,
        init_sigma=0.25,
        seed=3,
    )
    for _ in range(140):
        sg = ga.ask()
        ga.tell(sg, eval_hetero(sg))
        sd = dip.ask()
        dip.tell(sd, eval_hetero(sd))

    ga_best = float(ga.best_fitness.item())
    assert dip.best_fitness > 2.0 * ga_best, f"Expected DIP ({dip.best_fitness:.3f}) >> GA ({ga_best:.3f})"
    assert dip.best_fitness > 0.30


def test_codeepneat_evolves_2d_cnn_and_mlp_architectures_on_metal():
    """Canonical Miikkulainen et al. (2019) CoDeepNEAT test: 2-population coevolution + MLX NAS."""
    rng = np.random.default_rng(7)
    H = 12
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, H), indexing="ij")
    xs, ys = [], []
    for c in range(4):
        for _ in range(32):
            ph = rng.uniform(0, 2 * np.pi)
            freq = rng.uniform(2.5, 4.0)
            if c == 0:
                img = np.sin(freq * xx * np.pi + ph)
            elif c == 1:
                img = np.sin(freq * yy * np.pi + ph)
            elif c == 2:
                img = np.sin(freq * np.hypot(xx, yy) * np.pi + ph)
            else:
                img = np.sin(freq * xx * np.pi + ph) * np.sin(freq * yy * np.pi + ph)
            xs.append((img + rng.normal(0, 0.25, size=(H, H)))[..., None].astype(np.float32))
            ys.append(c)
    perm = rng.permutation(len(ys))
    X = mx.array(np.stack(xs)[perm])
    y = mx.array(np.array(ys, dtype=np.int32)[perm])
    X_tr, y_tr, X_va, y_va = X[:96], y[:96], X[96:], y[96:]

    # 1. Spatial 2D CNN mode (Conv2d / DepthwiseSep / Residual)
    cdn = mane.CoDeepNEAT(
        input_dim=1,
        output_dim=4,
        spatial_mode=True,
        module_popsize=10,
        blueprint_popsize=6,
        assemblies_per_gen=6,
        width_choices=(8, 16),
        kernel_choices=(3, 5),
        seed=5,
    )
    for g in range(4):
        plans = cdn.ask()
        assert len(plans) == 6
        fits = []
        for i, plan in enumerate(plans):
            # Verify strict topological ordering of assembled edges
            for u, v in plan.edges:
                assert 0 <= u < v < len(plan.layers)
            fit, model = cdn.evaluate_supervised(plan, X_tr, y_tr, X_va, y_va, epochs=6, batch_size=32, seed=g * 20 + i)
            assert model.num_parameters > 0
            fits.append(fit)
        cdn.tell(fits)

    assert cdn.best_plan is not None
    assert cdn.best_fitness > 0.80, f"Expected CoDeepNEAT CNN >80% val fitness, got {cdn.best_fitness:.3f}"
    assert cdn.num_module_species >= 1 and cdn.num_blueprint_species >= 1

    # 2. Tabular / MLP mode (Linear / Residual) with multi-branch skip merges
    cdn_mlp = mane.CoDeepNEAT(
        input_dim=4,
        output_dim=3,
        spatial_mode=False,
        module_popsize=8,
        blueprint_popsize=6,
        assemblies_per_gen=6,
        mod_add_node_rate=0.6,
        mod_add_edge_rate=0.6,
        bp_add_node_rate=0.6,
        bp_add_edge_rate=0.6,
        seed=9,
    )
    x_tab = mx.random.normal((16, 4), key=mx.random.key(0))
    for _ in range(3):
        plans = cdn_mlp.ask()
        fits = []
        for plan in plans:
            m = cdn_mlp.build_model(plan)
            out = m(x_tab)
            mx.eval(out)
            assert out.shape == (16, 3)
            fits.append(float(-mx.mean(mx.square(out)).item()))
        cdn_mlp.tell(fits)
    assert cdn_mlp.generation == 3


def test_dip_and_codeepneat_validation_guards():
    with pytest.raises(ValueError):
        mane.DIP([], protected_modules=[0])
    with pytest.raises(ValueError):
        mane.DIP([4, 4], protected_modules=[5])
    with pytest.raises(ValueError):
        mane.CoDeepNEAT(4, 2, module_popsize=1)


def test_animate_deep_neuroevolution(tmp_path):
    """Smoke test for DIP & CoDeepNEAT 2x2 showcase animation."""
    dip_h = [
        {"gen": g, "ages": np.array([0, 2, 5]), "fits": np.array([0.2, 0.4, 0.6]), "ranks": np.array([0, 0, 0]),
         "dip_best": 0.3 * g, "ga_best": 0.1 * g, "innovs": 4 * g}
        for g in (1, 2)
    ]
    plan = {
        "num_modules": 1, "depth": 1, "lr": 0.003, "params": 420,
        "edges": [(0, 1), (1, 2)],
        "layers": [
            {"is_input": True, "is_output": False, "type": 1, "w": 1, "k": 3, "act": 1, "species": -1},
            {"is_input": False, "is_output": False, "type": 1, "w": 16, "k": 3, "act": 1, "species": 0},
            {"is_input": False, "is_output": True, "type": 1, "w": 4, "k": 1, "act": 1, "species": -1},
        ],
    }
    cdn_h = [{"gen": g, "val_acc": 0.5 + 0.2 * g, "mean_acc": 0.4 + 0.15 * g, "best_plan": plan, "mod_sp": 2, "bp_sp": 2} for g in (1, 2)]
    out = mane.viz.animate_deep_neuroevolution(dip_h, cdn_h, tmp_path / "deep_ne.gif", hold_end_frames=1, dpi=60)
    assert out.exists() and out.stat().st_size > 1000
