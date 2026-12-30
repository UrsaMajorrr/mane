"""Unit & integration tests for Neuro-Symbolic ARC Typed Expression DAGs & Pure-NEAT Co-Evolution."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F
from mane.symbolic import count_neat_topology, evaluate_solver_on_suite


def test_cpp_typed_expression_dag_ops_and_semantic_dedup():
    names = F.symbolic_primitive_names()
    fams = F.symbolic_op_families()
    assert len(names) == 36
    assert len(fams) == 8
    assert sorted(op for fam in fams for op in fam) == list(range(36))

    # Build a deceptive 4-node binary DAG: overlay(recolor_with_dom(diff(fill_bbox(x), x), keep_smallest_obj(x)), x)
    g = np.zeros((7, 7), dtype=np.int32)
    g[1:4, 1:4] = 1  # Large L-like block with an interior notch at (2, 2)
    g[2, 2] = 0
    g[5, 5] = 2      # Smallest marker object (color 2 red)
    gx = mx.array(g)

    def nd(nm, a0=0, a1=0):
        return F.DagNode(names.index(nm), a0, a1)

    dag = [
        nd("fill_bbox", 0),
        nd("diff", 1, 0),
        nd("keep_smallest_obj", 0),
        nd("recolor_with_dom", 2, 3),
        nd("overlay", 4, 0),
    ]
    trace = F.symbolic_dag_trace(gx, dag)
    assert len(trace) == 6
    out = np.asarray(trace[-1])
    # Exact check: notch (2,2) was filled with color 2 (smallest object's color!), rest preserved!
    expected = g.copy()
    expected[2, 2] = 2
    np.testing.assert_array_equal(out, expected)
    expr = F.symbolic_dag_to_string(dag)
    assert "overlay(" in expr and "recolor_with_dom(" in expr and "diff(" in expr

    # Semantic hash deduplication: rot90(rot90(x)) must have identical 64-bit hash to rot180(x)!
    p_rot180 = [nd("rot180", 0)]
    p_rot90x2 = [nd("rot90", 0), nd("rot90", 1)]
    res = F.symbolic_dag_eval_batch([gx], [mx.array(expected)], [p_rot180, p_rot90x2])
    assert res[0].semantic_hash == res[1].semantic_hash
    assert len(res[0].features) == 16
    assert all(np.isfinite(res[0].features))


def test_arc_json_loader_and_zero_shot_benchmark(tmp_path: Path):
    # Verify official ARC-AGI JSON task format loads and solves cleanly
    sample = {
        "train": [
            {"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
            {"input": [[2, 3], [0, 0]], "output": [[3, 2], [0, 0]]},
        ],
        "test": [
            {"input": [[4, 5, 0], [0, 0, 0]], "output": [[0, 5, 4], [0, 0, 0]]},
        ],
    }
    p = tmp_path / "flip_test.json"
    p.write_text(json.dumps(sample))
    task = mane.ARCTask.from_json(p)
    qd = mane.QDDagSearch(max_depth=3, seed=0)
    out = qd.solve(task, max_evals=80)
    assert out.solved_train and out.solved_test
    assert "flip_h" in out.best_expr

    tr, te = mane.make_arc_benchmark(seed=0)
    assert len(tr) == 24 and len(te) == 16
    # Verify every benchmark ground-truth DAG passes strict zero-shot test evaluation!
    for t in tr + te:
        assert t.verify_test(t.ground_truth_nodes), f"Ground truth failed on {t.name}"


def test_pure_neat_coevolution_and_fixed_mlp_pruner():
    tr, te = mane.make_arc_benchmark(seed=1)

    # Pure-NEAT Co-Evolution smoke test (fast CPU-compatible!)
    co = mane.CoEvolvedNEATPruner(popsize=12, top_k_families=3, seed=2)
    hist = co.coevolve(tr[:12], val_tasks=te[:4], gens=4, eval_budget=60, tasks_per_gen=4, seed=2)
    assert len(hist) == 4
    assert co.best_genome is not None
    n_hid, n_edges = count_neat_topology(co.best_genome)
    assert n_edges > 0

    qd = mane.QDDagSearch(max_depth=5, top_k_families=3, seed=2)
    pfn = co.make_pruner_fn(co.best_genome)
    res = evaluate_solver_on_suite(
        te[:4],
        lambda task, i: qd.solve(task, max_evals=100, pruner_fn=pfn, motifs=co.motifs, seed_offset=i),
    )
    assert res["solve_rate"] >= 0.0 and res["mean_evals"] <= 100.0

    # Fixed-MLP CMA-ES Pruner smoke test
    mlp = mane.FixedMLPDagPruner(hidden=8, popsize=8, seed=3)
    h_m = mlp.evolve(tr[:8], gens=3, eval_budget=60, tasks_per_gen=4, seed=3)
    assert len(h_m) == 3
