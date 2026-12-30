"""Neuro-Symbolic ARC Program Synthesis: Pure-NEAT Pruner & Typed Expression DAG Co-Evolution.

Implements a 5-way controlled experimental framework for discrete symbolic reasoning on
ARC-style 2D visual grid tasks (compatible with official ARC-AGI JSON files):

1. ``RandomDagSearch``      — Unpruned random Typed Expression DAG baseline.
2. ``ObjectiveDagGP``       — Objective-only tournament GP (exposes deceptive fitness traps).
3. ``QDDagSearch``          — MAP-Elites + 64-bit semantic output-hash deduplication.
4. ``FixedMLPDagPruner``    — Fixed dense 16→16→9 MLP pruner evolved via MANE ``CMAES``.
5. ``CoEvolvedNEATPruner``  — Pure-NEAT sparse architecture pruner co-evolving alongside a
                              discrete Typed Expression DAG population & motif library.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core
from mane.neat import NEAT
from mane.strategies import CMAES

NUM_UNARY_OPS = 30
NUM_TOTAL_OPS = 36
NUM_FAMILIES = 8
NUM_REL_FEATURES = 16

REL_FEATURE_NAMES = [
    "log_h_ratio",
    "log_w_ratio",
    "same_shape",
    "dens_cur",
    "dens_tgt",
    "dens_delta",
    "cols_cur",
    "cols_tgt",
    "cols_delta",
    "cell_overlap",
    "hsym_cur",
    "hsym_tgt",
    "vsym_cur",
    "vsym_tgt",
    "comp_delta",
    "depth_frac",
]


# ============================================================================
# 1. ARC Task Representation & Official JSON Loader + Compositional Benchmark
# ============================================================================


@dataclass
class ARCTask:
    """An ARC-style 2D visual reasoning task (3+ train pairs, 1+ unseen held-out test pairs)."""

    name: str
    train_inputs: list[mx.array]
    train_outputs: list[mx.array]
    test_inputs: list[mx.array]
    test_outputs: list[mx.array]
    depth: int = 1
    deceptive: bool = False
    ground_truth_nodes: list[_core.DagNode] = field(default_factory=list)

    @staticmethod
    def from_json(path: str | Path) -> ARCTask:
        """Load an official ARC-AGI JSON task file."""
        p = Path(path)
        data = json.loads(p.read_text())
        tr_in = [mx.array(np.asarray(pair["input"], dtype=np.int32)) for pair in data["train"]]
        tr_out = [mx.array(np.asarray(pair["output"], dtype=np.int32)) for pair in data["train"]]
        te_in = [mx.array(np.asarray(pair["input"], dtype=np.int32)) for pair in data["test"]]
        te_out = [
            mx.array(np.asarray(pair["output"], dtype=np.int32))
            for pair in data["test"]
            if "output" in pair
        ]
        return ARCTask(
            name=p.stem,
            train_inputs=tr_in,
            train_outputs=tr_out,
            test_inputs=te_in,
            test_outputs=te_out,
        )

    def verify_test(self, nodes: Sequence[_core.DagNode]) -> bool:
        """Strict zero-shot generalization check on ALL unseen held-out test grids."""
        if not self.test_outputs:
            return True
        res = _core.symbolic_dag_eval_batch(self.test_inputs, self.test_outputs, [list(nodes)])
        return bool(res[0].exact_match)


def _node(op_name: str, arg0: int = 0, arg1: int = 0) -> _core.DagNode:
    names = _core.symbolic_primitive_names()
    return _core.DagNode(names.index(op_name), int(arg0), int(arg1))


def _make_rich_grid(rng: np.random.Generator, h: int, w: int, kind: str = "objects") -> np.ndarray:
    """Generate diverse, crisp ARC-like input grids with distinct objects, frames, & colors."""
    g = np.zeros((h, w), dtype=np.int32)
    colors = rng.choice(np.arange(1, 10, dtype=np.int32), size=4, replace=False)

    if kind == "hollow_frames":
        # 2 rectangular frames with interior pockets + a small marker object
        r0 = int(rng.integers(0, max(1, h - 4)))
        c0 = int(rng.integers(0, max(1, w - 4)))
        fh = int(rng.integers(3, min(6, h - r0) + 1))
        fw = int(rng.integers(3, min(6, w - c0) + 1))
        g[r0 : r0 + fh, c0 : c0 + fw] = colors[0]
        g[r0 + 1 : r0 + fh - 1, c0 + 1 : c0 + fw - 1] = 0
        # Small separate marker object
        mr = (r0 + fh) % h
        mc = (c0 + fw) % w
        g[mr, mc] = colors[1]
        if mc + 1 < w and g[mr, mc + 1] == 0:
            g[mr, mc + 1] = colors[1]
        return g

    if kind == "sparse_pairs":
        # Scattered same-color pixel pairs in shared rows/cols for connect/gravity/symmetry
        for col in colors[:3]:
            r = int(rng.integers(0, h))
            c1, c2 = sorted(rng.choice(np.arange(w), size=2, replace=False).tolist())
            g[r, c1] = col
            g[r, c2] = col
        c_v = int(rng.integers(0, w))
        r1, r2 = sorted(rng.choice(np.arange(h), size=2, replace=False).tolist())
        g[r1, c_v] = colors[3]
        g[r2, c_v] = colors[3]
        return g

    if kind == "asymmetric_sprite":
        # Compact asymmetric pattern inside a small grid (ideal for mirror/tile/symmetry/rot)
        n_pix = int(rng.integers(max(3, (h * w) // 4), max(4, (h * w) // 2)))
        for _ in range(n_pix):
            r = int(rng.integers(0, h))
            c = int(rng.integers(0, max(1, (w + 1) // 2)))
            g[r, c] = colors[int(rng.integers(0, 2))]
        g[0, 0] = colors[0]
        g[h - 1, max(0, w // 2 - 1)] = colors[2]
        return g

    # Default "objects": 3 distinct connected components of different sizes & colors!
    # Object 1 (large, ~6-9 cells, L-shape or notched block so fill_bbox differs from x!)
    r1 = int(rng.integers(0, max(1, h - 3)))
    c1 = int(rng.integers(0, max(1, w - 3)))
    g[r1 : min(h, r1 + 3), c1 : min(w, c1 + 3)] = colors[0]
    if r1 + 1 < h and c1 + 1 < w:
        g[r1 + 1, c1 + 1] = 0  # notch/hole inside bounding box!
    if r1 + 2 < h and c1 + 2 < w:
        g[r1 + 2, c1 + 2] = 0

    # Object 2 (medium, 3-4 cells)
    r2 = (r1 + 4) % max(1, h - 1)
    c2 = (c1 + 4) % max(1, w - 1)
    g[r2 : min(h, r2 + 2), c2 : min(w, c2 + 2)] = colors[1]

    # Object 3 (small, 1-2 cells — unique smallest & rarest!)
    for _ in range(25):
        r3 = int(rng.integers(0, h))
        c3 = int(rng.integers(0, w))
        if g[r3, c3] == 0:
            g[r3, c3] = colors[2]
            break
    return g


def _build_task_from_dag(
    name: str,
    nodes: list[_core.DagNode],
    *,
    kind: str = "objects",
    train_shapes: Sequence[tuple[int, int]] = ((6, 6), (7, 8), (8, 7)),
    test_shapes: Sequence[tuple[int, int]] = ((9, 9), (7, 9)),
    deceptive: bool = False,
    seed: int = 0,
) -> ARCTask:
    rng = np.random.default_rng(int(seed))
    tr_in, tr_out, te_in, te_out = [], [], [], []
    for h, w in train_shapes:
        x = mx.array(_make_rich_grid(rng, h, w, kind=kind))
        y = _core.symbolic_dag_exec(x, nodes)
        tr_in.append(x)
        tr_out.append(y)
    for h, w in test_shapes:
        x = mx.array(_make_rich_grid(rng, h, w, kind=kind))
        y = _core.symbolic_dag_exec(x, nodes)
        te_in.append(x)
        te_out.append(y)
    return ARCTask(
        name=name,
        train_inputs=tr_in,
        train_outputs=tr_out,
        test_inputs=te_in,
        test_outputs=te_out,
        depth=len(nodes),
        deceptive=deceptive,
        ground_truth_nodes=list(nodes),
    )


def make_arc_benchmark(seed: int = 0) -> tuple[list[ARCTask], list[ARCTask]]:
    """Create strict train (24 tasks) and completely unseen held-out test (16 tasks) ARC DAG benchmarks.

    - Train tasks span Depths 1..4 across all 8 semantic op families (including binary DAGs).
    - Held-out test tasks are novel compositions (Depths 2..5) NEVER seen during evolution,
      including deceptive multi-branch binary DAGs where intermediate states score worse than `x`.
    """
    N = _node
    # Small shapes for expansion tasks (tile/mirror/upscale) so outputs stay crisp & <= 30x30
    sm_tr = ((3, 4), (4, 3), (4, 4))
    sm_te = ((5, 4), (4, 5))

    train_specs: list[tuple[str, list[_core.DagNode], str, bool, bool]] = [
        # Depth 1 (8 tasks — one per core family so Gen-0 NEAT pruners get immediate signal!)
        ("tr_rot90", [N("rot90", 0)], "objects", False, False),
        ("tr_crop_largest", [N("crop_largest_obj", 0)], "objects", False, False),
        ("tr_mirror_h", [N("mirror_h_concat", 0)], "asymmetric_sprite", True, False),
        ("tr_sym_h", [N("symmetrize_h", 0)], "asymmetric_sprite", False, False),
        ("tr_grav_down", [N("gravity_down", 0)], "sparse_pairs", False, False),
        ("tr_fill_enc", [N("fill_enclosed", 0)], "hollow_frames", False, False),
        ("tr_size_rank", [N("recolor_by_size_rank", 0)], "objects", False, False),
        ("tr_connect", [N("connect_same_color", 0)], "sparse_pairs", False, False),
        # Depth 2 (8 tasks)
        ("tr_crop_tile", [N("crop_largest_obj", 0), N("tile_2x2", 1)], "objects", False, True),
        ("tr_grav_flip", [N("gravity_down", 0), N("flip_h", 1)], "sparse_pairs", False, True),
        ("tr_crop_rot90", [N("crop_nonbg", 0), N("rot90", 1)], "objects", False, True),
        ("tr_sym_swap", [N("symmetrize_h", 0), N("swap_top2_colors", 1)], "asymmetric_sprite", False, True),
        ("tr_fill_outline", [N("fill_bbox", 0), N("outline_objs", 1)], "objects", False, True),
        ("tr_keep_small_up", [N("crop_smallest_obj", 0), N("upscale_2x", 1)], "objects", False, True),
        ("tr_diff_bbox", [N("fill_bbox", 0), N("diff", 1, 0)], "objects", False, True),
        ("tr_overlay_flip", [N("flip_h", 0), N("overlay", 1, 0)], "asymmetric_sprite", False, False),
        # Depth 3 (6 tasks — multi-step + binary recombinations!)
        ("tr_crop_mir_rot", [N("crop_largest_obj", 0), N("mirror_h_concat", 1), N("flip_v", 2)], "objects", False, True),
        ("tr_grav_sym_inv", [N("gravity_left", 0), N("symmetrize_v", 1), N("swap_top2_colors", 2)], "sparse_pairs", False, True),
        ("tr_fill_diff_over", [N("fill_bbox", 0), N("diff", 1, 0), N("recolor_by_size_rank", 2)], "objects", False, True),
        ("tr_recol_large_by_small", [N("keep_largest_obj", 0), N("keep_smallest_obj", 0), N("recolor_with_dom", 1, 2)], "objects", False, True),
        ("tr_hconcat_rot", [N("crop_nonbg", 0), N("flip_v", 1), N("hconcat", 1, 2)], "asymmetric_sprite", True, True),
        ("tr_enc_crop_up", [N("fill_enclosed", 0), N("crop_nonbg", 1), N("upscale_2x", 2)], "hollow_frames", False, True),
        # Depth 4 (2 challenging training binary-DAG tasks!)
        (
            "tr_deceptive_paint_holes",
            [
                N("fill_bbox", 0),
                N("diff", 1, 0),
                N("keep_smallest_obj", 0),
                N("recolor_with_dom", 2, 3),
            ],
            "objects",
            False,
            True,
        ),
        (
            "tr_sym_tile_swap",
            [
                N("crop_nonbg", 0),
                N("symmetrize_h", 1),
                N("mirror_v_concat", 2),
                N("swap_top2_colors", 3),
            ],
            "asymmetric_sprite",
            True,
            True,
        ),
    ]

    # 16 COMPLETELY UNSEEN HELD-OUT COMPOSITIONAL TASKS (Depths 2..5)!
    test_specs: list[tuple[str, list[_core.DagNode], str, bool, bool]] = [
        # Depth 2 unseen compositions (4)
        ("te_crop_mirv", [N("crop_largest_obj", 0), N("mirror_v_concat", 1)], "objects", False, True),
        ("te_grav_r_rot", [N("gravity_right", 0), N("rot180", 1)], "sparse_pairs", False, True),
        ("te_sym_rot_up", [N("symmetrize_rot", 0), N("upscale_2x", 1)], "asymmetric_sprite", True, True),
        ("te_conn_rank", [N("connect_same_color", 0), N("recolor_by_size_rank", 1)], "sparse_pairs", False, True),
        # Depth 3 unseen compositions (6)
        ("te_crop_rot_tile", [N("crop_largest_obj", 0), N("rot90", 1), N("tile_2x2", 2)], "objects", False, True),
        ("te_grav_down_sym_h", [N("gravity_down", 0), N("symmetrize_h", 1), N("invert_bg", 2)], "sparse_pairs", False, True),
        ("te_rarest_crop_up", [N("extract_rarest_color", 0), N("crop_nonbg", 1), N("upscale_2x", 2)], "objects", False, True),
        ("te_enc_outline_swap", [N("fill_enclosed", 0), N("outline_objs", 1), N("swap_top2_colors", 2)], "hollow_frames", False, True),
        ("te_vconcat_flip", [N("crop_nonbg", 0), N("rot180", 1), N("vconcat", 1, 2)], "asymmetric_sprite", True, True),
        ("te_diff_grav_rank", [N("fill_bbox", 0), N("diff", 1, 0), N("gravity_down", 2)], "objects", False, True),
        # Depth 4 unseen deceptive binary DAGs (4)
        (
            "te_deceptive_overlay_recolor",
            [
                N("keep_largest_obj", 0),
                N("keep_smallest_obj", 0),
                N("recolor_with_dom", 1, 2),
                N("overlay", 3, 0),
            ],
            "objects",
            False,
            True,
        ),
        (
            "te_deceptive_bbox_hole_overlay",
            [
                N("fill_bbox", 0),
                N("diff", 1, 0),
                N("swap_top2_colors", 0),
                N("overlay", 2, 3),
            ],
            "objects",
            False,
            True,
        ),
        (
            "te_crop_sym_mir_rot",
            [
                N("crop_nonbg", 0),
                N("symmetrize_v", 1),
                N("mirror_h_concat", 2),
                N("rot90", 3),
            ],
            "asymmetric_sprite",
            True,
            True,
        ),
        (
            "te_conn_enc_crop_flip",
            [
                N("connect_same_color", 0),
                N("fill_enclosed", 1),
                N("crop_nonbg", 2),
                N("flip_h", 3),
            ],
            "sparse_pairs",
            False,
            True,
        ),
        # Depth 5 unseen deep deceptive binary DAGs (2)
        (
            "te_deep_hole_paint_overlay",
            [
                N("fill_bbox", 0),
                N("diff", 1, 0),
                N("keep_smallest_obj", 0),
                N("recolor_with_dom", 2, 3),
                N("overlay", 4, 0),
            ],
            "objects",
            False,
            True,
        ),
        (
            "te_deep_crop_rank_mir_rot_swap",
            [
                N("recolor_by_size_rank", 0),
                N("crop_largest_obj", 1),
                N("mirror_h_concat", 2),
                N("rot270", 3),
                N("tile_2x2", 4),
            ],
            "objects",
            False,
            True,
        ),
    ]

    train_tasks = [
        _build_task_from_dag(
            nm,
            nds,
            kind=kd,
            train_shapes=sm_tr if small else ((6, 6), (7, 8), (8, 7)),
            test_shapes=sm_te if small else ((9, 9), (7, 9)),
            deceptive=dec,
            seed=seed + 100 + i * 7,
        )
        for i, (nm, nds, kd, small, dec) in enumerate(train_specs)
    ]
    test_tasks = [
        _build_task_from_dag(
            nm,
            nds,
            kind=kd,
            train_shapes=sm_tr if small else ((6, 7), (8, 6), (7, 8)),
            test_shapes=sm_te if small else ((9, 8), (8, 9)),
            deceptive=dec,
            seed=seed + 5000 + i * 13,
        )
        for i, (nm, nds, kd, small, dec) in enumerate(test_specs)
    ]
    return train_tasks, test_tasks


# ============================================================================
# 2. Fast NEAT Genome Forward Pass (Zero-Overhead CPU Vectorized Evaluation)
# ============================================================================


def _neat_act(x: np.ndarray, act_type: Any) -> np.ndarray:
    a = int(getattr(act_type, "value", act_type))
    if a == 0:  # Identity
        return x
    if a == 1:  # Tanh
        return np.tanh(x)
    if a == 2:  # Sigmoid
        return 1.0 / (1.0 + np.exp(-np.clip(4.9 * x, -20.0, 20.0)))
    if a == 3:  # ReLU
        return np.maximum(0.0, x)
    if a == 4:  # Sin
        return np.sin(np.pi * x)
    if a == 5:  # Gaussian
        return np.exp(-np.clip(x * x, 0.0, 20.0))
    return x


def compile_neat_pruner(genome: _core.NeatGenome) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Pre-compile a pure-NEAT genome's topological evaluation schedule for fast CPU batch inference."""
    nodes = genome.nodes
    in_ids: list[int] = []
    out_ids: list[int] = []
    act_types: dict[int, int] = {}
    biases: dict[int, float] = {}
    for n in nodes:
        act_types[n.id] = int(getattr(n.activation, "value", n.activation))
        biases[n.id] = float(n.bias)
        if n.type == _core.NeatNodeType.Input:
            in_ids.append(n.id)
        elif n.type == _core.NeatNodeType.Output:
            out_ids.append(n.id)

    incoming: dict[int, list[tuple[int, float]]] = {n.id: [] for n in nodes}
    indeg: dict[int, int] = {n.id: 0 for n in nodes}
    adj: dict[int, list[int]] = {n.id: [] for n in nodes}
    for c in genome.connections:
        if not c.enabled:
            continue
        if c.in_node in incoming and c.out_node in incoming:
            incoming[c.out_node].append((c.in_node, float(c.weight)))
            adj[c.in_node].append(c.out_node)
            indeg[c.out_node] += 1

    q = [nid for nid, d in indeg.items() if d == 0]
    in_set = set(in_ids)
    eval_ops: list[tuple[int, float, int, list[tuple[int, float]]]] = []
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        if u not in in_set:
            eval_ops.append((u, biases[u], act_types[u], incoming[u]))
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    n_out = len(out_ids)

    def _forward(features_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(features_2d, dtype=np.float32)
        M = X.shape[0]
        vals: dict[int, np.ndarray] = {}
        for i, nid in enumerate(in_ids):
            vals[nid] = X[:, i] if i < X.shape[1] else np.zeros((M,), dtype=np.float32)
        for nid, b, act_id, inc in eval_ops:
            acc = np.full((M,), b, dtype=np.float32)
            for src, w in inc:
                v = vals.get(src)
                if v is not None:
                    acc = acc + w * v
            vals[nid] = _neat_act(acc, act_id)
        out_mat = np.zeros((M, n_out), dtype=np.float32)
        for j, nid in enumerate(out_ids):
            v = vals.get(nid)
            if v is not None:
                out_mat[:, j] = v
        return out_mat[:, :NUM_FAMILIES], out_mat[:, NUM_FAMILIES]

    return _forward


def eval_neat_pruner_genome(genome: _core.NeatGenome, features_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a pure-NEAT pruner genome on `(M, 16)` relational features -> `(fam_logits[M,8], state_val[M])`."""
    return compile_neat_pruner(genome)(features_2d)


def count_neat_topology(genome: _core.NeatGenome) -> tuple[int, int]:
    """Return `(num_hidden_nodes, num_enabled_connections)` of a NEAT genome."""
    hidden = sum(1 for n in genome.nodes if n.type == _core.NeatNodeType.Hidden)
    edges = sum(1 for c in genome.connections if c.enabled)
    return hidden, edges


# ============================================================================
# 3. Budget-Matched Discrete Typed Expression DAG Solvers
# ============================================================================


@dataclass
class SearchOutcome:
    solved_train: bool
    solved_test: bool
    evals_used: int
    best_fitness: float
    best_nodes: list[_core.DagNode]
    best_expr: str
    archive_size: int
    unique_semantics: int
    archive_grid: np.ndarray | None = None  # (8, 8) fitness grid for visualization


def _sample_next_node(
    cur_len: int,
    rng: np.random.Generator,
    allowed_ops: Sequence[int],
) -> _core.DagNode:
    """Sample a valid new Typed Expression DAG node extending a DAG of length `cur_len`."""
    op_id = int(allowed_ops[int(rng.integers(0, len(allowed_ops)))])
    # Node indices available so far: 0 (input x) .. cur_len (most recent output)
    # Bias arg0 strongly toward the latest node `cur_len` while allowing earlier branches!
    if cur_len == 0:
        a0 = 0
    elif float(rng.random()) < 0.72:
        a0 = cur_len
    else:
        a0 = int(rng.integers(0, cur_len + 1))

    if op_id >= NUM_UNARY_OPS:
        if cur_len == 0:
            a1 = 0
        else:
            # For binary ops (overlay, diff, recolor_with_dom), pick a distinct second branch!
            choices = [idx for idx in range(cur_len + 1) if idx != a0]
            a1 = int(choices[int(rng.integers(0, len(choices)))]) if choices else 0
    else:
        a1 = 0
    return _core.DagNode(op_id, a0, a1)


def _mutate_dag(
    parent: list[_core.DagNode],
    rng: np.random.Generator,
    allowed_ops: Sequence[int],
    max_depth: int,
    motifs: Sequence[list[_core.DagNode]] = (),
) -> list[_core.DagNode]:
    """Mutate a Typed Expression DAG: extend by 1 node, append a co-evolved motif, or rewrite a node."""
    # Optional co-evolved 2-node motif reuse!
    if motifs and len(parent) + 2 <= max_depth and float(rng.random()) < 0.16:
        motif = motifs[int(rng.integers(0, len(motifs)))]
        base = len(parent)
        out = list(parent)
        for m_i, mn in enumerate(motif):
            a0 = base if mn.arg0 == 0 else (base + mn.arg0)
            a1 = base if mn.arg1 == 0 else (base + mn.arg1)
            a0 = min(a0, len(out))
            a1 = min(a1, len(out))
            out.append(_core.DagNode(mn.op_id, a0, a1))
        return out

    if not parent or (len(parent) < max_depth and float(rng.random()) < 0.72):
        return list(parent) + [_sample_next_node(len(parent), rng, allowed_ops)]

    # Rewrite op or wiring of an existing node (or trim tail if at max depth)
    out = [_core.DagNode(nd.op_id, nd.arg0, nd.arg1) for nd in parent]
    if float(rng.random()) < 0.18 and len(out) > 1:
        return out[:-1]
    pos = int(rng.integers(0, len(out)))
    out[pos] = _sample_next_node(pos, rng, allowed_ops)
    return out


class RandomDagSearch:
    """Baseline 1: Uniform random Typed Expression DAG search under a strict eval budget."""

    def __init__(self, *, max_depth: int = 5, batch_size: int = 16, seed: int = 0) -> None:
        self.max_depth = int(max_depth)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._all_ops = list(range(NUM_TOTAL_OPS))

    def solve(self, task: ARCTask, *, max_evals: int = 200, seed_offset: int = 0) -> SearchOutcome:
        rng = np.random.default_rng(self.seed + seed_offset)
        evals = 0
        best_fit = -1.0
        best_nodes: list[_core.DagNode] = []
        seen: set[int] = set()

        while evals < max_evals:
            bs = min(self.batch_size, max_evals - evals)
            progs = []
            for _ in range(bs):
                d = int(rng.integers(1, self.max_depth + 1))
                p: list[_core.DagNode] = []
                for step in range(d):
                    p.append(_sample_next_node(step, rng, self._all_ops))
                progs.append(p)
            res = _core.symbolic_dag_eval_batch(task.train_inputs, task.train_outputs, progs)
            for p, r in zip(progs, res):
                evals += 1
                seen.add(int(r.semantic_hash))
                if r.cell_fitness > best_fit:
                    best_fit = float(r.cell_fitness)
                    best_nodes = p
                if r.exact_match:
                    ok_test = task.verify_test(p)
                    if ok_test:
                        return SearchOutcome(
                            True, True, evals, 1.0, p, _core.symbolic_dag_to_string(p), len(seen), len(seen)
                        )
        return SearchOutcome(
            False, False, evals, best_fit, best_nodes, _core.symbolic_dag_to_string(best_nodes), len(seen), len(seen)
        )


class ObjectiveDagGP:
    """Baseline 2: Objective-only tournament GP maximizing raw cell accuracy (deceptive landscape)."""

    def __init__(self, *, max_depth: int = 5, popsize: int = 24, seed: int = 0) -> None:
        self.max_depth = int(max_depth)
        self.popsize = int(popsize)
        self.seed = int(seed)
        self._all_ops = list(range(NUM_TOTAL_OPS))

    def solve(self, task: ARCTask, *, max_evals: int = 200, seed_offset: int = 0) -> SearchOutcome:
        rng = np.random.default_rng(self.seed + seed_offset)
        # Initialize with identity + depth-1 random ops
        pop: list[list[_core.DagNode]] = [[]] + [
            [_sample_next_node(0, rng, self._all_ops)] for _ in range(min(self.popsize - 1, max_evals - 1))
        ]
        evals = 0
        best_fit = -1.0
        best_nodes: list[_core.DagNode] = []
        seen: set[int] = set()

        while evals < max_evals:
            cur_batch = pop[: max_evals - evals]
            res = _core.symbolic_dag_eval_batch(task.train_inputs, task.train_outputs, cur_batch)
            scores = []
            for p, r in zip(cur_batch, res):
                evals += 1
                seen.add(int(r.semantic_hash))
                sc = float(r.cell_fitness) - 0.005 * float(len(p))
                scores.append(sc)
                if r.cell_fitness > best_fit:
                    best_fit = float(r.cell_fitness)
                    best_nodes = p
                if r.exact_match and task.verify_test(p):
                    return SearchOutcome(
                        True, True, evals, 1.0, p, _core.symbolic_dag_to_string(p), len(cur_batch), len(seen)
                    )
            if evals >= max_evals:
                break

            # Pure objective elitism + tournament selection (no behavioral archive!)
            order = np.argsort(scores)[::-1]
            next_pop = [cur_batch[int(order[0])]]
            while len(next_pop) < self.popsize:
                t_idx = rng.integers(0, len(cur_batch), size=min(4, len(cur_batch)))
                winner = int(t_idx[int(np.argmax([scores[i] for i in t_idx]))])
                next_pop.append(_mutate_dag(cur_batch[winner], rng, self._all_ops, self.max_depth))
            pop = next_pop

        return SearchOutcome(
            False, False, evals, best_fit, best_nodes, _core.symbolic_dag_to_string(best_nodes), self.popsize, len(seen)
        )


class QDDagSearch:
    """Method 3/4/5 Search Core: MAP-Elites + 64-bit Semantic Output-Hash Deduplication.

    - Without ``pruner_fn``: Pure Unpruned Quality-Diversity stepping-stone search.
    - With ``pruner_fn(feats_2d) -> (fam_logits[M,8], state_val[M])``: Neural-pruned QD search!
    """

    def __init__(
        self,
        *,
        max_depth: int = 5,
        grid_size: int = 5,
        batch_size: int = 12,
        top_k_families: int = 2,
        seed: int = 0,
    ) -> None:
        self.max_depth = int(max_depth)
        self.grid_size = int(grid_size)
        self.batch_size = int(batch_size)
        self.top_k_families = int(top_k_families)
        self.seed = int(seed)
        self._families = _core.symbolic_op_families()
        self._all_ops = list(range(NUM_TOTAL_OPS))

    def solve(
        self,
        task: ARCTask,
        *,
        max_evals: int = 200,
        pruner_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        motifs: Sequence[list[_core.DagNode]] = (),
        seed_offset: int = 0,
        record_grid: bool = False,
    ) -> SearchOutcome:
        rng = np.random.default_rng(self.seed + seed_offset)
        G = self.grid_size

        # Archive maps cell (r, c) -> (nodes, cell_fitness, features_16, semantic_hash)
        archive: dict[tuple[int, int], tuple[list[_core.DagNode], float, np.ndarray, int]] = {}
        # Semantic dedup map: hash -> shortest program length seen so far
        seen_hashes: dict[int, int] = {}
        # Never re-evaluate the exact same (parent_semantic_hash, op_id, arg0, arg1) transition!
        tried_transitions: set[tuple[int, int, int, int]] = set()
        # Expansion count per semantic hash so we never stall on a single exhausted parent
        expand_counts: dict[int, int] = {}

        # Always seed with identity `x` (0 nodes)
        r0 = _core.symbolic_dag_eval_batch(task.train_inputs, task.train_outputs, [[]])[0]
        evals = 1
        f0 = np.asarray(r0.features, dtype=np.float32)
        c0 = (min(G - 1, int(r0.bd0 * G)), min(G - 1, int(r0.bd1 * G)))
        h0 = int(r0.semantic_hash)
        archive[c0] = ([], float(r0.cell_fitness), f0, h0)
        seen_hashes[h0] = 0
        best_fit = float(r0.cell_fitness)
        best_nodes: list[_core.DagNode] = []

        if r0.exact_match and task.verify_test([]):
            grid_arr = np.full((G, G), np.nan, dtype=np.float32) if record_grid else None
            if grid_arr is not None:
                grid_arr[c0] = 1.0
            return SearchOutcome(True, True, evals, 1.0, [], "x", 1, 1, grid_arr)

        def _ingest(progs: list[list[_core.DagNode]]) -> SearchOutcome | None:
            nonlocal evals, best_fit, best_nodes
            if not progs:
                return None
            res = _core.symbolic_dag_eval_batch(task.train_inputs, task.train_outputs, progs)
            for p, r in zip(progs, res):
                evals += 1
                if r.cell_fitness > best_fit:
                    best_fit = float(r.cell_fitness)
                    best_nodes = p
                if r.exact_match and task.verify_test(p):
                    grid_arr = None
                    if record_grid:
                        grid_arr = np.full((G, G), np.nan, dtype=np.float32)
                        for (rr, cc), (_, cf, _, _) in archive.items():
                            grid_arr[rr, cc] = cf
                        grid_arr[min(G - 1, int(r.bd0 * G)), min(G - 1, int(r.bd1 * G))] = 1.0
                    return SearchOutcome(
                        True, True, evals, 1.0, p, _core.symbolic_dag_to_string(p), len(archive), len(seen_hashes), grid_arr
                    )

                sh = int(r.semantic_hash)
                plen = len(p)
                if sh in seen_hashes and seen_hashes[sh] <= plen:
                    continue
                seen_hashes[sh] = plen

                cell = (min(G - 1, int(r.bd0 * G)), min(G - 1, int(r.bd1 * G)))
                feat = np.asarray(r.features, dtype=np.float32)
                if cell not in archive:
                    archive[cell] = (p, float(r.cell_fitness), feat, sh)
                else:
                    old_p, old_f, _, _ = archive[cell]
                    new_score = float(r.cell_fitness) - 0.015 * plen
                    old_score = old_f - 0.015 * len(old_p)
                    if new_score > old_score:
                        archive[cell] = (p, float(r.cell_fitness), feat, sh)
            return None

        # First-wave expansion from `x` (pruner selects top-k families -> dramatic early pruning!)
        if pruner_fn is not None:
            fam_l, _ = pruner_fn(f0[None, :])
            top_fams = np.argsort(fam_l[0])[::-1][: self.top_k_families]
            first_ops = [op for fi in top_fams for op in self._families[int(fi)] if op < NUM_UNARY_OPS]
        else:
            first_ops = list(range(NUM_UNARY_OPS))
            rng.shuffle(first_ops)

        init_progs = []
        for op in first_ops:
            if evals + len(init_progs) >= max_evals:
                break
            tried_transitions.add((h0, op, 0, 0))
            init_progs.append([_core.DagNode(op, 0, 0)])
        hit = _ingest(init_progs)
        if hit is not None:
            return hit

        # Main QD Stepping-Stone Expansion Loop (zero duplicate transitions!)
        while evals < max_evals:
            elites = [e for e in archive.values() if len(e[0]) < self.max_depth]
            if not elites:
                elites = list(archive.values())
            M = len(elites)
            bs = min(self.batch_size, max_evals - evals)

            if pruner_fn is not None:
                feats_mat = np.stack([e[2] for e in elites], axis=0)  # (M, 16)
                fam_logits, state_vals = pruner_fn(feats_mat)
                # Penalize heavily re-expanded parents so beam stays diverse across stepping stones!
                pen = np.array([0.28 * expand_counts.get(e[3], 0) for e in elites], dtype=np.float32)
                sv = np.clip(state_vals - pen, -6.0, 6.0)
                sv = sv - np.max(sv)
                p_probs = np.exp(2.4 * sv)
                p_probs /= np.sum(p_probs)
            else:
                fam_logits = None
                # Unpruned QD (MAP-Elites + curiosity): 50% uniform stepping-stone diversity + 50% fitness-curiosity
                fit_pen = np.array(
                    [e[1] - 0.08 * expand_counts.get(e[3], 0) for e in elites],
                    dtype=np.float32,
                )
                fp = fit_pen - np.max(fit_pen)
                soft = np.exp(4.0 * fp)
                soft /= np.sum(soft)
                p_probs = 0.50 * (np.ones((M,), dtype=np.float32) / M) + 0.50 * soft

            progs: list[list[_core.DagNode]] = []
            for _ in range(bs):
                pi = int(rng.choice(M, p=p_probs))
                parent_nodes, _, _, phash = elites[pi]
                expand_counts[phash] = expand_counts.get(phash, 0) + 1

                if fam_logits is not None:
                    # Ranked op selection across pruner's family ordering (prioritizing top-k families,
                    # cleanly falling back to lower-ranked families only when top-k are exhausted!)
                    fam_order = np.argsort(fam_logits[pi])[::-1]
                    cand_ops = [op for fi in fam_order for op in self._families[int(fi)]]
                else:
                    cand_ops = list(self._all_ops)
                    rng.shuffle(cand_ops)

                # Optional co-evolved 2-node motif expansion (only when pruner enabled & motifs exist)
                if motifs and len(parent_nodes) + 2 <= self.max_depth and float(rng.random()) < 0.14:
                    motif = motifs[int(rng.integers(0, len(motifs)))]
                    base = len(parent_nodes)
                    child = list(parent_nodes)
                    for mn in motif:
                        a0 = base if mn.arg0 == 0 else min(base + mn.arg0, len(child))
                        a1 = base if mn.arg1 == 0 else min(base + mn.arg1, len(child))
                        child.append(_core.DagNode(mn.op_id, a0, a1))
                    progs.append(child)
                    continue

                # Pick an UNTRIED (parent_hash, op_id, arg0, arg1) transition OR cross-elite binary DAG splice!
                cur_len = len(parent_nodes)
                chosen: _core.DagNode | None = None
                spliced_child: list[_core.DagNode] | None = None
                for op in cand_ops:
                    if op >= NUM_UNARY_OPS and cur_len == 0:
                        continue
                    a0 = cur_len
                    if op >= NUM_UNARY_OPS:
                        # 1) Try intra-DAG binary recombination with input `0` or an earlier branch
                        #    (for `recolor_with_dom` (35), combining with `x` is rarely distinct from recolor,
                        #     so prioritize cross-elite QD splice first!)
                        prefer_splice = (op == 35) and M > 1 and (cur_len + 2 <= self.max_depth)
                        if not prefer_splice:
                            a1_cands = [0] + [idx for idx in range(cur_len - 1, 0, -1)]
                            for a1 in a1_cands:
                                key = (phash, op, a0, a1)
                                if key not in tried_transitions:
                                    tried_transitions.add(key)
                                    chosen = _core.DagNode(op, a0, a1)
                                    break
                        # 2) Cross-elite QD DAG splice: combine two distinct stepping stones from the archive!
                        if chosen is None and M > 1 and cur_len + 2 <= self.max_depth:
                            partner_order = rng.permutation(M)
                            for qi in partner_order:
                                q_nodes, _, _, qhash = elites[int(qi)]
                                if not q_nodes or qhash == phash:
                                    continue
                                if cur_len + len(q_nodes) + 1 > self.max_depth:
                                    continue
                                skey = (phash, op, -1, qhash)
                                if skey in tried_transitions:
                                    continue
                                tried_transitions.add(skey)
                                shifted_q = [
                                    _core.DagNode(
                                        nd.op_id,
                                        0 if nd.arg0 == 0 else cur_len + nd.arg0,
                                        0 if nd.arg1 == 0 else cur_len + nd.arg1,
                                    )
                                    for nd in q_nodes
                                ]
                                spliced_child = (
                                    list(parent_nodes)
                                    + shifted_q
                                    + [_core.DagNode(op, cur_len, cur_len + len(q_nodes))]
                                )
                                break
                        # Fallback to intra-DAG if splice exhausted for `recolor_with_dom`
                        if chosen is None and spliced_child is None and prefer_splice:
                            a1_cands = [0] + [idx for idx in range(cur_len - 1, 0, -1)]
                            for a1 in a1_cands:
                                key = (phash, op, a0, a1)
                                if key not in tried_transitions:
                                    tried_transitions.add(key)
                                    chosen = _core.DagNode(op, a0, a1)
                                    break
                    else:
                        key = (phash, op, a0, 0)
                        if key not in tried_transitions:
                            tried_transitions.add(key)
                            chosen = _core.DagNode(op, a0, 0)
                    if chosen is not None or spliced_child is not None:
                        break

                if spliced_child is not None:
                    progs.append(spliced_child)
                elif chosen is not None and cur_len < self.max_depth:
                    progs.append(list(parent_nodes) + [chosen])
                else:
                    progs.append(_mutate_dag(parent_nodes, rng, cand_ops[:12], self.max_depth, motifs=motifs))

            hit = _ingest(progs)
            if hit is not None:
                return hit

        grid_arr = None
        if record_grid:
            grid_arr = np.full((G, G), np.nan, dtype=np.float32)
            for (rr, cc), (_, cf, _, _) in archive.items():
                grid_arr[rr, cc] = cf
        return SearchOutcome(
            False,
            False,
            evals,
            best_fit,
            best_nodes,
            _core.symbolic_dag_to_string(best_nodes),
            len(archive),
            len(seen_hashes),
            grid_arr,
        )


# ============================================================================
# 4. Fixed Dense MLP Pruner (CMA-ES Pure Neuroevolution Baseline)
# ============================================================================


class FixedMLPDagPruner:
    """Fixed 16→16→9 dense MLP search pruner evolved purely via MANE ``CMAES``."""

    def __init__(self, *, hidden: int = 16, popsize: int = 24, sigma: float = 0.40, seed: int = 0) -> None:
        self.hidden = int(hidden)
        self.num_dims = NUM_REL_FEATURES * self.hidden + self.hidden + self.hidden * (NUM_FAMILIES + 1) + (NUM_FAMILIES + 1)
        self.cma = CMAES(num_dims=self.num_dims, popsize=int(popsize), sigma=float(sigma), seed=int(seed))
        self.best_params = np.zeros((self.num_dims,), dtype=np.float32)
        self.best_fitness = -1e9
        self.history: list[dict[str, float]] = []

    def make_pruner_fn(self, params: np.ndarray | None = None) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
        p = np.asarray(self.best_params if params is None else params, dtype=np.float32).reshape(-1)
        H = self.hidden
        i1 = NUM_REL_FEATURES * H
        W1 = p[:i1].reshape(NUM_REL_FEATURES, H)
        b1 = p[i1 : i1 + H]
        i2 = i1 + H
        i3 = i2 + H * (NUM_FAMILIES + 1)
        W2 = p[i2:i3].reshape(H, NUM_FAMILIES + 1)
        b2 = p[i3:]

        def _fn(feats_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            h = np.tanh(feats_2d @ W1 + b1)
            out = h @ W2 + b2
            return out[:, :NUM_FAMILIES], out[:, NUM_FAMILIES]

        return _fn

    def evolve(
        self,
        train_tasks: Sequence[ARCTask],
        *,
        gens: int = 24,
        eval_budget: int = 120,
        tasks_per_gen: int | None = None,
        top_k_families: int = 2,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(int(seed))
        searcher = QDDagSearch(max_depth=5, top_k_families=top_k_families, seed=int(seed))
        use_full = tasks_per_gen is None or tasks_per_gen >= len(train_tasks)

        def _eval_params(params: np.ndarray, tasks: Sequence[ARCTask], seed_base: int) -> tuple[float, float]:
            pfn = self.make_pruner_fn(params)
            sc_sum, solved_cnt = 0.0, 0
            for ti, task in enumerate(tasks):
                out = searcher.solve(task, max_evals=eval_budget, pruner_fn=pfn, seed_offset=seed_base + ti)
                if out.solved_test:
                    solved_cnt += 1
                    sc_sum += 1.0 + 0.35 * (1.0 - out.evals_used / max(1, eval_budget))
                else:
                    sc_sum += 0.25 * out.best_fitness
            return sc_sum / max(1, len(tasks)), solved_cnt / max(1, len(tasks))

        for g in range(1, int(gens) + 1):
            pop_mx = self.cma.ask()
            mx.eval(pop_mx)
            pop_np = np.asarray(pop_mx, dtype=np.float32)

            if use_full:
                batch_tasks = train_tasks
            else:
                idxs = rng.choice(len(train_tasks), size=int(tasks_per_gen), replace=False)
                batch_tasks = [train_tasks[int(i)] for i in idxs]

            fits = np.zeros((pop_np.shape[0],), dtype=np.float32)
            solve_rates = []
            for ci in range(pop_np.shape[0]):
                f, sr = _eval_params(pop_np[ci], batch_tasks, g * 97)
                fits[ci] = f
                solve_rates.append(sr)

            # Fair full-suite champion selection (eliminates minibatch lottery bias!)
            gen_best_i = int(np.argmax(fits))
            cand_f = float(fits[gen_best_i]) if use_full else _eval_params(pop_np[gen_best_i], train_tasks, 7000)[0]
            if cand_f > self.best_fitness:
                self.best_fitness = float(cand_f)
                self.best_params = pop_np[gen_best_i].copy()

            self.cma.tell(pop_mx, mx.array(fits))
            mx.eval(self.cma.state)
            self.history.append(
                {
                    "gen": float(g),
                    "best_fitness": float(self.best_fitness),
                    "gen_best_solve_rate": float(max(solve_rates)),
                    "mean_solve_rate": float(np.mean(solve_rates)),
                    "num_edges": float(self.num_dims),
                }
            )
        return self.history


# ============================================================================
# 5. Co-Evolved Pure-NEAT Pruner Architecture + Discrete DAG Motif Population
# ============================================================================


def _extract_2node_motifs(nodes: Sequence[_core.DagNode]) -> list[tuple[int, int, int, int]]:
    """Extract canonical reusable 2-node sequential/binary sub-DAG motifs from a solved DAG."""
    motifs: list[tuple[int, int, int, int]] = []
    for i in range(len(nodes) - 1):
        n1, n2 = nodes[i], nodes[i + 1]
        if n2.arg0 == i + 1 and (n2.op_id < NUM_UNARY_OPS or n2.arg1 in (0, i, i + 1)):
            rel_a1 = 0 if n2.op_id < NUM_UNARY_OPS else (0 if n2.arg1 == 0 else 1)
            motifs.append((int(n1.op_id), int(n2.op_id), 1, rel_a1))
    return motifs


class CoEvolvedNEATPruner:
    """Co-evolves sparse NEAT pruner topologies (Pop A) with discrete Typed Expression DAGs & motifs (Pop B).

    100% pure neuroevolution (zero gradient descent):
      - Pop A (MANE ``NEAT``): Evolves sparse 16→hidden→9 neural pruners with connection parsimony.
      - Pop B (Discrete DAG Archive + Motif Pool): Evolves Typed Expression DAGs inside each
        pruner's pruned search space, promoting recurring solved 2-node sub-DAGs into reusable motifs.
    """

    def __init__(
        self,
        *,
        popsize: int = 36,
        top_k_families: int = 2,
        initial_connect_prob: float = 0.22,
        edge_penalty: float = 0.0010,
        free_edges: int = 28,
        seed: int = 0,
    ) -> None:
        self.popsize = int(popsize)
        self.top_k_families = int(top_k_families)
        self.edge_penalty = float(edge_penalty)
        self.free_edges = int(free_edges)
        self.seed = int(seed)
        self.neat = NEAT(
            num_inputs=NUM_REL_FEATURES,
            num_outputs=NUM_FAMILIES + 1,
            popsize=int(popsize),
            initial_full_connect=True,
            initial_connect_prob=float(initial_connect_prob),
            output_activation="identity",
            add_node_rate=0.14,
            add_conn_rate=0.35,
            toggle_conn_rate=0.15,
            weight_mutate_power=0.55,
            compat_threshold=2.4,
            target_species=4,
            seed=int(seed),
        )
        self.best_genome: _core.NeatGenome | None = None
        self.best_fitness: float = -1e9
        self.motif_counts: Counter[tuple[int, int, int, int]] = Counter()
        self.motifs: list[list[_core.DagNode]] = []
        self.history: list[dict[str, float]] = []
        self.genome_history: list[_core.NeatGenome] = []

    def _rebuild_motifs(self, max_motifs: int = 6) -> None:
        self.motifs = []
        for (op1, op2, a0_2, a1_2), cnt in self.motif_counts.most_common(max_motifs):
            if cnt >= 2:
                self.motifs.append([_core.DagNode(op1, 0, 0), _core.DagNode(op2, a0_2, a1_2)])

    @staticmethod
    def make_pruner_fn(genome: _core.NeatGenome) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
        return compile_neat_pruner(genome)

    def coevolve(
        self,
        train_tasks: Sequence[ARCTask],
        *,
        val_tasks: Sequence[ARCTask] | None = None,
        gens: int = 30,
        eval_budget: int = 120,
        tasks_per_gen: int | None = None,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(int(seed))
        searcher = QDDagSearch(max_depth=5, top_k_families=self.top_k_families, seed=int(seed))
        use_full = tasks_per_gen is None or tasks_per_gen >= len(train_tasks)
        last_val_solve = 0.0

        def _eval_genome(
            genome: _core.NeatGenome,
            tasks: Sequence[ARCTask],
            seed_base: int,
            harvest_motifs: bool = False,
        ) -> tuple[float, float, int]:
            pfn = self.make_pruner_fn(genome)
            _, n_edges = count_neat_topology(genome)
            sc_sum, solved_cnt = 0.0, 0
            for ti, task in enumerate(tasks):
                out = searcher.solve(
                    task,
                    max_evals=eval_budget,
                    pruner_fn=pfn,
                    motifs=self.motifs,
                    seed_offset=seed_base + ti,
                )
                if out.solved_test:
                    solved_cnt += 1
                    sc_sum += 1.0 + 0.35 * (1.0 - out.evals_used / max(1, eval_budget))
                    if harvest_motifs:
                        for m in _extract_2node_motifs(out.best_nodes):
                            self.motif_counts[m] += 1
                else:
                    sc_sum += 0.25 * out.best_fitness
            # Mild parsimony pressure above `free_edges` + tiny bonus for having non-empty wiring
            excess = max(0, n_edges - self.free_edges)
            f = (sc_sum / max(1, len(tasks))) - self.edge_penalty * float(excess)
            if n_edges == 0:
                f -= 0.02
            return f, solved_cnt / max(1, len(tasks)), n_edges

        for g in range(1, int(gens) + 1):
            genomes = list(self.neat.population)
            if use_full:
                batch_tasks = train_tasks
            else:
                idxs = rng.choice(len(train_tasks), size=int(tasks_per_gen), replace=False)
                batch_tasks = [train_tasks[int(i)] for i in idxs]

            fits = np.zeros((len(genomes),), dtype=np.float32)
            solve_rates: list[float] = []
            for gi, genome in enumerate(genomes):
                f, sr, _ = _eval_genome(genome, batch_tasks, g * 131, harvest_motifs=True)
                fits[gi] = f
                solve_rates.append(sr)

            # Fair full-suite champion selection!
            gen_best_i = int(np.argmax(fits))
            cand_g = genomes[gen_best_i]
            cand_f = float(fits[gen_best_i]) if use_full else _eval_genome(cand_g, train_tasks, 7000)[0]
            if cand_f > self.best_fitness or self.best_genome is None:
                self.best_fitness = float(cand_f)
                self.best_genome = cand_g

            self.neat.tell(mx.array(fits))
            self._rebuild_motifs(max_motifs=6)

            if val_tasks is not None and (g % 4 == 0 or g == 1 or g == gens) and self.best_genome is not None:
                vpfn = self.make_pruner_fn(self.best_genome)
                v_solved = 0
                for vi, vt in enumerate(val_tasks):
                    vo = searcher.solve(vt, max_evals=eval_budget, pruner_fn=vpfn, motifs=self.motifs, seed_offset=900 + vi)
                    if vo.solved_test:
                        v_solved += 1
                last_val_solve = v_solved / max(1, len(val_tasks))

            b_hid, b_edges = count_neat_topology(self.best_genome)
            self.genome_history.append(self.best_genome)
            self.history.append(
                {
                    "gen": float(g),
                    "best_fitness": float(self.best_fitness),
                    "gen_best_solve_rate": float(max(solve_rates)),
                    "mean_solve_rate": float(np.mean(solve_rates)),
                    "val_solve_rate": float(last_val_solve),
                    "best_hidden": float(b_hid),
                    "best_edges": float(b_edges),
                    "num_motifs": float(len(self.motifs)),
                    "num_species": float(self.neat.num_species),
                }
            )
        return self.history


def evaluate_solver_on_suite(
    tasks: Sequence[ARCTask],
    solve_fn: Callable[[ARCTask, int], SearchOutcome],
) -> dict[str, Any]:
    """Evaluate a solver cleanly on a suite of held-out ARC tasks."""
    outcomes = [solve_fn(t, i) for i, t in enumerate(tasks)]
    solved = [o for o in outcomes if o.solved_test]
    return {
        "solve_rate": float(len(solved) / max(1, len(outcomes))),
        "num_solved": len(solved),
        "num_tasks": len(outcomes),
        "mean_evals": float(np.mean([o.evals_used for o in outcomes])),
        "mean_evals_solved": float(np.mean([o.evals_used for o in solved])) if solved else float("nan"),
        "mean_best_fit": float(np.mean([o.best_fitness for o in outcomes])),
        "outcomes": outcomes,
    }


__all__ = [
    "ARCTask",
    "CoEvolvedNEATPruner",
    "FixedMLPDagPruner",
    "ObjectiveDagGP",
    "QDDagSearch",
    "REL_FEATURE_NAMES",
    "RandomDagSearch",
    "SearchOutcome",
    "count_neat_topology",
    "eval_neat_pruner_genome",
    "evaluate_solver_on_suite",
    "make_arc_benchmark",
]
