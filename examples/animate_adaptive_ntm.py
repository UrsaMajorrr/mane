"""Adaptive ES-HyperNEAT (Risi & Stanley 2012) & Neural Turing Machine (2014/2016) Showcase.

Generates two 4-panel animated dashboards:
  1. ``assets/adaptive_es_hyperneat.gif``:
     Dynamic Reward-Switching T-Maze — Adaptive ES-HyperNEAT (unified CPPN geometry +
     neuromodulated ABCD plasticity) vs. Static ES-HyperNEAT.
  2. ``assets/evolved_ntm.gif``:
     Neural Turing Machine (external memory tape + Graves et al. content/shift addressing)
     on Algorithmic Copy Task with zero-shot OOD sequence-length generalization vs. RNN!
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mane
from mane import functional as F
from mane import viz
from mane.adaptive_ntm import make_copy_task_batch, train_ntm_copy


class _BaselineRNN(nn.Module):
    """Standard recurrent network WITHOUT an external memory tape for fair OOD length comparison."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 36) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)

    def __call__(self, x_seq: mx.array) -> mx.array:
        B, T, _ = x_seq.shape
        h = mx.zeros((B, self.hidden_dim), dtype=x_seq.dtype)
        outs = []
        for t in range(T):
            h = mx.tanh(self.cell(mx.concatenate([x_seq[:, t, :], h], axis=-1)))
            outs.append(self.out(h))
        return mx.stack(outs, axis=1)


def main() -> None:
    print(f"Device: {mx.default_device()} | Running Adaptive ES-HyperNEAT & NTM Showcase...")
    t0 = time.perf_counter()

    # ========================================================================
    # PART 1: Adaptive ES-HyperNEAT vs. Static ES-HyperNEAT on Dynamic T-Maze
    # ========================================================================
    in_coords = mx.array([[-0.75, -0.9], [-0.25, -0.9], [0.25, -0.9], [0.75, -0.9]], dtype=mx.float32)
    out_coords = mx.array([[-0.5, 0.9], [0.5, 0.9]], dtype=mx.float32)

    aes = mane.AdaptiveESHyperNEAT(
        in_coords, out_coords, popsize=64, max_hidden_nodes=18, mod_threshold=0.45, lr_scale=0.50, plasticity_enabled=True, seed=11
    )
    ses = mane.AdaptiveESHyperNEAT(
        in_coords, out_coords, popsize=64, max_hidden_nodes=18, plasticity_enabled=False, seed=11
    )

    n_gens = 55
    for _ in range(n_gens):
        ra = aes.step_tmaze(num_lifetimes=4, num_trials=8, switch_trial=4)
        rs = ses.step_tmaze(num_lifetimes=4, num_trials=8, switch_trial=4)

    # Pick the best symmetric switcher from the final population (strong on BOTH Left->Right & Right->Left!)
    sub = aes.best_substrate
    best_sym = -1.0
    for cppn in list(aes.state.population) + ([aes.best_cppn] if aes.best_cppn is not None else []):
        cand = aes.develop(cppn, record_quadtree=True)
        if cand.num_hidden < 2:
            continue
        tl = F.adaptive_es_tmaze_record(cand, initial_high_arm=-1, num_trials=8, switch_trial=4)
        tr = F.adaptive_es_tmaze_record(cand, initial_high_arm=+1, num_trials=8, switch_trial=4)
        sc = min(tl.total_reward, tr.total_reward) + 0.25 * (tl.total_reward + tr.total_reward)
        if sc > best_sym:
            best_sym = sc
            sub, tr_left, tr_right = cand, tl, tr
    print(
        f"Adaptive ES-HyperNEAT ({n_gens} gens in {time.perf_counter()-t0:.2f}s) | "
        f"Adaptive Fit={ra['best_fitness']:.3f} vs Static Fit={rs['best_fitness']:.3f} | "
        f"Hidden={sub.num_hidden} ({sum(sub.node_is_mod)} mod), Edges={len(sub.edges)}"
    )
    print(f"  Lifetime Left→Right  rewards: {[round(float(v), 1) for v in np.asarray(tr_left.trial_rewards)]}")
    print(f"  Lifetime Right→Left  rewards: {[round(float(v), 1) for v in np.asarray(tr_right.trial_rewards)]}")

    out1 = viz.animate_adaptive_es_hyperneat(
        sub,
        tr_left,
        tr_right,
        aes.history,
        ses.history,
        switch_trial=4,
        output_path=Path("assets/adaptive_es_hyperneat.gif"),
        fps=2,
    )
    print(f"Saved {out1} ({out1.stat().st_size / 1024 / 1024:.2f} MB)")

    # ========================================================================
    # PART 2: Neural Turing Machine (Metal GPU Evolution + Differentiable MLX)
    #         with Zero-Shot OOD Sequence-Length Generalization vs Standard RNN!
    # ========================================================================
    t1 = time.perf_counter()
    # 2A. Demonstrate Metal GPU Evolved NTM speed on Copy Task (L=3)
    entm = mane.EvolvedNTM(bit_width=3, hidden_dim=14, mem_slots=12, mem_width=4, popsize=128, sigma=0.18, lr=0.045, seed=5)
    for g in range(1, 81):
        ib, tb, mb = make_copy_task_batch(16, seq_len=3, bit_width=3, seed=200 + g)
        er = entm.step_copy(ib, tb, mb)
    print(f"Metal GPU EvolvedNTM (80 gens in {time.perf_counter()-t1:.2f}s) | L=3 Copy Bit Acc={er['best_acc']*100:.1f}%")

    # 2B. Train Differentiable MLX NTM & matched-size Baseline RNN on L in [2..5],
    #     then test ZERO-SHOT OOD length generalization up to L = 9!
    t2 = time.perf_counter()
    mx.random.seed(19)
    ntm = mane.NeuralTuringMachine(input_dim=4, output_dim=3, hidden_dim=32, mem_slots=14, mem_width=6)
    ntm_hist = train_ntm_copy(ntm, bit_width=3, min_len=2, max_len=5, steps=420, batch_size=24, lr=5e-3, seed=19)

    mx.random.seed(19)
    rnn = _BaselineRNN(input_dim=4, output_dim=3, hidden_dim=40)
    opt_r = optim.Adam(learning_rate=5e-3)
    rng_r = np.random.default_rng(19)

    def _rnn_loss(m, x, y, msk):
        bce = nn.losses.binary_cross_entropy(m(x), y, with_logits=True, reduction="none")
        return mx.sum(bce * msk[:, :, None]) / mx.maximum(mx.sum(msk) * 3.0, 1.0)

    vag_r = nn.value_and_grad(rnn, _rnn_loss)
    for st in range(1, 421):
        sl = int(rng_r.integers(2, 6))
        xb, yb, mb = make_copy_task_batch(24, sl, bit_width=3, seed=19 + st * 17)
        l, g = vag_r(rnn, xb, yb, mb)
        g = optim.clip_grad_norm(g, max_norm=3.0)[0]
        opt_r.update(rnn, g)
        mx.eval(rnn.parameters(), opt_r.state, l)

    ood_lengths = [3, 5, 7, 9]
    ood_ntm, ood_rnn = [], []
    for li, L in enumerate(ood_lengths):
        xe, ye, me = make_copy_task_batch(32, L, bit_width=3, seed=900 + li)
        pn = (mx.sigmoid(ntm(xe)) > 0.5).astype(mx.float32)
        pr = (mx.sigmoid(rnn(xe)) > 0.5).astype(mx.float32)
        an = float((mx.sum((pn == ye).astype(mx.float32) * me[:, :, None]) / (mx.sum(me) * 3.0)).item())
        ar = float((mx.sum((pr == ye).astype(mx.float32) * me[:, :, None]) / (mx.sum(me) * 3.0)).item())
        ood_ntm.append(an)
        ood_rnn.append(ar)
    print(f"MLX NTM vs Baseline RNN trained on L<=5 ({time.perf_counter()-t2:.1f}s):")
    for L, an, ar in zip(ood_lengths, ood_ntm, ood_rnn):
        tag = "ID " if L <= 5 else "OOD"
        print(f"  L={L} ({tag}) -> NTM={an*100:5.1f}%  vs  RNN={ar*100:5.1f}%")

    # Record a crisp OOD L=7 Copy Episode with live read/write head marching & tape!
    x_demo, y_demo, m_demo = make_copy_task_batch(1, seq_len=7, bit_width=3, seed=777)
    demo_logits, demo_trace = ntm.forward_with_trace(x_demo)
    demo_probs = mx.sigmoid(demo_logits)
    mx.eval(demo_probs, demo_trace["read_weights"], demo_trace["write_weights"], demo_trace["memory_hist"])

    out2 = viz.animate_evolved_ntm(
        np.asarray(x_demo[0], dtype=np.float32),
        np.asarray(y_demo[0], dtype=np.float32),
        np.asarray(demo_probs[0], dtype=np.float32),
        np.asarray(demo_trace["read_weights"][0], dtype=np.float32),
        np.asarray(demo_trace["write_weights"][0], dtype=np.float32),
        np.asarray(demo_trace["memory_hist"][0], dtype=np.float32),
        seq_len=7,
        evo_history=ntm_hist,
        ood_lengths=ood_lengths,
        ood_ntm_acc=ood_ntm,
        ood_rnn_acc=ood_rnn,
        output_path=Path("assets/evolved_ntm.gif"),
        fps=3,
    )
    print(f"Saved {out2} ({out2.stat().st_size / 1024 / 1024:.2f} MB) | Total elapsed {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
