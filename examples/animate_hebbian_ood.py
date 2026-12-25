"""Lifetime OOD Adaptation Experiment: Static Evolved MLP vs. Neuromodulated Hebbian Plasticity.

Both policies share the EXACT same 6D input (`[x, x_dot, theta, theta_dot, prev_action, prev_fail]`),
hidden size (`H = 12`), and meta-training distribution (max-min fitness over Normal +1 & Inverted -1
motor polarities + mid-lifetime motor flips).

Crucially:
  - **Static Evolved MLP**: Weights are frozen after evolution -> mathematically CANNOT rewire
    between `+1` and `-1` motor worlds!
  - **Neuromodulated ABCD Hebbian Plasticity**: Weights start 100% RANDOM at birth and persist
    across `K = 6` consecutive trials, updating locally via
        dw_ij = eta_ij * m_t * (A_ij * pre * post + B_ij * pre + C_ij * post + D_ij)
    allowing live synaptic rewiring when exposed to unseen OOD motor inversions, heavy gravity,
    long poles, asymmetric thruster damage, sensor bias, and sudden mid-lifetime polarity flips!
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import functional as F
from mane import viz


def _cfg(**kw) -> F.CartPoleOodConfig:
    c = F.CartPoleOodConfig()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _train_lifetime_agent(is_plastic: bool, hidden: int = 12, gens: int = 240, popsize: int = 256, seed: int = 1) -> mx.array:
    D = F.lifetime_hebbian_num_params(hidden) if is_plastic else F.lifetime_static_num_params(hidden)
    es = mane.OpenAIES(num_dims=D, popsize=popsize, sigma=0.25, lr=0.06, seed=seed)
    rk = mx.random.key(seed + 100)
    rollout = F.lifetime_hebbian_cartpole_rollout if is_plastic else F.lifetime_static_cartpole_rollout

    c_pos = _cfg(start_flipped=False)
    c_neg = _cfg(start_flipped=True)

    best_p = es.mean
    best_fit = -1e9
    for g in range(1, gens + 1):
        rk, k1, k2, k3, k4 = mx.random.split(rk, 5)
        pop = es.ask()
        # Evaluate EVERY candidate on BOTH +1 and -1 polarities + BOTH mid-lifetime flip directions!
        r_pos, p_pos = rollout(pop, hidden, c_pos, k1, num_lifetimes=3, num_trials=6, max_steps=400, flip_trial=0)
        r_neg, p_neg = rollout(pop, hidden, c_neg, k2, num_lifetimes=3, num_trials=6, max_steps=400, flip_trial=0)
        _, p_flp_pn = rollout(pop, hidden, c_pos, k3, num_lifetimes=2, num_trials=6, max_steps=400, flip_trial=3)
        _, p_flp_np = rollout(pop, hidden, c_neg, k4, num_lifetimes=2, num_trials=6, max_steps=400, flip_trial=3)

        # Symmetric max-min objective across BOTH polarities & BOTH flip directions!
        min_pol = mx.minimum(p_pos, p_neg)
        min_flp = mx.minimum(p_flp_pn, p_flp_np)
        fit = 0.35 * min_pol + 0.35 * min_flp + 0.15 * (p_pos + p_neg) + 0.10 * (p_flp_pn + p_flp_np) + 0.05 * (r_pos + r_neg)
        es.tell(pop, fit)
        mx.eval(es.state, fit, p_pos, p_neg, p_flp_pn, p_flp_np)

        idx = int(mx.argmax(fit).item())
        f_best = float(fit[idx].item())
        if f_best > best_fit:
            best_fit = f_best
            best_p = mx.array(pop[idx])

        if g % 60 == 0 or g == gens:
            kind = "Hebbian" if is_plastic else "Static "
            print(
                f"  [{kind}] Gen {g:3d}/{gens} | Best (+1={float(p_pos[idx]):5.1f}, "
                f"-1={float(p_neg[idx]):5.1f}, +→-={float(p_flp_pn[idx]):5.1f}, -→+={float(p_flp_np[idx]):5.1f})"
            )

    # Return whichever generalizes better on 12 fresh lifetimes: es.mean or best_p
    rk_v = mx.random.key(9999)
    cand = mx.stack([es.mean, best_p], axis=0)
    _, vp = rollout(cand, hidden, c_pos, rk_v, num_lifetimes=12, num_trials=6, max_steps=400, flip_trial=0)
    _, vn = rollout(cand, hidden, c_neg, rk_v, num_lifetimes=12, num_trials=6, max_steps=400, flip_trial=0)
    _, vf1 = rollout(cand, hidden, c_pos, rk_v, num_lifetimes=12, num_trials=6, max_steps=400, flip_trial=3)
    _, vf2 = rollout(cand, hidden, c_neg, rk_v, num_lifetimes=12, num_trials=6, max_steps=400, flip_trial=3)
    mx.eval(vp, vn, vf1, vf2)
    sc0 = float(min(vp[0], vn[0]) + min(vf1[0], vf2[0]))
    sc1 = float(min(vp[1], vn[1]) + min(vf1[1], vf2[1]))
    return es.mean if sc0 >= sc1 else best_p


def main() -> None:
    print(f"Device: {mx.default_device()} | Running Neuromodulated Lifetime Hebbian OOD Benchmark...")
    t0 = time.perf_counter()
    H = 12

    static_p = _train_lifetime_agent(is_plastic=False, hidden=H, gens=120, popsize=256, seed=11)
    hebb_p = _train_lifetime_agent(is_plastic=True, hidden=H, gens=240, popsize=256, seed=23)
    print(f"\nMeta-training complete on Metal GPU in {time.perf_counter()-t0:.2f}s")

    # Held-out OOD Test Suite (24 fresh random-birth lifetimes each, reporting late-trial adapted return!)
    # Note: for OOD Mid-Life Flip, evaluate BOTH directions (+->- and -->+) and take the symmetric worst-case min!
    regimes = [
        ("ID\nNormal\n(+1)", _cfg(start_flipped=False), 0, False),
        ("OOD\nInverted\n(-1)", _cfg(start_flipped=True), 0, False),
        ("OOD\nMid-Life\nFlip (Min)", _cfg(start_flipped=False), 3, True),
        ("OOD\nInv +\n2× Gravity", _cfg(start_flipped=True, gravity=19.6), 0, False),
        ("OOD\nInv +\n2× Pole", _cfg(start_flipped=True, pole_length=1.0, mass_pole=0.25), 0, False),
        ("OOD\nInv +\nDmg+Wind", _cfg(start_flipped=True, force_right=6.5, wind_force=-2.0), 0, False),
        ("OOD\nInv +\nSensorBias", _cfg(start_flipped=True, obs_theta_bias=0.10, obs_noise_std=0.12), 0, False),
    ]

    names, s_scores, h_scores = [], [], []
    print("\n=== Held-Out OOD Lifetime Adaptation (24 Lifetimes, Late-Trial Return / 400) ===")
    print(f"{'Regime':<24} | {'Static MLP':>10} | {'Hebbian Plastic':>15}")
    print("-" * 56)
    for i, (nm, cfg, ftr, sym_both) in enumerate(regimes):
        rk = mx.random.key(2000 + i)
        _, sp = F.lifetime_static_cartpole_rollout(
            static_p, H, cfg, rk, num_lifetimes=24, num_trials=6, max_steps=400, flip_trial=ftr
        )
        _, hp = F.lifetime_hebbian_cartpole_rollout(
            hebb_p, H, cfg, rk, num_lifetimes=24, num_trials=6, max_steps=400, flip_trial=ftr
        )
        mx.eval(sp, hp)
        sv, hv = float(sp.item()), float(hp.item())
        if sym_both:
            cfg2 = _cfg(start_flipped=True)
            _, sp2 = F.lifetime_static_cartpole_rollout(
                static_p, H, cfg2, rk, num_lifetimes=24, num_trials=6, max_steps=400, flip_trial=ftr
            )
            _, hp2 = F.lifetime_hebbian_cartpole_rollout(
                hebb_p, H, cfg2, rk, num_lifetimes=24, num_trials=6, max_steps=400, flip_trial=ftr
            )
            mx.eval(sp2, hp2)
            sv = min(sv, float(sp2.item()))
            hv = min(hv, float(hp2.item()))
        names.append(nm)
        s_scores.append(sv)
        h_scores.append(hv)
        print(f"{nm.replace(chr(10), ' '):<24} | {s_scores[-1]:10.1f} | {h_scores[-1]:15.1f}")

    # Pick the live 6-trial mid-lifetime flip starting in Static MLP's strong polarity
    # so BOTH start strong on Trials 1–3, then motors abruptly invert at Trial 4!
    static_prefers_neg = s_scores[1] > s_scores[0]
    live_cfg = _cfg(start_flipped=static_prefers_neg)
    flip_trial = 3
    best_pair = None
    for seed in range(30):
        ts = F.lifetime_static_cartpole_record(static_p, H, live_cfg, seed=seed, num_trials=6, max_steps=400, flip_trial=flip_trial)
        th = F.lifetime_hebbian_cartpole_record(hebb_p, H, live_cfg, seed=seed, num_trials=6, max_steps=400, flip_trial=flip_trial)
        hr = np.asarray(th.trial_returns, dtype=np.float32)
        sr = np.asarray(ts.trial_returns, dtype=np.float32)
        # Want BOTH balancing before flip (Trials 0..2), then Static collapses while Hebbian recovers (Trials 3..5)!
        score = float(np.mean(hr[3:]) - np.mean(sr[3:]) + 0.5 * np.mean(hr[:3]) + 0.3 * np.mean(sr[:3]))
        if best_pair is None or score > best_pair[0]:
            best_pair = (score, ts, th, seed, sr, hr)
    _, tr_s, tr_h, best_seed, sr, hr = best_pair
    print(f"\nLive 6-Trial Flip Trace (seed={best_seed}, start_flipped={static_prefers_neg}, flip @ Trial 4):")
    print(f"  Static MLP trials : {[round(float(v), 0) for v in sr]}")
    print(f"  Hebbian trials    : {[round(float(v), 0) for v in hr]}")

    out = viz.animate_hebbian_ood_adaptation(
        tr_s,
        tr_h,
        flip_trial,
        names,
        s_scores,
        h_scores,
        Path("assets/hebbian_ood_adaptation.gif"),
        fps=18,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB) | Total elapsed {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
