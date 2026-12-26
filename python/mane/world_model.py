"""World Models (Ha & Schmidhuber, 2018 NeurIPS) on Apple Silicon MLX.

Implements the complete **V–M–C** architecture from Ha & Schmidhuber (2018):
  - **V (Vision Model — ``VisionVAE``)**: MLX Conv2d Variational Autoencoder compressing
    real ``16×16×3`` RGB pixel observations into compact latent vectors ``z_t ∈ R^Z``.
  - **M (Memory Model — ``MDNRNN``)**: MLX Recurrent Mixture-Density Network predicting
    ``P(z_{t+1}, done_{t+1} | z_t, a_t, h_t)`` via a ``K``-component diagonal Gaussian mixture.
  - **C (Controller — ``WorldModel.evolve_controller_in_dream``)**: Compact linear controller
    ``a_t = tanh(W_c [z_t, h_t] + b_c)`` evolved **100% inside the learned latent dream**
    via MANE's ``CMAES`` (zero real-environment steps during evolution!) and transferred
    zero-shot back into the real pixel arena (``VisualDodgeArena`` — inspired by VizDoom
    Take Cover from Ha & Schmidhuber, 2018)!
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from mane.strategies import CMAES


# ============================================================================
# 1. Real RGB Pixel Environment: VisualDodgeArena (VizDoom Take Cover analog)
# ============================================================================


class VisualDodgeArena:
    """Fast 16×16×3 RGB top-down fireball-dodging environment for World Models.

    - Agent sits at bottom row (`y = 14`), controlled by continuous horizontal
      velocity `a in [-1, 1]`.
    - Glowing orange-red fireballs spawn at the top and descend toward the agent.
    - Episode ends if a fireball hits the agent (or after `max_steps`).
    """

    def __init__(self, *, size: int = 16, max_steps: int = 120, num_fireballs: int = 2, seed: int = 0) -> None:
        self.size = int(size)
        self.max_steps = int(max_steps)
        self.num_fireballs = int(num_fireballs)
        self.rng = np.random.default_rng(int(seed))
        self.agent_x = 0.0
        self.fireballs: list[list[float]] = []  # [x, y, vy]
        self.step_idx = 0
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.agent_x = float(self.rng.uniform(-0.45, 0.45))
        self.step_idx = 0
        self.fireballs = []
        for i in range(self.num_fireballs):
            # Aim first fireball directly at agent across full [-0.88, 0.88] range so wall-camping dies!
            if i == 0:
                fx = float(np.clip(self.agent_x + self.rng.normal(0.0, 0.12), -0.88, 0.88))
            else:
                fx = float(self.rng.uniform(-0.88, 0.88))
            fy = -0.95 - 0.85 * i
            vy = float(self.rng.uniform(0.09, 0.13))
            self.fireballs.append([fx, fy, vy])
        return self.render()

    def step(self, action: float) -> tuple[np.ndarray, float, bool]:
        a = float(np.clip(action, -1.0, 1.0))
        self.agent_x = float(np.clip(self.agent_x + 0.18 * a, -0.88, 0.88))
        self.step_idx += 1

        hit = False
        for fb in self.fireballs:
            fb[1] += fb[2]
            # Check collision near agent row (y ≈ +0.78)
            if abs(fb[1] - 0.78) < 0.18 and abs(fb[0] - self.agent_x) < 0.26:
                hit = True
            if fb[1] > 1.05:
                # Aim 80% of fireballs directly at agent's full [-0.88, 0.88] range so wall-camping fails!
                if float(self.rng.random()) < 0.80:
                    fb[0] = float(np.clip(self.agent_x + self.rng.normal(0.0, 0.12), -0.88, 0.88))
                else:
                    fb[0] = float(self.rng.uniform(-0.88, 0.88))
                fb[1] = -1.0
                fb[2] = float(self.rng.uniform(0.09, 0.13))

        done = hit or (self.step_idx >= self.max_steps)
        reward = 0.0 if hit else 1.0
        return self.render(), reward, done

    def render(self) -> np.ndarray:
        """Render crisp (H, W, 3) float32 RGB image in [0, 1]."""
        S = self.size
        img = np.zeros((S, S, 3), dtype=np.float32)
        # Subtle dark arena background + side walls
        img[:, :, 0] = 0.05
        img[:, :, 1] = 0.08
        img[:, :, 2] = 0.16
        img[:, 0, :] = (0.18, 0.25, 0.38)
        img[:, S - 1, :] = (0.18, 0.25, 0.38)

        # Draw fireballs (bright orange/red glow)
        for fx, fy, _ in self.fireballs:
            if fy < -1.0 or fy > 1.0:
                continue
            cx = int(round((fx + 1.0) * 0.5 * (S - 3) + 1))
            cy = int(round((fy + 1.0) * 0.5 * (S - 2)))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    py, px = cy + dy, cx + dx
                    if 0 <= py < S and 0 <= px < S:
                        fall = 1.0 if (dx == 0 and dy == 0) else 0.55
                        img[py, px, 0] = max(img[py, px, 0], 1.0 * fall)
                        img[py, px, 1] = max(img[py, px, 1], 0.42 * fall)
                        img[py, px, 2] = max(img[py, px, 2], 0.08 * fall)

        # Draw agent ship at bottom (bright cyan-emerald)
        ax = int(round((self.agent_x + 1.0) * 0.5 * (S - 3) + 1))
        ay = S - 2
        for dx in (-1, 0, 1):
            px = ax + dx
            if 0 <= px < S:
                img[ay, px, 0] = 0.15
                img[ay, px, 1] = 0.92
                img[ay, px, 2] = 0.85
        if 0 <= ay - 1 < S and 0 <= ax < S:
            img[ay - 1, ax, :] = (0.45, 1.0, 0.92)
        return img


# ============================================================================
# 2. V — Vision Model (Conv2d Variational Autoencoder in MLX)
# ============================================================================


class VisionVAE(nn.Module):
    """Compact NHWC MLX Conv2d-VAE compressing 16×16×3 RGB frames to ``latent_dim``."""

    def __init__(self, latent_dim: int = 8) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        # Encoder: 16x16x3 -> 8x8x16 -> 4x4x32 -> flat 512 -> mu, logvar
        self.enc1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.fc_mu = nn.Linear(4 * 4 * 32, self.latent_dim)
        self.fc_lv = nn.Linear(4 * 4 * 32, self.latent_dim)

        # Decoder: z -> 4x4x32 -> upsample 8x8 -> conv 16 -> upsample 16x16 -> conv 3
        self.dec_fc = nn.Linear(self.latent_dim, 4 * 4 * 32)
        self.dec1 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(16, 3, kernel_size=3, padding=1)

    def encode(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = nn.silu(self.enc1(x))
        h = nn.silu(self.enc2(h))
        flat = h.reshape(x.shape[0], -1)
        return self.fc_mu(flat), mx.clip(self.fc_lv(flat), -6.0, 2.0)

    def decode(self, z: mx.array) -> mx.array:
        h = nn.silu(self.dec_fc(z)).reshape(z.shape[0], 4, 4, 32)
        # Nearest 2x upsample (4x4 -> 8x8)
        h = mx.repeat(mx.repeat(h, 2, axis=1), 2, axis=2)
        h = nn.silu(self.dec1(h))
        # Nearest 2x upsample (8x8 -> 16x16)
        h = mx.repeat(mx.repeat(h, 2, axis=1), 2, axis=2)
        return mx.sigmoid(self.dec2(h))

    def __call__(self, x: mx.array, rng_key: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        mu, logvar = self.encode(x)
        if rng_key is not None:
            std = mx.exp(0.5 * logvar)
            z = mu + std * mx.random.normal(mu.shape, key=rng_key)
        else:
            z = mu
        return self.decode(z), mu, logvar


# ============================================================================
# 3. M — Memory Model (MDN-RNN in MLX)
# ============================================================================


class MDNRNN(nn.Module):
    """Recurrent Mixture Density Network predicting P(z_{t+1}, done_{t+1} | z_t, a_t, h_t)."""

    def __init__(self, latent_dim: int = 8, action_dim: int = 1, hidden_dim: int = 32, num_mixtures: int = 3) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_mixtures = int(num_mixtures)

        # GRU-style gated recurrent cell
        in_d = self.latent_dim + self.action_dim + self.hidden_dim
        self.fc_z = nn.Linear(in_d, self.hidden_dim)
        self.fc_r = nn.Linear(in_d, self.hidden_dim)
        self.fc_h = nn.Linear(self.latent_dim + self.action_dim + self.hidden_dim, self.hidden_dim)

        # MDN heads: K mixture logits, K*Z means, K*Z log-stds, plus 1 done logit!
        K, Z = self.num_mixtures, self.latent_dim
        self.head_pi = nn.Linear(self.hidden_dim, K)
        self.head_mu = nn.Linear(self.hidden_dim, K * Z)
        self.head_ls = nn.Linear(self.hidden_dim, K * Z)
        self.head_done = nn.Linear(self.hidden_dim, 1)

    def step(self, z_t: mx.array, a_t: mx.array, h_prev: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        # z_t: (B, Z), a_t: (B, A), h_prev: (B, H)
        cat = mx.concatenate([z_t, a_t, h_prev], axis=-1)
        ug = mx.sigmoid(self.fc_z(cat))
        rg = mx.sigmoid(self.fc_r(cat))
        h_cand = mx.tanh(self.fc_h(mx.concatenate([z_t, a_t, rg * h_prev], axis=-1)))
        h_new = (1.0 - ug) * h_prev + ug * h_cand

        B = z_t.shape[0]
        K, Z = self.num_mixtures, self.latent_dim
        pi_logits = self.head_pi(h_new)
        mu = self.head_mu(h_new).reshape(B, K, Z)
        log_std = mx.clip(self.head_ls(h_new).reshape(B, K, Z), -3.0, 0.8)
        done_logit = self.head_done(h_new).squeeze(-1)
        return h_new, pi_logits, mu, log_std, done_logit

    def nll_loss(
        self,
        z_seq: mx.array,
        a_seq: mx.array,
        z_next: mx.array,
        done_next: mx.array,
        mask: mx.array,
    ) -> mx.array:
        B, T, _ = z_seq.shape
        h = mx.zeros((B, self.hidden_dim), dtype=z_seq.dtype)
        total_mdn = mx.array(0.0, dtype=mx.float32)
        total_done = mx.array(0.0, dtype=mx.float32)
        for t in range(T):
            h, pi_l, mu, log_std, d_logit = self.step(z_seq[:, t, :], a_seq[:, t, :], h)
            # Diagonal Gaussian Mixture log-likelihood
            log_pi = nn.log_softmax(pi_l, axis=-1)  # (B, K)
            std = mx.exp(log_std)
            diff = (z_next[:, t, None, :] - mu) / (std + 1e-5)
            log_prob = -0.5 * mx.sum(diff * diff + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)  # (B, K)
            nll = -mx.logsumexp(log_pi + log_prob, axis=-1)  # (B,)
            d_bce = nn.losses.binary_cross_entropy(d_logit, done_next[:, t], with_logits=True)
            # Upweight rare death events so the dream learns a crisp collision detector!
            d_w = 1.0 + 6.0 * done_next[:, t]
            m_t = mask[:, t]
            total_mdn = total_mdn + mx.sum(nll * m_t)
            total_done = total_done + mx.sum(d_bce * d_w * m_t)

        denom = mx.maximum(mx.sum(mask), 1.0)
        return (total_mdn / denom) + 2.5 * (total_done / denom)

    def sample_next(
        self,
        z_t: mx.array,
        a_t: mx.array,
        h_prev: mx.array,
        rng_key: mx.array,
        temperature: float = 0.7,
    ) -> tuple[mx.array, mx.array, mx.array]:
        h_new, pi_l, mu, log_std, d_logit = self.step(z_t, a_t, h_prev)
        k1, k2 = mx.random.split(rng_key)
        probs = mx.softmax(pi_l / max(0.2, float(temperature)), axis=-1)  # (B, K)
        # Pick mixture component via Gumbel-max trick
        u = mx.clip(mx.random.uniform(shape=probs.shape, key=k1), 1e-6, 1.0 - 1e-6)
        comp = mx.argmax(mx.log(probs + 1e-7) - mx.log(-mx.log(u)), axis=-1)  # (B,)
        b_idx = mx.arange(z_t.shape[0])
        sel_mu = mu[b_idx, comp]
        sel_std = mx.exp(log_std[b_idx, comp]) * math.sqrt(max(0.05, float(temperature)))
        z_next = sel_mu + sel_std * mx.random.normal(sel_mu.shape, key=k2)
        done_prob = mx.sigmoid(d_logit)
        return z_next, h_new, done_prob


# ============================================================================
# 4. WorldModel: Full V -> M -> Dream-C (CMA-ES) Pipeline
# ============================================================================


class WorldModel:
    """Ha & Schmidhuber (2018) V–M–C World Model with CMA-ES Dream Policy Evolution."""

    def __init__(
        self,
        *,
        latent_dim: int = 8,
        rnn_hidden: int = 32,
        num_mixtures: int = 3,
        seed: int = 0,
    ) -> None:
        mx.random.seed(int(seed))
        self.latent_dim = int(latent_dim)
        self.rnn_hidden = int(rnn_hidden)
        self.vae = VisionVAE(latent_dim=self.latent_dim)
        self.mdn = MDNRNN(latent_dim=self.latent_dim, action_dim=1, hidden_dim=self.rnn_hidden, num_mixtures=num_mixtures)
        self.ctrl_dims = self.latent_dim + self.rnn_hidden + 1  # linear controller W_c * [z, h] + b_c
        self.best_ctrl: mx.array = mx.zeros((self.ctrl_dims,), dtype=mx.float32)
        self.seed = int(seed)

    def collect_random_rollouts(
        self,
        num_episodes: int = 60,
        max_steps: int = 60,
    ) -> dict[str, np.ndarray]:
        """Step 1: Gather random-policy pixel rollouts to train V and M."""
        rng = np.random.default_rng(self.seed + 10)
        frames = np.zeros((num_episodes, max_steps + 1, 16, 16, 3), dtype=np.float32)
        actions = np.zeros((num_episodes, max_steps, 1), dtype=np.float32)
        dones = np.zeros((num_episodes, max_steps), dtype=np.float32)
        masks = np.zeros((num_episodes, max_steps), dtype=np.float32)

        for ep in range(num_episodes):
            env = VisualDodgeArena(max_steps=max_steps, seed=self.seed + ep * 13)
            obs = env.reset()
            frames[ep, 0] = obs
            a = 0.0
            for t in range(max_steps):
                # Smooth random exploration (sticky action momentum covers full arena!)
                if float(rng.random()) < 0.35:
                    a = float(rng.uniform(-1.0, 1.0))
                obs, _, done = env.step(a)
                frames[ep, t + 1] = obs
                actions[ep, t, 0] = a
                dones[ep, t] = 1.0 if done else 0.0
                masks[ep, t] = 1.0
                if done:
                    break
        return {"frames": frames, "actions": actions, "dones": dones, "masks": masks}

    def train_vae(self, frames: np.ndarray, *, epochs: int = 35, batch_size: int = 128, lr: float = 4e-3) -> list[float]:
        """Step 2: Train Vision VAE (V) on collected RGB frames."""
        flat = frames.reshape(-1, 16, 16, 3)
        # Keep non-zero frames
        non_empty = np.sum(flat, axis=(1, 2, 3)) > 1.0
        flat = flat[non_empty]
        X = mx.array(flat)
        opt = optim.Adam(learning_rate=float(lr))
        rk = mx.random.key(self.seed + 20)

        def _loss(m: VisionVAE, xb: mx.array, k: mx.array) -> mx.array:
            recon, mu, lv = m(xb, k)
            rec_l = mx.mean((recon - xb) ** 2) * 256.0
            kl_l = -0.5 * mx.mean(1.0 + lv - mu * mu - mx.exp(lv))
            return rec_l + 0.15 * kl_l

        vag = nn.value_and_grad(self.vae, _loss)
        losses: list[float] = []
        n = int(X.shape[0])
        for _ in range(int(epochs)):
            perm = mx.array(np.random.default_rng(self.seed + len(losses)).permutation(n))
            ep_l = 0.0
            cnt = 0
            for s in range(0, n, batch_size):
                rk, k = mx.random.split(rk)
                xb = X[perm[s : s + batch_size]]
                l, g = vag(self.vae, xb, k)
                opt.update(self.vae, g)
                mx.eval(self.vae.parameters(), opt.state, l)
                ep_l += float(l.item())
                cnt += 1
            losses.append(ep_l / max(1, cnt))
        return losses

    def train_mdn_rnn(self, rollouts: dict[str, np.ndarray], *, epochs: int = 40, lr: float = 4e-3) -> list[float]:
        """Step 3: Encode rollouts with frozen V and train MDN-RNN (M) in latent space."""
        frames = rollouts["frames"]
        E, Tp1, H, W, C = frames.shape
        # Encode all frames in batches using V.encode
        z_all = []
        flat = mx.array(frames.reshape(-1, H, W, C))
        for s in range(0, flat.shape[0], 256):
            mu, _ = self.vae.encode(flat[s : s + 256])
            mx.eval(mu)
            z_all.append(np.asarray(mu, dtype=np.float32))
        Z_arr = np.concatenate(z_all, axis=0).reshape(E, Tp1, self.latent_dim)

        z_in = mx.array(Z_arr[:, :-1, :])
        z_nx = mx.array(Z_arr[:, 1:, :])
        a_in = mx.array(rollouts["actions"])
        d_nx = mx.array(rollouts["dones"])
        msk = mx.array(rollouts["masks"])

        opt = optim.Adam(learning_rate=float(lr))
        vag = nn.value_and_grad(
            self.mdn,
            lambda m, zi, ai, zn, dn, mk: m.nll_loss(zi, ai, zn, dn, mk),
        )
        losses: list[float] = []
        for _ in range(int(epochs)):
            l, g = vag(self.mdn, z_in, a_in, z_nx, d_nx, msk)
            g = optim.clip_grad_norm(g, max_norm=3.0)[0]
            opt.update(self.mdn, g)
            mx.eval(self.mdn.parameters(), opt.state, l)
            losses.append(float(l.item()))
        return losses

    def _rollout_in_dream(
        self,
        ctrl_pop: mx.array,
        z0_pool: mx.array,
        rng_key: mx.array,
        *,
        dream_steps: int = 80,
        temperature: float = 0.65,
    ) -> mx.array:
        """Vectorized MLX batch rollout of ``P`` controllers purely inside the MDN-RNN dream!"""
        P = int(ctrl_pop.shape[0])
        W_c = ctrl_pop[:, :-1]  # (P, Z + H)
        b_c = ctrl_pop[:, -1:]  # (P, 1)

        k_idx, rk = mx.random.split(rng_key)
        idx = mx.random.randint(0, int(z0_pool.shape[0]), shape=(P,), key=k_idx)
        z = z0_pool[idx]  # (P, Z)
        h = mx.zeros((P, self.rnn_hidden), dtype=mx.float32)
        alive = mx.ones((P,), dtype=mx.float32)
        ret = mx.zeros((P,), dtype=mx.float32)

        for _ in range(int(dream_steps)):
            rk, k_st = mx.random.split(rk)
            feat = mx.concatenate([z, h], axis=-1)  # (P, Z + H)
            a = mx.tanh(mx.sum(feat * W_c, axis=-1, keepdims=True) + b_c)  # (P, 1)
            z, h, done_p = self.mdn.sample_next(z, a, h, k_st, temperature=temperature)
            # Soft survival expectation inside the dream (low variance for CMA-ES!)
            alive = alive * (1.0 - done_p)
            ret = ret + alive
        return ret

    def evaluate_real_zero_shot(
        self,
        ctrl_1d: mx.array,
        *,
        num_episodes: int = 12,
        max_steps: int = 120,
        seed: int = 500,
    ) -> float:
        """Zero-shot transfer of a dream-evolved linear controller to the REAL RGB pixel arena."""
        w = ctrl_1d[:-1]
        b = ctrl_1d[-1]
        rets = []
        for ep in range(int(num_episodes)):
            env = VisualDodgeArena(max_steps=max_steps, seed=seed + ep * 17)
            obs = env.reset()
            h = mx.zeros((1, self.rnn_hidden), dtype=mx.float32)
            ep_r = 0.0
            for _ in range(int(max_steps)):
                z, _ = self.vae.encode(mx.array(obs[None, :, :, :]))
                feat = mx.concatenate([z, h], axis=-1)
                a_mx = mx.tanh(mx.sum(feat[0] * w) + b)
                a_val = float(a_mx.item())
                h, _, _, _, _ = self.mdn.step(z, mx.array([[a_val]], dtype=mx.float32), h)
                mx.eval(h)
                obs, r, done = env.step(a_val)
                ep_r += r
                if done:
                    break
            rets.append(ep_r)
        return float(np.mean(rets))

    def evolve_controller_in_dream(
        self,
        rollouts: dict[str, np.ndarray],
        *,
        gens: int = 30,
        popsize: int = 24,
        sigma: float = 0.40,
        dream_steps: int = 80,
        eval_real_every: int = 5,
    ) -> list[dict[str, float]]:
        """Step 4: Evolve compact linear controller C purely inside the MDN-RNN dream via CMA-ES!"""
        # Pool of initial latent states encoded from real starting frames
        f0 = mx.array(rollouts["frames"][:, 0])
        z0_pool, _ = self.vae.encode(f0)
        mx.eval(z0_pool)

        cma = CMAES(num_dims=self.ctrl_dims, popsize=int(popsize), sigma=float(sigma), seed=self.seed + 55)
        rk = mx.random.key(self.seed + 99)
        hist: list[dict[str, float]] = []
        best_dream = -1.0
        last_real = self.evaluate_real_zero_shot(cma.mean, num_episodes=8, seed=700)

        for g in range(1, int(gens) + 1):
            rk, k1, k2, k3, k4 = mx.random.split(rk, 5)
            pop = cma.ask()
            r1 = self._rollout_in_dream(pop, z0_pool, k1, dream_steps=dream_steps)
            r2 = self._rollout_in_dream(pop, z0_pool, k2, dream_steps=dream_steps)
            r3 = self._rollout_in_dream(pop, z0_pool, k3, dream_steps=dream_steps)
            r4 = self._rollout_in_dream(pop, z0_pool, k4, dream_steps=dream_steps)
            fits = 0.25 * (r1 + r2 + r3 + r4)
            cma.tell(pop, fits)
            mx.eval(cma.state, fits)

            idx = int(mx.argmax(fits).item())
            if float(fits[idx].item()) > best_dream:
                best_dream = float(fits[idx].item())
                self.best_ctrl = mx.array(pop[idx])

            if g % eval_real_every == 0 or g == gens:
                last_real = self.evaluate_real_zero_shot(self.best_ctrl, num_episodes=10, seed=700)

            hist.append(
                {
                    "gen": float(g),
                    "dream_best": float(best_dream),
                    "dream_mean": float(mx.mean(fits).item()),
                    "real_zero_shot": float(last_real),
                }
            )
        return hist

    def record_real_and_dream(self, *, max_steps: int = 100, seed: int = 808) -> dict[str, np.ndarray]:
        """Record side-by-side real RGB frames, VAE reconstructions, pure dream frames, latents, & actions."""
        env = VisualDodgeArena(max_steps=max_steps, seed=seed)
        obs = env.reset()
        w = self.best_ctrl[:-1]
        b = self.best_ctrl[-1]

        h_real = mx.zeros((1, self.rnn_hidden), dtype=mx.float32)
        z_dream, _ = self.vae.encode(mx.array(obs[None, :, :, :]))
        h_dream = mx.zeros((1, self.rnn_hidden), dtype=mx.float32)
        rk = mx.random.key(seed + 1)

        real_frames, recon_frames, dream_frames, z_hist, act_hist = [], [], [], [], []
        for _ in range(int(max_steps)):
            z_r, _ = self.vae.encode(mx.array(obs[None, :, :, :]))
            rec_r = self.vae.decode(z_r)[0]
            drm_img = self.vae.decode(z_dream)[0]
            a_r = float(mx.tanh(mx.sum(mx.concatenate([z_r, h_real], axis=-1)[0] * w) + b).item())
            a_d = mx.tanh(mx.sum(mx.concatenate([z_dream, h_dream], axis=-1) * w[None, :], axis=-1, keepdims=True) + b)

            mx.eval(z_r, rec_r, drm_img, a_d)
            real_frames.append(obs.copy())
            recon_frames.append(np.asarray(rec_r, dtype=np.float32))
            dream_frames.append(np.asarray(drm_img, dtype=np.float32))
            z_hist.append(np.asarray(z_r[0], dtype=np.float32))
            act_hist.append(a_r)

            h_real, _, _, _, _ = self.mdn.step(z_r, mx.array([[a_r]], dtype=mx.float32), h_real)
            rk, kd = mx.random.split(rk)
            z_dream, h_dream, _ = self.mdn.sample_next(z_dream, a_d, h_dream, kd, temperature=0.35)
            mx.eval(h_real, z_dream, h_dream)

            obs, _, done = env.step(a_r)
            if done:
                break

        return {
            "real_frames": np.stack(real_frames, axis=0),
            "recon_frames": np.stack(recon_frames, axis=0),
            "dream_frames": np.stack(dream_frames, axis=0),
            "latents": np.stack(z_hist, axis=0),
            "actions": np.asarray(act_hist, dtype=np.float32),
        }
