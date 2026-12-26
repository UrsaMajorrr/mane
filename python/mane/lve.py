"""Latent Variable Evolution (MarioGAN / LVE — Volz et al., 2018; Bontrager et al., 2018).

Combines an MLX generative neural model (``PlatformerLevelVAE``) with MANE's C++20
evolutionary optimizers (``CMAES`` and ``MAPElites``) and C++20 jump-physics A*
solvability verification (``evaluate_platformer_batch``) to evolve diverse, playable
2D platformer levels directly in latent space ``z ∈ R^Z``!
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from mane import _core
from mane.map_elites import MAPElites
from mane.strategies import CMAES

# Tile legend matching csrc/mane/genai.cpp:
#   0 = Sky, 1 = Ground/Brick, 2 = Pipe/Block, 3 = Coin, 4 = Hazard/Enemy
NUM_TILES = 5


def generate_platformer_dataset(
    num_levels: int = 320,
    height: int = 10,
    width: int = 20,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Generate a diverse procedural corpus of classic 2D platformer levels to train the generator."""
    rng = np.random.default_rng(int(seed))
    levels = np.zeros((num_levels, height, width), dtype=np.int32)

    for i in range(num_levels):
        g = np.zeros((height, width), dtype=np.int32)
        # Span 3 distinct level archetypes so the VAE covers a wide solid-density & difficulty spectrum:
        #   0 = Open Sky Bridges (low solid density ~0.12-0.20)
        #   1 = Classic Overworld (medium solid density ~0.22-0.34)
        #   2 = Underground Fortress (high solid density ~0.36-0.52)
        archetype = i % 3
        floor_rows = 1 if archetype == 0 else (2 if archetype == 1 else int(rng.integers(2, 4)))
        g[height - floor_rows :, :] = 1

        # Optional overhead fortress ceiling bricks for archetype 2 (never blocking start/goal/jumps)
        if archetype == 2 and float(rng.random()) < 0.85:
            ceil_h = int(rng.integers(1, 3))
            c0 = int(rng.integers(2, 5))
            c1 = int(rng.integers(width - 5, width - 1))
            g[:ceil_h, c0:c1] = 1

        # Safe start (cols 0..2) and safe goal (cols width-2..width-1)
        # Carve 0–4 jumpable gaps (width 1–2)
        n_gaps = int(rng.integers(0, 5))
        for _ in range(n_gaps):
            gc = int(rng.integers(3, width - 4))
            gw = int(rng.integers(1, 3))
            g[height - floor_rows :, gc : gc + gw] = 0

        # Add 0–4 pipes/steps of height 1–2
        n_pipes = int(rng.integers(0, 5))
        for _ in range(n_pipes):
            pc = int(rng.integers(3, width - 3))
            if g[height - floor_rows, pc] == 1:
                ph = int(rng.integers(1, 3))
                top_r = max(2, height - floor_rows - ph)
                g[top_r : height - floor_rows, pc] = 2

        # Add 0–3 elevated brick platforms with coins above them!
        n_plats = int(rng.integers(0, 3 if archetype == 0 else 4))
        for _ in range(n_plats):
            pr = int(rng.integers(max(3, height - floor_rows - 3), max(4, height - floor_rows - 1)))
            pc = int(rng.integers(3, width - 6))
            pw = int(rng.integers(3, 6))
            g[pr, pc : pc + pw] = 1
            if float(rng.random()) < 0.75 and pr - 1 >= 1:
                g[pr - 1, pc + 1 : pc + pw - 1] = 3  # Coins!

        # Scatter ground coins and 0–4 hazards
        stand_r = height - floor_rows - 1
        for _ in range(int(rng.integers(1, 5))):
            cc = int(rng.integers(2, width - 2))
            if stand_r >= 1 and g[stand_r, cc] == 0:
                g[stand_r, cc] = 3
        n_haz = int(rng.integers(0, 5))
        for _ in range(n_haz):
            hc = int(rng.integers(4, width - 3))
            if stand_r >= 1 and g[height - floor_rows, hc] == 1 and g[stand_r, hc] == 0:
                g[stand_r, hc] = 4

        levels[i] = g
    return levels


class PlatformerLevelVAE(nn.Module):
    """Compact MLX Variational Autoencoder generating ``(H, W)`` tile levels from ``z ∈ R^Z``."""

    def __init__(self, height: int = 10, width: int = 20, latent_dim: int = 12) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.latent_dim = int(latent_dim)
        flat_in = self.height * self.width * NUM_TILES

        self.enc1 = nn.Linear(flat_in, 192)
        self.enc2 = nn.Linear(192, 96)
        self.fc_mu = nn.Linear(96, self.latent_dim)
        self.fc_lv = nn.Linear(96, self.latent_dim)

        self.dec1 = nn.Linear(self.latent_dim, 96)
        self.dec2 = nn.Linear(96, 192)
        self.dec_out = nn.Linear(192, flat_in)

    def encode(self, x_oh: mx.array) -> tuple[mx.array, mx.array]:
        flat = x_oh.reshape(x_oh.shape[0], -1)
        h = nn.silu(self.enc2(nn.silu(self.enc1(flat))))
        return self.fc_mu(h), mx.clip(self.fc_lv(h), -5.0, 2.0)

    def decode_logits(self, z: mx.array) -> mx.array:
        h = nn.silu(self.dec2(nn.silu(self.dec1(z))))
        return self.dec_out(h).reshape(z.shape[0], self.height, self.width, NUM_TILES)

    def decode_tiles(self, z: mx.array) -> mx.array:
        logits = self.decode_logits(z)
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    def __call__(self, x_oh: mx.array, rng_key: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
        mu, lv = self.encode(x_oh)
        if rng_key is not None:
            z = mu + mx.exp(0.5 * lv) * mx.random.normal(mu.shape, key=rng_key)
        else:
            z = mu
        return self.decode_logits(z), mu, lv


class LatentVariableEvolution:
    """MarioGAN-style Latent Variable Evolution (CMA-ES + MAP-Elites in MLX generator latent space)."""

    def __init__(self, *, height: int = 10, width: int = 20, latent_dim: int = 12, seed: int = 0) -> None:
        mx.random.seed(int(seed))
        self.height = int(height)
        self.width = int(width)
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.generator = PlatformerLevelVAE(height=height, width=width, latent_dim=latent_dim)

    def train_generator(self, *, num_levels: int = 360, epochs: int = 45, batch_size: int = 64, lr: float = 5e-3) -> list[float]:
        """Train the MLX platformer generator on a procedural corpus of playable levels."""
        data = generate_platformer_dataset(num_levels, self.height, self.width, seed=self.seed)
        eye = np.eye(NUM_TILES, dtype=np.float32)
        X_oh = mx.array(eye[data])  # (N, H, W, 5)
        Y = mx.array(data, dtype=mx.int32)

        opt = optim.Adam(learning_rate=float(lr))
        rk = mx.random.key(self.seed + 11)

        def _loss(m: PlatformerLevelVAE, xoh: mx.array, y: mx.array, k: mx.array) -> mx.array:
            logits, mu, lv = m(xoh, k)
            ce = mx.mean(nn.losses.cross_entropy(logits, y))
            kl = -0.5 * mx.mean(1.0 + lv - mu * mu - mx.exp(lv))
            return ce + 0.015 * kl

        vag = nn.value_and_grad(self.generator, _loss)
        losses: list[float] = []
        n = int(Y.shape[0])
        for ep in range(int(epochs)):
            perm = mx.array(np.random.default_rng(self.seed + ep).permutation(n))
            ep_l = 0.0
            cnt = 0
            for s in range(0, n, batch_size):
                rk, k = mx.random.split(rk)
                idx = perm[s : s + batch_size]
                l, g = vag(self.generator, X_oh[idx], Y[idx], k)
                opt.update(self.generator, g)
                mx.eval(self.generator.parameters(), opt.state, l)
                ep_l += float(l.item())
                cnt += 1
            losses.append(ep_l / max(1, cnt))
        return losses

    def decode_and_eval(self, z_batch: mx.array) -> tuple[mx.array, list[_core.PlatformerEvalResult]]:
        tiles = self.generator.decode_tiles(z_batch)
        mx.eval(tiles)
        results = _core.evaluate_platformer_batch(tiles)
        return tiles, results

    def evolve_cmaes(
        self,
        *,
        target_jumps: int = 5,
        gens: int = 25,
        popsize: int = 32,
        sigma: float = 0.85,
    ) -> dict[str, Any]:
        """Use MANE's CMA-ES in latent space z to synthesize a playable, coin-rich target-difficulty level."""
        cma = CMAES(num_dims=self.latent_dim, popsize=int(popsize), sigma=float(sigma), seed=self.seed + 33)
        best_z = cma.mean
        best_fit = -1e9
        best_tiles = None
        best_eval = None
        hist = []

        for g in range(1, int(gens) + 1):
            pop = cma.ask()
            tiles, results = self.decode_and_eval(pop)
            fits = []
            for i, r in enumerate(results):
                f = (
                    (2.0 if r.playable else 0.0)
                    + 1.2 * float(r.progress)
                    + 0.25 * float(r.coins_collected)
                    - 0.22 * abs(float(r.num_jumps) - float(target_jumps))
                    + 0.15 * min(3.0, float(r.num_gaps))
                )
                fits.append(f)
                if f > best_fit:
                    best_fit = f
                    best_z = mx.array(pop[i])
                    best_tiles = np.asarray(tiles[i], dtype=np.int32)
                    best_eval = r
            cma.tell(pop, mx.array(fits, dtype=mx.float32))
            mx.eval(cma.state)
            hist.append(
                {
                    "gen": float(g),
                    "best_fitness": float(best_fit),
                    "playable_rate": float(np.mean([1.0 if r.playable else 0.0 for r in results])),
                }
            )
        return {
            "best_z": best_z,
            "best_tiles": best_tiles,
            "best_eval": best_eval,
            "history": hist,
        }

    def illuminate_map_elites(
        self,
        *,
        grid_shape: tuple[int, int] = (10, 10),
        gens: int = 30,
        batch_size: int = 48,
    ) -> dict[str, Any]:
        """Illuminate a 2D Quality-Diversity archive (Difficulty × Solid Density) of playable levels."""
        me = MAPElites(
            num_dims=self.latent_dim,
            descriptor_dim=2,
            grid_shape=grid_shape,
            bd_min=(0.10, 0.08),
            bd_max=(0.95, 0.50),
            batch_size=int(batch_size),
            init_sigma=1.25,
            iso_sigma=0.45,
            line_sigma=0.35,
            min_bound=-4.0,
            max_bound=4.0,
            seed=self.seed + 77,
        )
        snaps: list[dict[str, Any]] = []
        for g in range(1, int(gens) + 1):
            pop = me.ask()
            tiles, results = self.decode_and_eval(pop)
            bds = np.zeros((len(results), 2), dtype=np.float32)
            fits = np.zeros((len(results),), dtype=np.float32)
            for i, r in enumerate(results):
                bds[i, 0] = float(r.difficulty)
                bds[i, 1] = float(r.solid_density)
                # Playability is strongly rewarded so illuminated niches are genuinely solvable!
                fits[i] = (
                    (1.0 if r.playable else 0.1 * float(r.progress))
                    + 0.12 * min(6.0, float(r.coins_collected))
                    + 0.08 * min(5.0, float(r.num_jumps))
                )
            me.tell(pop, mx.array(bds), mx.array(fits))

            grid_f = np.asarray(me.state.elite_fitness, dtype=np.float32).reshape(grid_shape)
            occ = np.asarray(me.state.occupied, dtype=bool).reshape(grid_shape)
            grid_vis = np.where(occ, grid_f, np.nan)
            snaps.append(
                {
                    "gen": g,
                    "filled": int(me.state.num_filled),
                    "qd_score": float(me.state.qd_score),
                    "playable_rate": float(np.mean([1.0 if r.playable else 0.0 for r in results])),
                    "fitness_grid": grid_vis,
                }
            )

        # Decode all occupied elites from the final archive
        occ = np.asarray(me.state.occupied, dtype=bool)
        elites_z = me.state.elite_params[mx.array(np.where(occ)[0], dtype=mx.int32)]
        elites_tiles, elites_eval = self.decode_and_eval(elites_z)
        return {
            "archive": me,
            "snapshots": snaps,
            "elites_tiles": np.asarray(elites_tiles, dtype=np.int32),
            "elites_eval": elites_eval,
        }
