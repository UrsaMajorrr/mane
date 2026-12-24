"""POET & Enhanced POET on Apple Silicon Metal GPU.

Implements:
  - ``PoetEnv``: Parameterized 2D bipedal/quadruped obstacle-course environment backed by
    a single-dispatch coalesced Metal physics kernel (`poet_walker_rollout_mlp`) with 24D
    proprioceptive + 8-ray forward terrain-preview observations. Supports BOTH direct
    5-factor obstacle parameters (roughness, stumps, pits, stairs) AND Enhanced POET's
    unbounded 1D-CPPN terrain landscapes!
  - ``POET`` (Wang, Lehman, Clune & Stanley, 2019 GECCO): Paired Open-Ended Trailblazer
    co-evolving active ``(Environment, OpenAIES Agent)`` niches via Minimal Criterion (MC)
    filtering, direct-parameter novelty ranking, and Direct + Proposal cross-environment
    goal-switching transfer.
  - ``EnhancedPOET`` (Wang, Lehman, Rawal, Zhi, Li, Clune & Stanley, 2020 ICML): Adds
    **PATA-EC** (Performance of All Transferred Agents — Environment Characterization),
    **unbounded 1D-CPPN terrain evolution**, and **ANNECS** (Accumulated Number of Novel
    Environments Created and Solved).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core
from mane.poet_gym import BipedalWalkerPOET, GymPoetEnv, HAS_BOX2D_GYM, PoetGymConfig
from mane.strategies import OpenAIES


_CPPN_TERRAIN_ACTS = [
    _core.NeatActivation.Sin,
    _core.NeatActivation.Cos,
    _core.NeatActivation.Gaussian,
    _core.NeatActivation.Abs,
    _core.NeatActivation.Tanh,
    _core.NeatActivation.Hat,
    _core.NeatActivation.Square,
]


def _make_terrain_cppn_config() -> _core.NeatConfig:
    cfg = _core.NeatConfig()
    cfg.num_inputs = 3   # [x_norm, sin(0.6*x), cos(0.35*x)]
    cfg.num_outputs = 2  # [elevation, pit_logit]
    cfg.popsize = 4
    cfg.max_nodes = 32
    cfg.max_conns = 96
    cfg.hidden_activation = _core.NeatActivation.Sin
    cfg.output_activation = _core.NeatActivation.Tanh
    cfg.allowed_hidden_activations = list(_CPPN_TERRAIN_ACTS)
    cfg.activation_mutate_rate = 0.25
    cfg.weight_init_std = 0.85
    cfg.weight_mutate_rate = 0.85
    cfg.weight_mutate_power = 0.45
    cfg.bias_mutate_rate = 0.70
    cfg.bias_mutate_power = 0.35
    cfg.add_node_rate = 0.35
    cfg.add_conn_rate = 0.35
    return cfg


def _terrain_params_to_vec(p: _core.PoetTerrainParams) -> np.ndarray:
    return np.array(
        [
            p.roughness / 3.0,
            p.stump_height / 1.2,
            (6.0 - p.stump_spacing) / 4.2,
            p.pit_width / 1.4,
            p.stair_height / 0.45,
        ],
        dtype=np.float32,
    )


def _clone_terrain_params(src: _core.PoetTerrainParams) -> _core.PoetTerrainParams:
    dst = _core.PoetTerrainParams()
    dst.roughness = float(src.roughness)
    dst.stump_height = float(src.stump_height)
    dst.stump_spacing = float(src.stump_spacing)
    dst.pit_width = float(src.pit_width)
    dst.stair_height = float(src.stair_height)
    dst.terrain_seed = int(src.terrain_seed)
    return dst


class PoetEnv:
    """Parameterized POET 2D obstacle-course environment with single-dispatch Metal physics."""

    obs_dim: int = 24
    action_dim: int = 4

    def __init__(
        self,
        field_obj: _core.PoetTerrainField,
        *,
        name: str = "flat",
        direct_params: _core.PoetTerrainParams | None = None,
        cppn_genome: _core.NeatGenome | None = None,
        cppn_difficulty: float = 0.0,
        max_steps: int = 350,
    ) -> None:
        self.field = field_obj
        self.name = name
        self.direct_params = direct_params
        self.cppn_genome = cppn_genome
        self.cppn_difficulty = float(cppn_difficulty)
        self.max_steps = int(max_steps)

    @classmethod
    def flat(cls, *, max_steps: int = 350, course_len: float = 40.0) -> PoetEnv:
        p = _core.PoetTerrainParams()
        f = _core.poet_build_direct_terrain(p, course_len=course_len)
        return cls(f, name="flat", direct_params=p, max_steps=max_steps)

    @classmethod
    def direct(
        cls,
        *,
        roughness: float = 0.0,
        stump_height: float = 0.0,
        stump_spacing: float = 4.0,
        pit_width: float = 0.0,
        stair_height: float = 0.0,
        terrain_seed: int = 1,
        max_steps: int = 350,
        course_len: float = 40.0,
        name: str = "direct",
    ) -> PoetEnv:
        p = _core.PoetTerrainParams()
        p.roughness = float(roughness)
        p.stump_height = float(stump_height)
        p.stump_spacing = float(stump_spacing)
        p.pit_width = float(pit_width)
        p.stair_height = float(stair_height)
        p.terrain_seed = int(terrain_seed)
        f = _core.poet_build_direct_terrain(p, course_len=course_len)
        return cls(f, name=name, direct_params=p, max_steps=max_steps)

    @classmethod
    def from_cppn(
        cls,
        genome: _core.NeatGenome,
        cppn_config: _core.NeatConfig,
        *,
        difficulty_scale: float = 1.0,
        pit_threshold: float = 0.78,
        max_steps: int = 350,
        course_len: float = 40.0,
        name: str = "cppn",
    ) -> PoetEnv:
        f = _core.poet_build_cppn_terrain(
            genome,
            cppn_config,
            difficulty_scale=float(difficulty_scale),
            pit_threshold=float(pit_threshold),
            course_len=course_len,
        )
        return cls(f, name=name, cppn_genome=genome, cppn_difficulty=difficulty_scale, max_steps=max_steps)

    def evaluate_mlp(
        self,
        params: mx.array,
        layer_sizes: list[int],
        rng_key: mx.array,
        *,
        num_episodes: int = 2,
    ) -> mx.array:
        """Evaluate an MLP policy batch ``(P, num_params)`` on this terrain in ONE Metal launch."""
        p = mx.expand_dims(params, 0) if params.ndim == 1 else params
        return _core.poet_walker_rollout_mlp(
            p, layer_sizes, self.field, rng_key, num_episodes=num_episodes, max_steps=self.max_steps
        )

    def record_mlp(
        self,
        params: mx.array,
        layer_sizes: list[int],
        rng_key: mx.array,
    ) -> _core.PoetWalkerTrajectory:
        """Record a single full obstacle-course episode trajectory for visualization."""
        return _core.poet_walker_record_mlp(
            params, layer_sizes, self.field, rng_key, max_steps=self.max_steps
        )

    @property
    def complexity_score(self) -> float:
        """Summary geometric terrain difficulty (elevation roughness + pit coverage)."""
        h = np.asarray(self.field.heights, dtype=np.float32)
        pit = np.asarray(self.field.pit_mask, dtype=np.float32)
        dh = float(np.mean(np.abs(np.diff(h))))
        rng_h = float(np.max(h) - np.min(h))
        return round(rng_h + 6.0 * dh + 3.0 * float(np.mean(pit)), 3)


@dataclass
class PoetNiche:
    """An active or archived (Environment, Specialist Agent) pair in POET / Enhanced POET."""

    env_id: int
    parent_id: int
    env: PoetEnv | GymPoetEnv
    es: OpenAIES
    best_params: mx.array
    best_score: float = -1e9
    solved: bool = False
    created_iter: int = 0
    transfers_received: int = 0
    novelty_at_birth: float = 0.0
    score_history: list[float] = field(default_factory=list)


class POET:
    """Paired Open-Ended Trailblazer (Wang, Lehman, Clune & Stanley, 2019 GECCO).

    Co-evolves a population of ``(Environment, Agent)`` niches on Apple Silicon Metal GPU:
      1. Inner-loop ``OpenAIES`` optimization for every active niche.
      2. Minimal Criterion (MC) reproduction & direct-parameter novelty admission.
      3. Direct + Proposal cross-environment goal-switching transfers.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 24,
        hidden_dims: tuple[int, ...] | list[int] | None = None,
        env_backend: str = "metal",
        gym_workers: int = 8,
        es_popsize: int = 48,
        es_sigma: float = 0.14,
        es_lr: float = 0.06,
        es_steps_per_iter: int = 2,
        max_active: int = 6,
        mc_lower: float = 15.0,
        mc_upper: float = 190.0,
        repro_threshold: float = 45.0,
        solve_threshold: float = 80.0,
        mutate_interval: int = 6,
        transfer_interval: int = 4,
        max_admitted_per_cycle: int = 2,
        num_children_per_parent: int = 3,
        novelty_k: int = 4,
        max_steps: int = 320,
        num_episodes: int = 2,
        init_seed_params: mx.array | None = None,
        seed: int = 0,
    ) -> None:
        if env_backend not in ("metal", "gym"):
            raise ValueError("env_backend must be 'metal' or 'gym'")
        if env_backend == "gym" and not HAS_BOX2D_GYM:
            raise ImportError("env_backend='gym' requires gymnasium[box2d]. Install via: uv pip install 'gymnasium[box2d]'")
        self.env_backend = env_backend
        self.gym_workers = int(gym_workers)
        h_list = [int(x) for x in hidden_dims] if hidden_dims is not None else [int(hidden_dim)]
        self.layer_sizes = [24, *h_list, 4]
        self.num_params = int(_core.mlp_num_params(self.layer_sizes))
        self.es_popsize = int(es_popsize)
        self.es_sigma = float(es_sigma)
        self.es_lr = float(es_lr)
        self.es_steps_per_iter = max(1, int(es_steps_per_iter))
        self.max_active = int(max_active)
        self.mc_lower = float(mc_lower)
        self.mc_upper = float(mc_upper)
        self.repro_threshold = float(repro_threshold)
        self.solve_threshold = float(solve_threshold)
        self.mutate_interval = int(mutate_interval)
        self.transfer_interval = int(transfer_interval)
        self.max_admitted_per_cycle = int(max_admitted_per_cycle)
        self.num_children_per_parent = int(num_children_per_parent)
        self.novelty_k = int(novelty_k)
        self.max_steps = int(max_steps)
        self.num_episodes = int(num_episodes)
        self._init_seed_params = init_seed_params

        self._rng = np.random.default_rng(seed)
        self._mx_key = mx.random.key(seed)
        self._next_env_id = 0
        self.iteration = 0
        self.total_transfers = 0
        self.transfer_events: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

        self.active: list[PoetNiche] = []
        self.archived: list[PoetNiche] = []
        self._init_seed_niche()

    def _next_key(self) -> mx.array:
        self._mx_key, k = mx.random.split(self._mx_key)
        return k

    def _make_es(self, init_mean: mx.array | None = None) -> OpenAIES:
        return OpenAIES(
            self.num_params,
            popsize=self.es_popsize,
            sigma=self.es_sigma,
            lr=self.es_lr,
            seed=int(self._rng.integers(1, 1_000_000)),
            init_mean=mx.astype(init_mean, mx.float32) if init_mean is not None else None,
        )

    def _init_seed_niche(self) -> None:
        if self.env_backend == "gym":
            env0: PoetEnv | GymPoetEnv = GymPoetEnv.flat(max_steps=self.max_steps, num_workers=self.gym_workers)
        else:
            env0 = PoetEnv.flat(max_steps=self.max_steps)
        es0 = self._make_es(self._init_seed_params)
        mean0 = es0.mean
        sc = float(env0.evaluate_mlp(mean0, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)[0].item())
        niche0 = PoetNiche(
            env_id=self._next_env_id,
            parent_id=-1,
            env=env0,
            es=es0,
            best_params=mean0,
            best_score=sc,
            solved=(sc >= self.solve_threshold),
            created_iter=0,
        )
        self._next_env_id += 1
        self.active.append(niche0)

    def _mutate_env(self, parent_env: PoetEnv | GymPoetEnv) -> PoetEnv | GymPoetEnv:
        """Mutate direct 5-factor POET (2019) obstacle parameters with progressive escalation."""
        if self.env_backend == "gym":
            assert isinstance(parent_env, GymPoetEnv)
            s = parent_env.gym_config
            rough = float(s.ground_roughness)
            stump_h = s.stump_height if s.stump_height is not None else (0.0, 0.0)
            stump_w = s.stump_width if s.stump_width is not None else (1.0, 2.0)
            pit_g = s.pit_gap if s.pit_gap is not None else (0.0, 0.0)
            stair_h = s.stair_height if s.stair_height is not None else (0.0, 0.0)
            factors = self._rng.choice(4, size=int(self._rng.integers(1, 3)), replace=False)
            for f in factors:
                if f == 0:
                    rough = float(np.clip(rough + self._rng.uniform(0.15, 0.65), 0.0, 3.0))
                elif f == 1:
                    hi = float(np.clip(stump_h[1] + self._rng.uniform(0.20, 0.55), 0.0, 2.2))
                    stump_h = (round(hi * 0.35, 2), round(hi, 2))
                elif f == 2:
                    hi = float(np.clip(pit_g[1] + self._rng.uniform(0.30, 0.85), 0.0, 3.2))
                    pit_g = (round(hi * 0.35, 2), round(hi, 2))
                else:
                    hi = float(np.clip(stair_h[1] + self._rng.uniform(0.15, 0.45), 0.0, 1.6))
                    stair_h = (round(hi * 0.35, 2), round(hi, 2))
            cfg = PoetGymConfig(
                name=f"poet_gym_{self._next_env_id}",
                ground_roughness=rough,
                stump_height=stump_h if stump_h[1] > 0.05 else None,
                stump_width=stump_w if stump_h[1] > 0.05 else None,
                pit_gap=pit_g if pit_g[1] > 0.1 else None,
                stair_height=stair_h if stair_h[1] > 0.05 else None,
                stair_width=(4, 5) if stair_h[1] > 0.05 else None,
                stair_steps=(2, 4) if stair_h[1] > 0.05 else None,
                terrain_seed=int(self._rng.integers(1, 1_000_000)),
            )
            return GymPoetEnv(cfg, max_steps=self.max_steps, num_workers=self.gym_workers)

        assert isinstance(parent_env, PoetEnv)
        src = parent_env.direct_params if parent_env.direct_params is not None else _core.PoetTerrainParams()
        p = _clone_terrain_params(src)
        p.terrain_seed = int(self._rng.integers(1, 1_000_000))
        # Mutate 1-3 terrain factors with gentle upward bias so challenges escalate steadily
        factors = self._rng.choice(5, size=int(self._rng.integers(1, 4)), replace=False)
        for f in factors:
            if f == 0:
                p.roughness = float(np.clip(p.roughness + self._rng.uniform(-0.15, 0.45), 0.0, 2.8))
            elif f == 1:
                p.stump_height = float(np.clip(p.stump_height + self._rng.uniform(-0.05, 0.22), 0.0, 0.95))
            elif f == 2:
                p.stump_spacing = float(np.clip(p.stump_spacing + self._rng.uniform(-0.6, 0.35), 2.0, 5.5))
            elif f == 3:
                p.pit_width = float(np.clip(p.pit_width + self._rng.uniform(-0.08, 0.26), 0.0, 1.15))
            else:
                p.stair_height = float(np.clip(p.stair_height + self._rng.uniform(-0.04, 0.12), 0.0, 0.36))
        field_obj = _core.poet_build_direct_terrain(p, course_len=parent_env.field.course_len)
        return PoetEnv(
            field_obj,
            name=f"poet_e{self._next_env_id}",
            direct_params=p,
            max_steps=self.max_steps,
        )

    def _rank_candidates_by_novelty(self, candidates: list[tuple[PoetEnv | GymPoetEnv, PoetNiche, float]]) -> list[float]:
        """Original POET (2019): Euclidean k-NN novelty in direct terrain-parameter space."""
        all_envs = [n.env for n in self.active] + [n.env for n in self.archived]
        def _env_vec(e: PoetEnv | GymPoetEnv) -> np.ndarray:
            if isinstance(e, GymPoetEnv):
                return e.gym_config.to_param_vec()
            return _terrain_params_to_vec(e.direct_params)

        arch_vecs = mx.array(np.stack([_env_vec(e) for e in all_envs], axis=0), dtype=mx.float32)
        cand_vecs = mx.array(np.stack([_env_vec(c[0]) for c in candidates], axis=0), dtype=mx.float32)
        nov = _core.poet_knn_novelty(cand_vecs, arch_vecs, k=self.novelty_k)
        mx.eval(nov)
        return [float(x) for x in np.asarray(nov, dtype=np.float32)]

    def _optimize_niche_one_step(self, niche: PoetNiche) -> None:
        pop = niche.es.ask()
        fit = niche.env.evaluate_mlp(pop, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)
        niche.es.tell(pop, fit)
        # Evaluate updated ES mean for stable niche progress tracking
        mean_sc = float(
            niche.env.evaluate_mlp(niche.es.mean, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)[0].item()
        )
        best_pop_idx = int(mx.argmax(fit).item())
        best_pop_sc = float(fit[best_pop_idx].item())
        if best_pop_sc > niche.best_score:
            niche.best_score = best_pop_sc
            niche.best_params = pop[best_pop_idx]
        if mean_sc > niche.best_score:
            niche.best_score = mean_sc
            niche.best_params = niche.es.mean
        if niche.best_score >= self.solve_threshold:
            niche.solved = True
        niche.score_history.append(niche.best_score)

    def _attempt_transfers(self) -> int:
        """Cross-environment Direct + Proposal goal-switching transfers across all active niches."""
        if len(self.active) < 2:
            return 0
        # Stack all active specialist policies (M, num_params) for ONE batched Metal eval per env!
        M = len(self.active)
        pols = mx.stack([n.best_params for n in self.active], axis=0)
        mx.eval(pols)
        transfers = 0

        for i, target in enumerate(self.active):
            scores = target.env.evaluate_mlp(pols, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)
            mx.eval(scores)
            sc_np = np.asarray(scores, dtype=np.float32)

            # Find best foreign agent j != i
            best_j = -1
            best_sc = target.best_score
            for j in range(M):
                if j != i and float(sc_np[j]) > best_sc:
                    best_sc = float(sc_np[j])
                    best_j = j

            # Direct transfer!
            if best_j >= 0:
                src = self.active[best_j]
                target.es = self._make_es(src.best_params)
                target.best_params = src.best_params
                target.best_score = best_sc
                target.transfers_received += 1
                if target.best_score >= self.solve_threshold:
                    target.solved = True
                transfers += 1
                self.total_transfers += 1
                self.transfer_events.append(
                    {"iter": self.iteration, "from_env": src.env_id, "to_env": target.env_id, "score": best_sc, "mode": "direct"}
                )
                continue

            # Proposal transfer: take top foreign agent and run 1 ES fine-tuning step on target env
            foreign_order = [j for j in np.argsort(sc_np)[::-1] if j != i]
            if foreign_order:
                cand_j = int(foreign_order[0])
                prop_es = self._make_es(self.active[cand_j].best_params)
                pop = prop_es.ask()
                fit = target.env.evaluate_mlp(pop, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)
                prop_es.tell(pop, fit)
                prop_sc = float(
                    target.env.evaluate_mlp(prop_es.mean, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)[0].item()
                )
                if prop_sc > target.best_score + 2.0:
                    target.es = prop_es
                    target.best_params = prop_es.mean
                    target.best_score = prop_sc
                    target.transfers_received += 1
                    if target.best_score >= self.solve_threshold:
                        target.solved = True
                    transfers += 1
                    self.total_transfers += 1
                    self.transfer_events.append(
                        {"iter": self.iteration, "from_env": self.active[cand_j].env_id, "to_env": target.env_id, "score": prop_sc, "mode": "proposal"}
                    )
        return transfers

    def _mutate_and_admit(self) -> int:
        """Minimal Criterion (MC) reproduction + novelty ranking + FIFO archive admission."""
        eligible = [n for n in self.active if n.best_score >= self.repro_threshold]
        if not eligible:
            return 0

        # Evaluate every active agent on each candidate child env so MC uses the best transferred seed!
        pols = mx.stack([n.best_params for n in self.active], axis=0)
        mx.eval(pols)
        passing: list[tuple[PoetEnv, PoetNiche, float]] = []

        for parent in eligible:
            for _ in range(self.num_children_per_parent):
                child_env = self._mutate_env(parent.env)
                # Minimal Criterion check with parent's agent (and best active transfer)
                scores = child_env.evaluate_mlp(pols, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)
                mx.eval(scores)
                sc_np = np.asarray(scores, dtype=np.float32)
                best_idx = int(np.argmax(sc_np))
                best_sc = float(sc_np[best_idx])
                if self.mc_lower <= best_sc <= self.mc_upper:
                    passing.append((child_env, self.active[best_idx], best_sc))

        if not passing:
            return 0

        novs = self._rank_candidates_by_novelty(passing)
        order = np.argsort(novs)[::-1]
        admitted = 0
        for idx in order[: self.max_admitted_per_cycle]:
            child_env, seed_niche, init_sc = passing[int(idx)]
            child_env.name = f"env_{self._next_env_id}"
            new_niche = PoetNiche(
                env_id=self._next_env_id,
                parent_id=seed_niche.env_id,
                env=child_env,
                es=self._make_es(seed_niche.best_params),
                best_params=seed_niche.best_params,
                best_score=init_sc,
                solved=(init_sc >= self.solve_threshold),
                created_iter=self.iteration,
                novelty_at_birth=float(novs[int(idx)]),
            )
            self._next_env_id += 1
            self.active.append(new_niche)
            admitted += 1
            # FIFO eviction into archive when active queue exceeds capacity
            if len(self.active) > self.max_active:
                self.archived.append(self.active.pop(0))
        return admitted

    @property
    def all_niches(self) -> list[PoetNiche]:
        return self.archived + self.active

    @property
    def annecs(self) -> int:
        """ANNECS: Accumulated Number of Novel Environments Created and Solved (Wang et al., 2020)."""
        return sum(1 for n in self.all_niches if n.solved)

    def step(self) -> dict[str, Any]:
        """Advance POET by one outer open-ended iteration."""
        self.iteration += 1
        for niche in self.active:
            for _ in range(self.es_steps_per_iter):
                self._optimize_niche_one_step(niche)

        n_transfers = 0
        if self.transfer_interval > 0 and self.iteration % self.transfer_interval == 0:
            n_transfers = self._attempt_transfers()

        n_admitted = 0
        if self.mutate_interval > 0 and self.iteration % self.mutate_interval == 0:
            n_admitted = self._mutate_and_admit()

        snap = {
            "iteration": self.iteration,
            "num_active": len(self.active),
            "total_created": len(self.all_niches),
            "annecs": self.annecs,
            "transfers": n_transfers,
            "total_transfers": self.total_transfers,
            "admitted": n_admitted,
            "mean_score": float(np.mean([n.best_score for n in self.active])),
            "max_complexity": float(max(n.env.complexity_score for n in self.all_niches)),
        }
        self.history.append(snap)
        return snap

    def run(self, iterations: int) -> list[dict[str, Any]]:
        for _ in range(int(iterations)):
            self.step()
        return list(self.history)


class EnhancedPOET(POET):
    """Enhanced POET (Wang, Lehman, Rawal, Zhi, Li, Clune & Stanley, 2020 ICML).

    Upgrades POET (2019) with all three canonical ICML 2020 breakthroughs:
      1. **PATA-EC** (*Performance of All Transferred Agents — Environment Characterization*):
         Rank-normalizes the score vector of all active + archived specialists on each terrain
         to compute universal, encoding-agnostic k-NN environment novelty!
      2. **Unbounded 1D-CPPN Terrain Encoding** (``terrain_mode="cppn"``):
         Evolves arbitrary heightfields & pit landscapes via NEAT structural/activation mutations!
      3. **ANNECS** (*Accumulated Number of Novel Environments Created and Solved*) tracking.
    """

    def __init__(
        self,
        *,
        terrain_mode: str = "cppn",
        cppn_pit_threshold: float = 0.72,
        **poet_kwargs,
    ) -> None:
        if terrain_mode not in ("cppn", "direct"):
            raise ValueError("terrain_mode must be 'cppn' or 'direct'")
        self.terrain_mode = terrain_mode
        self.cppn_pit_threshold = float(cppn_pit_threshold)
        self._cppn_cfg = _make_terrain_cppn_config()
        self._cppn_state = _core.neat_init(self._cppn_cfg, seed=int(poet_kwargs.get("seed", 0)) + 999)
        super().__init__(**poet_kwargs)

    def _init_seed_niche(self) -> None:
        if self.terrain_mode == "direct":
            super()._init_seed_niche()
            return
        # Seed Enhanced POET with a flat (difficulty_scale=0.0) CPPN terrain genome!
        g0 = self._cppn_state.population[0]
        if self.env_backend == "gym":
            env0: PoetEnv | GymPoetEnv = GymPoetEnv.from_cppn(
                g0, self._cppn_cfg, difficulty_scale=0.0, pit_threshold=self.cppn_pit_threshold,
                max_steps=self.max_steps, num_workers=self.gym_workers, name="cppn_flat",
            )
        else:
            env0 = PoetEnv.from_cppn(
                g0, self._cppn_cfg, difficulty_scale=0.0, pit_threshold=self.cppn_pit_threshold,
                max_steps=self.max_steps, name="cppn_flat",
            )
        es0 = self._make_es(self._init_seed_params)
        mean0 = es0.mean
        sc = float(env0.evaluate_mlp(mean0, self.layer_sizes, self._next_key(), num_episodes=self.num_episodes)[0].item())
        niche0 = PoetNiche(
            env_id=self._next_env_id,
            parent_id=-1,
            env=env0,
            es=es0,
            best_params=mean0,
            best_score=sc,
            solved=(sc >= self.solve_threshold),
            created_iter=0,
        )
        self._next_env_id += 1
        self.active.append(niche0)

    def _mutate_env(self, parent_env: PoetEnv | GymPoetEnv) -> PoetEnv | GymPoetEnv:
        if self.terrain_mode == "direct":
            return super()._mutate_env(parent_env)
        # Enhanced POET (2020): structurally mutate the 1D CPPN terrain genome via NEAT!
        pg = parent_env.cppn_genome if parent_env.cppn_genome is not None else self._cppn_state.population[0]
        cg = _core.neat_breed_one(pg, 1.0, pg, 1.0, self._cppn_state, self._cppn_cfg, allow_crossover=False)
        next_diff = float(np.clip(parent_env.cppn_difficulty + self._rng.uniform(0.10, 0.35), 0.15, 1.55))
        if self.env_backend == "gym":
            return GymPoetEnv.from_cppn(
                cg,
                self._cppn_cfg,
                difficulty_scale=next_diff,
                pit_threshold=self.cppn_pit_threshold,
                max_steps=self.max_steps,
                num_workers=self.gym_workers,
                name=f"ep_cppn_gym_{self._next_env_id}",
            )
        assert isinstance(parent_env, PoetEnv)
        return PoetEnv.from_cppn(
            cg,
            self._cppn_cfg,
            difficulty_scale=next_diff,
            pit_threshold=self.cppn_pit_threshold,
            max_steps=self.max_steps,
            course_len=parent_env.field.course_len,
            name=f"ep_cppn_{self._next_env_id}",
        )

    def _rank_candidates_by_novelty(self, candidates: list[tuple[PoetEnv, PoetNiche, float]]) -> list[float]:
        """Enhanced POET PATA-EC novelty: rank-normalized performance vectors across ALL specialists!"""
        all_niches = self.all_niches
        # Stack all active + archived specialist agents (K, num_params)
        pols = mx.stack([n.best_params for n in all_niches], axis=0)
        mx.eval(pols)
        eval_key = self._next_key()

        arch_rows = [
            n.env.evaluate_mlp(pols, self.layer_sizes, eval_key, num_episodes=1)
            for n in all_niches
        ]
        cand_rows = [
            c[0].evaluate_mlp(pols, self.layer_sizes, eval_key, num_episodes=1)
            for c in candidates
        ]
        all_scores = mx.stack(arch_rows + cand_rows, axis=0)  # (A + C, K)
        pata_ec = _core.poet_pata_ec_descriptors(all_scores, self.mc_lower, self.mc_upper)
        n_arch = len(arch_rows)
        nov = _core.poet_knn_novelty(pata_ec[n_arch:], pata_ec[:n_arch], k=self.novelty_k)
        mx.eval(nov)
        return [float(x) for x in np.asarray(nov, dtype=np.float32)]


__all__ = ["EnhancedPOET", "POET", "PoetEnv", "PoetNiche"]
