"""De Novo AI Hardware Invention Lab for Sodarace on Metal GPU.

Tests the thesis that AI can invent genuinely novel mechanical technologies from scratch
(tabula rasa — starting from bare 3-mass triangles with ZERO human presets or templates!)
by combining:

  1. Rich physical hardware primitives:
       - Heterogeneous counterweights & flywheels (variable node masses)
       - Rigid bones vs compliant leaf-springs (variable per-spring stiffness)
       - Pre-stressed tensegrity & elastic energy storage (rest_length != init_dist)
       - Modular sub-assembly duplication, lever arms, & triangulated truss growth
       - Strict physical build-box constraints (no spawning pre-stretched across gaps!)
  2. Non-obvious Hardware Engineering Challenges (Design Briefs):
       - ``chasm``:    Cross bottomless chasms wider than the build box
       - ``ice``:      Locomote on ultra-slippery wet ice (surface_friction = 0.06)
       - ``catapult``: Launch the ENTIRE body cleanly into the air (AirborneJump)
       - ``cliff``:    Ascend steep 0.42m vertical rock ledges
       - ``tunnel``:   Navigate a low-clearance undulating cave ceiling
       - ``agility``:  Multi-terrain hills + hurdles + ascent
       - ``flat``:     Open-ended de novo locomotion invention
  3. Graph-Space MAP-Elites Mechanical Illumination:
       Illuminates a 2D Mechanical Principle Archive across:
         - Axis 0: Airborne / Contact Regime (1 - contact_duty: Crawlers -> Striders -> Launchers)
         - Axis 1: Rotational Dynamics (total_revolutions / 2.5: Walkers -> Tumblers -> Wheels)
       Discovering a full patent portfolio of distinct mechanisms in one Metal GPU run!
  4. Automatic Mechanical Patent Classifier (``classify_invention``):
       Analyzes anatomy & kinematics to identify the physical principles each AI-invented
       mechanism discovered (counterweights, tensegrity, rolling wheels, ballistic catapults,
       normal-force ratchets, compliant hinges, etc.).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from mane.sodarace import SodaraceCreature, SodaraceEnv, SodaraceSpring

_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class InventionChallenge:
    """Engineering design brief defining a physical hardware invention problem."""

    name: str
    title: str
    description: str
    track: str
    fitness_mode: str = "distance"
    surface_friction: float | None = None
    surface_restitution: float | None = None
    max_steps: int = 600
    course_len: float = 28.0


INVENTION_CHALLENGES: dict[str, InventionChallenge] = {
    "chasm": InventionChallenge(
        name="chasm",
        title="Chasm Crosser",
        description="Cross wide bottomless chasms from inside a bounded 2.5m build volume.",
        track="chasm",
        fitness_mode="distance",
        max_steps=600,
    ),
    "ice": InventionChallenge(
        name="ice",
        title="Ice Ratchet",
        description="Achieve high-speed propulsion on ultra-slippery wet ice (mu = 0.06).",
        track="ice",
        fitness_mode="distance",
        surface_friction=0.06,
        max_steps=600,
    ),
    "catapult": InventionChallenge(
        name="catapult",
        title="Ballistic Launcher",
        description="Launch the ENTIRE machine completely off the ground (maximize lowest-mass clearance).",
        track="flat",
        fitness_mode="airborne_jump",
        max_steps=420,
    ),
    "cliff": InventionChallenge(
        name="cliff",
        title="Cliff Climber",
        description="Ascend steep 0.42m vertical rock ledges from a flat runway.",
        track="cliff",
        fitness_mode="distance",
        max_steps=600,
    ),
    "tunnel": InventionChallenge(
        name="tunnel",
        title="Cave Crawler",
        description="Navigate a cramped 1.65m low-clearance undulating tunnel.",
        track="tunnel",
        fitness_mode="distance",
        max_steps=600,
    ),
    "agility": InventionChallenge(
        name="agility",
        title="All-Terrain Adaptor",
        description="Conquer rolling hills, hurdles, and climbs without human templates.",
        track="agility",
        fitness_mode="distance",
        max_steps=600,
    ),
    "flat": InventionChallenge(
        name="flat",
        title="De Novo Locomotion",
        description="Invent novel locomotion mechanisms from bare 3-mass triangles on flat ground.",
        track="flat",
        fitness_mode="distance",
        max_steps=600,
    ),
}


def make_challenge_env(name: str, *, max_steps: int | None = None) -> SodaraceEnv:
    """Create the ``SodaraceEnv`` for a named hardware invention challenge."""
    key = name.lower().strip()
    if key not in INVENTION_CHALLENGES:
        raise ValueError(
            f"Unknown invention challenge '{name}'. Expected one of {list(INVENTION_CHALLENGES)}"
        )
    ch = INVENTION_CHALLENGES[key]
    return SodaraceEnv(
        ch.track,
        course_len=ch.course_len,
        fitness_mode=ch.fitness_mode,
        surface_friction=ch.surface_friction,
        surface_restitution=ch.surface_restitution,
        max_steps=ch.max_steps if max_steps is None else int(max_steps),
    )


@dataclass
class InventionPatent:
    """Analyzed AI-invented hardware mechanism with discovered physical principles."""

    archetype: str
    principles: list[str]
    challenge: str
    creature: SodaraceCreature
    cell: tuple[int, int]
    fitness: float
    distance: float
    max_airborne: float
    total_revolutions: float
    peak_accel_g: float
    contact_duty: float
    efficiency: float
    mass_contrast: float
    stiffness_contrast: float
    mean_prestress: float
    num_masses: int
    num_springs: int
    num_muscles: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "archetype": self.archetype,
            "principles": list(self.principles),
            "challenge": self.challenge,
            "cell": [self.cell[0], self.cell[1]],
            "fitness": round(self.fitness, 3),
            "distance": round(self.distance, 3),
            "max_airborne": round(self.max_airborne, 3),
            "total_revolutions": round(self.total_revolutions, 2),
            "peak_accel_g": round(self.peak_accel_g, 2),
            "contact_duty": round(self.contact_duty, 3),
            "efficiency": round(self.efficiency, 3),
            "mass_contrast": round(self.mass_contrast, 2),
            "stiffness_contrast": round(self.stiffness_contrast, 2),
            "mean_prestress": round(self.mean_prestress, 3),
            "num_masses": self.num_masses,
            "num_springs": self.num_springs,
            "num_muscles": self.num_muscles,
            "creature": self.creature.to_dict(),
        }


def analyze_anatomy(creature: SodaraceCreature) -> tuple[float, float, float]:
    """Compute (mass_contrast, stiffness_contrast, mean_prestress) of a creature blueprint."""
    weights = [max(0.05, m.mass) for m in creature.masses] or [1.0]
    mass_contrast = max(weights) / max(1e-6, min(weights))

    ks = [max(0.05, s.k_scale) for s in creature.springs] or [1.0]
    stiffness_contrast = max(ks) / max(1e-6, min(ks))

    prestresses: list[float] = []
    for s in creature.springs:
        d = creature._edge_distance(s.a, s.b)
        rl = d if s.rest_length is None else s.rest_length
        prestresses.append(abs(rl / max(1e-6, d) - 1.0))
    mean_prestress = float(np.mean(prestresses)) if prestresses else 0.0
    return float(mass_contrast), float(stiffness_contrast), float(mean_prestress)


def classify_invention(
    creature: SodaraceCreature,
    *,
    challenge: str,
    fitness: float,
    distance: float,
    descriptors: np.ndarray,
    kinematics: np.ndarray,
    cell: tuple[int, int] = (0, 0),
) -> InventionPatent:
    """Automatically classify an AI-invented creature's mechanical archetype & physical principles."""
    mean_h, bounce_std, contact_duty, _mean_vx = [float(x) for x in descriptors]
    max_airborne, total_revs, peak_accel_g, efficiency = [float(x) for x in kinematics]
    mass_c, stiff_c, prestress = analyze_anatomy(creature)

    # Identify mechanical archetype from kinematics & physics
    if total_revs >= 1.5 and max_airborne >= 0.45:
        archetype = "Somersaulting Vault-Wheel"
    elif total_revs >= 1.2:
        archetype = "Eccentric Rolling Wheel" if mass_c >= 2.0 else "De Novo Rolling Wheel"
    elif max_airborne >= 1.2:
        archetype = "Ballistic Snap-Catapult" if (prestress >= 0.08 or peak_accel_g >= 5.0) else "Resonant Pogo-Launcher"
    elif max_airborne >= 0.40:
        archetype = "Spring-Loaded Hopper" if peak_accel_g >= 3.5 else "Vaulting Strider"
    elif challenge == "ice" and distance >= 3.0:
        archetype = "Dynamic Normal-Force Ice Ratchet"
    elif contact_duty >= 0.45 and mean_h < 0.55:
        archetype = "Peristaltic Friction-Crawler"
    elif prestress >= 0.10 and stiff_c >= 2.2:
        archetype = "Pre-Stressed Tensegrity Walker"
    elif mass_c >= 2.3:
        archetype = "Counterweighted Pendulum-Strider"
    elif total_revs >= 0.45:
        archetype = "Pivoting Tumbler-Arm"
    else:
        archetype = "Articulated Compliant Strider"

    # Extract concrete discovered physical principles
    principles: list[str] = []
    if total_revs >= 1.0:
        principles.append(f"Rotary propulsion ({total_revs:.1f} full revolutions)")
    if max_airborne >= 0.35:
        principles.append(f"Full-body ballistic flight ({max_airborne:.2f}m clearance)")
    if peak_accel_g >= 4.0:
        principles.append(f"Elastic snap-impulse amplification ({peak_accel_g:.1f}g peak)")
    if mass_c >= 2.0:
        principles.append(f"Counterweight / inertial asymmetry ({mass_c:.1f}x mass ratio)")
    if stiff_c >= 2.2:
        principles.append(f"Rigid-bone + compliant-spring hybrid ({stiff_c:.1f}x stiffness ratio)")
    if prestress >= 0.07:
        principles.append(f"Pre-stressed tensegrity ({prestress * 100:.0f}% rest tension/compression)")
    if creature.num_springs > 0:
        passive_frac = 1.0 - (creature.num_muscles / creature.num_springs)
        if passive_frac >= 0.35:
            principles.append(f"Passive structural skeleton ({passive_frac * 100:.0f}% rigid/elastic struts)")
    if not principles:
        principles.append(f"Coordinated wave locomotion (duty={contact_duty:.2f}, bounce={bounce_std:.2f}m)")

    return InventionPatent(
        archetype=archetype,
        principles=principles,
        challenge=challenge,
        creature=creature.clone(),
        cell=cell,
        fitness=float(fitness),
        distance=float(distance),
        max_airborne=max_airborne,
        total_revolutions=total_revs,
        peak_accel_g=peak_accel_g,
        contact_duty=contact_duty,
        efficiency=efficiency,
        mass_contrast=mass_c,
        stiffness_contrast=stiff_c,
        mean_prestress=prestress,
        num_masses=creature.num_masses,
        num_springs=creature.num_springs,
        num_muscles=creature.num_muscles,
    )


class SodaraceInventionLab:
    """Tabula-Rasa Quality-Diversity Hardware Invention Engine on Metal GPU.

    Starts exclusively from minimal 3-mass random triangles inside a bounded build box
    (ZERO human presets!) and illuminates an ``N x N`` 2D Mechanical Principle Archive:
      - Axis 0: Airborne / Contact Regime ``(1 - contact_duty)`` in ``[0, 1]``
      - Axis 1: Rotational Dynamics ``min(1, total_revolutions / 2.5)`` in ``[0, 1]``
    """

    def __init__(
        self,
        challenge: str = "chasm",
        *,
        env: SodaraceEnv | None = None,
        grid_shape: tuple[int, int] = (8, 8),
        batch_size: int = 128,
        max_masses: int = 18,
        max_springs: int = 56,
        build_box: tuple[float, float] = (2.4, 1.8),
        allow_prestress: bool = True,
        allow_mass_weights: bool = True,
        seed: int = 0,
    ) -> None:
        self.challenge = challenge if env is None else env.terrain.name
        self.env = env if env is not None else make_challenge_env(challenge)
        self.grid_h, self.grid_w = int(grid_shape[0]), int(grid_shape[1])
        self.batch_size = int(batch_size)
        self.max_masses = min(32, max(6, int(max_masses)))
        self.max_springs = min(120, max(12, int(max_springs)))
        self.box_half_w = float(build_box[0]) * 0.5
        self.box_h = float(build_box[1])
        self.allow_prestress = bool(allow_prestress)
        self.allow_mass_weights = bool(allow_mass_weights)
        self.rng = np.random.default_rng(int(seed))

        # 2D QD archive storing InventionPatent per occupied mechanical niche
        self.archive: dict[tuple[int, int], InventionPatent] = {}
        self.generation = 0
        self.total_evals = 0
        self.history: list[dict[str, float]] = []
        self.best_patent: InventionPatent | None = None

    # ------------------------------------------------------------------
    # Tabula Rasa Primordial Seed & Build-Box Enforcement
    # ------------------------------------------------------------------

    def _enforce_build_box(self, c: SodaraceCreature) -> SodaraceCreature:
        """Keep every invented mechanism inside the physical build volume at t = 0."""
        if not c.masses:
            return c
        xs = [m.x for m in c.masses]
        ys = [m.y for m in c.masses]
        cx = 0.5 * (min(xs) + max(xs))
        min_y = min(ys)
        for m in c.masses:
            m.x = float(np.clip(m.x - cx, -self.box_half_w, self.box_half_w))
            m.y = float(np.clip(m.y - min_y, 0.0, self.box_h))
        # Clamp spring rest lengths to physical prestress bounds relative to Euclidean length
        for s in c.springs:
            d = c._edge_distance(s.a, s.b)
            if self.allow_prestress and s.rest_length is not None:
                s.rest_length = float(np.clip(s.rest_length, 0.85 * d, 1.18 * d))
            else:
                s.rest_length = d
        return c

    def _primordial_triangle(self, name: str) -> SodaraceCreature:
        """Generate a minimal tabula-rasa 3- or 4-mass triangle (ZERO human priors!)."""
        rng = self.rng
        c = SodaraceCreature(name=name)
        n = int(rng.integers(3, 5))
        for _ in range(n):
            c.add_mass(
                float(rng.uniform(-0.75, 0.75)),
                float(rng.uniform(0.0, 1.05)),
                mass=float(math.exp(rng.uniform(-0.5, 0.6))) if self.allow_mass_weights else 1.0,
            )
        for i in range(n):
            for j in range(i + 1, n):
                d = c._edge_distance(i, j)
                pre = float(rng.uniform(0.85, 1.15)) if self.allow_prestress else 1.0
                ks = float(math.exp(rng.uniform(-0.5, 0.5)))
                if rng.random() < 0.68:
                    c.add_muscle(
                        i, j,
                        amplitude=float(rng.uniform(0.12, 0.42)),
                        phase=float(rng.uniform(0.0, _TWO_PI)),
                        rest_length=d * pre,
                        k_scale=ks,
                    )
                else:
                    c.add_spring(i, j, rest_length=d * pre, k_scale=ks)
        return self._enforce_build_box(c)

    # ------------------------------------------------------------------
    # Rich Mechanical & Structural Mutation Operators
    # ------------------------------------------------------------------

    def _is_connected(self, n_m: int, springs: list[SodaraceSpring]) -> bool:
        if n_m <= 1:
            return True
        adj: list[list[int]] = [[] for _ in range(n_m)]
        for s in springs:
            adj[s.a].append(s.b)
            adj[s.b].append(s.a)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == n_m

    def mutate_hardware(self, parent: SodaraceCreature, *, fine_tune: bool = False, name: str = "inv") -> SodaraceCreature:
        """Apply physical/structural invention mutations (truss growth, levers, symmetry, counterweights, tensegrity)."""
        rng = self.rng
        c = parent.clone(name=name)
        scale = 0.42 if fine_tune else 1.0

        # 1. Node positions & counterweight masses
        for m in c.masses:
            if not m.fixed:
                if rng.random() < (0.30 if fine_tune else 0.45):
                    m.x += float(rng.normal(0.0, 0.14 * scale))
                    m.y += float(rng.normal(0.0, 0.12 * scale))
                if self.allow_mass_weights and rng.random() < 0.30:
                    m.mass = float(np.clip(m.mass * math.exp(float(rng.normal(0.0, 0.28 * scale))), 0.22, 3.8))

        if not fine_tune:
            existing = {(min(s.a, s.b), max(s.a, s.b)) for s in c.springs}

            # 2a. Structural: Grow a triangulated truss node (attached to 2-3 nearest nodes)
            if c.num_masses < self.max_masses and c.num_springs + 3 <= self.max_springs and rng.random() < 0.30:
                ref = c.masses[int(rng.integers(0, c.num_masses))]
                nx = ref.x + float(rng.normal(0.0, 0.55))
                ny = max(0.0, ref.y + float(rng.normal(0.0, 0.45)))
                dists = sorted(range(c.num_masses), key=lambda i: math.hypot(c.masses[i].x - nx, c.masses[i].y - ny))
                mw = float(math.exp(rng.uniform(-0.7, 0.9))) if self.allow_mass_weights else 1.0
                new_i = c.add_mass(nx, ny, mass=mw)
                k_attach = min(len(dists), 3 if rng.random() < 0.45 else 2)
                for tgt in dists[:k_attach]:
                    d = c._edge_distance(new_i, tgt)
                    pre = float(rng.uniform(0.82, 1.22)) if self.allow_prestress else 1.0
                    ks = float(math.exp(rng.uniform(-0.7, 0.7)))
                    if rng.random() < 0.62:
                        c.add_muscle(
                            new_i, tgt,
                            amplitude=float(rng.uniform(0.10, 0.45)),
                            phase=float(rng.uniform(0.0, _TWO_PI)),
                            rest_length=d * pre,
                            k_scale=ks,
                        )
                    else:
                        c.add_spring(new_i, tgt, rest_length=d * pre, k_scale=ks)

            # 2b. Structural: Modular symmetry / sub-assembly duplication (invents legs, spokes, trusses!)
            elif (
                3 <= c.num_masses <= self.max_masses - 2
                and c.num_springs + 5 <= self.max_springs
                and rng.random() < 0.14
            ):
                # Pick 2 connected nodes and duplicate + offset/mirror them as a new module
                seed_e = c.springs[int(rng.integers(0, c.num_springs))]
                sub = [seed_e.a, seed_e.b]
                dx_off = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.75))
                dy_off = float(rng.uniform(-0.15, 0.30))
                new_ids = []
                for old in sub:
                    om = c.masses[old]
                    new_ids.append(c.add_mass(om.x + dx_off, max(0.0, om.y + dy_off), mass=om.mass))
                # Connect duplicated module with a phase-shifted copy of the seed edge + 2 cross-braces
                ph_shift = float(rng.uniform(0.4, math.pi))
                if seed_e.is_muscle:
                    c.add_muscle(
                        new_ids[0], new_ids[1],
                        amplitude=seed_e.amplitude,
                        phase=(seed_e.phase + ph_shift) % _TWO_PI,
                        k_scale=seed_e.k_scale,
                    )
                else:
                    c.add_spring(new_ids[0], new_ids[1], k_scale=seed_e.k_scale)
                c.add_spring(sub[0], new_ids[0], k_scale=1.3)
                c.add_muscle(
                    sub[1], new_ids[1],
                    amplitude=float(rng.uniform(0.15, 0.38)),
                    phase=float(rng.uniform(0.0, _TWO_PI)),
                )
                c.add_spring(sub[0], new_ids[1], k_scale=1.1)

            # 2c. Structural: Add cross-bracing spring or muscle
            existing = {(min(s.a, s.b), max(s.a, s.b)) for s in c.springs}
            if c.num_springs < self.max_springs and rng.random() < 0.32:
                for _ in range(8):
                    a, b = int(rng.integers(0, c.num_masses)), int(rng.integers(0, c.num_masses))
                    if a != b and (min(a, b), max(a, b)) not in existing:
                        d = c._edge_distance(a, b)
                        pre = float(rng.uniform(0.80, 1.25)) if self.allow_prestress else 1.0
                        ks = float(math.exp(rng.uniform(-0.8, 0.8)))
                        if rng.random() < 0.58:
                            c.add_muscle(
                                a, b,
                                amplitude=float(rng.uniform(0.08, 0.45)),
                                phase=float(rng.uniform(0.0, _TWO_PI)),
                                rest_length=d * pre,
                                k_scale=ks,
                            )
                        else:
                            c.add_spring(a, b, rest_length=d * pre, k_scale=ks)
                        break

            # 2d. Structural: Prune a non-bridge spring to simplify / allow compliant hinges
            if c.num_springs > c.num_masses and rng.random() < 0.20:
                idx = int(rng.integers(0, c.num_springs))
                trial = c.springs[:idx] + c.springs[idx + 1 :]
                if self._is_connected(c.num_masses, trial):
                    c.springs = trial

            # 2e. Structural: Prune a low-degree mass if > 4 masses
            if c.num_masses > 4 and rng.random() < 0.10:
                drop_m = int(rng.integers(0, c.num_masses))
                rem_springs = [
                    SodaraceSpring(
                        s.a - (1 if s.a > drop_m else 0),
                        s.b - (1 if s.b > drop_m else 0),
                        s.rest_length, s.is_muscle, s.amplitude, s.phase, s.k_scale,
                    )
                    for s in c.springs
                    if s.a != drop_m and s.b != drop_m
                ]
                if len(rem_springs) >= c.num_masses - 1 and self._is_connected(c.num_masses - 1, rem_springs):
                    c.masses.pop(drop_m)
                    c.springs = rem_springs

        # 3. Parametric: mutate muscle wave, stiffness contrast, and tensegrity prestress
        for s in c.springs:
            d = c._edge_distance(s.a, s.b)
            if not fine_tune and rng.random() < 0.10:
                s.is_muscle = not s.is_muscle
                if s.is_muscle and abs(s.amplitude) < 0.05:
                    s.amplitude = float(rng.uniform(0.15, 0.40))
                    s.phase = float(rng.uniform(0.0, _TWO_PI))
            if s.is_muscle:
                if rng.random() < 0.50:
                    s.amplitude = float(np.clip(s.amplitude + rng.normal(0.0, 0.10 * scale), -0.52, 0.52))
                if rng.random() < 0.60:
                    s.phase = float((s.phase + rng.normal(0.0, 0.70 * scale)) % _TWO_PI)
            if rng.random() < 0.35:
                s.k_scale = float(np.clip(s.k_scale * math.exp(float(rng.normal(0.0, 0.28 * scale))), 0.25, 2.8))
            if self.allow_prestress and rng.random() < 0.30:
                cur_ratio = (s.rest_length / max(1e-6, d)) if s.rest_length is not None else 1.0
                new_ratio = float(np.clip(cur_ratio + rng.normal(0.0, 0.06 * scale), 0.85, 1.18))
                s.rest_length = d * new_ratio
            elif not self.allow_prestress:
                s.rest_length = d

        return self._enforce_build_box(c)

    # ------------------------------------------------------------------
    # Mechanical Niche Mapping & GPU Evaluation Step
    # ------------------------------------------------------------------

    def _behavior_cell(self, contact_duty: float, total_revs: float) -> tuple[int, int]:
        """Map (airborne_regime, rotational_dynamics) -> 2D Mechanical Invention Grid cell."""
        air_axis = float(np.clip(1.0 - contact_duty, 0.0, 0.9999))
        rot_axis = float(np.clip(total_revs / 2.5, 0.0, 0.9999))
        col = int(air_axis * self.grid_w)
        row = int(rot_axis * self.grid_h)
        return (row, col)

    def _propose_batch(self) -> list[SodaraceCreature]:
        if not self.archive or self.generation < 2:
            return [
                self._primordial_triangle(f"inv_g{self.generation}_{i}")
                for i in range(self.batch_size)
            ]

        patents = list(self.archive.values())
        # Rank-bias slightly toward high-performing niches while preserving full diversity
        fits = np.array([p.fitness for p in patents], dtype=np.float64)
        ranks = np.argsort(np.argsort(fits))
        weights = 0.55 + (ranks + 1.0) / max(1.0, float(len(patents)))
        probs = weights / np.sum(weights)

        batch: list[SodaraceCreature] = []
        # Inject ~8% fresh primordial seeds every generation to prevent phylogenetic lock-in
        n_fresh = max(2, self.batch_size // 12)
        for i in range(n_fresh):
            batch.append(self._primordial_triangle(f"inv_g{self.generation}_seed{i}"))

        for i in range(n_fresh, self.batch_size):
            p_idx = int(self.rng.choice(len(patents), p=probs))
            parent = patents[p_idx].creature
            fine = bool(self.rng.random() < 0.42)
            child = self.mutate_hardware(parent, fine_tune=fine, name=f"inv_g{self.generation}_{i}")
            batch.append(child)
        return batch

    def step(self) -> dict[str, float]:
        """Run one Metal GPU generation of tabula-rasa hardware invention & update QD archive."""
        candidates = self._propose_batch()
        res = self.env.evaluate(candidates, return_details=True)
        mx.eval(res.fitness, res.descriptors, res.metrics, res.kinematics)

        fits = np.asarray(res.fitness, dtype=np.float32)
        descs = np.asarray(res.descriptors, dtype=np.float32)
        mets = np.asarray(res.metrics, dtype=np.float32)
        kins = np.asarray(res.kinematics, dtype=np.float32)

        new_discoveries = 0
        for i, cand in enumerate(candidates):
            fit = float(fits[i])
            if not math.isfinite(fit):
                continue
            contact_duty = float(descs[i, 2])
            total_revs = float(kins[i, 1])
            cell = self._behavior_cell(contact_duty, total_revs)
            existing = self.archive.get(cell)
            if existing is None or fit > existing.fitness:
                dist = float(mets[i, 1] - mets[i, 0])
                cand_named = cand.clone(name=f"{self.challenge}_c{cell[0]}_{cell[1]}")
                patent = classify_invention(
                    cand_named,
                    challenge=self.challenge,
                    fitness=fit,
                    distance=dist,
                    descriptors=descs[i],
                    kinematics=kins[i],
                    cell=cell,
                )
                self.archive[cell] = patent
                new_discoveries += 1
                if self.best_patent is None or fit > self.best_patent.fitness:
                    self.best_patent = patent

        self.total_evals += len(candidates)
        best_f = self.best_patent.fitness if self.best_patent is not None else 0.0
        archetypes = len({p.archetype for p in self.archive.values()})
        rec = {
            "generation": float(self.generation),
            "best_fitness": float(best_f),
            "gen_best_fitness": float(np.max(fits)),
            "filled_niches": float(len(self.archive)),
            "coverage": float(len(self.archive)) / float(self.grid_h * self.grid_w),
            "distinct_archetypes": float(archetypes),
            "new_discoveries": float(new_discoveries),
        }
        self.history.append(rec)
        self.generation += 1
        return rec

    def run(self, generations: int = 50) -> dict[str, Any]:
        """Run ``generations`` of tabula-rasa hardware invention on Metal GPU."""
        t0 = time.perf_counter()
        for _ in range(int(generations)):
            self.step()
        elapsed = max(1e-6, time.perf_counter() - t0)
        steps_s = (self.total_evals * self.env.config.max_steps) / elapsed
        return {
            "challenge": self.challenge,
            "generations": self.generation,
            "total_evals": self.total_evals,
            "elapsed_s": elapsed,
            "throughput_msteps_s": steps_s / 1e6,
            "filled_niches": len(self.archive),
            "total_niches": self.grid_h * self.grid_w,
            "best_fitness": self.best_patent.fitness if self.best_patent else 0.0,
            "best_archetype": self.best_patent.archetype if self.best_patent else "None",
        }

    def fitness_grid(self) -> np.ndarray:
        """Return ``(grid_h, grid_w)`` fitness matrix with ``np.nan`` for empty mechanical niches."""
        grid = np.full((self.grid_h, self.grid_w), np.nan, dtype=np.float32)
        for (r, c), pat in self.archive.items():
            grid[r, c] = pat.fitness
        return grid

    def top_diverse_patents(self, k: int = 5) -> list[InventionPatent]:
        """Return up to ``k`` top inventions prioritizing distinct mechanical archetypes."""
        ranked = sorted(self.archive.values(), key=lambda p: p.fitness, reverse=True)
        chosen: list[InventionPatent] = []
        seen_types: set[str] = set()
        for p in ranked:
            if p.archetype not in seen_types:
                chosen.append(p)
                seen_types.add(p.archetype)
                if len(chosen) >= k:
                    return chosen
        for p in ranked:
            if p not in chosen:
                chosen.append(p)
                if len(chosen) >= k:
                    break
        return chosen

    def patent_report(self, top_k: int = 6) -> str:
        """Format a human-readable AI Hardware Patent Portfolio report."""
        ch_title = INVENTION_CHALLENGES[self.challenge].title if self.challenge in INVENTION_CHALLENGES else self.challenge
        lines = [
            f"=== MANE AI Hardware Patent Portfolio — {ch_title} ({self.challenge}) ===",
            f"Evaluations: {self.total_evals:,} | Niches illuminated: {len(self.archive)}/{self.grid_h * self.grid_w} "
            f"| Distinct mechanical archetypes: {len({p.archetype for p in self.archive.values()})}",
        ]
        for idx, p in enumerate(self.top_diverse_patents(top_k), start=1):
            lines.append(
                f"  Patent #{idx}: {p.archetype}  [fitness={p.fitness:.2f}, dist={p.distance:.2f}m, "
                f"air={p.max_airborne:.2f}m, revs={p.total_revolutions:.1f}, "
                f"M={p.num_masses}/S={p.num_springs}/Musc={p.num_muscles}]"
            )
            lines.append(f"      Principles: {'; '.join(p.principles)}")
        return "\n".join(lines)


__all__ = [
    "INVENTION_CHALLENGES",
    "InventionChallenge",
    "InventionPatent",
    "SodaraceInventionLab",
    "analyze_anatomy",
    "classify_invention",
    "make_challenge_env",
]
