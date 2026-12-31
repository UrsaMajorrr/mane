"""Sodarace — Classic SodaConstructor / Sodarace 2D Physics & Neuroevolution Suite.

Faithful C++20 + JIT Metal reimplementation of the classic SodaConstructor / Sodarace
simulation environment (Soda Creative Ltd. & Queen Mary University of London):

  - ``SodaraceCreature``: Mass-spring-muscle creature model with builder helpers,
    classic SodaConstructor XML import/export, and JSON serialization.
  - ``sodarace_preset(name)``: Iconic built-in Sodaracers (``daintywalker``, ``amoeba``,
    ``caterpillar``, ``quadruped``, ``hopper``, ``strandbeest``, ``wheel``).
  - ``SodaraceEnv``: Single-dispatch Metal GPU batched simulation, trajectory recording,
    head-to-head multi-racer racing, built-in tracks (``flat``, ``hills``, ``bumpy``,
    ``stairs``, ``hurdles``, ``agility``, ``bowl``), and direct MANE POET terrain support.
  - ``SodaraceMuscleAdapter``: Vectorized MLX zero-loop adapter connecting ``CMAES``,
    ``OpenAIES``, ``SNES``, ``SimpleGA``, ``MAPElites``, ``CMAME``, and ``CMAMAE`` to
    Sodarace muscle/morphology optimization on Metal GPU.
  - ``CPPNSodaracer``: Indirect CPPN-NEAT morphology & muscle wave generator.
  - ``SodaraceMorphologyEvolver``: Open-ended structural graph + muscle evolution.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core

_TWO_PI = 2.0 * math.pi

SODARACE_TRACKS: tuple[str, ...] = (
    "flat",
    "hills",
    "bumpy",
    "stairs",
    "hurdles",
    "agility",
    "bowl",
    "chasm",
    "cliff",
    "tunnel",
    "ice",
)

SODARACE_PRESETS: tuple[str, ...] = (
    "daintywalker",
    "amoeba",
    "caterpillar",
    "quadruped",
    "hopper",
    "strandbeest",
    "wheel",
)

_FITNESS_MODES: dict[str, _core.SodaraceFitnessMode] = {
    "distance": _core.SodaraceFitnessMode.Distance,
    "sprint": _core.SodaraceFitnessMode.Sprint,
    "height": _core.SodaraceFitnessMode.Height,
    "max_distance": _core.SodaraceFitnessMode.MaxDistance,
    "airborne_jump": _core.SodaraceFitnessMode.AirborneJump,
}


@dataclass
class SodaraceMass:
    """A single point mass (node) in a Sodarace creature."""

    x: float
    y: float
    mass: float = 1.0
    fixed: bool = False


@dataclass
class SodaraceSpring:
    """A passive spring or wave-actuated muscle connecting two masses."""

    a: int
    b: int
    rest_length: float | None = None
    is_muscle: bool = False
    amplitude: float = 0.0
    phase: float = 0.0  # radians in [0, 2*pi)
    k_scale: float = 1.0


@dataclass
class SodaraceCreature:
    """Editable SodaConstructor / Sodarace mass-spring-muscle creature."""

    name: str = "sodaracer"
    masses: list[SodaraceMass] = field(default_factory=list)
    springs: list[SodaraceSpring] = field(default_factory=list)

    @property
    def num_masses(self) -> int:
        return len(self.masses)

    @property
    def num_springs(self) -> int:
        return len(self.springs)

    @property
    def num_muscles(self) -> int:
        return sum(1 for s in self.springs if s.is_muscle)

    def add_mass(self, x: float, y: float, *, mass: float = 1.0, fixed: bool = False) -> int:
        """Append a point mass and return its node index."""
        idx = len(self.masses)
        self.masses.append(SodaraceMass(float(x), float(y), max(0.05, float(mass)), bool(fixed)))
        return idx

    def _edge_distance(self, a: int, b: int) -> float:
        ma, mb = self.masses[a], self.masses[b]
        return max(0.05, math.hypot(mb.x - ma.x, mb.y - ma.y))

    def add_spring(
        self,
        a: int,
        b: int,
        *,
        rest_length: float | None = None,
        k_scale: float = 1.0,
    ) -> int:
        """Connect masses ``a`` and ``b`` with a passive structural spring."""
        if a == b:
            raise ValueError("Cannot connect a mass to itself")
        L0 = self._edge_distance(a, b) if rest_length is None else max(0.05, float(rest_length))
        idx = len(self.springs)
        self.springs.append(
            SodaraceSpring(int(a), int(b), L0, False, 0.0, 0.0, max(0.05, float(k_scale)))
        )
        return idx

    def add_muscle(
        self,
        a: int,
        b: int,
        *,
        amplitude: float = 0.25,
        phase: float = 0.0,
        rest_length: float | None = None,
        k_scale: float = 1.0,
    ) -> int:
        """Connect masses ``a`` and ``b`` with a wave-actuated muscle."""
        if a == b:
            raise ValueError("Cannot connect a mass to itself")
        L0 = self._edge_distance(a, b) if rest_length is None else max(0.05, float(rest_length))
        idx = len(self.springs)
        self.springs.append(
            SodaraceSpring(
                int(a),
                int(b),
                L0,
                True,
                float(np.clip(amplitude, -0.75, 0.75)),
                float(phase),
                max(0.05, float(k_scale)),
            )
        )
        return idx

    def clone(self, name: str | None = None) -> SodaraceCreature:
        return SodaraceCreature(
            name=self.name if name is None else str(name),
            masses=[SodaraceMass(m.x, m.y, m.mass, m.fixed) for m in self.masses],
            springs=[
                SodaraceSpring(s.a, s.b, s.rest_length, s.is_muscle, s.amplitude, s.phase, s.k_scale)
                for s in self.springs
            ],
        )

    def flip_x(self) -> SodaraceCreature:
        """Return a horizontally mirrored copy (reverses travel direction)."""
        out = self.clone()
        if not out.masses:
            return out
        cx = sum(m.x for m in out.masses) / len(out.masses)
        for m in out.masses:
            m.x = 2.0 * cx - m.x
        return out

    def center_and_ground(self, x_center: float = 0.0, y_bottom: float = 0.0) -> SodaraceCreature:
        """Return a shifted copy centered at ``x_center`` with lowest mass at ``y_bottom``."""
        out = self.clone()
        if not out.masses:
            return out
        cx = sum(m.x for m in out.masses) / len(out.masses)
        min_y = min(m.y for m in out.masses)
        for m in out.masses:
            m.x += x_center - cx
            m.y += y_bottom - min_y
        return out

    def to_core(self) -> _core.SodaraceCreature:
        """Convert to the C++20 ``_core.SodaraceCreature`` representation."""
        c = _core.SodaraceCreature()
        c.name = self.name
        c.mass_x = [float(m.x) for m in self.masses]
        c.mass_y = [float(m.y) for m in self.masses]
        c.mass_weight = [float(m.mass) for m in self.masses]
        c.mass_fixed = [1 if m.fixed else 0 for m in self.masses]
        c.spring_a = [int(s.a) for s in self.springs]
        c.spring_b = [int(s.b) for s in self.springs]
        c.spring_rest = [
            float(self._edge_distance(s.a, s.b) if s.rest_length is None else s.rest_length)
            for s in self.springs
        ]
        c.spring_is_muscle = [1 if s.is_muscle else 0 for s in self.springs]
        c.spring_amplitude = [float(s.amplitude) for s in self.springs]
        c.spring_phase = [float(s.phase) for s in self.springs]
        c.spring_k_scale = [float(s.k_scale) for s in self.springs]
        return c

    @classmethod
    def from_core(cls, core_c: _core.SodaraceCreature) -> SodaraceCreature:
        masses = [
            SodaraceMass(
                float(core_c.mass_x[i]),
                float(core_c.mass_y[i]),
                float(core_c.mass_weight[i]) if i < len(core_c.mass_weight) else 1.0,
                bool(core_c.mass_fixed[i]) if i < len(core_c.mass_fixed) else False,
            )
            for i in range(len(core_c.mass_x))
        ]
        springs = [
            SodaraceSpring(
                int(core_c.spring_a[j]),
                int(core_c.spring_b[j]),
                float(core_c.spring_rest[j]) if j < len(core_c.spring_rest) else None,
                bool(core_c.spring_is_muscle[j]) if j < len(core_c.spring_is_muscle) else False,
                float(core_c.spring_amplitude[j]) if j < len(core_c.spring_amplitude) else 0.0,
                float(core_c.spring_phase[j]) if j < len(core_c.spring_phase) else 0.0,
                float(core_c.spring_k_scale[j]) if j < len(core_c.spring_k_scale) else 1.0,
            )
            for j in range(len(core_c.spring_a))
        ]
        return cls(name=str(core_c.name), masses=masses, springs=springs)

    # ------------------------------------------------------------------
    # JSON / Dict Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "masses": [
                {"x": float(m.x), "y": float(m.y), "mass": float(m.mass), "fixed": m.fixed}
                for m in self.masses
            ],
            "springs": [
                {
                    "a": s.a,
                    "b": s.b,
                    "rest_length": float(
                        self._edge_distance(s.a, s.b) if s.rest_length is None else s.rest_length
                    ),
                    "is_muscle": s.is_muscle,
                    "amplitude": float(s.amplitude),
                    "phase": float(s.phase),
                    "k_scale": float(s.k_scale),
                }
                for s in self.springs
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SodaraceCreature:
        c = cls(name=str(data.get("name", "sodaracer")))
        for m in data.get("masses", []):
            c.add_mass(
                float(m["x"]),
                float(m["y"]),
                mass=float(m.get("mass", 1.0)),
                fixed=bool(m.get("fixed", False)),
            )
        for s in data.get("springs", []):
            rest = s.get("rest_length", s.get("restlength"))
            rest_f = None if rest is None else float(rest)
            if bool(s.get("is_muscle", False)):
                c.add_muscle(
                    int(s["a"]),
                    int(s["b"]),
                    amplitude=float(s.get("amplitude", 0.25)),
                    phase=float(s.get("phase", 0.0)),
                    rest_length=rest_f,
                    k_scale=float(s.get("k_scale", 1.0)),
                )
            else:
                c.add_spring(
                    int(s["a"]),
                    int(s["b"]),
                    rest_length=rest_f,
                    k_scale=float(s.get("k_scale", 1.0)),
                )
        return c

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> SodaraceCreature:
        return cls.from_dict(json.loads(text))

    # ------------------------------------------------------------------
    # Classic SodaConstructor / Sodarace XML Format
    # ------------------------------------------------------------------

    def to_xml(
        self,
        config: _core.SodaraceConfig | None = None,
        *,
        coordinate_mode: str = "sodaconstructor",
        pixels_per_meter: float = 100.0,
    ) -> str:
        """Export creature in classic SodaConstructor / Sodarace XML format.

        In ``coordinate_mode="sodaconstructor"`` (default), coordinates are scaled to
        classic SodaConstructor screen pixels (Y-down, origin at ``(200, 300)``) and
        muscle phase is normalized to ``[0, 1)`` cycles. Use ``coordinate_mode="world"``
        to write raw world-meter coordinates directly.
        """
        root = ET.Element("sodaconstructor", {"name": self.name, "units": coordinate_mode})
        cfg = config if config is not None else _core.SodaraceConfig()
        ET.SubElement(
            root,
            "environment",
            {
                "gravity": f"{cfg.gravity:.4f}",
                "friction": f"{cfg.air_damping:.4f}",
                "springyness": f"{cfg.spring_k:.4f}",
                "surface_friction": f"{cfg.surface_friction:.4f}",
                "surface_reflectance": f"{cfg.surface_restitution:.4f}",
            },
        )
        ET.SubElement(
            root,
            "wave",
            {
                "amplitude": f"{cfg.wave_amplitude:.4f}",
                "phase": f"{(cfg.wave_phase / _TWO_PI) % 1.0:.5f}",
                "speed": f"{cfg.wave_speed:.4f}",
            },
        )

        scale = float(pixels_per_meter) if coordinate_mode == "sodaconstructor" else 1.0
        nodes_el = ET.SubElement(root, "nodes")
        for idx, m in enumerate(self.masses):
            if coordinate_mode == "sodaconstructor":
                px = 200.0 + m.x * scale
                py = 300.0 - m.y * scale
            else:
                px, py = m.x, m.y
            attrs = {
                "id": f"m{idx}",
                "x": f"{px:.4f}",
                "y": f"{py:.4f}",
                "mass": f"{m.mass:.4f}",
            }
            if m.fixed:
                attrs["fixed"] = "true"
            ET.SubElement(nodes_el, "node", attrs)

        springs_el = ET.SubElement(root, "springs")
        muscles_el = ET.SubElement(root, "muscles")
        for s in self.springs:
            L0 = self._edge_distance(s.a, s.b) if s.rest_length is None else s.rest_length
            L_out = L0 * scale
            if s.is_muscle:
                ph_out = (s.phase / _TWO_PI) % 1.0 if coordinate_mode == "sodaconstructor" else s.phase
                attrs = {
                    "a": f"m{s.a}",
                    "b": f"m{s.b}",
                    "restlength": f"{L_out:.4f}",
                    "amplitude": f"{s.amplitude:.5f}",
                    "phase": f"{ph_out:.5f}",
                }
                if abs(s.k_scale - 1.0) > 1e-4:
                    attrs["k_scale"] = f"{s.k_scale:.4f}"
                ET.SubElement(muscles_el, "muscle", attrs)
            else:
                attrs = {
                    "a": f"m{s.a}",
                    "b": f"m{s.b}",
                    "restlength": f"{L_out:.4f}",
                }
                if abs(s.k_scale - 1.0) > 1e-4:
                    attrs["k_scale"] = f"{s.k_scale:.4f}"
                ET.SubElement(springs_el, "spring", attrs)

        ET.indent(root, space="  ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")

    @classmethod
    def from_xml_with_config(
        cls,
        source: str | Path,
        *,
        coordinate_mode: str = "auto",
        pixels_per_meter: float = 100.0,
    ) -> tuple[SodaraceCreature, _core.SodaraceConfig]:
        """Parse a classic SodaConstructor / Sodarace XML string or file path."""
        text = Path(source).read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        root = ET.fromstring(text.strip())
        name = root.attrib.get("name", "sodaracer")

        cfg = _core.SodaraceConfig()
        env_el = root.find(".//environment")
        if env_el is not None:
            if "gravity" in env_el.attrib:
                cfg.gravity = float(env_el.attrib["gravity"])
            if "friction" in env_el.attrib:
                cfg.air_damping = float(env_el.attrib["friction"])
            if "springyness" in env_el.attrib:
                cfg.spring_k = float(env_el.attrib["springyness"])
            elif "stiffness" in env_el.attrib:
                cfg.spring_k = float(env_el.attrib["stiffness"])
            if "surface_friction" in env_el.attrib:
                cfg.surface_friction = float(env_el.attrib["surface_friction"])
            if "surface_reflectance" in env_el.attrib:
                cfg.surface_restitution = float(env_el.attrib["surface_reflectance"])

        wave_el = root.find(".//wave")
        raw_nodes = list(root.findall(".//node")) + list(root.findall(".//mass"))
        if not raw_nodes:
            raise ValueError("SodaConstructor XML contains no <node> or <mass> elements")

        xs = [float(el.attrib["x"]) for el in raw_nodes]
        ys = [float(el.attrib["y"]) for el in raw_nodes]
        span = max(max(xs) - min(xs), max(ys) - min(ys))

        units_attr = root.attrib.get("units", "").lower()
        if coordinate_mode == "auto":
            if units_attr == "world":
                is_pixel = False
            elif units_attr == "sodaconstructor":
                is_pixel = True
            else:
                is_pixel = span > 15.0 or max(abs(v) for v in xs + ys) > 20.0
        elif coordinate_mode == "sodaconstructor":
            is_pixel = True
        elif coordinate_mode == "world":
            is_pixel = False
        else:
            raise ValueError(f"Unknown coordinate_mode '{coordinate_mode}'")

        if wave_el is not None:
            if "amplitude" in wave_el.attrib:
                cfg.wave_amplitude = float(wave_el.attrib["amplitude"])
            if "speed" in wave_el.attrib:
                cfg.wave_speed = float(wave_el.attrib["speed"])
            if "phase" in wave_el.attrib:
                wp = float(wave_el.attrib["phase"])
                cfg.wave_phase = wp * _TWO_PI if is_pixel else wp

        scale = float(pixels_per_meter) if is_pixel else 1.0
        cx_px = sum(xs) / len(xs)
        max_y_px = max(ys)

        id_to_idx: dict[str, int] = {}
        creature = cls(name=name)
        for idx, el in enumerate(raw_nodes):
            nid = el.attrib.get("id", f"m{idx}")
            id_to_idx[nid] = idx
            rx, ry = float(el.attrib["x"]), float(el.attrib["y"])
            if is_pixel:
                wx = (rx - cx_px) / scale
                wy = (max_y_px - ry) / scale
            else:
                wx, wy = rx, ry
            mw = float(el.attrib.get("mass", "1.0"))
            fixed = el.attrib.get("fixed", "false").lower() in ("true", "1", "yes")
            creature.add_mass(wx, wy, mass=mw, fixed=fixed)

        def _resolve_node(ref: str) -> int:
            if ref in id_to_idx:
                return id_to_idx[ref]
            return int(ref)

        for el in root.findall(".//spring"):
            a = _resolve_node(el.attrib["a"])
            b = _resolve_node(el.attrib["b"])
            rl_str = el.attrib.get("restlength", el.attrib.get("rest_length"))
            rl = (float(rl_str) / scale) if rl_str is not None else None
            ks = float(el.attrib.get("k_scale", "1.0"))
            creature.add_spring(a, b, rest_length=rl, k_scale=ks)

        for el in root.findall(".//muscle"):
            a = _resolve_node(el.attrib["a"])
            b = _resolve_node(el.attrib["b"])
            rl_str = el.attrib.get("restlength", el.attrib.get("rest_length"))
            rl = (float(rl_str) / scale) if rl_str is not None else None
            amp = float(el.attrib.get("amplitude", "0.25"))
            ph_raw = float(el.attrib.get("phase", "0.0"))
            ph = ph_raw * _TWO_PI if is_pixel else ph_raw
            ks = float(el.attrib.get("k_scale", "1.0"))
            creature.add_muscle(a, b, amplitude=amp, phase=ph, rest_length=rl, k_scale=ks)

        return creature, cfg

    @classmethod
    def from_xml(
        cls,
        source: str | Path,
        *,
        coordinate_mode: str = "auto",
        pixels_per_meter: float = 100.0,
    ) -> SodaraceCreature:
        creature, _ = cls.from_xml_with_config(
            source, coordinate_mode=coordinate_mode, pixels_per_meter=pixels_per_meter
        )
        return creature

    def save(self, path: str | Path, config: _core.SodaraceConfig | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".xml":
            p.write_text(self.to_xml(config), encoding="utf-8")
        else:
            p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> SodaraceCreature:
        p = Path(path)
        if p.suffix.lower() == ".xml":
            return cls.from_xml(p)
        return cls.from_json(p.read_text(encoding="utf-8"))


# ============================================================================
# Iconic Classic SodaConstructor / Sodarace Preset Creatures
# ============================================================================

def _build_daintywalker() -> SodaraceCreature:
    """Classic SodaConstructor-inspired triangular arch strider (~11.7m/10s)."""
    c = SodaraceCreature(name="daintywalker")
    # 0: rear foot, 1: front foot, 2: rear hip, 3: front hip, 4: crown apex
    c.add_mass(-0.65, 0.0, mass=1.0)
    c.add_mass(0.65, 0.0, mass=1.0)
    c.add_mass(-0.42, 0.85, mass=1.1)
    c.add_mass(0.42, 0.85, mass=1.1)
    c.add_mass(0.0, 1.48, mass=0.9)

    # Rigid upper truss
    c.add_spring(2, 3, k_scale=1.6)
    c.add_spring(2, 4, k_scale=1.5)
    c.add_spring(3, 4, k_scale=1.5)
    # Legs (outer struts)
    c.add_spring(0, 2, k_scale=1.4)
    c.add_spring(1, 3, k_scale=1.4)
    # GPU-tuned striding muscles (positive amplitudes with normalized phases)
    c.add_muscle(0, 3, amplitude=0.333, phase=3.707, k_scale=1.3)
    c.add_muscle(1, 2, amplitude=0.200, phase=1.164, k_scale=1.3)
    c.add_muscle(0, 1, amplitude=0.359, phase=3.752, k_scale=1.1)
    c.add_muscle(0, 4, amplitude=0.246, phase=2.241, k_scale=1.2)
    c.add_muscle(1, 4, amplitude=0.172, phase=2.056, k_scale=1.2)
    return c


def _build_amoeba() -> SodaraceCreature:
    """Classic SodaConstructor rolling radial soft-body Amoeba (~16.2m/10s)."""
    c = SodaraceCreature(name="amoeba")
    n_ring = 8
    radius = 0.72
    hub = c.add_mass(0.0, radius, mass=1.3)
    ring = []
    for i in range(n_ring):
        ang = _TWO_PI * i / n_ring
        ring.append(c.add_mass(radius * math.cos(ang), radius + radius * math.sin(ang), mass=0.9))

    spoke_params = [
        (0.341, 0.509), (0.224, 5.545), (0.046, 3.656), (0.336, 3.784),
        (0.339, 1.175), (0.349, 5.601), (0.024, 0.188), (0.305, 2.201),
    ]
    rim_params = [
        (0.301, 4.618), (0.097, 5.047), (0.212, 4.509), (0.060, 3.692),
        (0.142, 3.999), (0.130, 3.244), (0.224, 0.708), (0.157, 3.565),
    ]
    for i in range(n_ring):
        nxt = ring[(i + 1) % n_ring]
        nxt2 = ring[(i + 2) % n_ring]
        sa, sp = spoke_params[i]
        ra, rp = rim_params[i]
        c.add_muscle(hub, ring[i], amplitude=sa, phase=sp, k_scale=1.3)
        c.add_muscle(ring[i], nxt, amplitude=ra, phase=rp, k_scale=1.2)
        c.add_spring(ring[i], nxt2, k_scale=0.9)
    return c


def _build_caterpillar() -> SodaraceCreature:
    """Multi-segment peristaltic undulator / inchworm crawler (~5.0m/10s)."""
    c = SodaraceCreature(name="caterpillar")
    n_seg = 5
    dx = 0.52
    h = 0.52
    bot = []
    top = []
    for i in range(n_seg):
        x = (i - 0.5 * (n_seg - 1)) * dx
        bot.append(c.add_mass(x, 0.0, mass=1.0))
        top.append(c.add_mass(x + 0.08, h, mass=0.85))

    for i in range(n_seg):
        c.add_spring(bot[i], top[i], k_scale=1.5)

    seg_muscles = [
        ((0.360, 5.210), (0.252, 3.450), (0.353, 4.431)),
        ((0.359, 4.207), (0.358, 0.369), (0.360, 5.185)),
        ((0.050, 2.591), (0.359, 6.121), (0.360, 4.942)),
        ((0.360, 2.030), (0.342, 2.838), (0.347, 3.439)),
    ]
    for i in range(n_seg - 1):
        (ba, bp), (ta, tp), (da, dp) = seg_muscles[i]
        c.add_muscle(bot[i], bot[i + 1], amplitude=ba, phase=bp, k_scale=1.4)
        c.add_muscle(top[i], top[i + 1], amplitude=ta, phase=tp, k_scale=1.3)
        c.add_muscle(bot[i], top[i + 1], amplitude=da, phase=dp, k_scale=1.2)
        c.add_spring(top[i], bot[i + 1], k_scale=1.1)
    return c


def _build_quadruped() -> SodaraceCreature:
    """Four-legged truss quadruped with coordinated galloping wave (~11.5m/10s)."""
    c = SodaraceCreature(name="quadruped")
    # Feet: 0 (rear-back), 1 (rear-front), 2 (front-back), 3 (front-front)
    c.add_mass(-0.95, 0.0, mass=1.0)
    c.add_mass(-0.35, 0.0, mass=1.0)
    c.add_mass(0.35, 0.0, mass=1.0)
    c.add_mass(0.95, 0.0, mass=1.0)
    # Spine: 4 (rear hip), 5 (mid back), 6 (front shoulder)
    c.add_mass(-0.65, 0.78, mass=1.1)
    c.add_mass(0.0, 0.92, mass=1.1)
    c.add_mass(0.65, 0.78, mass=1.1)

    # Spine truss
    c.add_spring(4, 5, k_scale=1.7)
    c.add_spring(5, 6, k_scale=1.7)
    c.add_muscle(4, 6, amplitude=0.358, phase=5.320, k_scale=1.4)

    # Rear legs
    c.add_spring(0, 4, k_scale=1.5)
    c.add_spring(1, 4, k_scale=1.5)
    c.add_muscle(0, 1, amplitude=0.354, phase=4.582, k_scale=1.2)
    c.add_muscle(0, 5, amplitude=0.360, phase=3.398, k_scale=1.2)
    c.add_muscle(1, 5, amplitude=0.349, phase=1.976, k_scale=1.2)

    # Front legs
    c.add_spring(2, 6, k_scale=1.5)
    c.add_spring(3, 6, k_scale=1.5)
    c.add_muscle(2, 3, amplitude=0.359, phase=1.803, k_scale=1.2)
    c.add_muscle(2, 5, amplitude=0.307, phase=1.066, k_scale=1.2)
    c.add_muscle(3, 5, amplitude=0.226, phase=0.799, k_scale=1.2)

    # Cross-body belly stabilizer
    c.add_muscle(1, 2, amplitude=0.248, phase=4.696, k_scale=1.0)
    return c


def _build_hopper() -> SodaraceCreature:
    """Spring-loaded forward-leaning kangaroo hopper (~12.0m/10s)."""
    c = SodaraceCreature(name="hopper")
    # 0: rear heel, 1: front toe, 2: knee, 3: hip, 4: head/chest forward mass
    c.add_mass(-0.48, 0.0, mass=1.0)
    c.add_mass(0.38, 0.0, mass=1.0)
    c.add_mass(-0.22, 0.58, mass=0.9)
    c.add_mass(0.18, 1.10, mass=1.2)
    c.add_mass(0.76, 1.25, mass=1.0)

    c.add_spring(0, 1, k_scale=1.6)
    c.add_spring(0, 2, k_scale=1.5)
    c.add_spring(2, 3, k_scale=1.6)
    c.add_spring(3, 4, k_scale=1.7)
    c.add_spring(2, 4, k_scale=1.3)

    c.add_muscle(0, 3, amplitude=0.040, phase=6.023, k_scale=1.6)
    c.add_muscle(1, 3, amplitude=0.360, phase=1.813, k_scale=1.5)
    c.add_muscle(1, 2, amplitude=0.007, phase=5.395, k_scale=1.4)
    c.add_muscle(1, 4, amplitude=0.360, phase=2.539, k_scale=1.2)
    return c


def _build_strandbeest() -> SodaraceCreature:
    """Theo Jansen / SodaConstructor linkage-inspired 3-leg strider (~11.8m/10s)."""
    c = SodaraceCreature(name="strandbeest")
    # Frame: 0 (rear top), 1 (front top), 2 (center crank)
    c.add_mass(-0.62, 1.12, mass=1.1)
    c.add_mass(0.62, 1.12, mass=1.1)
    c.add_mass(0.0, 0.88, mass=1.2)
    c.add_spring(0, 1, k_scale=1.8)
    c.add_spring(0, 2, k_scale=1.8)
    c.add_spring(1, 2, k_scale=1.8)

    leg_xs = [-0.72, 0.0, 0.72]
    leg_muscles = [
        ((0.353, 0.149), (0.360, 4.996), (0.340, 4.885)),
        ((0.319, 4.401), (0.202, 5.114), (0.255, 2.371)),
        ((0.060, 3.745), (0.188, 1.923), (0.028, 0.125)),
    ]
    for k, lx in enumerate(leg_xs):
        knee = c.add_mass(lx * 0.9, 0.52, mass=0.8)
        foot = c.add_mass(lx, 0.0, mass=0.95)
        (a0, p0), (a1, p1), (a2, p2) = leg_muscles[k]
        c.add_spring(knee, foot, k_scale=1.6)
        c.add_muscle(0, knee, amplitude=a0, phase=p0, k_scale=1.3)
        c.add_muscle(1, knee, amplitude=a1, phase=p1, k_scale=1.3)
        c.add_muscle(2, foot, amplitude=a2, phase=p2, k_scale=1.3)
        c.add_spring(2, knee, k_scale=1.2)
    return c


def _build_wheel() -> SodaraceCreature:
    """Spoked 6-rim rolling wagon wheel with radial rim muscles (~12.0m/10s)."""
    c = SodaraceCreature(name="wheel")
    n = 6
    r = 0.75
    hub = c.add_mass(0.0, r, mass=1.4)
    rim = []
    for i in range(n):
        ang = _TWO_PI * i / n
        rim.append(c.add_mass(r * math.cos(ang), r + r * math.sin(ang), mass=0.9))

    spoke_params = [
        (0.328, 5.400), (0.325, 3.714), (0.023, 0.934),
        (0.173, 0.321), (0.167, 5.813), (0.325, 3.247),
    ]
    rim_params = [
        (0.331, 1.136), (0.071, 5.635), (0.307, 0.944),
        (0.095, 3.292), (0.130, 1.241), (0.329, 4.578),
    ]
    for i in range(n):
        nxt = rim[(i + 1) % n]
        opp = rim[(i + n // 2) % n]
        sa, sp = spoke_params[i]
        ra, rp = rim_params[i]
        c.add_muscle(hub, rim[i], amplitude=sa, phase=sp, k_scale=1.5)
        c.add_muscle(rim[i], nxt, amplitude=ra, phase=rp, k_scale=1.4)
        if i < n // 2:
            c.add_spring(rim[i], opp, k_scale=1.1)
    return c


_PRESET_BUILDERS = {
    "daintywalker": _build_daintywalker,
    "amoeba": _build_amoeba,
    "caterpillar": _build_caterpillar,
    "quadruped": _build_quadruped,
    "hopper": _build_hopper,
    "strandbeest": _build_strandbeest,
    "wheel": _build_wheel,
}


def sodarace_preset(name: str) -> SodaraceCreature:
    """Return a copy of a built-in iconic Sodarace preset creature."""
    key = name.lower().strip()
    if key not in _PRESET_BUILDERS:
        raise ValueError(f"Unknown Sodarace preset '{name}'. Available: {list(SODARACE_PRESETS)}")
    return _PRESET_BUILDERS[key]()


# ============================================================================
# Sodarace Simulation & Racing Environment
# ============================================================================

@dataclass
class SodaraceRaceEntry:
    """Result for one competitor in a head-to-head Sodarace race."""

    rank: int
    name: str
    creature: SodaraceCreature
    trajectory: _core.SodaraceTrajectory
    distance: float
    max_distance: float
    max_height: float
    fitness: float
    finish_step: int
    finish_time: float | None
    descriptors: np.ndarray


@dataclass
class SodaraceRaceResult:
    """Complete leaderboard and recorded trajectories for a multi-racer Sodarace."""

    track_name: str
    terrain: _core.SodaraceTerrain
    config: _core.SodaraceConfig
    entries: list[SodaraceRaceEntry]

    @property
    def winner(self) -> SodaraceRaceEntry:
        return self.entries[0]

    def summary_table(self) -> str:
        lines = [f"Sodarace Results — Track: {self.track_name} (finish @ {self.terrain.finish_x:.1f}m)"]
        lines.append(f"{'Rank':<5} {'Racer':<18} {'Distance':>9} {'MaxDist':>9} {'Finish':>9} {'Fitness':>9}")
        for e in self.entries:
            fin = f"{e.finish_time:.2f}s" if e.finish_time is not None else "DNF"
            lines.append(
                f"#{e.rank:<4} {e.name:<18} {e.distance:>8.2f}m {e.max_distance:>8.2f}m {fin:>9} {e.fitness:>9.2f}"
            )
        return "\n".join(lines)


class SodaraceEnv:
    """Classic Sodarace 2D physics simulation & racing environment on Metal GPU."""

    def __init__(
        self,
        track: str = "flat",
        *,
        terrain: _core.SodaraceTerrain | None = None,
        config: _core.SodaraceConfig | None = None,
        course_len: float = 30.0,
        terrain_dx: float = 0.25,
        terrain_seed: int = 0,
        gravity: float | None = None,
        air_damping: float | None = None,
        spring_k: float | None = None,
        spring_damping: float | None = None,
        wave_speed: float | None = None,
        wave_amplitude: float | None = None,
        wave_phase: float | None = None,
        surface_friction: float | None = None,
        surface_restitution: float | None = None,
        dt: float | None = None,
        substeps: int | None = None,
        max_steps: int | None = None,
        auto_place: bool | None = None,
        fitness_mode: str | _core.SodaraceFitnessMode | None = None,
    ) -> None:
        self.terrain = (
            terrain
            if terrain is not None
            else _core.sodarace_terrain_preset(track, course_len=float(course_len), dx=float(terrain_dx), seed=int(terrain_seed))
        )
        cfg = _core.SodaraceConfig() if config is None else config
        if gravity is not None:
            cfg.gravity = float(gravity)
        if air_damping is not None:
            cfg.air_damping = float(air_damping)
        if spring_k is not None:
            cfg.spring_k = float(spring_k)
        if spring_damping is not None:
            cfg.spring_damping = float(spring_damping)
        if wave_speed is not None:
            cfg.wave_speed = float(wave_speed)
        if wave_amplitude is not None:
            cfg.wave_amplitude = float(wave_amplitude)
        if wave_phase is not None:
            cfg.wave_phase = float(wave_phase)
        if surface_friction is not None:
            cfg.surface_friction = float(surface_friction)
        elif terrain is None and track == "ice" and config is None:
            cfg.surface_friction = 0.06
        if surface_restitution is not None:
            cfg.surface_restitution = float(surface_restitution)
        if dt is not None:
            cfg.dt = float(dt)
        if substeps is not None:
            cfg.substeps = int(substeps)
        if max_steps is not None:
            cfg.max_steps = int(max_steps)
        if auto_place is not None:
            cfg.auto_place = bool(auto_place)
        if fitness_mode is not None:
            if isinstance(fitness_mode, str):
                key = fitness_mode.lower().strip()
                if key not in _FITNESS_MODES:
                    raise ValueError(f"Unknown fitness_mode '{fitness_mode}'. Expected one of {list(_FITNESS_MODES)}")
                cfg.fitness_mode = _FITNESS_MODES[key]
            else:
                cfg.fitness_mode = fitness_mode
        if cfg.max_steps <= 0:
            raise ValueError("SodaraceEnv max_steps must be > 0")
        if cfg.substeps <= 0:
            raise ValueError("SodaraceEnv substeps must be > 0")
        if cfg.dt <= 0.0:
            raise ValueError("SodaraceEnv dt must be > 0")
        self.config = cfg

    @classmethod
    def from_poet(
        cls,
        poet_terrain: _core.PoetTerrainField,
        *,
        name: str = "poet",
        **kwargs: Any,
    ) -> SodaraceEnv:
        """Build a Sodarace environment directly on a MANE POET / Enhanced POET terrain."""
        terr = _core.sodarace_terrain_from_poet(poet_terrain, name=name)
        return cls(terrain=terr, **kwargs)

    @staticmethod
    def terrain_preset(
        name: str,
        *,
        course_len: float = 30.0,
        dx: float = 0.25,
        seed: int = 0,
    ) -> _core.SodaraceTerrain:
        return _core.sodarace_terrain_preset(name, course_len=course_len, dx=dx, seed=seed)

    @staticmethod
    def compile_batch(creatures: Sequence[SodaraceCreature | _core.SodaraceCreature]) -> _core.SodaraceBatch:
        core_list = [c.to_core() if isinstance(c, SodaraceCreature) else c for c in creatures]
        return _core.sodarace_compile_batch(core_list)

    def evaluate_batch(
        self,
        batch: _core.SodaraceBatch,
        *,
        return_details: bool = False,
    ) -> mx.array | _core.SodaraceRolloutResult:
        """Evaluate a pre-compiled ``SodaraceBatch`` in a single Metal GPU dispatch."""
        res = _core.sodarace_rollout_batch(batch, self.terrain, self.config)
        return res if return_details else res.fitness

    def evaluate(
        self,
        creatures: Sequence[SodaraceCreature | _core.SodaraceCreature],
        *,
        return_details: bool = False,
    ) -> mx.array | _core.SodaraceRolloutResult:
        """Compile and evaluate a list of variable-topology creatures in one Metal dispatch."""
        batch = self.compile_batch(creatures)
        return self.evaluate_batch(batch, return_details=return_details)

    def record(self, creature: SodaraceCreature | _core.SodaraceCreature) -> _core.SodaraceTrajectory:
        """Record a full frame-by-frame trajectory for a single creature."""
        core_c = creature.to_core() if isinstance(creature, SodaraceCreature) else creature
        return _core.sodarace_record(core_c, self.terrain, self.config)

    def race(self, creatures: Sequence[SodaraceCreature]) -> SodaraceRaceResult:
        """Run a head-to-head race across multiple creatures and return ranked results."""
        if not creatures:
            raise ValueError("race() requires at least one creature")
        entries: list[SodaraceRaceEntry] = []
        for c in creatures:
            traj = self.record(c)
            desc = np.asarray(traj.descriptors, dtype=np.float32)
            fin_t = (traj.finish_step * self.config.dt) if traj.finish_step >= 0 else None
            entries.append(
                SodaraceRaceEntry(
                    rank=0,
                    name=c.name,
                    creature=c.clone(),
                    trajectory=traj,
                    distance=float(traj.distance),
                    max_distance=float(traj.max_com_x - traj.start_com_x),
                    max_height=float(traj.max_height),
                    fitness=float(traj.fitness),
                    finish_step=int(traj.finish_step),
                    finish_time=fin_t,
                    descriptors=desc,
                )
            )

        # Rank finishers by earliest finish_step, then remaining racers by fitness/distance
        entries.sort(
            key=lambda e: (
                0 if e.finish_step >= 0 else 1,
                e.finish_step if e.finish_step >= 0 else 0,
                -e.fitness,
            )
        )
        for rank, entry in enumerate(entries, start=1):
            entry.rank = rank

        return SodaraceRaceResult(
            track_name=self.terrain.name,
            terrain=self.terrain,
            config=self.config,
            entries=entries,
        )


# ============================================================================
# 1. Vectorized MLX Adapter for ES / CMA-ES / MAP-Elites / CMA-ME
# ============================================================================

class SodaraceMuscleAdapter:
    """Zero-loop MLX parameter adapter for evolving muscles & morphology with MANE ES/QD.

    Maps flat parameter vectors ``(P, num_dims)`` from ``CMAES``, ``OpenAIES``, ``SNES``,
    ``SimpleGA``, ``MAPElites``, ``CMAME``, or ``CMAMAE`` directly into a GPU
    ``SodaraceBatch`` with zero Python loops!

    Parameters per muscle (or all springs if ``all_springs_muscles=True``):
      - ``amp``: mapped via ``max_amplitude * tanh(raw)``
      - ``phase``: mapped via ``pi * raw`` (unbounded periodic phase in radians)
    Optional extensions:
      - ``evolve_stiffness=True``: adds per-spring stiffness scale ``exp(0.4 * tanh(raw))``
      - ``evolve_positions=True``: adds per-mass ``(dx, dy)`` offset ``pos_scale * tanh(raw)``
        (automatically recomputing rest lengths to match mutated geometry!)
    """

    def __init__(
        self,
        template: SodaraceCreature,
        *,
        all_springs_muscles: bool = False,
        evolve_stiffness: bool = False,
        evolve_positions: bool = False,
        max_amplitude: float = 0.42,
        pos_scale: float = 0.25,
    ) -> None:
        self.template = template.clone()
        self.all_springs_muscles = bool(all_springs_muscles)
        self.evolve_stiffness = bool(evolve_stiffness)
        self.evolve_positions = bool(evolve_positions)
        self.max_amplitude = float(np.clip(max_amplitude, 0.05, 0.70))
        self.pos_scale = float(pos_scale)

        if self.all_springs_muscles:
            for s in self.template.springs:
                s.is_muscle = True

        self.muscle_indices = [i for i, s in enumerate(self.template.springs) if s.is_muscle]
        if not self.muscle_indices:
            raise ValueError("Template creature has no muscles; set all_springs_muscles=True or add muscles")

        self.num_masses = self.template.num_masses
        self.num_springs = self.template.num_springs
        self.num_muscles = len(self.muscle_indices)

        # Layout: [amp(K), phase(K), optional k_scale(S), optional pos_xy(2*M)]
        self._amp_slice = slice(0, self.num_muscles)
        self._phase_slice = slice(self.num_muscles, 2 * self.num_muscles)
        cursor = 2 * self.num_muscles
        self._k_slice = slice(cursor, cursor + (self.num_springs if self.evolve_stiffness else 0))
        cursor = self._k_slice.stop
        self._pos_slice = slice(cursor, cursor + (2 * self.num_masses if self.evolve_positions else 0))
        self.num_dims = self._pos_slice.stop

        # Pre-compile base template tensors once
        base_batch = _core.sodarace_compile_batch([self.template.to_core()])
        self._base_xy = base_batch.mass_init_xy[0]      # (M, 2)
        self._base_props = base_batch.mass_props[0]     # (M, 2)
        self._base_nodes = base_batch.spring_nodes[0]   # (S, 2)
        self._base_params = base_batch.spring_params[0] # (S, 4)
        self._base_k = base_batch.spring_stiffness[0]   # (S,)
        self._m_idx_mx = mx.array(self.muscle_indices, dtype=mx.int32)
        self._a_idx = self._base_nodes[:, 0]
        self._b_idx = self._base_nodes[:, 1]
        self._is_all_muscles = len(self.muscle_indices) == self.num_springs

    def initial_params(self) -> mx.array:
        """Encode the template creature's current muscle parameters as a starting vector ``(D,)``."""
        vec = np.zeros(self.num_dims, dtype=np.float32)
        for k, s_idx in enumerate(self.muscle_indices):
            s = self.template.springs[s_idx]
            ratio = float(np.clip(s.amplitude / self.max_amplitude, -0.95, 0.95))
            vec[k] = math.atanh(ratio)
            vec[self.num_muscles + k] = s.phase / math.pi
        return mx.array(vec, dtype=mx.float32)

    def params_to_batch(self, params: mx.array) -> _core.SodaraceBatch:
        """Vectorized MLX conversion of ``params (P, D)`` -> GPU ``SodaraceBatch``."""
        p2d = params if params.ndim == 2 else mx.expand_dims(params, axis=0)
        p2d = mx.astype(p2d, mx.float32)
        P = int(p2d.shape[0])
        if int(p2d.shape[1]) != self.num_dims:
            raise ValueError(f"Expected params shape (P, {self.num_dims}), got {tuple(p2d.shape)}")

        M, S = self.num_masses, self.num_springs
        mass_count = mx.full((P,), M, dtype=mx.int32)
        spring_count = mx.full((P,), S, dtype=mx.int32)
        mass_props = mx.broadcast_to(self._base_props[None, :, :], (P, M, 2))
        spring_nodes = mx.broadcast_to(self._base_nodes[None, :, :], (P, S, 2))

        if self.evolve_positions:
            dxy = mx.tanh(p2d[:, self._pos_slice]) * self.pos_scale
            dxy = mx.reshape(dxy, (P, M, 2))
            mass_xy = self._base_xy[None, :, :] + dxy
            pa = mass_xy[:, self._a_idx, :]
            pb = mass_xy[:, self._b_idx, :]
            diff = pb - pa
            rest = mx.maximum(mx.sqrt(mx.sum(diff * diff, axis=-1) + 1e-8), 0.08)  # (P, S)
        else:
            mass_xy = mx.broadcast_to(self._base_xy[None, :, :], (P, M, 2))
            rest = mx.broadcast_to(self._base_params[None, :, 0], (P, S))

        amps_m = mx.tanh(p2d[:, self._amp_slice]) * self.max_amplitude
        phases_m = p2d[:, self._phase_slice] * math.pi

        if self._is_all_muscles:
            is_m = mx.ones((P, S), dtype=mx.float32)
            amps = amps_m
            phases = phases_m
        else:
            is_m = mx.broadcast_to(self._base_params[None, :, 1], (P, S))
            # Scatter muscle values into full (P, S) tensor via one-hot projection
            oh = (mx.arange(S, dtype=mx.int32)[None, :] == self._m_idx_mx[:, None]).astype(mx.float32)  # (K, S)
            base_a = mx.broadcast_to(self._base_params[None, :, 2], (P, S))
            base_p = mx.broadcast_to(self._base_params[None, :, 3], (P, S))
            mask = mx.sum(oh, axis=0)[None, :]  # (1, S)
            amps = base_a * (1.0 - mask) + (amps_m @ oh)
            phases = base_p * (1.0 - mask) + (phases_m @ oh)

        spring_params = mx.stack([rest, is_m, amps, phases], axis=-1)  # (P, S, 4)

        if self.evolve_stiffness:
            k_scale = self._base_k[None, :] * mx.exp(0.55 * mx.tanh(p2d[:, self._k_slice]))
        else:
            k_scale = mx.broadcast_to(self._base_k[None, :], (P, S))

        return _core.SodaraceBatch(
            P, M, S, mass_count, spring_count, mass_xy, mass_props, spring_nodes, spring_params, k_scale
        )

    def decode(self, param_vec: mx.array, *, name: str | None = None) -> SodaraceCreature:
        """Decode a single parameter vector ``(D,)`` back into a ``SodaraceCreature``."""
        v = np.asarray(param_vec, dtype=np.float32).reshape(-1)
        if v.shape[0] != self.num_dims:
            raise ValueError(f"Expected vector of length {self.num_dims}, got {v.shape[0]}")
        out = self.template.clone(name=name or f"{self.template.name}_evolved")
        if self.evolve_positions:
            dxy = np.tanh(v[self._pos_slice]) * self.pos_scale
            for i, m in enumerate(out.masses):
                m.x += float(dxy[2 * i])
                m.y += float(dxy[2 * i + 1])
            for s in out.springs:
                s.rest_length = out._edge_distance(s.a, s.b)
        amps = np.tanh(v[self._amp_slice]) * self.max_amplitude
        phases = v[self._phase_slice] * math.pi
        for k, s_idx in enumerate(self.muscle_indices):
            out.springs[s_idx].is_muscle = True
            out.springs[s_idx].amplitude = float(amps[k])
            out.springs[s_idx].phase = float(phases[k])
        if self.evolve_stiffness:
            ks = np.exp(0.55 * np.tanh(v[self._k_slice]))
            for j, s in enumerate(out.springs):
                s.k_scale = float(self.template.springs[j].k_scale * ks[j])
        return out

    def evaluate(
        self,
        env: SodaraceEnv,
        params: mx.array,
        *,
        return_details: bool = False,
    ) -> mx.array | _core.SodaraceRolloutResult:
        """Evaluate an entire ES/QD population ``(P, D)`` in ONE Metal GPU dispatch."""
        batch = self.params_to_batch(params)
        return env.evaluate_batch(batch, return_details=return_details)


# ============================================================================
# 2. CPPN Indirect Encoding for Sodarace Morphology + Muscle Waves
# ============================================================================

class CPPNSodaracer:
    """CPPN-NEAT indirect encoder generating Sodarace creatures on a 2D spatial lattice.

    Queries a population of MANE ``NEAT`` CPPNs (5 inputs ``[x1, y1, x2, y2, dist]`` ->
    4 outputs ``[edge_logit, muscle_logit, amplitude, phase]``) across all candidate node
    pairs on a ``cols x rows`` lattice, prunes disconnected fragments to the largest
    connected component, and evaluates the whole population in one Metal GPU dispatch!
    """

    num_inputs: int = 5
    num_outputs: int = 4

    def __init__(
        self,
        cols: int = 4,
        rows: int = 2,
        *,
        width: float = 1.6,
        height: float = 0.85,
        edge_threshold: float = 0.10,
        max_edge_dist: float = 1.15,
        max_amplitude: float = 0.36,
    ) -> None:
        if cols < 2 or rows < 2 or cols * rows > 32:
            raise ValueError("CPPNSodaracer requires cols >= 2, rows >= 2, and cols*rows <= 32")
        self.cols = int(cols)
        self.rows = int(rows)
        self.width = float(width)
        self.height = float(height)
        self.edge_threshold = float(edge_threshold)
        self.max_edge_dist = float(max_edge_dist)
        self.max_amplitude = float(max_amplitude)

        xs = np.linspace(-0.5 * width, 0.5 * width, cols, dtype=np.float32)
        ys = np.linspace(0.0, height, rows, dtype=np.float32)
        pts = [(float(x), float(y)) for y in ys for x in xs]
        self.node_coords = pts

        # Candidate edge pairs within max_edge_dist
        pairs: list[tuple[int, int]] = []
        queries: list[list[float]] = []
        max_span = max(width, height, 1e-3)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
                if d <= max_edge_dist:
                    pairs.append((i, j))
                    queries.append([
                        pts[i][0] / (0.5 * width),
                        (pts[i][1] / max(height, 1e-3)) * 2.0 - 1.0,
                        pts[j][0] / (0.5 * width),
                        (pts[j][1] / max(height, 1e-3)) * 2.0 - 1.0,
                        d / max_span,
                    ])
        self.candidate_pairs = pairs
        self._query_mx = mx.array(queries, dtype=mx.float32)  # (E, 5)

    def make_neat(self, *, popsize: int = 48, seed: int = 0) -> Any:
        """Create a pre-configured MANE ``NEAT`` CPPN evolver for this lattice."""
        from mane.neat import NEAT

        return NEAT(
            num_inputs=self.num_inputs,
            num_outputs=self.num_outputs,
            popsize=popsize,
            hidden_activation="sin",
            output_activation="tanh",
            allowed_hidden_activations=["sin", "cos", "gaussian", "abs", "tanh", "sigmoid"],
            activation_mutate_rate=0.20,
            add_node_rate=0.18,
            add_conn_rate=0.25,
            weight_mutate_power=0.45,
            seed=seed,
        )

    def decode_batch(self, neat_batch: _core.NeatBatch, *, name_prefix: str = "cppn_racer") -> list[SodaraceCreature]:
        """Query all CPPNs in ``neat_batch`` on GPU and decode into valid ``SodaraceCreature``s."""
        outs = _core.neat_forward(neat_batch, self._query_mx)  # (P, E, 4)
        mx.eval(outs)
        arr = np.asarray(outs, dtype=np.float32)
        P = arr.shape[0]
        creatures: list[SodaraceCreature] = []

        for p in range(P):
            edges: list[tuple[int, int, bool, float, float]] = []
            for e_idx, (a, b) in enumerate(self.candidate_pairs):
                presence, musc, amp_raw, ph_raw = arr[p, e_idx]
                if presence > self.edge_threshold:
                    is_m = bool(musc > -0.15)
                    amp = float(amp_raw * self.max_amplitude) if is_m else 0.0
                    ph = float(ph_raw * math.pi)
                    edges.append((a, b, is_m, amp, ph))

            # Guarantee minimal connected triangle if CPPN outputs were too sparse
            if len(edges) < 3:
                edges = [
                    (0, 1, True, 0.25, 0.0),
                    (1, self.cols, True, 0.25, 1.5),
                    (0, self.cols, False, 0.0, 0.0),
                ]

            # Keep largest connected component so no detached floating masses exist
            adj: dict[int, list[int]] = {}
            for a, b, *_ in edges:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            visited: set[int] = set()
            best_comp: set[int] = set()
            for node in adj:
                if node in visited:
                    continue
                comp: set[int] = set()
                stack = [node]
                while stack:
                    cur = stack.pop()
                    if cur in comp:
                        continue
                    comp.add(cur)
                    visited.add(cur)
                    for nb_n in adj.get(cur, ()):
                        if nb_n not in comp:
                            stack.append(nb_n)
                if len(comp) > len(best_comp):
                    best_comp = comp

            sorted_nodes = sorted(best_comp)
            remap = {old: new for new, old in enumerate(sorted_nodes)}
            c = SodaraceCreature(name=f"{name_prefix}_{p}")
            for old in sorted_nodes:
                x, y = self.node_coords[old]
                c.add_mass(x, y, mass=1.0)
            for a, b, is_m, amp, ph in edges:
                if a in remap and b in remap:
                    if is_m:
                        c.add_muscle(remap[a], remap[b], amplitude=amp, phase=ph)
                    else:
                        c.add_spring(remap[a], remap[b])
            creatures.append(c)

        return creatures

    def evaluate_neat(
        self,
        env: SodaraceEnv,
        neat_batch: _core.NeatBatch,
        *,
        return_details: bool = False,
    ) -> mx.array | _core.SodaraceRolloutResult:
        """Decode a ``NeatBatch`` of CPPNs and evaluate all creatures in one Metal dispatch."""
        creatures = self.decode_batch(neat_batch)
        return env.evaluate(creatures, return_details=return_details)


# ============================================================================
# 3. Open-Ended Structural + Muscle Sodarace Morphology Evolver
# ============================================================================

class SodaraceMorphologyEvolver:
    """Direct graph-based Sodarace AI racer evolver (structural + muscle mutations).

    Evolves variable-topology mass-spring-muscle creatures via:
      - Node coordinate perturbation (with automatic rest-length adaptation)
      - Adding a triangulated new mass connected to 2 existing masses
      - Pruning a non-cut mass or redundant spring
      - Adding a bracing spring or muscle between unconnected nodes
      - Toggling passive springs <-> active muscles
      - Mutating muscle amplitude, wave phase, and per-spring stiffness
    Evaluates the full variable-topology population in ONE Metal GPU dispatch per generation!
    """

    def __init__(
        self,
        env: SodaraceEnv,
        *,
        popsize: int = 64,
        seed_creatures: Sequence[SodaraceCreature] | None = None,
        min_masses: int = 4,
        max_masses: int = 16,
        max_springs: int = 48,
        elite_count: int = 4,
        tournament_size: int = 4,
        seed: int = 0,
    ) -> None:
        self.env = env
        self.popsize = int(popsize)
        self.min_masses = max(3, int(min_masses))
        self.max_masses = min(_core.SodaraceCreature().__class__.__name__ and 48, int(max_masses))
        self.max_springs = min(140, int(max_springs))
        self.elite_count = max(1, min(int(elite_count), self.popsize))
        self.tournament_size = max(2, int(tournament_size))
        self.rng = np.random.default_rng(int(seed))

        self.generation = 0
        self.best_creature: SodaraceCreature | None = None
        self.best_fitness: float = -1e9
        self.history: list[dict[str, float]] = []

        if seed_creatures:
            seeds = [c.clone() for c in seed_creatures]
            self.population = [
                seeds[i % len(seeds)].clone(name=f"racer_g0_{i}")
                if i < len(seeds)
                else self.mutate(seeds[i % len(seeds)], strength=0.8, name=f"racer_g0_{i}")
                for i in range(self.popsize)
            ]
        else:
            self.population = [self._random_creature(f"racer_g0_{i}") for i in range(self.popsize)]

    def _random_creature(self, name: str) -> SodaraceCreature:
        c = SodaraceCreature(name=name)
        n = int(self.rng.integers(max(self.min_masses, 4), min(self.max_masses, 9) + 1))
        # Start with a triangulated chain/polygon so initial creatures are self-supporting
        for i in range(n):
            ang = _TWO_PI * i / n + float(self.rng.uniform(-0.25, 0.25))
            r = float(self.rng.uniform(0.45, 0.95))
            c.add_mass(r * math.cos(ang), max(0.0, 0.75 + r * math.sin(ang)), mass=float(self.rng.uniform(0.8, 1.3)))

        added: set[tuple[int, int]] = set()
        for i in range(n):
            for step in (1, 2):
                a, b = i, (i + step) % n
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                if key in added:
                    continue
                added.add(key)
                if self.rng.random() < 0.65:
                    c.add_muscle(
                        a,
                        b,
                        amplitude=float(self.rng.uniform(0.10, 0.36)),
                        phase=float(self.rng.uniform(0.0, _TWO_PI)),
                        k_scale=float(self.rng.uniform(0.8, 1.5)),
                    )
                else:
                    c.add_spring(a, b, k_scale=float(self.rng.uniform(0.9, 1.6)))
        return c

    def mutate(self, parent: SodaraceCreature, *, strength: float = 1.0, name: str | None = None) -> SodaraceCreature:
        c = parent.clone(name=name or parent.name)
        rng = self.rng

        # 1. Perturb node coordinates
        for m in c.masses:
            if not m.fixed and rng.random() < 0.35:
                m.x = float(np.clip(m.x + rng.normal(0.0, 0.12 * strength), -2.2, 2.2))
                m.y = float(np.clip(m.y + rng.normal(0.0, 0.10 * strength), 0.0, 2.4))

        # 2. Structural: add a triangulated mass connected to 2 nearest nodes
        if c.num_masses < self.max_masses and c.num_springs + 2 <= self.max_springs and rng.random() < 0.16 * strength:
            ref = c.masses[int(rng.integers(0, c.num_masses))]
            nx = float(np.clip(ref.x + rng.normal(0.0, 0.45), -2.0, 2.0))
            ny = float(np.clip(ref.y + rng.normal(0.0, 0.40), 0.0, 2.2))
            dists = sorted(range(c.num_masses), key=lambda i: math.hypot(c.masses[i].x - nx, c.masses[i].y - ny))
            new_idx = c.add_mass(nx, ny, mass=float(rng.uniform(0.8, 1.25)))
            for target in dists[:2]:
                if rng.random() < 0.6:
                    c.add_muscle(
                        new_idx,
                        target,
                        amplitude=float(rng.uniform(0.12, 0.35)),
                        phase=float(rng.uniform(0.0, _TWO_PI)),
                    )
                else:
                    c.add_spring(new_idx, target)

        # 3. Structural: add a new spring/muscle between two unconnected nodes
        existing = {(min(s.a, s.b), max(s.a, s.b)) for s in c.springs}
        if c.num_springs < self.max_springs and rng.random() < 0.25 * strength:
            for _ in range(6):
                a, b = int(rng.integers(0, c.num_masses)), int(rng.integers(0, c.num_masses))
                if a != b and (min(a, b), max(a, b)) not in existing:
                    if rng.random() < 0.65:
                        c.add_muscle(
                            a,
                            b,
                            amplitude=float(rng.uniform(0.10, 0.36)),
                            phase=float(rng.uniform(0.0, _TWO_PI)),
                        )
                    else:
                        c.add_spring(a, b)
                    break

        # 4. Structural: optionally drop one redundant spring (keeping graph connected & >= num_masses edges)
        if c.num_springs > c.num_masses + 1 and rng.random() < 0.14 * strength:
            drop_idx = int(rng.integers(0, c.num_springs))
            deg = [0] * c.num_masses
            for s in c.springs:
                deg[s.a] += 1
                deg[s.b] += 1
            cand = c.springs[drop_idx]
            if deg[cand.a] > 2 and deg[cand.b] > 2:
                c.springs.pop(drop_idx)

        # 5. Parametric: mutate muscle amplitudes, phases, stiffnesses, and toggle spring<->muscle
        for s in c.springs:
            s.rest_length = c._edge_distance(s.a, s.b)
            if rng.random() < 0.08 * strength:
                s.is_muscle = not s.is_muscle
                if s.is_muscle and abs(s.amplitude) < 0.05:
                    s.amplitude = float(rng.uniform(0.12, 0.32))
                    s.phase = float(rng.uniform(0.0, _TWO_PI))
            if s.is_muscle:
                if rng.random() < 0.45:
                    s.amplitude = float(np.clip(s.amplitude + rng.normal(0.0, 0.08 * strength), -0.45, 0.45))
                if rng.random() < 0.55:
                    s.phase = float((s.phase + rng.normal(0.0, 0.65 * strength)) % _TWO_PI)
            if rng.random() < 0.25:
                s.k_scale = float(np.clip(s.k_scale * math.exp(float(rng.normal(0.0, 0.18 * strength))), 0.4, 2.5))

        return c

    def step(self) -> dict[str, float]:
        """Evaluate current population on Metal GPU and breed the next generation."""
        res = self.env.evaluate(self.population, return_details=True)
        mx.eval(res.fitness, res.descriptors, res.metrics)
        fits = np.asarray(res.fitness, dtype=np.float32)

        order = np.argsort(fits)[::-1]
        gen_best_idx = int(order[0])
        gen_best_fit = float(fits[gen_best_idx])
        if gen_best_fit > self.best_fitness or self.best_creature is None:
            self.best_fitness = gen_best_fit
            self.best_creature = self.population[gen_best_idx].clone(name=f"champion_gen{self.generation}")

        next_gen: list[SodaraceCreature] = []
        for k in range(self.elite_count):
            next_gen.append(self.population[int(order[k])].clone(name=f"racer_g{self.generation + 1}_{k}"))

        while len(next_gen) < self.popsize:
            cand_idxs = self.rng.integers(0, self.popsize, size=self.tournament_size)
            winner = int(cand_idxs[int(np.argmax(fits[cand_idxs]))])
            child = self.mutate(
                self.population[winner],
                strength=1.0,
                name=f"racer_g{self.generation + 1}_{len(next_gen)}",
            )
            next_gen.append(child)

        rec = {
            "generation": float(self.generation),
            "best_fitness": self.best_fitness,
            "gen_best_fitness": gen_best_fit,
            "mean_fitness": float(np.mean(fits)),
            "best_masses": float(self.best_creature.num_masses),
            "best_springs": float(self.best_creature.num_springs),
        }
        self.history.append(rec)
        self.population = next_gen
        self.generation += 1
        return rec


__all__ = [
    "CPPNSodaracer",
    "SODARACE_PRESETS",
    "SODARACE_TRACKS",
    "SodaraceCreature",
    "SodaraceEnv",
    "SodaraceMass",
    "SodaraceMorphologyEvolver",
    "SodaraceMuscleAdapter",
    "SodaraceRaceEntry",
    "SodaraceRaceResult",
    "SodaraceSpring",
    "sodarace_preset",
]
