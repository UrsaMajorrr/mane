"""Interactive Browser SodaConstructor + Sodarace Studio backed by MANE's Metal GPU core.

Launch from Python or CLI:
    python examples/sodarace_studio.py --serve

Features:
  - Construct Mode: Place free/fixed masses, wire passive springs and wave muscles,
    edit muscle amplitude/phase/stiffness, load classic presets, import/export
    classic SodaConstructor XML and JSON.
  - Simulate Mode: Real-time 60 FPS interactive spring-mass-muscle physics with
    mouse drag-and-toss, live Gravity/Friction/Springiness/Surface sliders,
    classic Reverse/Pause/Forward wave controls, and a live muscle oscilloscope.
  - Race & GPU Evolution Mode: Head-to-head multi-creature Sodarace across all
    tracks (Flat, Hills, Bumpy, Stairs, Hurdles, AgilityZone, Walled Box) plus
    one-click Metal GPU evolution via MANE's CMA-ES, CPPN-NEAT, and Structural Evolver!
"""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core
from mane.sodarace import (
    CPPNSodaracer,
    SODARACE_PRESETS,
    SODARACE_TRACKS,
    SodaraceCreature,
    SodaraceEnv,
    SodaraceMorphologyEvolver,
    SodaraceMuscleAdapter,
    sodarace_preset,
)
from mane.sodarace_invention import INVENTION_CHALLENGES, SodaraceInventionLab, make_challenge_env
from mane.strategies import CMAES


def _terrain_to_dict(terrain: _core.SodaraceTerrain) -> dict[str, Any]:
    return {
        "name": str(terrain.name),
        "heights": [round(float(v), 5) for v in np.asarray(terrain.heights, dtype=np.float32)],
        "pit_mask": [float(v) for v in np.asarray(terrain.pit_mask, dtype=np.float32)],
        "x_start": float(terrain.x_start),
        "dx": float(terrain.dx),
        "finish_x": float(terrain.finish_x),
        "use_walls": bool(terrain.use_walls),
        "wall_x_min": float(terrain.wall_x_min),
        "wall_x_max": float(terrain.wall_x_max),
        "use_ceiling": bool(terrain.use_ceiling),
        "ceiling_y": float(terrain.ceiling_y),
    }


def _config_from_dict(d: dict[str, Any] | None) -> _core.SodaraceConfig:
    cfg = _core.SodaraceConfig()
    if not d:
        return cfg
    for key in (
        "gravity", "air_damping", "spring_k", "spring_damping",
        "wave_speed", "wave_amplitude", "wave_phase",
        "surface_friction", "surface_restitution", "dt",
    ):
        if key in d and d[key] is not None:
            setattr(cfg, key, float(d[key]))
    for key in ("substeps", "max_steps"):
        if key in d and d[key] is not None:
            setattr(cfg, key, int(d[key]))
    if "auto_place" in d:
        cfg.auto_place = bool(d["auto_place"])
    return cfg


def _config_to_dict(cfg: _core.SodaraceConfig) -> dict[str, Any]:
    return {
        "gravity": float(cfg.gravity),
        "air_damping": float(cfg.air_damping),
        "spring_k": float(cfg.spring_k),
        "spring_damping": float(cfg.spring_damping),
        "wave_speed": float(cfg.wave_speed),
        "wave_amplitude": float(cfg.wave_amplitude),
        "wave_phase": float(cfg.wave_phase),
        "surface_friction": float(cfg.surface_friction),
        "surface_restitution": float(cfg.surface_restitution),
        "dt": float(cfg.dt),
        "substeps": int(cfg.substeps),
        "max_steps": int(cfg.max_steps),
    }


class SodaraceStudio:
    """Backend controller & local HTTP server for the Interactive Sodarace Studio."""

    def __init__(self, *, default_track: str = "flat", default_preset: str = "daintywalker") -> None:
        self.default_track = default_track if default_track in SODARACE_TRACKS else "flat"
        self.default_preset = default_preset if default_preset in SODARACE_PRESETS else "daintywalker"
        self._lock = threading.Lock()
        self.presets: dict[str, SodaraceCreature] = {
            name: sodarace_preset(name) for name in SODARACE_PRESETS
        }

    def get_initial_state(self) -> dict[str, Any]:
        return {
            "device": str(mx.default_device()),
            "default_track": self.default_track,
            "default_preset": self.default_preset,
            "tracks": list(SODARACE_TRACKS),
            "challenges": [
                {"name": c.name, "title": c.title, "description": c.description, "track": c.track}
                for c in INVENTION_CHALLENGES.values()
            ],
            "preset_names": list(SODARACE_PRESETS),
            "presets": {k: v.to_dict() for k, v in self.presets.items()},
            "config": _config_to_dict(_core.SodaraceConfig()),
        }

    def get_track(self, name: str = "flat", course_len: float = 30.0, seed: int = 0) -> dict[str, Any]:
        terr = _core.sodarace_terrain_preset(name, course_len=float(course_len), dx=0.25, seed=int(seed))
        return _terrain_to_dict(terr)

    def run_race(self, payload: dict[str, Any]) -> dict[str, Any]:
        track = str(payload.get("track", "flat"))
        course_len = float(payload.get("course_len", 30.0))
        cfg = _config_from_dict(payload.get("config"))
        creatures_raw = payload.get("creatures", [])
        if not creatures_raw:
            raise ValueError("No creatures supplied for race")
        creatures = [SodaraceCreature.from_dict(c) for c in creatures_raw]
        env = SodaraceEnv(track, config=cfg, course_len=course_len)
        with self._lock:
            res = env.race(creatures)
        return {
            "track": res.track_name,
            "finish_x": float(res.terrain.finish_x),
            "leaderboard": [
                {
                    "rank": e.rank,
                    "name": e.name,
                    "distance": round(e.distance, 3),
                    "max_distance": round(e.max_distance, 3),
                    "max_height": round(e.max_height, 3),
                    "fitness": round(e.fitness, 3),
                    "finish_step": e.finish_step,
                    "finish_time": None if e.finish_time is None else round(e.finish_time, 3),
                    "descriptors": [round(float(x), 4) for x in e.descriptors],
                }
                for e in res.entries
            ],
        }

    def run_evolution(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run Metal GPU neuroevolution for the Studio's Evolution Lab."""
        method = str(payload.get("method", "cmaes_muscles"))
        track = str(payload.get("track", "flat"))
        course_len = float(payload.get("course_len", 30.0))
        generations = int(np.clip(int(payload.get("generations", 30)), 5, 120))
        popsize = int(np.clip(int(payload.get("popsize", 96)), 16, 512))
        seed = int(payload.get("seed", int(time.time()) % 100000))
        cfg = _config_from_dict(payload.get("config"))
        cfg.max_steps = int(np.clip(int(payload.get("max_steps", 480)), 120, 1200))

        base_raw = payload.get("creature")
        base_creature = (
            SodaraceCreature.from_dict(base_raw)
            if base_raw is not None
            else sodarace_preset(self.default_preset)
        )
        env = SodaraceEnv(track, config=cfg, course_len=course_len)
        curve: list[float] = []
        total_evals = 0

        with self._lock:
            t0 = time.perf_counter()
            if method in ("cmaes_muscles", "cmaes_morph"):
                evolve_pos = method == "cmaes_morph"
                adapter = SodaraceMuscleAdapter(
                    base_creature,
                    all_springs_muscles=(base_creature.num_muscles == 0),
                    evolve_positions=evolve_pos,
                    evolve_stiffness=evolve_pos,
                    max_amplitude=0.40,
                )
                es = CMAES(
                    adapter.num_dims,
                    popsize=popsize,
                    sigma=0.65,
                    init_mean=adapter.initial_params(),
                    seed=seed,
                )
                for _ in range(generations):
                    sol = es.ask()
                    fit = adapter.evaluate(env, sol)
                    es.tell(sol, fit)
                    mx.eval(es.best_fitness)
                    curve.append(round(float(es.best_fitness.item()), 3))
                    total_evals += popsize
                champion = adapter.decode(es.best_params, name=f"{base_creature.name}_gpu")
                best_fit = float(es.best_fitness.item())

            elif method == "cppn":
                cppn_enc = CPPNSodaracer(cols=4, rows=2)
                neat = cppn_enc.make_neat(popsize=popsize, seed=seed)
                best_fit = -1e9
                champion = base_creature.clone(name="cppn_champion")
                for _ in range(generations):
                    batch = neat.ask()
                    creatures = cppn_enc.decode_batch(batch)
                    fits = env.evaluate(creatures)
                    mx.eval(fits)
                    neat.tell(fits)
                    f_np = np.asarray(fits, dtype=np.float32)
                    idx = int(np.argmax(f_np))
                    if float(f_np[idx]) > best_fit:
                        best_fit = float(f_np[idx])
                        champion = creatures[idx].clone(name=f"cppn_{track}")
                    curve.append(round(best_fit, 3))
                    total_evals += popsize

            elif method == "structural":
                evolver = SodaraceMorphologyEvolver(
                    env,
                    popsize=popsize,
                    seed_creatures=[base_creature],
                    max_masses=14,
                    seed=seed,
                )
                for _ in range(generations):
                    rec = evolver.step()
                    curve.append(round(float(rec["best_fitness"]), 3))
                    total_evals += popsize
                champion = evolver.best_creature.clone(name=f"evolved_{track}")
                best_fit = float(evolver.best_fitness)

            else:
                raise ValueError(f"Unknown evolution method '{method}'")

            elapsed = max(1e-6, time.perf_counter() - t0)
            steps_per_sec = (total_evals * cfg.max_steps) / elapsed

        return {
            "method": method,
            "track": track,
            "best_fitness": round(best_fit, 3),
            "curve": curve,
            "elapsed_ms": round(elapsed * 1000.0, 1),
            "total_evals": total_evals,
            "throughput_msteps_s": round(steps_per_sec / 1e6, 2),
            "creature": champion.to_dict(),
        }

    def run_invention(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run Tabula-Rasa De Novo Hardware Invention (MAP-Elites over variable topologies)."""
        challenge = str(payload.get("challenge", "chasm"))
        generations = int(np.clip(int(payload.get("generations", 40)), 6, 140))
        batch_size = int(np.clip(int(payload.get("batch_size", 128)), 24, 384))
        seed = int(payload.get("seed", int(time.time()) % 100000))
        max_steps = int(np.clip(int(payload.get("max_steps", 480)), 180, 900))

        env = make_challenge_env(challenge, max_steps=max_steps)
        lab = SodaraceInventionLab(
            challenge,
            env=env,
            grid_shape=(6, 6),
            batch_size=batch_size,
            seed=seed,
        )
        with self._lock:
            stats = lab.run(generations=generations)

        patents = [p.to_summary_dict() for p in lab.archive.values()]
        patents.sort(key=lambda d: d["fitness"], reverse=True)
        return {
            "challenge": challenge,
            "track": env.terrain.name,
            "config": _config_to_dict(env.config),
            "grid_shape": [lab.grid_h, lab.grid_w],
            "filled_niches": stats["filled_niches"],
            "total_niches": stats["total_niches"],
            "elapsed_ms": round(stats["elapsed_s"] * 1000.0, 1),
            "total_evals": stats["total_evals"],
            "throughput_msteps_s": round(stats["throughput_msteps_s"], 2),
            "best_fitness": round(stats["best_fitness"], 3),
            "best_archetype": stats["best_archetype"],
            "curve": [round(float(h["best_fitness"]), 3) for h in lab.history],
            "patents": patents,
        }

    def create_server(self, host: str = "127.0.0.1", port: int = 8766) -> ThreadingHTTPServer:
        studio = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, code: int, obj: Any) -> None:
                self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    if parsed.path in ("/", "/index.html"):
                        self._send(200, _STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    elif parsed.path == "/api/state":
                        self._send_json(200, studio.get_initial_state())
                    elif parsed.path == "/api/track":
                        name = qs.get("name", ["flat"])[0]
                        course_len = float(qs.get("course_len", ["30.0"])[0])
                        seed = int(qs.get("seed", ["0"])[0])
                        self._send_json(200, studio.get_track(name, course_len=course_len, seed=seed))
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                try:
                    payload = self._read_json()
                    if parsed.path == "/api/race":
                        self._send_json(200, studio.run_race(payload))
                    elif parsed.path == "/api/evolve":
                        self._send_json(200, studio.run_evolution(payload))
                    elif parsed.path == "/api/invent":
                        self._send_json(200, studio.run_invention(payload))
                    elif parsed.path == "/api/xml/export":
                        c = SodaraceCreature.from_dict(payload["creature"])
                        cfg = _config_from_dict(payload.get("config"))
                        mode = str(payload.get("coordinate_mode", "sodaconstructor"))
                        self._send_json(200, {"xml": c.to_xml(cfg, coordinate_mode=mode)})
                    elif parsed.path == "/api/xml/import":
                        xml_str = str(payload["xml"])
                        c, cfg = SodaraceCreature.from_xml_with_config(xml_str)
                        self._send_json(200, {"creature": c.to_dict(), "config": _config_to_dict(cfg)})
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})

        return ThreadingHTTPServer((host, int(port)), Handler)

    def launch(self, *, host: str = "127.0.0.1", port: int = 8766, open_browser: bool = True) -> None:
        """Start the interactive Sodarace Studio web server."""
        server = self.create_server(host=host, port=port)
        url = f"http://{host}:{server.server_port}/"
        print(f"MANE Sodarace Studio running at {url} (Device: {mx.default_device()})")
        print("Press Ctrl+C to stop.")
        if open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


# ============================================================================
# Self-Contained Interactive HTML5 Canvas SodaConstructor + Sodarace Studio
# ============================================================================

_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MANE Sodarace Studio — SodaConstructor & Metal GPU Evolution</title>
<style>
  :root {
    --bg: #0b101b;
    --panel: #121a2b;
    --panel-alt: #18233a;
    --border: #263552;
    --text: #e6eefc;
    --muted: #8ea2c8;
    --accent: #38bdf8;
    --accent2: #f472b6;
    --good: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: 0.3px; }
  .badge {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .mode-tabs { display: flex; gap: 6px; background: var(--bg); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
  .mode-tabs button {
    border: none; background: transparent; color: var(--muted); padding: 6px 14px;
    border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 13px; transition: 0.15s;
  }
  .mode-tabs button.active { background: var(--accent); color: #051222; }
  main { flex: 1; display: grid; grid-template-columns: 290px 1fr 295px; min-height: 0; }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }
  aside.right { border-right: none; border-left: 1px solid var(--border); }
  .card {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .card h3 {
    margin: 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.9px;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  button.btn {
    background: #1f2e4a; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: 0.12s; flex: 1; min-width: 60px;
  }
  button.btn:hover { border-color: var(--accent); background: #26395c; }
  button.btn.active { background: var(--accent); color: #051222; border-color: var(--accent); }
  button.btn.primary { background: linear-gradient(135deg, #0ea5e9, #6366f1); border-color: transparent; color: #fff; }
  button.btn.primary:hover { filter: brightness(1.1); }
  button.btn.danger { background: rgba(248, 113, 113, 0.15); border-color: rgba(248, 113, 113, 0.4); color: var(--danger); }
  select, input[type="text"], input[type="number"], textarea {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font-size: 12px;
  }
  .slider-row { display: flex; flex-direction: column; gap: 2px; font-size: 12px; }
  .slider-row label { display: flex; justify-content: space-between; color: var(--muted); }
  .slider-row label span { color: var(--text); font-variant-numeric: tabular-nums; font-weight: 600; }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .stage-wrap {
    position: relative; display: flex; flex-direction: column; min-width: 0; background: #070b13;
  }
  #simCanvas { flex: 1; width: 100%; height: 100%; display: block; cursor: crosshair; }
  .wave-bar {
    height: 76px; background: var(--panel); border-top: 1px solid var(--border);
    display: flex; align-items: center; gap: 12px; padding: 6px 14px;
  }
  #waveCanvas { flex: 1; height: 60px; background: #090e19; border: 1px solid var(--border); border-radius: 8px; }
  .hud {
    position: absolute; top: 12px; left: 12px; right: 12px; pointer-events: none;
    display: flex; justify-content: space-between; gap: 10px;
  }
  .hud-pill {
    background: rgba(11, 16, 27, 0.82); backdrop-filter: blur(6px);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px;
    font-size: 12px; font-variant-numeric: tabular-nums; color: var(--text);
  }
  .racer-list { display: flex; flex-direction: column; gap: 5px; max-height: 185px; overflow-y: auto; }
  .racer-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    font-size: 12px; padding: 5px 8px; border-radius: 6px; background: rgba(11, 16, 27, 0.65);
    border: 1px solid var(--border);
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .evo-log { font-size: 11px; color: var(--muted); line-height: 1.45; }
  .evo-log b { color: var(--good); }
  #evoSpark { width: 100%; height: 64px; background: #090e19; border: 1px solid var(--border); border-radius: 6px; }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(4, 7, 14, 0.78); display: none;
    align-items: center; justify-content: center; z-index: 50;
  }
  .modal {
    width: min(680px, 92vw); background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 10px;
  }
  .modal textarea { height: 280px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .hint { font-size: 11px; color: var(--muted); line-height: 1.4; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>MANE Sodarace Studio</span>
    <span class="badge" id="deviceBadge">Metal GPU</span>
  </div>
  <div class="mode-tabs">
    <button id="tabConstruct" class="active" onclick="setMode('construct')">Construct</button>
    <button id="tabSimulate" onclick="setMode('simulate')">Simulate</button>
    <button id="tabRace" onclick="setMode('race')">Race</button>
  </div>
  <div class="btn-row" style="flex:0 0 auto;">
    <button class="btn" onclick="openXmlModal()">XML / JSON</button>
    <button class="btn primary" onclick="resetSimulation()">Reset</button>
  </div>
</header>

<main>
  <!-- Left Sidebar: Constructor & Presets -->
  <aside>
    <div class="card">
      <h3>Creature & Presets</h3>
      <select id="presetSelect" onchange="loadSelectedPreset()"></select>
      <div class="btn-row">
        <button class="btn" onclick="flipCreature()">Mirror</button>
        <button class="btn" onclick="centerCreature()">Ground</button>
        <button class="btn" onclick="undoEdit()">Undo</button>
        <button class="btn danger" onclick="clearCreature()">Clear</button>
      </div>
      <div class="hint" id="creatureStats">Masses: 0 | Springs: 0 | Muscles: 0</div>
    </div>

    <div class="card" id="constructToolsCard">
      <h3>Construct Tools</h3>
      <div class="btn-row">
        <button class="btn active" id="toolMass" onclick="setTool('mass')">+ Mass</button>
        <button class="btn" id="toolFixed" onclick="setTool('fixed')">+ Fixed</button>
      </div>
      <div class="btn-row">
        <button class="btn" id="toolSpring" onclick="setTool('spring')">Spring</button>
        <button class="btn" id="toolMuscle" onclick="setTool('muscle')">Muscle</button>
      </div>
      <div class="btn-row">
        <button class="btn" id="toolSelect" onclick="setTool('select')">Inspect</button>
        <button class="btn danger" id="toolDelete" onclick="setTool('delete')">Delete</button>
      </div>
      <div class="hint">
        Click empty space to place masses. Drag between two masses to connect springs/muscles.
        In <b>Simulate</b> mode, drag any mass to lift &amp; fling!
      </div>
    </div>

    <div class="card" id="inspectorCard">
      <h3>Selected Edge <span id="selEdgeLabel">None</span></h3>
      <div class="btn-row">
        <button class="btn" id="btnToggleMuscle" onclick="toggleSelectedMuscle()">Toggle Muscle</button>
      </div>
      <div class="slider-row">
        <label>Amplitude <span id="valSelAmp">0.25</span></label>
        <input type="range" id="selAmp" min="-0.60" max="0.60" step="0.01" value="0.25" oninput="updateSelectedEdge()" />
      </div>
      <div class="slider-row">
        <label>Phase (deg) <span id="valSelPhase">0°</span></label>
        <input type="range" id="selPhase" min="0" max="360" step="1" value="0" oninput="updateSelectedEdge()" />
      </div>
      <div class="slider-row">
        <label>Stiffness Scale <span id="valSelK">1.00</span></label>
        <input type="range" id="selK" min="0.3" max="3.0" step="0.05" value="1.0" oninput="updateSelectedEdge()" />
      </div>
    </div>

    <div class="card">
      <h3>Track &amp; Arena</h3>
      <select id="trackSelect" onchange="loadTrack(this.value)"></select>
      <div class="slider-row">
        <label>Track Length <span id="valCourseLen">30m</span></label>
        <input type="range" id="courseLen" min="15" max="60" step="5" value="30" onchange="loadTrack(document.getElementById('trackSelect').value)" />
      </div>
      <div class="btn-row">
        <button class="btn" onclick="camFollow = !camFollow; updateHud();">Toggle Cam Follow</button>
      </div>
    </div>
  </aside>

  <!-- Center Canvas + SodaConstructor Wave Bar -->
  <section class="stage-wrap">
    <div class="hud">
      <div class="hud-pill" id="hudLeft">Mode: Construct</div>
      <div class="hud-pill" id="hudRight">t = 0.00s | Dist = 0.00m</div>
    </div>
    <canvas id="simCanvas"></canvas>
    <div class="wave-bar">
      <div class="btn-row" style="flex:0 0 215px;">
        <button class="btn" id="btnWaveRev" onclick="setWaveDir(-1)">&laquo; Rev</button>
        <button class="btn" id="btnWavePause" onclick="setWaveDir(0)">|| Pause</button>
        <button class="btn active" id="btnWaveFwd" onclick="setWaveDir(1)">Fwd &raquo;</button>
      </div>
      <canvas id="waveCanvas"></canvas>
    </div>
  </section>

  <!-- Right Sidebar: Physics Deck + Race + Metal GPU Evolution -->
  <aside class="right">
    <div class="card">
      <h3>SodaConstructor Physics</h3>
      <div class="slider-row">
        <label>Gravity <span id="valGravity">9.8</span></label>
        <input type="range" id="slGravity" min="0" max="24" step="0.2" value="9.8" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Air Friction <span id="valAir">0.35</span></label>
        <input type="range" id="slAir" min="0" max="2.5" step="0.05" value="0.35" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Springiness (k) <span id="valSpringK">140</span></label>
        <input type="range" id="slSpringK" min="30" max="320" step="5" value="140" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Wave Speed <span id="valWaveSpeed">5.0</span></label>
        <input type="range" id="slWaveSpeed" min="0" max="14" step="0.2" value="5.0" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Wave Amplitude <span id="valWaveAmp">1.00</span></label>
        <input type="range" id="slWaveAmp" min="0" max="1.6" step="0.05" value="1.0" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Ground Friction <span id="valSurfFric">0.85</span></label>
        <input type="range" id="slSurfFric" min="0" max="2.2" step="0.05" value="0.85" oninput="syncPhysicsFromUI()" />
      </div>
      <div class="slider-row">
        <label>Ground Bounce <span id="valSurfRest">0.15</span></label>
        <input type="range" id="slSurfRest" min="0" max="0.9" step="0.05" value="0.15" oninput="syncPhysicsFromUI()" />
      </div>
    </div>

    <div class="card">
      <h3>Metal GPU Evolution Lab</h3>
      <select id="evoMethod">
        <option value="cmaes_muscles">CMA-ES Muscle Waves</option>
        <option value="cmaes_morph">CMA-ES Muscles + Morphology</option>
        <option value="cppn">CPPN-NEAT Indirect Morphology</option>
        <option value="structural">Open-Ended Structural Evolution</option>
      </select>
      <div class="btn-row">
        <div style="flex:1">
          <div class="hint">Generations</div>
          <input type="number" id="evoGens" value="35" min="5" max="120" />
        </div>
        <div style="flex:1">
          <div class="hint">Popsize</div>
          <input type="number" id="evoPop" value="128" min="16" max="512" />
        </div>
      </div>
      <button class="btn primary" id="btnEvolve" onclick="runGpuEvolution()">Evolve on Metal GPU</button>
      <canvas id="evoSpark"></canvas>
      <div class="evo-log" id="evoLog">Click <b>Evolve on Metal GPU</b> to breed a champion for the active track.</div>
    </div>

    <div class="card">
      <h3>De Novo Hardware Invention Lab</h3>
      <select id="invChallenge">
        <option value="chasm">Chasm Crosser (Vault Bottomless Pit)</option>
        <option value="ice">Ice Ratchet (Low Friction mu=0.06)</option>
        <option value="catapult">Ballistic Launcher (Airborne Jump)</option>
        <option value="cliff">Cliff Climber (0.42m Steep Ledges)</option>
        <option value="tunnel">Cave Crawler (1.65m Low Ceiling)</option>
        <option value="agility">All-Terrain Adaptor</option>
      </select>
      <button class="btn primary" id="btnInvent" onclick="runDeNovoInvention()">Invent From Scratch (Zero Templates)</button>
      <div id="invGrid" style="display:grid;grid-template-columns:repeat(6,1fr);gap:3px;min-height:112px;background:#090e19;padding:4px;border:1px solid var(--border);border-radius:6px;"></div>
      <div class="evo-log" id="invLog">Starts from bare 3-mass triangles. Click any glowing cell to inspect &amp; test an AI-invented technology.</div>
    </div>

    <div class="card">
      <h3>Race Lineup &amp; Leaderboard</h3>
      <div class="racer-list" id="racerList"></div>
      <div class="btn-row">
        <button class="btn primary" onclick="startMultiRace()">Start Race</button>
        <button class="btn" onclick="verifyRaceOnGpu()">GPU Official</button>
      </div>
    </div>
  </aside>
</main>

<!-- Classic SodaConstructor XML / JSON Modal -->
<div class="modal-bg" id="xmlModal">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <b>Classic SodaConstructor XML / JSON</b>
      <button class="btn" style="flex:0 0 auto;" onclick="closeXmlModal()">Close</button>
    </div>
    <div class="btn-row">
      <button class="btn" onclick="exportXmlToBox('sodaconstructor')">Export Classic XML</button>
      <button class="btn" onclick="exportJsonToBox()">Export JSON</button>
      <button class="btn primary" onclick="importFromBox()">Import into Editor</button>
    </div>
    <textarea id="xmlBox" spellcheck="false"></textarea>
  </div>
</div>

<script>
const COLORS = ["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185", "#2dd4bf", "#f97316"];
let mode = "construct";
let tool = "mass";
let waveDir = 1;
let camFollow = true;

let presets = {};
let track = null;
let creature = { name: "daintywalker", masses: [], springs: [] };
let undoStack = [];
let selectedEdge = -1;

let cfg = {
  gravity: 9.8, air_damping: 0.35, spring_k: 140.0, spring_damping: 3.2,
  wave_speed: 5.0, wave_amplitude: 1.0, wave_phase: 0.0,
  surface_friction: 0.85, surface_restitution: 0.15, dt: 1/60, substeps: 4
};

// Live runtime simulation state (supports 1 creature in Simulate or N racers in Race!)
let simBodies = [];
let raceRoster = []; // [{name, creature, enabled, color}]
let simTime = 0.0;
let waveTheta = 0.0;
let camX = 0.0, camY = 1.6, zoom = 115.0;

// Mouse interaction state
let dragStartNode = -1;
let dragGrabBody = -1, dragGrabNode = -1;
let mouseWorld = { x: 0, y: 0 };
let isMouseDown = false;

const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");
const waveCanvas = document.getElementById("waveCanvas");
const wctx = waveCanvas.getContext("2d");

function cloneObj(o) { return JSON.parse(JSON.stringify(o)); }

async function init() {
  const res = await fetch("/api/state");
  const st = await res.json();
  document.getElementById("deviceBadge").textContent = st.device;
  presets = st.presets;
  Object.assign(cfg, st.config);

  const pSel = document.getElementById("presetSelect");
  st.preset_names.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n; opt.textContent = n;
    pSel.appendChild(opt);
  });
  pSel.value = st.default_preset;

  const tSel = document.getElementById("trackSelect");
  st.tracks.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n; opt.textContent = n;
    tSel.appendChild(opt);
  });
  tSel.value = st.default_track;

  // Seed default race roster with presets
  raceRoster = st.preset_names.map((n, i) => ({
    name: n,
    creature: cloneObj(presets[n]),
    enabled: i < 4,
    color: COLORS[i % COLORS.length]
  }));

  creature = cloneObj(presets[st.default_preset]);
  await loadTrack(st.default_track);
  syncUIFromPhysics();
  refreshCreatureStats();
  renderRoster();
  resizeCanvases();
  window.addEventListener("resize", resizeCanvases);
  requestAnimationFrame(loop);
}

function resizeCanvases() {
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = Math.max(300, Math.floor(rect.width * devicePixelRatio));
  canvas.height = Math.max(200, Math.floor((rect.height - 76) * devicePixelRatio));
  const wRect = waveCanvas.getBoundingClientRect();
  waveCanvas.width = Math.max(150, Math.floor(wRect.width * devicePixelRatio));
  waveCanvas.height = Math.max(40, Math.floor(wRect.height * devicePixelRatio));
}

async function loadTrack(name) {
  const clen = parseFloat(document.getElementById("courseLen").value);
  document.getElementById("valCourseLen").textContent = `${clen}m`;
  const res = await fetch(`/api/track?name=${encodeURIComponent(name)}&course_len=${clen}`);
  track = await res.json();
  resetSimulation();
}

function loadSelectedPreset() {
  pushUndo();
  const n = document.getElementById("presetSelect").value;
  creature = cloneObj(presets[n]);
  selectedEdge = -1;
  refreshCreatureStats();
  resetSimulation();
}

function pushUndo() {
  undoStack.push(cloneObj(creature));
  if (undoStack.length > 30) undoStack.shift();
}
function undoEdit() {
  if (!undoStack.length) return;
  creature = undoStack.pop();
  selectedEdge = -1;
  refreshCreatureStats();
  if (mode !== "construct") resetSimulation();
}
function clearCreature() {
  pushUndo();
  creature = { name: "custom", masses: [], springs: [] };
  selectedEdge = -1;
  refreshCreatureStats();
  resetSimulation();
}
function flipCreature() {
  pushUndo();
  if (!creature.masses.length) return;
  const cx = creature.masses.reduce((a, m) => a + m.x, 0) / creature.masses.length;
  creature.masses.forEach(m => m.x = 2 * cx - m.x);
  resetSimulation();
}
function centerCreature() {
  pushUndo();
  if (!creature.masses.length) return;
  const cx = creature.masses.reduce((a, m) => a + m.x, 0) / creature.masses.length;
  const minY = Math.min(...creature.masses.map(m => m.y));
  creature.masses.forEach(m => { m.x -= cx; m.y -= minY; });
  resetSimulation();
}

function refreshCreatureStats() {
  const nm = creature.masses.length;
  const ns = creature.springs.length;
  const nmusc = creature.springs.filter(s => s.is_muscle).length;
  document.getElementById("creatureStats").textContent = `Masses: ${nm} | Springs: ${ns} | Muscles: ${nmusc}`;
  updateInspectorUI();
}

function setMode(m) {
  mode = m;
  ["Construct", "Simulate", "Race"].forEach(k => {
    document.getElementById("tab" + k).classList.toggle("active", k.toLowerCase() === m);
  });
  document.getElementById("constructToolsCard").style.opacity = (m === "construct") ? "1" : "0.45";
  resetSimulation();
}

function setTool(t) {
  tool = t;
  ["Mass", "Fixed", "Spring", "Muscle", "Select", "Delete"].forEach(k => {
    document.getElementById("tool" + k).classList.toggle("active", k.toLowerCase() === t);
  });
}

function setWaveDir(d) {
  waveDir = d;
  document.getElementById("btnWaveRev").classList.toggle("active", d === -1);
  document.getElementById("btnWavePause").classList.toggle("active", d === 0);
  document.getElementById("btnWaveFwd").classList.toggle("active", d === 1);
}

function syncPhysicsFromUI() {
  cfg.gravity = parseFloat(document.getElementById("slGravity").value);
  cfg.air_damping = parseFloat(document.getElementById("slAir").value);
  cfg.spring_k = parseFloat(document.getElementById("slSpringK").value);
  cfg.wave_speed = parseFloat(document.getElementById("slWaveSpeed").value);
  cfg.wave_amplitude = parseFloat(document.getElementById("slWaveAmp").value);
  cfg.surface_friction = parseFloat(document.getElementById("slSurfFric").value);
  cfg.surface_restitution = parseFloat(document.getElementById("slSurfRest").value);
  document.getElementById("valGravity").textContent = cfg.gravity.toFixed(1);
  document.getElementById("valAir").textContent = cfg.air_damping.toFixed(2);
  document.getElementById("valSpringK").textContent = Math.round(cfg.spring_k);
  document.getElementById("valWaveSpeed").textContent = cfg.wave_speed.toFixed(1);
  document.getElementById("valWaveAmp").textContent = cfg.wave_amplitude.toFixed(2);
  document.getElementById("valSurfFric").textContent = cfg.surface_friction.toFixed(2);
  document.getElementById("valSurfRest").textContent = cfg.surface_restitution.toFixed(2);
}

function syncUIFromPhysics() {
  document.getElementById("slGravity").value = cfg.gravity;
  document.getElementById("slAir").value = cfg.air_damping;
  document.getElementById("slSpringK").value = cfg.spring_k;
  document.getElementById("slWaveSpeed").value = Math.abs(cfg.wave_speed);
  document.getElementById("slWaveAmp").value = cfg.wave_amplitude;
  document.getElementById("slSurfFric").value = cfg.surface_friction;
  document.getElementById("slSurfRest").value = cfg.surface_restitution;
  syncPhysicsFromUI();
}

function sampleTerrain(x) {
  if (!track) return { h: 0, slope: 0, pit: false };
  const n = track.heights.length;
  const invDx = 1.0 / track.dx;
  let f = (x - track.x_start) * invDx;
  let idx = Math.floor(f);
  if (idx < 0) { idx = 0; f = 0; }
  else if (idx >= n - 1) { idx = n - 2; f = idx + 1; }
  const frac = Math.max(0, Math.min(1, f - idx));
  const h0 = track.heights[idx], h1 = track.heights[idx + 1];
  const pit = (track.pit_mask[idx] > 0.5 && track.pit_mask[idx + 1] > 0.5);
  return { h: h0 + frac * (h1 - h0), slope: (h1 - h0) * invDx, pit };
}

function buildSimBody(c, color) {
  const M = c.masses.length;
  const px = new Float32Array(M), py = new Float32Array(M);
  const vx = new Float32Array(M), vy = new Float32Array(M);
  const fx = new Float32Array(M), fy = new Float32Array(M);
  const mw = new Float32Array(M), invM = new Float32Array(M), fixed = new Uint8Array(M);
  let anyFixed = false, totalMass = 0;
  for (let i = 0; i < M; i++) {
    px[i] = c.masses[i].x; py[i] = c.masses[i].y;
    mw[i] = Math.max(0.05, c.masses[i].mass || 1.0);
    fixed[i] = c.masses[i].fixed ? 1 : 0;
    invM[i] = fixed[i] ? 0 : 1.0 / mw[i];
    if (fixed[i]) anyFixed = true;
    totalMass += mw[i];
  }
  if (!anyFixed && M > 0) {
    let minGap = 1e9;
    for (let i = 0; i < M; i++) {
      const t = sampleTerrain(px[i]);
      minGap = Math.min(minGap, py[i] - t.h);
    }
    const shift = 0.02 - minGap;
    for (let i = 0; i < M; i++) py[i] += shift;
  }
  let startX = 0;
  for (let i = 0; i < M; i++) startX += mw[i] * px[i];
  startX = M > 0 ? startX / Math.max(1e-6, totalMass) : 0;

  return {
    name: c.name, color, springs: c.springs, M, px, py, vx, vy, fx, fy, mw, invM, fixed,
    totalMass: Math.max(1e-6, totalMass), startX, comX: startX, comY: 0.5,
    trail: [], finishTime: null
  };
}

function resetSimulation() {
  simTime = 0.0;
  waveTheta = cfg.wave_phase || 0.0;
  camX = 0.0; camY = 1.4;
  if (mode === "race") {
    const active = raceRoster.filter(r => r.enabled && r.creature.masses.length > 0);
    simBodies = active.map(r => buildSimBody(r.creature, r.color));
    if (!simBodies.length && creature.masses.length > 0) {
      simBodies = [buildSimBody(creature, COLORS[0])];
    }
  } else {
    simBodies = creature.masses.length > 0 ? [buildSimBody(creature, COLORS[0])] : [];
  }
  updateHud();
}

function startMultiRace() {
  // Ensure current editor creature is also available in roster
  const customIdx = raceRoster.findIndex(r => r.name === "Editor: " + creature.name);
  if (creature.masses.length > 0) {
    if (customIdx >= 0) {
      raceRoster[customIdx].creature = cloneObj(creature);
      raceRoster[customIdx].enabled = true;
    } else if (!presets[creature.name]) {
      raceRoster.unshift({ name: creature.name, creature: cloneObj(creature), enabled: true, color: "#ffffff" });
    }
  }
  setMode("race");
  renderRoster();
}

function stepPhysics(dt) {
  const substeps = cfg.substeps || 4;
  const dtSub = dt / substeps;
  const airDecay = Math.max(0, 1.0 - cfg.air_damping * dtSub);
  const restDrag = Math.max(0, 1.0 - cfg.surface_friction * 6.0 * dtSub);
  const touchDrag = Math.max(0, 1.0 - cfg.surface_friction * 4.0 * dtSub);
  const omega = cfg.wave_speed * waveDir;

  for (let sub = 0; sub < substeps; sub++) {
    waveTheta += omega * dtSub;
    for (let bIdx = 0; bIdx < simBodies.length; bIdx++) {
      const b = simBodies[bIdx];
      const { M, px, py, vx, vy, fx, fy, invM, fixed, springs } = b;
      fx.fill(0); fy.fill(0);

      for (let s = 0; s < springs.length; s++) {
        const sp = springs[s];
        const a = sp.a, c = sp.b;
        if (a < 0 || a >= M || c < 0 || c >= M || a === c) continue;
        const l0 = Math.max(0.05, sp.rest_length || 0.5);
        let lTgt = l0;
        if (sp.is_muscle) {
          const amp = Math.max(-0.75, Math.min(0.75, sp.amplitude || 0));
          lTgt = Math.max(0.15 * l0, l0 * (1.0 + cfg.wave_amplitude * amp * Math.sin(waveTheta + (sp.phase || 0))));
        }
        const dx = px[c] - px[a], dy = py[c] - py[a];
        const dist = Math.sqrt(dx * dx + dy * dy + 1e-8);
        const ux = dx / dist, uy = dy / dist;
        const vRel = (vx[c] - vx[a]) * ux + (vy[c] - vy[a]) * uy;
        const ks = cfg.spring_k * Math.max(0.05, Math.min(10.0, sp.k_scale || 1.0));
        const fMag = Math.max(-2000, Math.min(2000, ks * (dist - lTgt) + cfg.spring_damping * vRel));
        fx[a] += fMag * ux; fy[a] += fMag * uy;
        fx[c] -= fMag * ux; fy[c] -= fMag * uy;
      }

      // Mouse drag spring in Simulate mode!
      if (bIdx === dragGrabBody && dragGrabNode >= 0 && dragGrabNode < M) {
        const g = dragGrabNode;
        fx[g] += (mouseWorld.x - px[g]) * 380.0 - vx[g] * 18.0;
        fy[g] += (mouseWorld.y - py[g]) * 380.0 - vy[g] * 18.0;
      }

      for (let i = 0; i < M; i++) {
        if (fixed[i]) { vx[i] = 0; vy[i] = 0; continue; }
        let nvx = Math.max(-30, Math.min(30, (vx[i] + fx[i] * invM[i] * dtSub) * airDecay));
        let nvy = Math.max(-30, Math.min(30, (vy[i] + (fy[i] * invM[i] - cfg.gravity) * dtSub) * airDecay));
        let npx = px[i] + nvx * dtSub;
        let npy = py[i] + nvy * dtSub;

        const tr = sampleTerrain(npx);
        if (!tr.pit && npy < tr.h) {
          if (tr.h - npy > 0.24) {
            npx = px[i];
            nvx = -cfg.surface_restitution * nvx;
          } else {
            const invN = 1.0 / Math.sqrt(1.0 + tr.slope * tr.slope);
            const nx = -tr.slope * invN, ny = invN;
            const tx = ny, ty = -nx;
            const pen = (tr.h - npy) * ny;
            npx += nx * pen; npy += ny * pen;
            const vn = nvx * nx + nvy * ny;
            let vt = nvx * tx + nvy * ty;
            if (vn < 0) {
              const e = (-vn > 0.35) ? cfg.surface_restitution : 0.0;
              const vnNew = -e * vn;
              const jn = -(1.0 + e) * vn;
              const maxJt = cfg.surface_friction * jn;
              let vtNew = 0.0;
              if (Math.abs(vt) > maxJt) vtNew = vt - Math.sign(vt) * maxJt;
              if (vnNew === 0) vtNew *= restDrag;
              nvx = vnNew * nx + vtNew * tx;
              nvy = vnNew * ny + vtNew * ty;
            } else {
              vt *= touchDrag;
              nvx = vn * nx + vt * tx;
              nvy = vn * ny + vt * ty;
            }
          }
        }
        if (track && track.use_walls) {
          if (npx < track.wall_x_min) { npx = track.wall_x_min; if (nvx < 0) nvx = -cfg.surface_restitution * nvx; }
          if (npx > track.wall_x_max) { npx = track.wall_x_max; if (nvx > 0) nvx = -cfg.surface_restitution * nvx; }
        }
        if (track && track.use_ceiling && npy > track.ceiling_y) {
          npy = track.ceiling_y; if (nvy > 0) nvy = -cfg.surface_restitution * nvy;
        }
        if (npy < -12) { npy = -12; nvx *= 0.5; nvy = 0; }
        px[i] = npx; py[i] = npy; vx[i] = nvx; vy[i] = nvy;
      }
    }
  }

  simTime += dt;
  for (const b of simBodies) {
    let cx = 0, cy = 0;
    for (let i = 0; i < b.M; i++) { cx += b.mw[i] * b.px[i]; cy += b.mw[i] * b.py[i]; }
    b.comX = cx / b.totalMass; b.comY = cy / b.totalMass;
    if (b.trail.length === 0 || Math.hypot(b.comX - b.trail[b.trail.length - 1][0], b.comY - b.trail[b.trail.length - 1][1]) > 0.08) {
      b.trail.push([b.comX, b.comY]);
      if (b.trail.length > 260) b.trail.shift();
    }
    if (b.finishTime === null && track && b.comX >= track.finish_x) {
      b.finishTime = simTime;
    }
  }
}

function worldToScreen(wx, wy) {
  const w = canvas.width, h = canvas.height;
  return [w * 0.42 + (wx - camX) * zoom * devicePixelRatio, h * 0.72 - (wy - camY) * zoom * devicePixelRatio];
}
function screenToWorld(sx, sy) {
  const rect = canvas.getBoundingClientRect();
  const x = (sx - rect.left) * devicePixelRatio;
  const y = (sy - rect.top) * devicePixelRatio;
  return {
    x: camX + (x - canvas.width * 0.42) / (zoom * devicePixelRatio),
    y: camY - (y - canvas.height * 0.72) / (zoom * devicePixelRatio)
  };
}

function drawScene() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Background grid
  const stepM = 1.0;
  const minX = Math.floor(camX - w / (zoom * devicePixelRatio));
  const maxX = Math.ceil(camX + w / (zoom * devicePixelRatio));
  ctx.strokeStyle = "rgba(38, 53, 82, 0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let gx = minX; gx <= maxX; gx += stepM) {
    const [sx] = worldToScreen(gx, 0);
    ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
  }
  for (let gy = -2; gy <= 10; gy += stepM) {
    const [, sy] = worldToScreen(0, gy);
    ctx.moveTo(0, sy); ctx.lineTo(w, sy);
  }
  ctx.stroke();

  // Distance markers along ground
  ctx.fillStyle = "rgba(142, 162, 200, 0.55)";
  ctx.font = `${11 * devicePixelRatio}px ui-monospace, monospace`;
  for (let gx = Math.floor(minX / 2) * 2; gx <= maxX; gx += 2) {
    const tr = sampleTerrain(gx);
    const [sx, sy] = worldToScreen(gx, tr.h);
    ctx.fillText(`${gx}m`, sx + 3 * devicePixelRatio, sy + 15 * devicePixelRatio);
  }

  // Terrain fill & surface stroke (with bottomless chasm gaps & ceiling support)
  if (track) {
    // Draw solid terrain segments separated by pits
    let segStart = -1;
    const drawSolidSeg = (i0, i1) => {
      if (i1 <= i0) return;
      ctx.beginPath();
      const [sx0] = worldToScreen(track.x_start + i0 * track.dx, track.heights[i0]);
      ctx.moveTo(sx0, h);
      for (let i = i0; i <= i1; i++) {
        const [sx, sy] = worldToScreen(track.x_start + i * track.dx, track.heights[i]);
        ctx.lineTo(sx, sy);
      }
      const [sx1] = worldToScreen(track.x_start + i1 * track.dx, track.heights[i1]);
      ctx.lineTo(sx1, h); ctx.closePath();
      const grad = ctx.createLinearGradient(0, h * 0.5, 0, h);
      grad.addColorStop(0, track.name === "ice" ? "rgba(56, 189, 248, 0.45)" : "rgba(30, 58, 95, 0.72)");
      grad.addColorStop(1, "rgba(11, 18, 32, 0.96)");
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const [sx, sy] = worldToScreen(track.x_start + i * track.dx, track.heights[i]);
        if (i === i0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = track.name === "ice" ? "#7dd3fc" : "#38bdf8";
      ctx.lineWidth = 2.5 * devicePixelRatio;
      ctx.stroke();
    };
    for (let i = 0; i < track.heights.length; i++) {
      const isPit = track.pit_mask && track.pit_mask[i] > 0.5;
      if (!isPit && segStart < 0) segStart = i;
      else if (isPit && segStart >= 0) { drawSolidSeg(segStart, i - 1); segStart = -1; }
    }
    if (segStart >= 0) drawSolidSeg(segStart, track.heights.length - 1);

    if (track.use_ceiling) {
      const [, cy] = worldToScreen(0, track.ceiling_y);
      ctx.fillStyle = "rgba(127, 29, 29, 0.25)";
      ctx.fillRect(0, 0, w, Math.max(0, cy));
      ctx.strokeStyle = "rgba(248, 113, 113, 0.85)";
      ctx.lineWidth = 2.5 * devicePixelRatio;
      ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();
    }

    // Start & Finish flags
    const drawFlag = (fx, label, col) => {
      const tr = sampleTerrain(fx);
      const [sx, sy] = worldToScreen(fx, tr.h);
      ctx.strokeStyle = col; ctx.lineWidth = 2 * devicePixelRatio;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx, sy - 64 * devicePixelRatio); ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillRect(sx, sy - 64 * devicePixelRatio, 44 * devicePixelRatio, 18 * devicePixelRatio);
      ctx.fillStyle = "#06101f";
      ctx.font = `bold ${10 * devicePixelRatio}px sans-serif`;
      ctx.fillText(label, sx + 5 * devicePixelRatio, sy - 51 * devicePixelRatio);
    };
    drawFlag(0, "START", "#34d399");
    drawFlag(track.finish_x, "FINISH", "#fbbf24");

    if (track.use_walls) {
      ctx.strokeStyle = "rgba(248, 113, 113, 0.65)";
      ctx.lineWidth = 3 * devicePixelRatio;
      [track.wall_x_min, track.wall_x_max].forEach(wx => {
        const [sx] = worldToScreen(wx, 0);
        ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, h); ctx.stroke();
      });
    }
  }

  // Draw Creature(s)
  if (mode === "construct") {
    drawConstructCreature();
  } else {
    for (const b of simBodies) drawSimBody(b);
  }
  drawWaveOscilloscope();
}

function drawConstructCreature() {
  // Springs & muscles
  creature.springs.forEach((s, idx) => {
    const ma = creature.masses[s.a], mb = creature.masses[s.b];
    if (!ma || !mb) return;
    const [x1, y1] = worldToScreen(ma.x, ma.y);
    const [x2, y2] = worldToScreen(mb.x, mb.y);
    const isSel = idx === selectedEdge;
    ctx.strokeStyle = isSel ? "#fbbf24" : (s.is_muscle ? "#f472b6" : "#94a3b8");
    ctx.lineWidth = (isSel ? 4.5 : (s.is_muscle ? 3.2 : 2.0)) * devicePixelRatio;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  });

  // Preview edge while dragging
  if (dragStartNode >= 0 && (tool === "spring" || tool === "muscle")) {
    const ma = creature.masses[dragStartNode];
    const [x1, y1] = worldToScreen(ma.x, ma.y);
    const [x2, y2] = worldToScreen(mouseWorld.x, mouseWorld.y);
    ctx.setLineDash([6 * devicePixelRatio, 4 * devicePixelRatio]);
    ctx.strokeStyle = tool === "muscle" ? "#f472b6" : "#38bdf8";
    ctx.lineWidth = 2.5 * devicePixelRatio;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.setLineDash([]);
  }

  // Masses
  creature.masses.forEach((m, i) => {
    const [sx, sy] = worldToScreen(m.x, m.y);
    ctx.beginPath();
    ctx.arc(sx, sy, 7.5 * devicePixelRatio, 0, Math.PI * 2);
    ctx.fillStyle = m.fixed ? "#fbbf24" : "#38bdf8";
    ctx.fill();
    ctx.strokeStyle = "#06101f"; ctx.lineWidth = 2 * devicePixelRatio; ctx.stroke();
    ctx.fillStyle = "#06101f"; ctx.font = `bold ${9 * devicePixelRatio}px monospace`;
    ctx.fillText(String(i), sx - 3 * devicePixelRatio, sy + 3 * devicePixelRatio);
  });
}

function drawSimBody(b) {
  // Trail
  if (b.trail.length > 1) {
    ctx.beginPath();
    b.trail.forEach(([tx, ty], i) => {
      const [sx, sy] = worldToScreen(tx, ty);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.strokeStyle = b.color + "55";
    ctx.lineWidth = 2 * devicePixelRatio;
    ctx.stroke();
  }

  // Springs & live pulsing muscles
  for (const s of b.springs) {
    const [x1, y1] = worldToScreen(b.px[s.a], b.py[s.a]);
    const [x2, y2] = worldToScreen(b.px[s.b], b.py[s.b]);
    if (s.is_muscle) {
      const act = Math.sin(waveTheta + (s.phase || 0)) * (s.amplitude || 0);
      ctx.strokeStyle = act >= 0 ? "#38bdf8" : "#f472b6";
      ctx.lineWidth = (2.2 + Math.min(3.0, Math.abs(act) * 9.0)) * devicePixelRatio;
    } else {
      ctx.strokeStyle = mode === "race" ? (b.color + "aa") : "#94a3b8";
      ctx.lineWidth = 1.9 * devicePixelRatio;
    }
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }

  // Masses (radius scales with mass weight so AI-invented counterweights stand out!)
  for (let i = 0; i < b.M; i++) {
    const [sx, sy] = worldToScreen(b.px[i], b.py[i]);
    const r = (b.fixed[i] ? 7.2 : (3.6 + 2.4 * Math.sqrt(b.mw[i]))) * devicePixelRatio;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fillStyle = b.fixed[i] ? "#fbbf24" : b.color;
    ctx.fill();
    ctx.strokeStyle = "#06101f"; ctx.lineWidth = 1.5 * devicePixelRatio; ctx.stroke();
  }

  // Name tag above creature in race mode
  if (mode === "race") {
    const [cx, cy] = worldToScreen(b.comX, b.comY + 1.1);
    ctx.fillStyle = b.color;
    ctx.font = `bold ${11 * devicePixelRatio}px sans-serif`;
    ctx.fillText(`${b.name} (${(b.comX - b.startX).toFixed(1)}m)`, cx - 32 * devicePixelRatio, cy);
  }
}

function drawWaveOscilloscope() {
  const w = waveCanvas.width, h = waveCanvas.height;
  wctx.clearRect(0, 0, w, h);
  wctx.strokeStyle = "rgba(38, 53, 82, 0.7)";
  wctx.beginPath(); wctx.moveTo(0, h / 2); wctx.lineTo(w, h / 2); wctx.stroke();

  wctx.strokeStyle = "#38bdf8";
  wctx.lineWidth = 2 * devicePixelRatio;
  wctx.beginPath();
  for (let x = 0; x < w; x++) {
    const ang = waveTheta + (x / w) * Math.PI * 2;
    const y = h * 0.5 - Math.sin(ang) * (h * 0.36 * Math.min(1.2, cfg.wave_amplitude));
    if (x === 0) wctx.moveTo(x, y); else wctx.lineTo(x, y);
  }
  wctx.stroke();

  // Plot each muscle's phase dot on the wave
  creature.springs.forEach((s, idx) => {
    if (!s.is_muscle) return;
    const ph = ((s.phase % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
    const x = (ph / (Math.PI * 2)) * w;
    const y = h * 0.5 - Math.sin(waveTheta + ph) * (h * 0.36 * Math.min(1.2, cfg.wave_amplitude));
    wctx.beginPath();
    wctx.arc(x, y, (idx === selectedEdge ? 5.5 : 3.5) * devicePixelRatio, 0, Math.PI * 2);
    wctx.fillStyle = idx === selectedEdge ? "#fbbf24" : "#f472b6";
    wctx.fill();
  });
}

function updateHud() {
  document.getElementById("hudLeft").textContent =
    `Mode: ${mode.toUpperCase()} | Track: ${track ? track.name : "..."} | Cam Follow: ${camFollow ? "ON" : "OFF"}`;
  if (simBodies.length > 0) {
    const lead = simBodies.reduce((a, b) => ((b.comX - b.startX) > (a.comX - a.startX) ? b : a), simBodies[0]);
    const d = lead.comX - lead.startX;
    document.getElementById("hudRight").textContent =
      `t = ${simTime.toFixed(2)}s | Leader: ${lead.name} (${d.toFixed(2)}m)`;
  } else {
    document.getElementById("hudRight").textContent = `t = 0.00s | Dist = 0.00m`;
  }
}

function loop() {
  if (mode === "simulate" || mode === "race") {
    stepPhysics(1 / 60);
    if (camFollow && simBodies.length > 0) {
      const lead = simBodies.reduce((a, b) => ((b.comX - b.startX) > (a.comX - a.startX) ? b : a), simBodies[0]);
      camX += (lead.comX - camX) * 0.08;
      camY += (Math.max(1.2, lead.comY + 0.3) - camY) * 0.06;
    }
    updateHud();
  }
  drawScene();
  requestAnimationFrame(loop);
}

// ============================================================================
// Canvas Pointer Interaction (Construct Editor + Simulate Drag-and-Toss)
// ============================================================================

function findNearestNode(wx, wy, thresh = 0.22) {
  let best = -1, bestD = thresh;
  creature.masses.forEach((m, i) => {
    const d = Math.hypot(m.x - wx, m.y - wy);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

function findNearestEdge(wx, wy, thresh = 0.16) {
  let best = -1, bestD = thresh;
  creature.springs.forEach((s, i) => {
    const a = creature.masses[s.a], b = creature.masses[s.b];
    if (!a || !b) return;
    const dx = b.x - a.x, dy = b.y - a.y;
    const len2 = dx * dx + dy * dy + 1e-8;
    const u = Math.max(0, Math.min(1, ((wx - a.x) * dx + (wy - a.y) * dy) / len2));
    const d = Math.hypot(wx - (a.x + u * dx), wy - (a.y + u * dy));
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

canvas.addEventListener("mousedown", (e) => {
  isMouseDown = true;
  mouseWorld = screenToWorld(e.clientX, e.clientY);

  if (mode === "simulate" && simBodies.length > 0) {
    const b = simBodies[0];
    let best = -1, bestD = 0.35;
    for (let i = 0; i < b.M; i++) {
      const d = Math.hypot(b.px[i] - mouseWorld.x, b.py[i] - mouseWorld.y);
      if (d < bestD) { bestD = d; best = i; }
    }
    if (best >= 0) { dragGrabBody = 0; dragGrabNode = best; }
    return;
  }

  if (mode !== "construct") return;
  const hitNode = findNearestNode(mouseWorld.x, mouseWorld.y);
  const hitEdge = findNearestEdge(mouseWorld.x, mouseWorld.y);

  if (tool === "mass" || tool === "fixed") {
    if (hitNode < 0) {
      pushUndo();
      creature.masses.push({
        x: Math.round(mouseWorld.x * 100) / 100,
        y: Math.max(0, Math.round(mouseWorld.y * 100) / 100),
        mass: 1.0,
        fixed: tool === "fixed" || e.shiftKey
      });
      refreshCreatureStats();
    }
  } else if (tool === "spring" || tool === "muscle") {
    if (hitNode >= 0) dragStartNode = hitNode;
  } else if (tool === "select") {
    selectedEdge = hitEdge;
    updateInspectorUI();
  } else if (tool === "delete") {
    if (hitNode >= 0) {
      pushUndo();
      creature.masses.splice(hitNode, 1);
      creature.springs = creature.springs
        .filter(s => s.a !== hitNode && s.b !== hitNode)
        .map(s => ({ ...s, a: s.a > hitNode ? s.a - 1 : s.a, b: s.b > hitNode ? s.b - 1 : s.b }));
      selectedEdge = -1;
      refreshCreatureStats();
    } else if (hitEdge >= 0) {
      pushUndo();
      creature.springs.splice(hitEdge, 1);
      selectedEdge = -1;
      refreshCreatureStats();
    }
  }
});

canvas.addEventListener("mousemove", (e) => {
  mouseWorld = screenToWorld(e.clientX, e.clientY);
});

window.addEventListener("mouseup", () => {
  if (mode === "construct" && dragStartNode >= 0 && (tool === "spring" || tool === "muscle")) {
    const endNode = findNearestNode(mouseWorld.x, mouseWorld.y, 0.28);
    if (endNode >= 0 && endNode !== dragStartNode) {
      const dup = creature.springs.some(s => (s.a === dragStartNode && s.b === endNode) || (s.a === endNode && s.b === dragStartNode));
      if (!dup) {
        pushUndo();
        const ma = creature.masses[dragStartNode], mb = creature.masses[endNode];
        const rest = Math.max(0.05, Math.hypot(mb.x - ma.x, mb.y - ma.y));
        creature.springs.push({
          a: dragStartNode, b: endNode, rest_length: rest,
          is_muscle: tool === "muscle", amplitude: tool === "muscle" ? 0.25 : 0.0,
          phase: 0.0, k_scale: 1.0
        });
        selectedEdge = creature.springs.length - 1;
        refreshCreatureStats();
      }
    }
  }
  isMouseDown = false;
  dragStartNode = -1;
  dragGrabBody = -1;
  dragGrabNode = -1;
});

function updateInspectorUI() {
  const s = (selectedEdge >= 0 && selectedEdge < creature.springs.length) ? creature.springs[selectedEdge] : null;
  document.getElementById("selEdgeLabel").textContent = s ? `#${selectedEdge} (${s.a}-${s.b})` : "None";
  if (!s) return;
  document.getElementById("selAmp").value = s.amplitude;
  document.getElementById("valSelAmp").textContent = Number(s.amplitude).toFixed(2);
  const deg = Math.round((((s.phase || 0) * 180 / Math.PI) % 360 + 360) % 360);
  document.getElementById("selPhase").value = deg;
  document.getElementById("valSelPhase").textContent = `${deg}°`;
  document.getElementById("selK").value = s.k_scale || 1.0;
  document.getElementById("valSelK").textContent = Number(s.k_scale || 1.0).toFixed(2);
}

function toggleSelectedMuscle() {
  if (selectedEdge < 0 || selectedEdge >= creature.springs.length) return;
  pushUndo();
  const s = creature.springs[selectedEdge];
  s.is_muscle = !s.is_muscle;
  if (s.is_muscle && Math.abs(s.amplitude) < 0.05) s.amplitude = 0.25;
  refreshCreatureStats();
}

function updateSelectedEdge() {
  if (selectedEdge < 0 || selectedEdge >= creature.springs.length) return;
  const s = creature.springs[selectedEdge];
  s.amplitude = parseFloat(document.getElementById("selAmp").value);
  s.phase = parseFloat(document.getElementById("selPhase").value) * Math.PI / 180.0;
  s.k_scale = parseFloat(document.getElementById("selK").value);
  updateInspectorUI();
}

// ============================================================================
// Roster, GPU Official Race & Metal GPU Evolution Lab
// ============================================================================

function renderRoster() {
  const el = document.getElementById("racerList");
  el.innerHTML = "";
  raceRoster.forEach((r, idx) => {
    const row = document.createElement("div");
    row.className = "racer-item";
    row.innerHTML = `
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;flex:1;">
        <input type="checkbox" ${r.enabled ? "checked" : ""} onchange="raceRoster[${idx}].enabled=this.checked" />
        <span class="dot" style="background:${r.color}"></span>
        <span>${r.name}</span>
      </label>
      <button class="btn" style="flex:0 0 auto;min-width:44px;padding:3px 6px;" onclick="loadRosterIntoEditor(${idx})">Edit</button>
    `;
    el.appendChild(row);
  });
}

function loadRosterIntoEditor(idx) {
  pushUndo();
  creature = cloneObj(raceRoster[idx].creature);
  selectedEdge = -1;
  refreshCreatureStats();
  setMode("construct");
}

async function runGpuEvolution() {
  const btn = document.getElementById("btnEvolve");
  const log = document.getElementById("evoLog");
  btn.disabled = true; btn.textContent = "Evolving on Metal GPU...";
  log.textContent = "Running fused Metal GPU rollout kernel...";
  try {
    const payload = {
      method: document.getElementById("evoMethod").value,
      track: document.getElementById("trackSelect").value,
      course_len: parseFloat(document.getElementById("courseLen").value),
      generations: parseInt(document.getElementById("evoGens").value, 10),
      popsize: parseInt(document.getElementById("evoPop").value, 10),
      creature,
      config: cfg
    };
    const res = await fetch("/api/evolve", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const out = await res.json();
    if (out.error) throw new Error(out.error);
    pushUndo();
    creature = out.creature;
    refreshCreatureStats();
    // Add champion to race roster!
    raceRoster.unshift({
      name: out.creature.name,
      creature: cloneObj(out.creature),
      enabled: true,
      color: "#34d399"
    });
    renderRoster();
    drawSparkline(out.curve);
    log.innerHTML = `Champion <b>${out.creature.name}</b>: <b>${out.best_fitness.toFixed(2)}m</b> in ${out.elapsed_ms}ms (${out.throughput_msteps_s}M steps/s)`;
    setMode("simulate");
  } catch (err) {
    log.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Evolve on Metal GPU";
  }
}

async function verifyRaceOnGpu() {
  const active = raceRoster.filter(r => r.enabled);
  if (!active.length) return;
  const res = await fetch("/api/race", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      track: document.getElementById("trackSelect").value,
      course_len: parseFloat(document.getElementById("courseLen").value),
      creatures: active.map(r => r.creature),
      config: cfg
    })
  });
  const out = await res.json();
  if (out.leaderboard) {
    const summary = out.leaderboard.map(e => `#${e.rank} ${e.name}: ${e.distance.toFixed(2)}m`).join(" | ");
    document.getElementById("evoLog").innerHTML = `<b>GPU Official Race:</b> ${summary}`;
  }
}

let lastInventionPatents = [];
async function runDeNovoInvention() {
  const btn = document.getElementById("btnInvent");
  const log = document.getElementById("invLog");
  const gridEl = document.getElementById("invGrid");
  btn.disabled = true; btn.textContent = "Inventing on Metal GPU...";
  log.textContent = "Tabula-rasa MAP-Elites hardware search running from bare 3-node triangles...";
  try {
    const ch = document.getElementById("invChallenge").value;
    const res = await fetch("/api/invent", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ challenge: ch, generations: 40, batch_size: 128 })
    });
    const out = await res.json();
    if (out.error) throw new Error(out.error);
    lastInventionPatents = out.patents || [];
    Object.assign(cfg, out.config);
    syncUIFromPhysics();
    document.getElementById("trackSelect").value = out.track;
    await loadTrack(out.track);

    // Render clickable 6x6 Mechanical Invention Grid (Row=Rotation, Col=Airborne)
    const [gh, gw] = out.grid_shape;
    const byCell = {};
    let fMin = 1e9, fMax = -1e9;
    lastInventionPatents.forEach((p, idx) => {
      byCell[`${p.cell[0]},${p.cell[1]}`] = { p, idx };
      fMin = Math.min(fMin, p.fitness); fMax = Math.max(fMax, p.fitness);
    });
    gridEl.innerHTML = "";
    for (let r = gh - 1; r >= 0; r--) {
      for (let c = 0; c < gw; c++) {
        const hit = byCell[`${r},${c}`];
        const cellBtn = document.createElement("button");
        cellBtn.style.cssText = "border:none;border-radius:3px;height:18px;cursor:pointer;font-size:9px;padding:0;";
        if (hit) {
          const norm = Math.max(0.15, Math.min(1, (hit.p.fitness - fMin) / Math.max(0.1, fMax - fMin)));
          const hue = Math.round(190 - norm * 145);
          cellBtn.style.background = `hsl(${hue}, 82%, ${34 + Math.round(norm * 26)}%)`;
          cellBtn.style.color = "#05101e";
          cellBtn.title = `${hit.p.archetype} | fit=${hit.p.fitness} | air=${hit.p.max_airborne}m | revs=${hit.p.total_revolutions}`;
          cellBtn.onclick = () => selectInventionPatent(hit.idx);
        } else {
          cellBtn.style.background = "#111a2e";
          cellBtn.disabled = true;
        }
        gridEl.appendChild(cellBtn);
      }
    }
    if (lastInventionPatents.length > 0) {
      selectInventionPatent(0);
    }
    log.innerHTML = `Invented <b>${out.filled_niches}/${out.total_niches}</b> mechanisms in ${out.elapsed_ms}ms (${out.throughput_msteps_s}M steps/s). Top: <b>${out.best_archetype}</b> (${out.best_fitness})`;
  } catch (err) {
    log.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Invent From Scratch (Zero Templates)";
  }
}

function selectInventionPatent(idx) {
  const p = lastInventionPatents[idx];
  if (!p) return;
  pushUndo();
  creature = cloneObj(p.creature);
  refreshCreatureStats();
  raceRoster.unshift({ name: p.archetype, creature: cloneObj(p.creature), enabled: true, color: "#fbbf24" });
  renderRoster();
  document.getElementById("invLog").innerHTML =
    `<b>${p.archetype}</b> (fit=${p.fitness}, air=${p.max_airborne}m, revs=${p.total_revolutions})<br>${p.principles.join(" · ")}`;
  setMode("simulate");
}

function drawSparkline(vals) {
  const c = document.getElementById("evoSpark");
  const g = c.getContext("2d");
  c.width = c.clientWidth * devicePixelRatio;
  c.height = c.clientHeight * devicePixelRatio;
  g.clearRect(0, 0, c.width, c.height);
  if (!vals || vals.length < 2) return;
  const lo = Math.min(...vals), hi = Math.max(...vals, lo + 0.1);
  g.strokeStyle = "#34d399"; g.lineWidth = 2 * devicePixelRatio;
  g.beginPath();
  vals.forEach((v, i) => {
    const x = (i / (vals.length - 1)) * (c.width - 12) + 6;
    const y = c.height - 6 - ((v - lo) / (hi - lo)) * (c.height - 12);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  });
  g.stroke();
}

// ============================================================================
// Classic SodaConstructor XML / JSON Modal
// ============================================================================

function openXmlModal() {
  document.getElementById("xmlModal").style.display = "flex";
  exportXmlToBox("sodaconstructor");
}
function closeXmlModal() {
  document.getElementById("xmlModal").style.display = "none";
}
async function exportXmlToBox(modeName) {
  const res = await fetch("/api/xml/export", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ creature, config: cfg, coordinate_mode: modeName })
  });
  const out = await res.json();
  document.getElementById("xmlBox").value = out.xml || out.error;
}
function exportJsonToBox() {
  document.getElementById("xmlBox").value = JSON.stringify(creature, null, 2);
}
async function importFromBox() {
  const txt = document.getElementById("xmlBox").value.trim();
  if (!txt) return;
  try {
    pushUndo();
    if (txt.startsWith("{")) {
      creature = JSON.parse(txt);
    } else {
      const res = await fetch("/api/xml/import", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ xml: txt })
      });
      const out = await res.json();
      if (out.error) throw new Error(out.error);
      creature = out.creature;
      Object.assign(cfg, out.config);
      syncUIFromPhysics();
    }
    selectedEdge = -1;
    refreshCreatureStats();
    closeXmlModal();
    resetSimulation();
  } catch (err) {
    alert("Import failed: " + err.message);
  }
}

init();
</script>
</body>
</html>
"""


__all__ = ["SodaraceStudio"]
