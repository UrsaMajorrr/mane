import json
import math
import threading
import urllib.request

import mlx.core as mx
import numpy as np
import pytest

import mane
from mane import _core, sodarace_viz


def test_sodarace_metal_matches_cpu_fallback():
    """Verify tight Metal GPU vs C++20 CPU parity across variable-topology creatures & tracks."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal GPU device")

    creatures = [mane.sodarace_preset(n) for n in mane.SODARACE_PRESETS]
    for track in ("flat", "hills", "stairs", "agility", "bowl"):
        env = mane.SodaraceEnv(track, max_steps=180)
        gpu_res = env.evaluate(creatures, return_details=True)
        mx.eval(gpu_res.fitness, gpu_res.descriptors, gpu_res.metrics)

        mx.set_default_device(mx.cpu)
        try:
            cpu_res = env.evaluate(creatures, return_details=True)
            mx.eval(cpu_res.fitness, cpu_res.descriptors, cpu_res.metrics)
        finally:
            mx.set_default_device(mx.gpu)

        for label, g, c in (
            ("fitness", gpu_res.fitness, cpu_res.fitness),
            ("descriptors", gpu_res.descriptors, cpu_res.descriptors),
            ("metrics", gpu_res.metrics, cpu_res.metrics),
        ):
            max_abs = float(mx.max(mx.abs(g - c)).item())
            scale = max(1.0, float(mx.max(mx.abs(c)).item()))
            assert max_abs <= 1e-3 * scale, f"{track}/{label} GPU/CPU mismatch: {max_abs} (scale={scale})"


def test_sodarace_presets_locomote_forward_and_race():
    """Verify all 7 iconic Sodarace presets move briskly forward and produce a ranked race."""
    env = mane.SodaraceEnv("flat", max_steps=600)
    creatures = [mane.sodarace_preset(n) for n in mane.SODARACE_PRESETS]
    race = env.race(creatures)

    assert len(race.entries) == len(mane.SODARACE_PRESETS)
    assert race.entries[0].rank == 1
    assert race.winner.distance > 12.0
    for e in race.entries:
        assert e.distance > 4.0, f"Preset '{e.name}' moved only {e.distance:.2f}m"
        assert e.trajectory.mass_xy.shape == (601, e.creature.num_masses, 2)
        assert e.trajectory.contacts.shape == (601, e.creature.num_masses)
    assert "Sodarace Results" in race.summary_table()


def test_sodarace_fixed_masses_and_walled_bowl():
    """Verify fixed anchor masses stay pinned and walled 'bowl' keeps creatures inside bounds."""
    # 1. Fixed pendulum mass stays at exact coordinates while free bob swings below
    pend = mane.SodaraceCreature(name="pendulum")
    a = pend.add_mass(0.0, 3.0, mass=1.0, fixed=True)
    b = pend.add_mass(0.8, 3.0, mass=1.0, fixed=False)
    pend.add_spring(a, b, rest_length=0.8)

    env = mane.SodaraceEnv("flat", max_steps=120, auto_place=False)
    tr = env.record(pend)
    xy = np.asarray(tr.mass_xy, dtype=np.float32)
    assert np.allclose(xy[:, 0, :], np.array([0.0, 3.0], dtype=np.float32), atol=1e-6)
    assert float(np.min(xy[:, 1, 1])) < 2.6  # free bob dropped under gravity

    # 2. Walled bowl arena confines creature horizontally
    bowl_env = mane.SodaraceEnv("bowl", max_steps=400)
    tr_b = bowl_env.record(mane.sodarace_preset("amoeba"))
    bxy = np.asarray(tr_b.mass_xy, dtype=np.float32)
    assert float(np.min(bxy[:, :, 0])) >= bowl_env.terrain.wall_x_min - 1e-4
    assert float(np.max(bxy[:, :, 0])) <= bowl_env.terrain.wall_x_max + 1e-4


def test_sodarace_xml_and_json_roundtrip(tmp_path):
    """Verify classic SodaConstructor XML (pixel + world units) and JSON round-trip physics."""
    orig = mane.sodarace_preset("daintywalker")
    env = mane.SodaraceEnv("flat", max_steps=300, gravity=10.5, wave_speed=5.5)
    ref_fit = float(env.evaluate([orig]).item())

    # 1. Classic SodaConstructor pixel XML round-trip
    xml_path = orig.save(tmp_path / "dainty.xml", config=env.config)
    loaded_xml, loaded_cfg = mane.SodaraceCreature.from_xml_with_config(xml_path)
    assert loaded_xml.num_masses == orig.num_masses
    assert loaded_xml.num_springs == orig.num_springs
    assert loaded_xml.num_muscles == orig.num_muscles
    assert abs(loaded_cfg.gravity - 10.5) < 1e-3
    assert abs(loaded_cfg.wave_speed - 5.5) < 1e-3

    loaded_cfg.max_steps = 300
    env2 = mane.SodaraceEnv("flat", config=loaded_cfg)
    xml_fit = float(env2.evaluate([loaded_xml]).item())
    assert abs(xml_fit - ref_fit) < 0.15, f"XML round-trip physics drift: {xml_fit} vs {ref_fit}"

    # 2. Classic external SodaConstructor-style XML snippet (with <mass>, Y-down px, phase in [0,1])
    classic_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
    <sodaconstructor name="classic_tri">
      <environment gravity="9.8" friction="0.35" springyness="140.0" />
      <wave amplitude="1.0" phase="0.0" speed="5.0" />
      <node id="n0" x="100" y="300" />
      <node id="n1" x="220" y="300" />
      <node id="n2" x="160" y="210" />
      <spring a="n0" b="n2" restlength="108.0" />
      <spring a="n1" b="n2" restlength="108.0" />
      <muscle a="n0" b="n1" restlength="120.0" amplitude="0.3" phase="0.25" />
    </sodaconstructor>"""
    parsed = mane.SodaraceCreature.from_xml(classic_xml)
    assert parsed.name == "classic_tri"
    assert parsed.num_masses == 3 and parsed.num_springs == 3 and parsed.num_muscles == 1
    assert abs(parsed.springs[2].phase - 0.5 * math.pi) < 1e-4

    # 3. JSON save/load round-trip
    json_path = orig.save(tmp_path / "dainty.json")
    loaded_json = mane.SodaraceCreature.load(json_path)
    json_fit = float(env.evaluate([loaded_json]).item())
    assert abs(json_fit - ref_fit) < 1e-3


def test_sodarace_poet_terrain_bridge():
    """Verify SodaraceEnv runs seamlessly on MANE's POET direct & 1D-CPPN terrains."""
    params = _core.PoetTerrainParams()
    params.roughness = 0.6
    params.stump_height = 0.25
    params.terrain_seed = 7
    poet_field = _core.poet_build_direct_terrain(params)

    env = mane.SodaraceEnv.from_poet(poet_field, max_steps=300)
    fit = env.evaluate([mane.sodarace_preset("amoeba"), mane.sodarace_preset("quadruped")])
    mx.eval(fit)
    assert fit.shape == (2,)
    assert np.all(np.isfinite(np.asarray(fit)))


def test_sodarace_cmaes_and_map_elites_evolution():
    """Verify vectorized SodaraceMuscleAdapter evolves fast locomotion with CMA-ES & MAP-Elites."""
    env = mane.SodaraceEnv("hills", max_steps=360)
    tpl = mane.sodarace_preset("daintywalker")
    # Zero out phases to confirm evolution genuinely discovers locomotion from scratch
    for s in tpl.springs:
        if s.is_muscle:
            s.amplitude = 0.05
            s.phase = 0.0

    adapter = mane.SodaraceMuscleAdapter(tpl, max_amplitude=0.38)
    baseline = float(env.evaluate([tpl]).item())

    es = mane.CMAES(adapter.num_dims, popsize=64, sigma=0.75, seed=3)
    for _ in range(25):
        sol = es.ask()
        fit = adapter.evaluate(env, sol)
        es.tell(sol, fit)
    mx.eval(es.best_fitness)
    evolved = adapter.decode(es.best_params, name="evolved_hills")
    decoded_fit = float(env.evaluate([evolved]).item())
    assert abs(decoded_fit - float(es.best_fitness.item())) < 1e-2
    assert decoded_fit > baseline + 3.5, f"CMA-ES failed to improve on hills ({decoded_fit:.2f} vs {baseline:.2f})"

    # MAP-Elites QD illumination using Sodarace's 4D GPU behavioral descriptors
    me = mane.MAPElites(
        num_dims=adapter.num_dims,
        descriptor_dim=2,
        grid_shape=(6, 6),
        bd_min=[0.2, 0.0],
        bd_max=[1.1, 0.4],
        batch_size=32,
        init_batches=2,
        seed=1,
    )
    for _ in range(6):
        sol = me.ask()
        res = adapter.evaluate(env, sol, return_details=True)
        mx.eval(res.fitness, res.descriptors)
        me.tell(sol, res.descriptors[:, :2], res.fitness)
    filled = int(mx.sum(me.occupied).item())
    assert filled >= 5


def test_sodarace_cppn_and_structural_evolution():
    """Verify CPPN-NEAT indirect morphology & open-ended structural graph evolution."""
    env = mane.SodaraceEnv("flat", max_steps=240)

    # 1. CPPN-NEAT indirect encoding
    enc = mane.CPPNSodaracer(cols=3, rows=2)
    neat = enc.make_neat(popsize=24, seed=2)
    best_cppn = -1e9
    for _ in range(8):
        b = neat.ask()
        fits = enc.evaluate_neat(env, b)
        mx.eval(fits)
        neat.tell(fits)
        best_cppn = max(best_cppn, float(mx.max(fits).item()))
    assert best_cppn > 0.5

    # 2. Structural graph + muscle evolution
    evolver = mane.SodaraceMorphologyEvolver(env, popsize=32, seed=4)
    first = evolver.step()["best_fitness"]
    for _ in range(9):
        last = evolver.step()["best_fitness"]
    assert last >= first and last > 1.0
    assert evolver.best_creature is not None


def test_sodarace_studio_http_api():
    """Verify interactive SodaraceStudio backend REST API end-to-end."""
    studio = mane.SodaraceStudio(default_track="flat", default_preset="daintywalker")
    server = studio.create_server(host="127.0.0.1", port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _get(path: str):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.status, r.read()

    def _post(path: str, data: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        code, html = _get("/")
        assert code == 200 and b"MANE Sodarace Studio" in html

        code, raw_st = _get("/api/state")
        st = json.loads(raw_st.decode("utf-8"))
        assert code == 200 and "daintywalker" in st["presets"]

        code, raw_tr = _get("/api/track?name=agility&course_len=25")
        tr = json.loads(raw_tr.decode("utf-8"))
        assert code == 200 and tr["name"] == "agility" and len(tr["heights"]) > 50

        # XML export & re-import round-trip via API
        c_dict = st["presets"]["daintywalker"]
        code, exp = _post("/api/xml/export", {"creature": c_dict})
        assert code == 200 and "<sodaconstructor" in exp["xml"]
        code, imp = _post("/api/xml/import", {"xml": exp["xml"]})
        assert code == 200 and len(imp["creature"]["masses"]) == len(c_dict["masses"])

        # Race endpoint
        code, race_out = _post("/api/race", {
            "track": "flat",
            "creatures": [st["presets"]["daintywalker"], st["presets"]["amoeba"]],
            "config": {"max_steps": 120},
        })
        assert code == 200 and len(race_out["leaderboard"]) == 2

        # Metal GPU evolution endpoint
        code, evo_out = _post("/api/evolve", {
            "method": "cmaes_muscles",
            "track": "flat",
            "generations": 6,
            "popsize": 24,
            "max_steps": 120,
            "creature": c_dict,
        })
        assert code == 200 and len(evo_out["curve"]) == 6 and evo_out["throughput_msteps_s"] > 0
    finally:
        server.shutdown()
        server.server_close()


def test_sodarace_validation_and_viz(tmp_path):
    """Verify input validation guards and GIF animation export."""
    with pytest.raises(ValueError):
        mane.SodaraceEnv("nonexistent_track")
    with pytest.raises(ValueError):
        mane.sodarace_preset("nonexistent_preset")
    with pytest.raises(ValueError):
        mane.SodaraceEnv("flat", max_steps=0)

    env = mane.SodaraceEnv("hills", max_steps=60)
    race = env.race([mane.sodarace_preset("daintywalker"), mane.sodarace_preset("amoeba")])
    gif1 = sodarace_viz.animate_sodarace_race(race, tmp_path / "race.gif", num_frames=8, dpi=60)
    assert gif1.exists() and gif1.stat().st_size > 1000

    grid = np.full((4, 4), -1e9, dtype=np.float32)
    grid[1, 2] = 5.0
    grid[2, 1] = 8.0
    gif2 = sodarace_viz.animate_sodarace_showcase(
        race, {"CMA-ES": [1.0, 3.0, 5.0]}, grid, ((0.2, 1.0), (0.0, 0.4)),
        tmp_path / "showcase.gif", num_frames=8, dpi=60,
    )
    assert gif2.exists() and gif2.stat().st_size > 1000


def test_sodarace_kinematics_and_de_novo_hardware_invention(tmp_path):
    """Verify kinematic telemetry (airborne clearance, rotary rev count) & tabula-rasa Invention Lab."""
    # 1. Verify Metal GPU vs CPU parity for kinematics tensor on chasm, cliff, tunnel, ice
    creatures = [mane.sodarace_preset("amoeba"), mane.sodarace_preset("hopper")]
    for track in ("chasm", "cliff", "tunnel", "ice"):
        env = mane.SodaraceEnv(track, max_steps=160)
        gpu_res = env.evaluate(creatures, return_details=True)
        mx.eval(gpu_res.fitness, gpu_res.kinematics)
        if mx.default_device() == mx.gpu:
            mx.set_default_device(mx.cpu)
            try:
                cpu_res = env.evaluate(creatures, return_details=True)
                mx.eval(cpu_res.fitness, cpu_res.kinematics)
            finally:
                mx.set_default_device(mx.gpu)
            max_abs = float(mx.max(mx.abs(gpu_res.kinematics - cpu_res.kinematics)).item())
            scale = max(1.0, float(mx.max(mx.abs(cpu_res.kinematics)).item()))
            assert max_abs <= 2e-3 * scale, f"{track} kinematics GPU/CPU mismatch: {max_abs}"

    # 2. Rolling amoeba should register significant body-frame rotation (> 1.0 full revolution)
    tr_amoeba = mane.SodaraceEnv("flat", max_steps=600).record(mane.sodarace_preset("amoeba"))
    assert tr_amoeba.total_revolutions > 1.0

    # 3. Tabula-rasa Hardware Invention Lab on Ballistic Jump & Ice Ratchet (zero human templates!)
    lab_jump = mane.SodaraceInventionLab("catapult", grid_shape=(6, 6), batch_size=64, seed=7)
    stats_j = lab_jump.run(generations=18)
    assert stats_j["filled_niches"] >= 6
    assert lab_jump.best_patent is not None
    assert lab_jump.best_patent.max_airborne > 0.25
    assert "Patent #1" in lab_jump.patent_report()

    lab_ice = mane.SodaraceInventionLab("ice", grid_shape=(6, 6), batch_size=64, seed=11)
    stats_i = lab_ice.run(generations=18)
    assert stats_i["filled_niches"] >= 6
    assert lab_ice.best_patent is not None and lab_ice.best_patent.distance > 1.0

    # 4. Invention Lab HTTP endpoint in SodaraceStudio
    studio = mane.SodaraceStudio()
    out = studio.run_invention({"challenge": "catapult", "generations": 8, "batch_size": 32, "max_steps": 180})
    assert out["filled_niches"] >= 2 and len(out["patents"]) == out["filled_niches"]

    # 5. Inventions gallery GIF rendering
    race_j = lab_jump.env.race([lab_jump.best_patent.creature])
    race_i = lab_ice.env.race([lab_ice.best_patent.creature])
    gif = sodarace_viz.animate_inventions_gallery(
        [("Jump", lab_jump.best_patent, race_j), ("Ice", lab_ice.best_patent, race_i)],
        tmp_path / "inventions.gif",
        num_frames=8,
        dpi=60,
    )
    assert gif.exists() and gif.stat().st_size > 1000

