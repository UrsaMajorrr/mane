"""Interactive 3D CPPN Neuroevolution (EndlessForms — Clune & Lipson, 2011) on Metal GPU.

Provides:
  - ``InteractiveCPPN3D``: Human-in-the-loop evolutionary gallery of 3D volumetric CPPNs
    rendered in a single Metal GPU dispatch (``cppn_render_3d``), extracted to watertight
    smooth-shaded colored triangle meshes (``cppn_extract_mesh``), and exportable as
    standard ``.obj`` and 3D-printable binary ``.stl`` artifacts!
  - ``launch_studio()``: Zero-dependency interactive local WebGL/HTML5 3D Breeding Studio
    where you drag-rotate 3D artifacts, click favorites to breed the next generation on
    Metal GPU, undo, and download ``.obj`` / ``.stl`` files right from your browser.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mane import _core


_CPPN_3D_ACTS = [
    _core.NeatActivation.Sin,
    _core.NeatActivation.Cos,
    _core.NeatActivation.Gaussian,
    _core.NeatActivation.Abs,
    _core.NeatActivation.Tanh,
    _core.NeatActivation.Sigmoid,
    _core.NeatActivation.Hat,
    _core.NeatActivation.Square,
]


def _clone_neat_config(src: _core.NeatConfig) -> _core.NeatConfig:
    dst = _core.NeatConfig()
    for attr in (
        "num_inputs", "num_outputs", "popsize", "max_nodes", "max_conns",
        "hidden_activation", "output_activation", "allowed_hidden_activations",
        "activation_mutate_rate", "initial_full_connect", "weight_init_std",
        "weight_mutate_rate", "weight_perturb_rate", "weight_mutate_power",
        "weight_clamp", "bias_mutate_rate", "bias_mutate_power", "bias_clamp",
        "add_node_rate", "add_conn_rate", "toggle_conn_rate", "crossover_rate",
        "disable_inherited_rate", "survival_threshold", "species_elitism",
        "c1_excess", "c2_disjoint", "c3_weight", "compat_threshold",
        "target_species", "compat_step", "max_stagnation",
    ):
        setattr(dst, attr, getattr(src, attr))
    return dst


class InteractiveCPPN3D:
    """Interactive 3D Artifact Neuroevolution Studio backed by MANE's Metal 3D CPPN core."""

    def __init__(
        self,
        *,
        gallery_size: int = 9,
        include_radius: bool = True,
        mirror_x: bool = True,
        scale: float = 1.0,
        iso_level: float = 0.0,
        radial_falloff: float = 0.65,
        resolution: int = 24,
        weight_mutate_power: float = 0.55,
        add_node_rate: float = 0.35,
        add_conn_rate: float = 0.30,
        activation_mutate_rate: float = 0.25,
        initial_mutations: int = 3,
        seed: int = 0,
    ) -> None:
        if gallery_size < 2:
            raise ValueError("gallery_size must be >= 2")
        self.gallery_size = int(gallery_size)
        self.include_radius = bool(include_radius)
        self.mirror_x = bool(mirror_x)
        self.scale = float(scale)
        self.iso_level = float(iso_level)
        self.radial_falloff = float(radial_falloff)
        self.resolution = int(resolution)
        self._radial_cache: dict[int, mx.array] = {}

        num_in = 3 + (1 if include_radius else 0)
        cfg = _core.NeatConfig()
        cfg.num_inputs = num_in
        cfg.num_outputs = 4  # [density, R, G, B]
        cfg.popsize = self.gallery_size
        cfg.max_nodes = 48
        cfg.max_conns = 192
        cfg.hidden_activation = _core.NeatActivation.Sin
        cfg.output_activation = _core.NeatActivation.Identity
        cfg.allowed_hidden_activations = list(_CPPN_3D_ACTS)
        cfg.activation_mutate_rate = float(activation_mutate_rate)
        cfg.weight_init_std = 1.2
        cfg.weight_mutate_rate = 0.85
        cfg.weight_mutate_power = float(weight_mutate_power)
        cfg.bias_mutate_rate = 0.75
        cfg.bias_mutate_power = 0.45
        cfg.add_node_rate = float(add_node_rate)
        cfg.add_conn_rate = float(add_conn_rate)
        cfg.crossover_rate = 0.70

        self.config = cfg
        self._state = _core.neat_init(cfg, seed=seed)
        self._history: list[list[_core.NeatGenome]] = []
        self.generation = 0

        # Warm-start gallery with sculpted multi-basis CPPNs so gen 0 has rich organic 3D forms!
        warm_cfg = _clone_neat_config(cfg)
        warm_cfg.add_node_rate = 0.75
        warm_cfg.add_conn_rate = 0.50
        self._gallery: list[_core.NeatGenome] = []
        for i in range(self.gallery_size):
            g = self._state.population[i]
            for _ in range(max(1, int(initial_mutations))):
                g = _core.neat_breed_one(g, 1.0, g, 1.0, self._state, warm_cfg, allow_crossover=False)
            self._gallery.append(self._ensure_sculpted(g, warm_cfg))

    def _apply_radial_envelope(self, vols: mx.array) -> mx.array:
        """Apply a soft radial density falloff so sculptures float organically inside the unit sphere."""
        if self.radial_falloff <= 0.0:
            return vols
        r = int(vols.shape[1])
        r2 = self._radial_cache.get(r)
        if r2 is None:
            coords = mx.linspace(-1.0, 1.0, r, dtype=mx.float32)
            zz, yy, xx = mx.meshgrid(coords, coords, coords, indexing="ij")
            r2 = (xx * xx + yy * yy + zz * zz)[None, :, :, :]  # (1, R, R, R)
            self._radial_cache[r] = r2
        dens = vols[:, :, :, :, :1] - self.radial_falloff * r2[:, :, :, :, None]
        if vols.shape[-1] > 1:
            return mx.concatenate([dens, vols[:, :, :, :, 1:]], axis=-1)
        return dens

    def _ensure_sculpted(self, genome: _core.NeatGenome, cfg: _core.NeatConfig) -> _core.NeatGenome:
        """Retry degenerate empty or solid-cube artifacts so every gallery slot is an interesting 3D form."""
        cand = genome
        best_cand = genome
        best_score = 1e9
        for _ in range(10):
            batch = _core.neat_compile_batch([cand], self.config)
            vol = self._apply_radial_envelope(
                _core.cppn_render_3d(
                    batch, 12, 12, 12, include_radius=self.include_radius, mirror_x=self.mirror_x, scale=self.scale
                )
            )
            dens = vol[0, :, :, :, 0]
            fill = float(mx.mean((dens > self.iso_level).astype(mx.float32)).item())
            dist = abs(fill - 0.28)
            if dist < best_score:
                best_score = dist
                best_cand = cand
            if 0.08 <= fill <= 0.55:
                return cand
            cand = _core.neat_breed_one(cand, 1.0, cand, 1.0, self._state, cfg, allow_crossover=False)
        return best_cand

    def _auto_iso(self, vol: mx.array, iso_level: float | None) -> float:
        iso = self.iso_level if iso_level is None else float(iso_level)
        dens = np.asarray(vol[:, :, :, 0], dtype=np.float32)
        fill = float(np.mean(dens > iso))
        if fill < 0.06 or fill > 0.58:
            # Automatically center isosurface around the 72nd density percentile so a bounded sculpture always forms
            return float(np.quantile(dens, 0.72))
        return iso

    @property
    def gallery(self) -> list[_core.NeatGenome]:
        return list(self._gallery)

    def render_volumes(self, resolution: int | None = None) -> mx.array:
        """Render all gallery 3D CPPNs in ONE single Metal dispatch: ``(G, R, R, R, 4)``."""
        r = int(resolution if resolution is not None else self.resolution)
        batch = _core.neat_compile_batch(self._gallery, self.config)
        vols = _core.cppn_render_3d(
            batch, r, r, r, include_radius=self.include_radius, mirror_x=self.mirror_x, scale=self.scale
        )
        return self._apply_radial_envelope(vols)

    def extract_meshes(self, resolution: int | None = None, *, iso_level: float | None = None) -> list[_core.Mesh3D]:
        """Render all gallery artifacts on Metal GPU and extract watertight colored ``Mesh3D`` meshes."""
        vols = self.render_volumes(resolution=resolution)
        mx.eval(vols)
        return [
            _core.cppn_extract_mesh(vols[i], iso_level=self._auto_iso(vols[i], iso_level), scale=self.scale)
            for i in range(len(self._gallery))
        ]

    def extract_mesh(self, index: int, resolution: int = 40, *, iso_level: float | None = None) -> _core.Mesh3D:
        """High-resolution single-artifact mesh extraction (great for `.obj`/`.stl` export!)."""
        batch = _core.neat_compile_batch([self._gallery[index]], self.config)
        vol = self._apply_radial_envelope(
            _core.cppn_render_3d(
                batch, resolution, resolution, resolution,
                include_radius=self.include_radius, mirror_x=self.mirror_x, scale=self.scale,
            )
        )
        return _core.cppn_extract_mesh(vol[0], iso_level=self._auto_iso(vol[0], iso_level), scale=self.scale)

    def select(
        self,
        selected_indices: Sequence[int],
        *,
        mutation_scale: float = 1.0,
        keep_parents: bool = True,
    ) -> list[_core.NeatGenome]:
        """Interactive breeding step: evolve the next gallery from user-selected parent indices."""
        if not selected_indices:
            raise ValueError("select() requires at least 1 selected parent index")
        parents = []
        for idx in selected_indices:
            i = int(idx)
            if not (0 <= i < len(self._gallery)):
                raise IndexError(f"Selected index {i} out of range [0, {len(self._gallery) - 1}]")
            parents.append(self._gallery[i])

        self._history.append(list(self._gallery))

        mut_cfg = _clone_neat_config(self.config)
        ms = max(0.1, float(mutation_scale))
        mut_cfg.weight_mutate_power = float(self.config.weight_mutate_power * ms)
        mut_cfg.bias_mutate_power = float(self.config.bias_mutate_power * ms)
        mut_cfg.add_node_rate = min(0.85, float(self.config.add_node_rate * ms))
        mut_cfg.add_conn_rate = min(0.85, float(self.config.add_conn_rate * ms))

        next_gal: list[_core.NeatGenome] = []
        if keep_parents:
            for p in parents[: self.gallery_size]:
                next_gal.append(p)

        n_p = len(parents)
        child_i = 0
        while len(next_gal) < self.gallery_size:
            p1 = parents[child_i % n_p]
            p2 = parents[(child_i + 1) % n_p] if n_p > 1 else p1
            child = _core.neat_breed_one(
                p1, 1.0, p2, 1.0, self._state, mut_cfg, allow_crossover=(n_p > 1)
            )
            next_gal.append(self._ensure_sculpted(child, mut_cfg))
            child_i += 1

        self._gallery = next_gal
        self.generation += 1
        return list(self._gallery)

    def undo(self) -> bool:
        """Revert to the previous interactive generation if available."""
        if not self._history:
            return False
        self._gallery = self._history.pop()
        self.generation = max(0, self.generation - 1)
        return True

    def save_obj(self, index: int, path: str | Path, *, resolution: int = 44) -> Path:
        """Export gallery artifact ``index`` to a colored Wavefront ``.obj`` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mesh = self.extract_mesh(index, resolution=resolution)
        _core.export_mesh_obj(mesh, str(p))
        return p

    def save_stl(self, index: int, path: str | Path, *, resolution: int = 44) -> Path:
        """Export gallery artifact ``index`` to a 3D-printable binary ``.stl`` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mesh = self.extract_mesh(index, resolution=resolution)
        _core.export_mesh_stl(mesh, str(p))
        return p

    def launch_studio(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        resolution: int = 22,
        open_browser: bool = True,
    ) -> None:
        """Launch a zero-dependency local interactive 3D WebGL/Canvas breeding studio."""
        studio = self

        def _serialize_gallery() -> dict[str, Any]:
            meshes = studio.extract_meshes(resolution=resolution)
            items = []
            for i, (g, m) in enumerate(zip(studio._gallery, meshes)):
                items.append(
                    {
                        "index": i,
                        "hidden": g.num_hidden,
                        "conns": g.num_enabled_connections,
                        "fill": round(float(m.fill_ratio), 3),
                        "verts": np.round(np.asarray(m.vertices, dtype=np.float32), 3).ravel().tolist(),
                        "norms": np.round(np.asarray(m.normals, dtype=np.float32), 2).ravel().tolist(),
                        "cols": np.round(np.asarray(m.colors, dtype=np.float32), 2).ravel().tolist(),
                        "faces": np.asarray(m.faces, dtype=np.int32).ravel().tolist(),
                    }
                )
            return {"generation": studio.generation, "items": items}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send(self, code: int, ctype: str, body: bytes, extra: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if extra:
                    for k, v in extra.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/":
                    self._send(200, "text/html; charset=utf-8", _STUDIO_HTML.encode("utf-8"))
                elif self.path == "/api/gallery":
                    self._send(200, "application/json", json.dumps(_serialize_gallery()).encode("utf-8"))
                elif self.path.startswith("/api/export/"):
                    parts = self.path.split("/")
                    fmt, idx = parts[3], int(parts[4])
                    import tempfile

                    with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=True) as tf:
                        if fmt == "stl":
                            studio.save_stl(idx, tf.name, resolution=40)
                            ct = "application/sla"
                        else:
                            studio.save_obj(idx, tf.name, resolution=40)
                            ct = "text/plain"
                        data = Path(tf.name).read_bytes()
                    self._send(
                        200,
                        ct,
                        data,
                        {"Content-Disposition": f'attachment; filename="mane_artifact_g{studio.generation}_{idx}.{fmt}"'},
                    )
                else:
                    self._send(404, "text/plain", b"Not found")

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if self.path == "/api/evolve":
                    studio.select(payload.get("selected", [0]), mutation_scale=float(payload.get("mutation", 1.0)))
                elif self.path == "/api/undo":
                    studio.undo()
                self._send(200, "application/json", json.dumps(_serialize_gallery()).encode("utf-8"))

        server = HTTPServer((host, port), Handler)
        url = f"http://{host}:{port}"
        print(f"MANE Interactive 3D CPPN Studio running on Metal GPU at {url} (Ctrl+C to stop)")
        if open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStudio stopped.")
        finally:
            server.server_close()


_STUDIO_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MANE Interactive 3D CPPN Studio</title>
<style>
body{margin:0;background:#0b1120;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;padding:12px 20px;border-bottom:1px solid #1e293b;background:#0f172a}
button{background:#38bdf8;color:#0b1120;border:none;padding:8px 14px;border-radius:8px;font-weight:700;cursor:pointer}
button.sec{background:#1e293b;color:#e2e8f0;border:1px solid #334155}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;padding:16px;max-width:1180px;margin:0 auto}
.card{background:#0f172a;border:2px solid #1e293b;border-radius:12px;overflow:hidden;transition:border-color .15s}
.card.sel{border-color:#34d399;box-shadow:0 0 18px rgba(52,211,153,.28)}
canvas{width:100%;height:260px;display:block;cursor:grab}
.meta{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;font-size:12px;color:#94a3b8}
.meta a{color:#38bdf8;text-decoration:none;margin-left:8px;font-weight:600}
</style></head><body>
<header>
  <div><b>MANE Interactive 3D CPPN Studio</b> <span id="gen" style="color:#38bdf8;margin-left:8px">Gen 0</span></div>
  <div style="display:flex;gap:10px;align-items:center">
    <label style="font-size:13px">Mutation <input id="mut" type="range" min="0.3" max="2.2" step="0.1" value="1.0"></label>
    <button class="sec" onclick="undoGen()">Undo</button>
    <button onclick="evolve()">Evolve Selected →</button>
  </div>
</header>
<div id="grid" class="grid"></div>
<script>
let state={generation:0,items:[]}, sel=new Set(), yaw=0.6, pitch=0.45, drag=false, lx=0, ly=0;
function renderMesh(ctx, m, w, h){
  ctx.fillStyle='#0f172a'; ctx.fillRect(0,0,w,h);
  const v=m.verts, c=m.cols, f=m.faces, cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const nv=v.length/3, px=new Float32Array(nv), py=new Float32Array(nv), pz=new Float32Array(nv);
  const sc=Math.min(w,h)*0.40;
  for(let i=0;i<nv;i++){
    const x=v[i*3], y=v[i*3+1], z=v[i*3+2];
    const x1=x*cy+z*sy, z1=-x*sy+z*cy, y2=y*cp-z1*sp, z2=y*sp+z1*cp;
    const p=2.6/(3.4-z2);
    px[i]=w*0.5+x1*sc*p; py[i]=h*0.5-y2*sc*p; pz[i]=z2;
  }
  const tris=[];
  for(let i=0;i<f.length;i+=3){
    const a=f[i],b=f[i+1],d=f[i+2];
    const ax=px[b]-px[a], ay=py[b]-py[a], bx=px[d]-px[a], by=py[d]-py[a];
    if(ax*by-ay*bx>0) continue;
    tris.push([a,b,d,(pz[a]+pz[b]+pz[d])/3]);
  }
  tris.sort((u,v)=>u[3]-v[3]);
  for(const [a,b,d] of tris){
    const ax=v[b*3]-v[a*3],ay=v[b*3+1]-v[a*3+1],az=v[b*3+2]-v[a*3+2];
    const bx=v[d*3]-v[a*3],by=v[d*3+1]-v[a*3+1],bz=v[d*3+2]-v[a*3+2];
    let nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx;
    const nl=Math.hypot(nx,ny,nz)||1; nx/=nl; ny/=nl; nz/=nl;
    const rx=nx*cy+nz*sy, rz=-nx*sy+nz*cy, ry=ny*cp-rz*sp, rz2=ny*sp+rz*cp;
    const lit=0.28+0.72*Math.max(0, rx*0.4+ry*0.6+rz2*0.7);
    const r=Math.min(255,Math.round((c[a*3]+c[b*3]+c[d*3])/3*255*lit));
    const g=Math.min(255,Math.round((c[a*3+1]+c[b*3+1]+c[d*3+1])/3*255*lit));
    const bl=Math.min(255,Math.round((c[a*3+2]+c[b*3+2]+c[d*3+2])/3*255*lit));
    ctx.fillStyle=`rgb(${r},${g},${bl})`;
    ctx.beginPath(); ctx.moveTo(px[a],py[a]); ctx.lineTo(px[b],py[b]); ctx.lineTo(px[d],py[d]); ctx.closePath(); ctx.fill();
  }
}
function drawAll(){
  document.querySelectorAll('canvas').forEach((cv,i)=>{if(state.items[i]) renderMesh(cv.getContext('2d'),state.items[i],cv.width,cv.height);});
}
function buildUI(){
  document.getElementById('gen').textContent=`Gen ${state.generation}`;
  const g=document.getElementById('grid'); g.innerHTML=''; sel.clear();
  state.items.forEach((m,i)=>{
    const card=document.createElement('div'); card.className='card';
    const cv=document.createElement('canvas'); cv.width=360; cv.height=260;
    cv.onclick=()=>{if(sel.has(i)){sel.delete(i);card.classList.remove('sel');}else{sel.add(i);card.classList.add('sel');}};
    const meta=document.createElement('div'); meta.className='meta';
    meta.innerHTML=`<span>#${i+1} • H=${m.hidden} E=${m.conns}</span><span><a href="/api/export/obj/${i}">OBJ</a><a href="/api/export/stl/${i}">STL</a></span>`;
    card.append(cv,meta); g.append(card);
  });
  drawAll();
}
window.onmousedown=e=>{if(e.target.tagName==='CANVAS'){drag=true;lx=e.clientX;ly=e.clientY;}};
window.onmouseup=()=>drag=false;
window.onmousemove=e=>{if(drag){yaw+=(e.clientX-lx)*0.01;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-ly)*0.01));lx=e.clientX;ly=e.clientY;drawAll();}};
async function load(){state=await(await fetch('/api/gallery')).json();buildUI();}
async function evolve(){const s=sel.size?[...sel]:[0];state=await(await fetch('/api/evolve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({selected:s,mutation:+document.getElementById('mut').value})})).json();buildUI();}
async function undoGen(){state=await(await fetch('/api/undo',{method:'POST'})).json();buildUI();}
setInterval(()=>{if(!drag){yaw+=0.015;drawAll();}},45);
load();
</script></body></html>"""


__all__ = ["InteractiveCPPN3D"]
