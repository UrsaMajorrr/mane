"""Interactive 3D CPPN Neuroevolution Studio & Rotating 3D Artifact Showcase (EndlessForms).

Usage:
  # Launch interactive live browser 3D breeding studio on Metal GPU:
  python examples/interactive_3d_studio.py --serve

  # Render a rotating 6-artifact 3D morphogenesis gallery GIF + export .obj & .stl:
  python examples/interactive_3d_studio.py --render-gif assets/interactive_3d_cppn.gif
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import viz


def main() -> None:
    parser = argparse.ArgumentParser(description="MANE Interactive 3D CPPN Studio & Showcase.")
    parser.add_argument("--serve", action="store_true", help="Launch live browser 3D breeding studio.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--render-gif", type=Path, default=None, help="Render rotating 6-artifact gallery GIF.")
    parser.add_argument("--export-dir", type=Path, default=None, help="Optional directory to export sample .obj/.stl.")
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}")
    studio = mane.InteractiveCPPN3D(gallery_size=9, resolution=24, mirror_x=True, initial_mutations=4, seed=args.seed)

    if args.serve:
        studio.launch_studio(port=args.port, resolution=22, open_browser=True)
        return

    # Simulate a 4-generation interactive breeding lineage (picking visually rich, organic forms!)
    t0 = time.perf_counter()
    lineage_meshes = []
    lineage_labels = []

    def _pick_most_sculpted(meshes, start_idx: int = 0):
        # Prefer bounded, intricate sculptures (many faces & moderate fill ~0.18..0.42),
        # choosing newly evolved offspring (start_idx=2 after gen 0) so every panel shows visible evolution!
        scores = []
        for idx, m in enumerate(meshes):
            if idx < start_idx:
                scores.append(-1e9)
            elif 0.06 <= m.fill_ratio <= 0.58 and m.num_faces > 100:
                scores.append(m.num_faces * (1.0 - abs(m.fill_ratio - 0.26)))
            else:
                scores.append(-1.0)
        order = np.argsort(scores)[::-1]
        return int(order[0]), int(order[1])

    for gen in range(6):
        meshes = studio.extract_meshes(resolution=18)
        p1, p2 = _pick_most_sculpted(meshes, start_idx=0 if gen == 0 else 2)
        # Use watertight 18^3 mesh (~4k-8k tris) for solid, gap-free rotating GIF showcase
        g_obj = studio.gallery[p1]
        lineage_meshes.append(meshes[p1])
        lineage_labels.append(f"Gen {gen} Artifact (H={g_obj.num_hidden}, E={g_obj.num_enabled_connections})")
        if gen < 5:
            studio.select([p1, p2], mutation_scale=1.35)

    print(f"Evolved & extracted 6 high-res 3D CPPN lineage artifacts on Metal GPU in {time.perf_counter()-t0:.2f}s!")

    if args.export_dir is not None:
        args.export_dir.mkdir(parents=True, exist_ok=True)
        obj_p = studio.save_obj(0, args.export_dir / "mane_evolved_artifact.obj", resolution=40)
        stl_p = studio.save_stl(0, args.export_dir / "mane_evolved_artifact.stl", resolution=40)
        print(f"Exported 3D artifacts: {obj_p} ({obj_p.stat().st_size:,} B), {stl_p} ({stl_p.stat().st_size:,} B)")

    gif_out = args.render_gif if args.render_gif is not None else Path("assets/interactive_3d_cppn.gif")
    out = viz.animate_cppn_3d_gallery(lineage_meshes, lineage_labels, gif_out, num_frames=36, fps=12)
    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
