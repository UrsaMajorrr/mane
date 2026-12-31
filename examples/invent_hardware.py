"""De Novo AI Hardware Invention Experiment in Sodarace on Metal GPU.

Demonstrates AI inventing genuinely novel, never-before-seen mechanical technologies
completely tabula rasa (starting from bare 3-mass random triangles inside a strict
2.4m x 1.8m build volume — ZERO human templates or presets!) across 4 hard physical
engineering challenges:

  1. Chasm Crosser    — Cross wide bottomless chasms wider than the build box
  2. Ice Ratchet      — Propel on near-frictionless wet ice (mu = 0.06)
  3. Ballistic Launch — Launch the ENTIRE body cleanly into the air (AirborneJump)
  4. Cliff Climber    — Ascend steep 0.42m vertical rock ledges

Compares the AI-invented mechanisms directly against human-designed presets on each
challenge, prints an AI Hardware Patent Portfolio report, exports the top blueprints
as classic SodaConstructor XML, and renders `assets/sodarace_inventions.gif`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

import mane
from mane import sodarace_viz


def main() -> None:
    parser = argparse.ArgumentParser(description="Run De Novo AI Hardware Invention in Sodarace on Metal GPU.")
    parser.add_argument("--generations", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--out", type=Path, default=Path("assets/sodarace_inventions.gif"))
    parser.add_argument("--export-dir", type=Path, default=None, help="Optional dir to save invented .xml blueprints.")
    args = parser.parse_args()

    print(f"MANE De Novo AI Hardware Invention Lab | Device: {mx.default_device()}")
    print("=" * 78)

    challenges = [
        ("chasm", "1. Chasm Crosser"),
        ("ice", "2. Wet Ice (mu=0.06)"),
        ("catapult", "3. Ballistic High-Jump"),
        ("cliff", "4. Steep Cliff Ledges"),
    ]
    human_presets = [mane.sodarace_preset(n) for n in mane.SODARACE_PRESETS]
    panels = []

    for idx, (ch_key, label) in enumerate(challenges):
        env = mane.make_challenge_env(ch_key)
        human_fits = np.asarray(env.evaluate(human_presets), dtype=np.float32)
        best_human_i = int(np.argmax(human_fits))
        best_human_name = mane.SODARACE_PRESETS[best_human_i]
        best_human_fit = float(human_fits[best_human_i])

        lab = mane.SodaraceInventionLab(
            ch_key,
            env=env,
            grid_shape=(8, 8),
            batch_size=args.batch_size,
            seed=101 + idx * 17,
        )
        stats = lab.run(generations=args.generations)
        champ = lab.best_patent
        assert champ is not None

        print(f"\n{lab.patent_report(top_k=4)}")
        print(
            f"  [Human Preset Baseline] Best human preset on '{ch_key}': {best_human_name} = {best_human_fit:.2f} "
            f"| AI De Novo Invention = {champ.fitness:.2f} "
            f"({stats['elapsed_s']:.2f}s, {stats['throughput_msteps_s']:.1f}M steps/s)"
        )

        if args.export_dir is not None:
            args.export_dir.mkdir(parents=True, exist_ok=True)
            p_xml = champ.creature.save(args.export_dir / f"ai_invention_{ch_key}.xml", config=env.config)
            print(f"  Exported AI blueprint: {p_xml}")

        # Race the AI-invented champion head-to-head against the best human preset!
        ai_c = champ.creature.clone(name="AI Invention")
        hu_c = human_presets[best_human_i].clone(name=f"Human: {best_human_name}")
        race = env.race([ai_c, hu_c])
        panels.append((label, champ, race))

    out = sodarace_viz.animate_inventions_gallery(panels, args.out, num_frames=72, fps=18, dpi=100)
    print(f"\nSaved De Novo Hardware Inventions showcase GIF: {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
