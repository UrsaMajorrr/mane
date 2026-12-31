"""Interactive Browser SodaConstructor + Sodarace Studio & Head-to-Head Race CLI.

Usage:
  # Launch interactive live SodaConstructor / Sodarace studio in your browser:
  python examples/sodarace_studio.py --serve

  # Run an instant Metal GPU head-to-head race across all iconic presets:
  python examples/sodarace_studio.py --race --track agility
"""

from __future__ import annotations

import argparse

import mane


def main() -> None:
    parser = argparse.ArgumentParser(description="MANE Interactive Sodarace Studio & Race CLI.")
    parser.add_argument("--serve", action="store_true", help="Launch live browser SodaConstructor & Sodarace studio.")
    parser.add_argument("--race", action="store_true", help="Run a head-to-head CLI race across all presets.")
    parser.add_argument("--track", type=str, default="flat", choices=list(mane.SODARACE_TRACKS))
    parser.add_argument("--preset", type=str, default="daintywalker", choices=list(mane.SODARACE_PRESETS))
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args()

    if args.race or not args.serve:
        env = mane.SodaraceEnv(args.track, max_steps=600)
        racers = [mane.sodarace_preset(n) for n in mane.SODARACE_PRESETS]
        result = env.race(racers)
        print(result.summary_table())
        if not args.serve:
            return

    studio = mane.SodaraceStudio(default_track=args.track, default_preset=args.preset)
    studio.launch(port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
