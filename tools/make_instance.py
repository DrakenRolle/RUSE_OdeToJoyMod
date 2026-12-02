"""Builds a playable modded copy of R.U.S.E. (an "instance") from a mod folder you generated before
(mod\\OdeToJoy, made by generator\\build_v2.py or tools\\build.ps1), without generating the map again; for example a
second copy in another folder. No release attaches a ready mod folder: every player generates their own, from their
own copy of the game (docs/BUILDING.md). It is the same build as `build_v2.py --instance` (the patched R.U.S.E. 2.0
engine, the game's own title), so the same mod folder gives the same join code.

    .venv\\Scripts\\python tools\\make_instance.py --mod mod\\OdeToJoy --instance D:\\Games\\RUSE-OdeToJoy
    .venv\\Scripts\\python tools\\make_instance.py --mod mod\\OdeToJoy --check      # build, write nothing
    ... --game E:\\SteamLibrary\\steamapps\\common\\R.U.S.E                           # when Steam can't tell

Needs tools\\setup.ps1 (the patched engine; the stock engine can't build this map). The game is only read.
Exit 0: done; 2: the build found errors (nothing written).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "generator"))

from europa import config as C   # noqa: E402  (puts the engine, RUSE-2.0-Project/src, on the path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a playable modded copy of R.U.S.E. from a generated mod folder.")
    ap.add_argument("--mod", default=str(C.MOD), help="the mod folder (with mod.toml); default mod\\OdeToJoy")
    ap.add_argument("--instance", help="build the modded copy in this folder (never the Steam install)")
    ap.add_argument("--check", action="store_true", help="run the build, writing nothing")
    ap.add_argument("--game", help="the R.U.S.E. folder (default: $RUSE_GAME_DIR, else found through Steam)")
    args = ap.parse_args()
    if not args.instance and not args.check:
        ap.error("give --instance FOLDER (or --check)")
    if not (C.RUSE20 / "src" / "rusemod" / "scenery_counts.py").is_file():   # (a file the engine patch adds)
        raise SystemExit("The patched R.U.S.E. 2.0 engine is not set up (RUSE-2.0-Project empty or unpatched): run "
                         "tools\\setup.ps1. The stock engine can't build this map.")
    if args.game:
        if not C.is_game(args.game):
            raise SystemExit(f"--game {args.game!r} is not an R.U.S.E. folder (no RUSE.exe and Data\\PC in it)")
        C.GAME = Path(args.game)
    mod = Path(args.mod)
    if not (mod / "mod.toml").is_file():
        raise SystemExit(f"{mod} is no mod folder (no mod.toml in it)")
    from rusemod.build import build_and_write, build_cache, load_mod
    t0 = time.time()

    def say(line) -> None:
        print(f"[{time.time() - t0:7.1f}s] {line}", flush=True)
    say(f"game: {C.GAME} (read only)")
    result = build_and_write(C.GAME, [load_mod(mod)], cache=build_cache(), say=say,
                             instance=Path(args.instance) if args.instance else None, signature=False)
    say(f"build: {len(result.errors)} error(s)")
    return 2 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
