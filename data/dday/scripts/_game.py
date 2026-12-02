"""The R.U.S.E. folder for the research scripts: $RUSE_GAME_DIR (or the engine's $RUSE_GAME), else the game as Steam
installed it (rusemod.steam). There is no fixed default path. The game is only read."""
from __future__ import annotations

import os
from pathlib import Path


def game_dir() -> Path:
    for var in ("RUSE_GAME_DIR", "RUSE_GAME"):
        v = os.environ.get(var)
        if v:
            return Path(v)
    from rusemod.steam import find_game
    got = find_game()
    if got:
        return Path(got["game_dir"])
    raise SystemExit("R.U.S.E. was not found through Steam: set RUSE_GAME_DIR to the game's folder, "
                     r"e.g. $env:RUSE_GAME_DIR = 'E:\SteamLibrary\steamapps\common\R.U.S.E'")
