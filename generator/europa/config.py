"""Every fixed decision of the Europe map in one place (the design decisions of 2026-11-07, docs/v2-design.md).

Coordinates used throughout the generator:
  - geographic: lon, lat in degrees (WGS84);
  - projected: Lambert azimuthal equal-area on a sphere, centre LON0/LAT0 (EPSG:3035's centre), x east / y north in km;
  - map: R.U.S.E. map units, x east and y SOUTH from the map's north-west corner (the game's own axes), 260 a metre.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # RUSE_OdeToJoyMod
RUSE20 = ROOT / "RUSE-2.0-Project"                   # the R.U.S.E. 2.0 Project (git submodule, patched: patches/)
DATA = ROOT / "data"                                 # downloaded open data (raw) and derived rasters
RAW = DATA / "raw"
BUILD = Path(os.environ.get("ODE_BUILD_DIR") or ROOT / "build")    # intermediate products, caches and previews
MOD = Path(os.environ.get("ODE_MOD_DIR") or ROOT / "mod" / "OdeToJoy")   # the generated mod folder
if str(RUSE20 / "src") not in sys.path:               # the R.U.S.E. 2.0 engine (rusemod), used as a library
    sys.path.insert(0, str(RUSE20 / "src"))

# The owned Steam install of R.U.S.E. (read only, never written). `GAME` is looked up the first time it is used
# (find_game), so the steps that don't read the game (the data download) run without it; build_v2.py --game sets it.
GAME_ENV = ("RUSE_GAME_DIR", "RUSE_GAME")             # environment variables naming the game folder (the second is the
                                                     # R.U.S.E. 2.0 engine's own, `ruse --game`)


def is_game(path) -> bool:
    """Whether `path` is an R.U.S.E. install: RUSE.exe and its Data\\PC folder."""
    p = Path(path)
    return (p / "RUSE.exe").is_file() and (p / "Data" / "PC").is_dir()


def find_game() -> Path:
    """The R.U.S.E. folder: $RUSE_GAME_DIR (or $RUSE_GAME), else found through Steam (its libraries'
    libraryfolders.vdf and appmanifest_21970.acf: rusemod.steam). There is no fixed default path. Stops with a
    message saying what to do when neither finds an R.U.S.E. install."""
    for var in GAME_ENV:
        v = os.environ.get(var)
        if v:
            if is_game(v):
                return Path(v)
            raise SystemExit(f"{var} = {v!r} is not an R.U.S.E. folder (no RUSE.exe and Data\\PC in it). Set it to "
                             f"the folder Steam installed the game in, e.g. ...\\steamapps\\common\\R.U.S.E")
    try:
        from rusemod.steam import find_game as _steam_find
        got = _steam_find()
    except Exception:                 # (a broken Steam file is no reason to stop: the message follows)
        got = None
    if got and is_game(got["game_dir"]):
        return Path(got["game_dir"])
    raise SystemExit("R.U.S.E. was not found through Steam. Install it from your Steam library, or name its folder: "
                     "set RUSE_GAME_DIR (e.g. $env:RUSE_GAME_DIR = 'E:\\SteamLibrary\\steamapps\\common\\R.U.S.E') or "
                     "pass --game to build_v2.py. The game is only read, never changed.")


def __getattr__(name: str):
    """`GAME` on first use (PEP 562): find_game(), kept."""
    if name == "GAME":
        game = find_game()
        globals()["GAME"] = game
        return game
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# --- the map ---------------------------------------------------------------------------------------------------
PACK = "Europa"                 # the new map's pack name (its folder under maps/)
NAME = {"us": "Europe (Ode to Joy)", "fr": "Europe (Ode à la joie)", "ger": "Europa (Ode an die Freude)",
        "ita": "Europa (Inno alla gioia)", "spa": "Europa (Oda a la alegría)", "pol": "Europa (Oda do radości)",
        "ru": "Европа (Ода к радости)", "cz": "Evropa (Óda na radost)"}
CELLS = (18, 12)                # cells across, down: 1.5 x D-Day's 12 x 8 per side (v2; v1 was 36 x 24)
CASE = 327680.0                 # map units a cell is across (rusemod.bigmap.CASE)
M = 260.0                       # map units a metre (rusemod.realplace.M)
PLAYERS = 8                     # 4 v 4
MOVEMENT_LEAST_M = 40.0         # the smallest circle the movement's blocks are filled back with (map.toml
                                # movement_least; the engine's own 5 m overflowed the 16-bit graph: with 40 m the sea
                                # takes 24,580 of its 65,535 list entries, measured by generator/nav_budget2.py)
MOVEMENT_PITCH_M = 300.0        # the movement lattice's circles this far apart (map.toml movement_pitch): bigmap's own
                                # 354 m leaves the 16-bit graph no room for Europe's coast (the 80 km test map: 630 m)

# The desert's towns (North Africa, the Middle East) in the North African campaign's own buildings (design
# decision, 2026-11-07): the new map loads the game's Africa decor set beside D-Day's France one (map.toml
# decor_sets, an extension of the R.U.S.E. 2.0 engine in this project: patches/ruse20-engine-all.patch). Only the
# old v1 generator (build_map.py) reads this; build_v2.py loads no extra decor set.
AFRICA_BUILDINGS = False         # v2: off (the Africa decor set beside France's crashed the game on load)
DESERT_SECTORS = ("LEVANT",)
# v2: Africa is not on the map: its land made sea (design decision, 2026-11-07: "without Africa")
AFRICA = ("MAR", "DZA", "TUN", "LBY", "EGY", "SAH", "SDN", "MRT", "MLI", "NER", "TCD")

# The coast as the movement graph can hold it (generator/nav_budget.py measures it with the engine's own steps):
COAST_SMOOTH_PX = 0             # relief samples (19.7 game m) the coast is opened and closed by
COAST_MIN_ISLAND_KM2 = 0.0      # islands smaller than this (real km²) are made sea

# The sea and the lakes blocked by the mod's own movement blocks along a simpler coast (europa/seablocks.py), the
# water itself a thin layer to the build's own blocking: Europe's coast traced by the build overflowed the movement
# graph's 16-bit lists ("the graph would be too big for its 16-bit numbers").
SEA_BLOCKS_OWN = True

# Natural Earth's borders as Germany sees them (internationally recognised: Crimea in Ukraine, Kosovo, one Cyprus)
COUNTRIES = "ne_10m_admin_0_countries_deu"

# --- the frame over Europe (projected km) -----------------------------------------------------------------------
LON0, LAT0 = 10.0, 52.0
EARTH_R = 6371.0088             # km, mean radius
X0, X1 = -2000.0, 2500.0        # west .. east edge (km): Atlantic west of Portugal .. past Moscow
Y0, Y1 = -1850.0, 1150.0        # south .. north edge (km): Algeria's coast / Crete .. Oslo, Helsinki, St Petersburg
# download box (degrees) round the frame's corners, with a margin
BBOX = (-27.0, 30.5, 54.0, 63.5)   # west, south, east, north

# --- land bridges ("causeways") across straits: ground units can't cross the sea (R.U.S.E. has no navy), and land
# no unit can reach crashes the game when a unit is ordered onto it (rusemod.nav, MOD_FORMAT §8 "open"). So the big
# islands are joined to the mainland by causeways that carry a road; every other island is blocked to ground units.
# Each: name, the (lon, lat) points it runs through, its width in real km.
CAUSEWAYS = [   # v2: one hex wide (45 km real at 1:198), so D-Day's road tiles can cross; the long ones dropped
    ("Channel (Dover - Calais)", [(1.30, 51.13), (1.85, 50.96)], 45.0),
    ("North Channel", [(-5.72, 54.84), (-5.12, 54.85)], 45.0),
    ("Oresund", [(12.62, 55.62), (12.97, 55.58)], 45.0),
    ("Great Belt", [(11.14, 55.33), (10.81, 55.31)], 45.0),
    ("Little Belt", [(9.79, 55.51), (9.70, 55.53)], 45.0),
    ("Strait of Messina", [(15.62, 38.26), (15.70, 38.22)], 45.0),
    ("Strait of Bonifacio", [(9.17, 41.39), (9.20, 41.24)], 45.0),
    ("Bosporus", [(29.00, 41.03), (29.07, 41.05)], 45.0),
    ("Euripus (Euboea)", [(23.58, 38.46), (23.61, 38.47)], 45.0),
]

MAP_W = CELLS[0] * CASE        # map units across (5,898,240 = 22.69 km)
MAP_H = CELLS[1] * CASE         # map units down   (3,932,160 = 15.12 km)
SCALE = (X1 - X0) * 1000.0 * M / MAP_W   # real metres per game metre (~198.4)
