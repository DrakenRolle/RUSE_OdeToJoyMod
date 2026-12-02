"""Writing the mod's files (the R.U.S.E. 2.0 mod format, docs/MOD_FORMAT.md section 8) with the engine's own writers,
and reading each back as the build does (rusemod.build.read_map_file)."""
from __future__ import annotations

import csv
import io
from pathlib import Path

LANG_FIELDS = {"us": "NAME_EN", "fr": "NAME_FR", "ger": "NAME_DE", "ita": "NAME_IT", "spa": "NAME_ES",
               "pol": "NAME_PL", "ru": "NAME_RU", "jpn": "NAME_JA", "sc": "NAME_ZH"}
LANGS = ("us", "fr", "ger", "ita", "spa", "pol", "ru", "cz", "jpn", "sc")

CREDITS = """# Ode to Joy: where this map comes from (keep this file with the map)
title = "Europe (Ode to Joy), a R.U.S.E. map generated from open data"
borders_rivers_lakes_roads_places = "Natural Earth (public domain), naturalearthdata.com; borders as Germany sees them (admin_0_countries_deu)"
elevation = "Terrain Tiles on AWS (Terrarium): open data from SRTM, GMTED, ETOPO1, EU-DEM and others (github.com/tilezen/joerd, docs/attribution.md)"
land_cover = "ESA WorldCover 10m 2021 v200 (c) ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, CC BY 4.0"
engine = "Built with the R.U.S.E. 2.0 Project (GPL-3.0), github.com/sneadtristen6/R.U.S.E-2.0-Project"
game = "R.U.S.E. belongs to Eugen Systems and Ubisoft; this mod changes only the game's data, on a copy you own."
"""


VERSION = "0.1.0"
DESCRIPTION = ("One map of all Europe, 18 x 12 cells (1.5 x D-Day each way), dressed with D-Day's own hex tiles: "
               "relief, rivers crossed by bridges, forests, towns, roads and sectors generated from open geodata. "
               "8 players, 4 v 4.")                     # v2 (build_v2.py)
DESCRIPTION_V1 = ("One map of all Europe, 36 x 24 cells (3 x D-Day each way): relief, forests, rivers, towns, roads "
                  "and sectors generated from open geodata. 8 players, 4 v 4.")   # the old v1 (build_map.py)


def mod_toml(description: str = DESCRIPTION, version: str = VERSION) -> str:
    return ('[mod]\n'
            'id = "ode-to-joy"\n'
            'name = "Ode to Joy: Europe"\n'
            f'version = "{version}"\n'
            'authors = ["DrakenRolle"]\n'
            f'description = "{description}"\n')


def write(path: Path, text) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


def text_csv(rows: list) -> str:
    """rows: {key, game_key, us, fr, ...} -> a text/<name>.ville_multi.csv."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["key", "game_key", *LANGS])
    for r in rows:
        w.writerow([r["key"], r["game_key"], *[r.get(lang, "") for lang in LANGS]])
    return buf.getvalue()


def names_of(props: dict, fallback: str) -> dict:
    out = {}
    for lang, field in LANG_FIELDS.items():
        v = (props.get(field) or "").strip()
        if v:
            out[lang] = v
    out.setdefault("us", fallback)
    return out


def check(mod: Path, folder: Path) -> list:
    """Every map file read back the way the build reads it."""
    from rusemod.build import read_map_file
    said = []
    for f in sorted(folder.glob("*.toml")):
        rows = read_map_file(mod, f)
        said.append(f"{f.name}: {len(rows) if hasattr(rows, '__len__') else 'ok'} row(s) read back")
    return said
