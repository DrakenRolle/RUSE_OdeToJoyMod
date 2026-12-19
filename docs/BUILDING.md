# Building Ode to Joy

This guide takes you from an empty folder to a playable copy of R.U.S.E. with the **Europe (Ode to Joy)** map: one
8-player (4 v 4) BATTLES map of all of Europe, generated from open geodata and dressed with D-Day's own hex tiles.

You build everything on your own PC: set up (sections 1 and 2), generate the map and build your game copy
(section 3), then play (section 5). The first time this takes about 30 minutes and downloads about 180 MB of open
data; later builds take about 10 minutes. The releases attach no ready-made mod folder, because the generated mod
carries data laid out from your own installed game (see
[what is not in this repository, and why](#what-is-not-in-this-repository-and-why)). If you want to play online with
friends, everyone must end up with the **same build** (see [Multiplayer](#6-multiplayer)).

---

## Prerequisites

- **Windows 10 or 11, 64-bit.**
- **R.U.S.E. on Steam, owned and installed.** The build only *reads* your installed game; it never changes the Steam
  folder. It writes a separate, modded copy of the game (an *instance*) into a folder you choose. Tested with the
  current Steam build (game data revision `190852`).
- **Git for Windows** (https://git-scm.com). Tested with 2.55.
- **Python 3.12, 64-bit** (https://www.python.org, with the `py` launcher). Tested with 3.12.10. The Python
  packages are pinned in `requirements.txt` to the versions the release was built with.
- **Disk space:**
  - repository with the engine: ~80 MB; Python environment (`.venv`): ~210 MB;
  - downloaded open data (`data/raw`): ~180 MB;
  - caches and products (`build/`): ~240 MB; the generated mod (`mod/OdeToJoy`): ~27 MB;
  - the engine's build cache (`%LOCALAPPDATA%\RUSE Mod Platform\cache\build`): up to ~1 GB;
  - the game copy (instance): **~3 GB** when it is on the same drive as the game (unchanged game files are
    hard-linked, not copied), **~6 GB** on another drive.
- **RAM:** 8 GB or more (the generator and the engine build peak at about 4 GB).
- **Internet** for the first setup (GitHub, PyPI) and the data download (GitHub, Amazon S3 open data, ESA
  WorldCover on S3).

---

## 1. Get the code

The repository is private: you need access to it, and Git must be signed in to GitHub (Git Credential Manager comes
with Git for Windows and asks the first time; or `gh auth login`).

```powershell
git clone --recurse-submodules https://github.com/DrakenRolle/RUSE_OdeToJoyMod.git
cd RUSE_OdeToJoyMod
```

`RUSE-2.0-Project` is a **git submodule**: the public [R.U.S.E. 2.0 Project](https://github.com/sneadtristen6/R.U.S.E-2.0-Project)
engine (GPL-3.0), pinned at commit `353690c7c9345f194ef354586270ea5f2ac3642c`. If you cloned without
`--recurse-submodules`, the folder is empty; the setup in the next step fills it.

## 2. Set up

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup.ps1
```

This runs `tools\setup.py` with Python 3.12 and does three things, each only once (running it again is safe):

1. **Engine:** checks out the `RUSE-2.0-Project` submodule at the pinned commit (`git submodule update --init`).
2. **Engine patch:** applies `patches\ruse20-engine-all.patch` to it. The stock engine (and the stock RUSE Launcher /
   RUSE Studio) **cannot build this map**; the patch adds what it needs: grown maps (`map.toml` `grow`,
   `movement_pitch`, `movement_least`), the cover picture (`cover.toml` `[picture]`), town local maps
   (`movement.toml` `[[local_map]]`), road mending, water atlas sharing and more. The setup skips it when it is
   already applied (`git apply --check --reverse`) and copes with a `.patch` file checked out with CRLF line ends.
3. **Python:** makes `.venv` and installs `requirements.txt` (numpy, scipy, pillow).

`tools\setup.ps1 -Check` only reports what is done and changes nothing. `-NoVenv` leaves out step 3.

<details>
<summary>The same by hand</summary>

```powershell
git submodule update --init RUSE-2.0-Project
git -C RUSE-2.0-Project apply --check ..\patches\ruse20-engine-all.patch   # must say nothing
git -C RUSE-2.0-Project apply ..\patches\ruse20-engine-all.patch
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

If `git apply` complains about every hunk, your checkout gave the `.patch` file CRLF line ends: use the setup script,
which converts them, or clone again with `git -c core.autocrlf=false clone ...`.
</details>

---

## 3. Build the map and your game copy

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Instance D:\Games\RUSE-OdeToJoy
```

`tools\build.ps1` runs these steps (all from the `generator` folder, with `.venv`):

| Step | Command | What it does | Time |
| --- | --- | --- | --- |
| Data | `python fetch_data.py` | Downloads what is missing into `data\raw` and checks every file against `data\raw-manifest.sha256` | a few minutes the first time (~180 MB), seconds after |
| Map | `python build_v2.py --instance <folder>` | Generates `mod\OdeToJoy` (~4 min, the first run included), then runs the R.U.S.E. 2.0 build and writes the instance | engine build ~20 min the first time on a PC, ~4-6 min after |

Options of `tools\build.ps1`: `-Check` (run the engine build but write no instance), `-Game <folder>`,
`-MovementCheck` (work out the movement offline, a few minutes more), `-Fresh` (make the groundwork again),
`-SkipFetch`. Without `-Instance` or `-Check` it only generates `mod\OdeToJoy`.

The first time on a PC, the engine build is the slow part (about 20 minutes): it paints the map's ground and works
out its movement, and keeps both in `%LOCALAPPDATA%\RUSE Mod Platform\cache\build` (safe to delete; it is made
again). Building the same map again takes about 4 minutes. It ends with `build: 0 error(s)`, the `fingerprint:` and
the `join code:` (see [Multiplayer](#6-multiplayer)).

<details>
<summary>The same by hand</summary>

```powershell
cd generator
..\.venv\Scripts\python fetch_data.py
..\.venv\Scripts\python build_v2.py                                        # only mod\OdeToJoy
..\.venv\Scripts\python build_v2.py --check                                # + the engine build, writing nothing
..\.venv\Scripts\python build_v2.py --instance D:\Games\RUSE-OdeToJoy  # + a playable copy
```

Set `$env:PYTHONIOENCODING = 'utf-8'` first if your console shows mangled characters.
</details>

### The data

| Source | What | Licence | Files |
| --- | --- | --- | --- |
| [Natural Earth](https://www.naturalearthdata.com) 1:10m, release v5.1.2 (GeoJSON from github.com/nvkelso/natural-earth-vector) | coast, borders (as Germany recognises them), rivers, lakes, places, regions | public domain | 14 layers, ~150 MB |
| [Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/), Terrarium encoding, zoom 7 | elevation | open data (SRTM, GMTED, ETOPO1, EU-DEM and others; see tilezen/joerd attribution) | 570 tiles, ~32 MB |
| [ESA WorldCover](https://esa-worldcover.org) 10 m 2021 v200, coarsest overview of each 3° tile | land cover | CC BY 4.0 (contains modified Copernicus Sentinel data 2021) | 253 tiles, ~9 MB |

`fetch_data.py` exits with 1 when files are missing (a download failed: run it again) and with 2 when files differ
from the manifest (the data changed upstream: your map, and its join code, will differ from the release).

### What the first run makes

The first `build_v2.py` makes the groundwork and caches in `build\` and reuses them afterwards:

- from the open data: `v2_height.npy`, `v2_elev.npy`, `v2_landfrac.npy`, `v2_rivers.pkl` (the relief with the big
  rivers cut in), `v2_lc.npy` (land cover), `v2_plan.pkl` (the hex plan: which D-Day tile goes on which hex, the 59
  towns, the roads), `v2_sectors_2km.npy`;
- read from your game (D-Day, `M04_Cotentin`, read only): `dday_hextiles.json`, `v2_tile_tall.json`,
  `v2_block_shapes.json` and `v2_collision_dday.pkl` (D-Day's walkability and cover under its tiles);
- `v2_depot_spots.json`, where a supply depot fits beside D-Day's straight road tiles: a fresh `build\` starts from
  the table the release was built with, `data\dday\v2_depot_spots.json` (an earlier version of the generator worked
  it out; worked out again from today's tiles it moves the depots, and the map's join code changes). Delete both
  files to work it out again.

The groundwork takes under a minute and the reads from the game about half a minute, so the first run is hardly
slower than the next ones (~4 min in all on a recent PC). `--fresh` makes the groundwork again; deleting `build\`
makes everything again. Every step uses fixed seeds, so the same data and package versions give the same map: a
fresh clone built this way gives a `mod\OdeToJoy` identical, file for file, to the one v0.1.0 was made from. Also
written: `build\v2_preview.png` (the plan from above) and, after an engine build, `build\v2_build_log.txt`.

The generated mod folder `mod\OdeToJoy` holds `mod.toml`, `CREDITS.toml`, `maps\Europa\*.toml` (terrain, roads,
scenario, places, scenery, cover, movement, map), `maps\Europa\cover.png` and the menu pictures,
`files\terrain\*.png` (the heightmap and its areas) and `text\europa.ville_multi.csv` (the names). It is for your own
use: its cover picture and its towns' movement are laid out from your game's D-Day map, so keep it to yourself.
Everyone who wants the map generates their own.

## 4. A game copy from a mod folder you already have

Once `mod\OdeToJoy` is generated, `tools\make_instance.py` builds a game copy from it without generating the map
again, for example a second copy in another folder.

```powershell
.venv\Scripts\python tools\make_instance.py --mod mod\OdeToJoy --instance D:\Games\RUSE-OdeToJoy
```

It runs the same engine build as `build_v2.py --instance`, so the same mod folder gives the same fingerprint and join
code. `--check` runs the build without writing anything; `--game` names the game folder if Steam can't tell.

---

## 5. Play

- **Where the instance goes:** any folder you choose with `--instance` / `-Instance`, for example
  `D:\Games\RUSE-OdeToJoy`, never inside the Steam folder (the engine refuses). Put it on the same drive as the
  game to save space. Building again replaces it (the old copy is set aside while the new one builds), so close
  R.U.S.E. first.
- **Start it:** Steam must be running and signed in to the account that owns R.U.S.E. Then start `RUSE.exe` **in
  the instance folder**, or run

  ```bat
  tools\start-game.bat "D:\Games\RUSE-OdeToJoy"
  ```

- **Find the map:** BATTLES, **(8) Europe (Ode to Joy) (4v4)**. The HQs: London, Paris, Madrid, Rome (team 1)
  against Berlin, Warsaw, Vienna, Moscow (team 2).

Your normal Steam install stays unmodded: start R.U.S.E. from Steam as usual to play without the map.

## 6. Multiplayer

All players need **the same build**. At the end of a build the engine prints the build's fingerprint and, when it
wrote an instance, its join code:

```
fingerprint: FZNG-BD8M
join code: RUSE1:040QGW2P...
```

Compare them: when they match, you have the same build. For v0.2.0 on the current Steam build of the game the
fingerprint is **`FZNG-BD8M`** (v0.1.0: `1M9E-JBJH`, checked on a fresh clone with an empty `build\`). Builds match when everyone uses
the same commit, `fetch_data.py` reports `0 missing, 0 different`, and the same game version is installed.

---

## Troubleshooting

**"R.U.S.E. was not found through Steam"** — the generator looks for the game through Steam's libraries
(`libraryfolders.vdf`, `appmanifest_21970.acf`). Name the folder yourself:
`$env:RUSE_GAME_DIR = 'E:\SteamLibrary\steamapps\common\R.U.S.E'`, or pass `--game` (`-Game` to `tools\build.ps1`).
The folder must hold `RUSE.exe` and `Data\PC`.

**The patch does not apply** — `tools\setup.py` says *"neither applies nor is applied"* when the engine has other
changes or is not at the pinned commit. Check with `git -C RUSE-2.0-Project status` and
`git -C RUSE-2.0-Project rev-parse HEAD` (must be `353690c7...`). To start the engine over (this discards changes in
it): `git -C RUSE-2.0-Project checkout -f 353690c7c9345f194ef354586270ea5f2ac3642c`, then
`git -C RUSE-2.0-Project clean -fd`, then run the setup again. Never update the submodule to a newer engine
commit: the patch is made for this one.

**`RUSE-2.0-Project` is empty, or `No module named 'rusemod'`** — the submodule is not checked out: run
`tools\setup.ps1` (or `git submodule update --init`).

**"the graph would be too big for its 16-bit numbers"** (or another movement or graph limit in the build log) — the
game's movement graphs count in 16 bits, and Europe sits close to their limits. The released settings fit; this
appears when the movement changed: other settings in `generator\europa\config.py` (`MOVEMENT_PITCH_M`,
`MOVEMENT_LEAST_M`, `SEA_BLOCKS_OWN`), other data, or other package versions. Go back to the pinned versions and
the manifest's data; `build_v2.py --movement-check` works the movement out offline and says what is off.

**`fetch_data.py` reports missing files** — a download failed (timeouts, proxy): run it again; files already there
are kept. Behind a firewall, the hosts are `raw.githubusercontent.com`, `s3.amazonaws.com` and
`esa-worldcover.s3.eu-central-1.amazonaws.com`.

**The build ends with errors (exit 2)** — nothing was written; the lines marked `error` say why, and
`build\v2_build_log.txt` keeps the engine's whole report.

**`warning ... buildings erased by name ... leave their ground closed to units`** — expected: every build of this
map since v2_full3 prints it, v0.1.0's included. The map erases D-Day's own scenery type by type, and the engine
warns that the ground under D-Day's erased buildings may stay closed to units. What this means in the game (invisible
obstacles, and where) has not been checked yet; please report it ([TESTING.md](TESTING.md)).

**"R.U.S.E. is still running from the modded copy"** or **"The modded copy ... is in use"** — close R.U.S.E.
(started from that instance) and build again.

**"refusing to build an instance inside the game folder"** — choose an instance folder outside the Steam install.

**Python not found, or the wrong one** — install Python 3.12 (64-bit) with the `py` launcher, or pass it:
`tools\setup.ps1 -Python C:\Path\To\python.exe`.

---

## Running the engine patch's tests

The patch adds tests to the engine (`RUSE-2.0-Project\tests\test_v2_*.py`). Run them from the engine's folder with
its `src` folder on the Python path, as the engine's own `CONTRIBUTING.md` says (without it they stop with
`No module named 'rusemod'`):

```powershell
cd RUSE-2.0-Project
$env:PYTHONPATH = 'src'
$env:RUSE_GAME = 'E:\SteamLibrary\steamapps\common\R.U.S.E'   # your game folder
..\.venv\Scripts\python -m unittest discover -s tests -p "test_v2_*.py"
cd ..
```

The tests that read the game look for it in `RUSE_GAME`; without it they look in one fixed folder (the author's) and
are skipped when the game isn't there. They only read the game.

---

## What is not in this repository, and why

- **No game files.** R.U.S.E. belongs to Eugen Systems and Ubisoft. Like the R.U.S.E. 2.0 Project, this mod
  supports only copies people own on Steam: the build reads your own installed game and writes a modded copy of it
  on your PC. Nothing extracted from the game (textures, models, packs, scripts, pictures) is in the repository or
  in the releases. `data\dday\` holds only facts we measured on D-Day (tile numbers, coordinates, counts, the game's
  own type names), which mean something only when applied to your own copy of the game; the research scripts that
  measured them are in `data\dday\scripts\` (they need the game and are not part of the build).
- **No downloaded data** (`data\raw\`): `fetch_data.py` downloads it from the original sources, so the licences
  and attributions stay with them ([NOTICE.md](../NOTICE.md) lists them in full, the mod's `CREDITS.toml` in
  short); `data\raw-manifest.sha256` pins the exact files.
- **No caches or products** (`build\`, `mod\OdeToJoy`, `.venv`, instances): they are made by the steps above.
  `build\` also holds facts read from your game.
- **No ready-made mod, in the repository or in the releases.** The generated mod folder (`mod\OdeToJoy`) holds a
  cover picture whose cells carry D-Day's own cover bits from under the tile laid there, and town local maps fitted
  to D-Day's own walkability. Both are read from your installed game while the map is generated. They are not
  textures or files of the game, but they are close enough to its data that every player makes them from their own
  copy instead of downloading them. The releases attach only the engine patch.
- **The engine is not copied in**: it is a git submodule of the public GPL-3.0 project, pinned to one commit, and
  our changes to it are one patch file, `patches\ruse20-engine-all.patch`.

## Repository layout

| Path | What |
| --- | --- |
| `generator\build_v2.py` | the map generator (v2, the current map); `generator\europa\` its modules |
| `generator\fetch_data.py` | downloads and checks the open data |
| `generator\build_map.py` | the old v1 generator (36 x 24 cells; legacy, some helpers still used by v2) |
| `generator\render_images.py` | draws the README pictures (`docs\images`) from a finished build; no game access |
| `generator\nav_budget.py`, `nav_budget2.py`, `preview.py` | small v1-era measuring and preview tools |
| `tools\setup.ps1`, `tools\setup.py` | setup: engine submodule, engine patch, `.venv` |
| `tools\build.ps1` | data, map and instance in one go |
| `tools\make_instance.py` | an instance from a mod folder you generated (section 4) |
| `tools\start-game.bat` | starts R.U.S.E. from an instance |
| `tools\start-studio.bat` | opens RUSE Studio from the patched engine, to look at `mod\OdeToJoy` (needs `pywebview`) |
| `patches\ruse20-engine-all.patch` | our changes to the R.U.S.E. 2.0 engine |
| `RUSE-2.0-Project\` | the engine (git submodule) |
| `data\dday\` | facts measured on D-Day (see above) |
| `data\raw-manifest.sha256` | SHA-256 of every downloaded data file the map was made from |
| `docs\v2-design.md` | how the v2 map is designed |
| `docs\TESTING.md` | what to check in the game |
| `LICENSE`, `NOTICE.md` | GPL-3.0; the engine's and the open data's attributions |
| `CHANGELOG.md` | what changed in each release |
