![Ode to Joy – Europe for R.U.S.E.: an 8-player (4 v 4) battle map, generated from open geodata](docs/images/banner.png)

# Ode to Joy: Europe for R.U.S.E.

**Ode to Joy** is one big 8-player (4 v 4) BATTLES map of Europe for the 2010 RTS game **R.U.S.E.** It runs from
Portugal and Ireland to beyond Moscow, and from Oslo, Stockholm and Helsinki to the Mediterranean, Turkey and the
Levant. The map is generated from open geodata: coasts, borders, rivers and towns from Natural Earth, relief from
open elevation data, and forests from ESA WorldCover. It is dressed exactly the way the game's own D-Day map
(Cotentin) is: D-Day's hexagonal landscape tiles (fields, woods, towns, road pieces) are laid by reference on D-Day's
own hex lattice. The [R.U.S.E. 2.0 Project](https://github.com/sneadtristen6/R.U.S.E-2.0-Project) engine, with this
repository's patch applied, then builds the map into a separate, modded copy of **your own** installed game.

This repository has everything you need to build it yourself: the generator, the engine patch, setup and build
scripts, and the exact list of open-data files the release was made from. The
[releases](CHANGELOG.md) attach only the engine patch: there is no ready-made mod to download. You
generate the mod on your own PC, from your own copy of the game
([why](docs/BUILDING.md#what-is-not-in-this-repository-and-why)).

![In the game: Western and Central Europe from the map-table view, from the British Isles to the Mediterranean](docs/images/ingame-europe.jpg)
*In the game: Western and Central Europe from the map-table view, in a 1 v 1 test game. The West's HQ at London (blue)
is on the upper left, the East's HQ (red) on the right; the sector borders run along the countries.*

| | |
| --- | --- |
| ![The whole map from above](docs/images/overview.png) | ![Western and Central Europe close up](docs/images/detail-central.png) |
| **The whole map from above.** D-Day's hex tiles laid over Europe by class (farmland, woods, mountain forest, rock, marsh, towns), the roads, the big rivers with their 13 bridges, the 46 supply depots and the 8 HQs. | **Western and Central Europe close up.** The London, Paris, Berlin, Warsaw and Vienna HQs, towns and rivers named, every bridge drawn (including both Vistula bridges at Warsaw). |
| ![Relief and sectors](docs/images/relief-sectors.png) | ![Hiding and movement around Prague](docs/images/cover-hiding.png) |
| **Relief and sectors.** Relief from open elevation data, scaled to the game and hill-shaded, with the 27 sectors (countries, and regions made of the small ones) and the HQs. | **Hiding and movement around Prague.** The hex plan (left) beside what the build makes of each kind of hex (right): where infantry hide, which woods are closed to vehicles, and the solid towns whose buildings block sight, with each kind's share of hiding or blocking ground. Both halves are drawn from the hex plan. |

The four pictures in the table are drawn by [`generator/render_images.py`](generator/render_images.py) from the
generator's own data; only the picture above them is a screenshot of the game.

## Features

- **Size:** 18 x 12 cells, 1.5 times D-Day's 12 x 8 in each direction. That is about 22.7 x 15.1 km in game, at a
  scale of about 1:198, on a Lambert equal-area projection centred on 10° E, 52° N. One hex is 227 m across, the
  same as on D-Day.
- **Region:** Europe from the Atlantic to the Volga (Kazan, Saratov, Volgograd), with the British Isles, southern
  Scandinavia (Oslo, Stockholm, Helsinki), Turkey and the Levant (Damascus, Amman). North Africa is not on the map:
  its land is turned into sea.
- **8 players, 4 v 4.** The HQs are:
  - **West:** London, Paris, Madrid, Rome.
  - **East:** Berlin, Warsaw, Vienna, Moscow.
- **59 towns**, the 8 HQ cities among them, picked from Natural Earth's populated places (capitals first, then by
  population) and spread evenly over the map. Each town is one of D-Day's own town clusters. Town names appear in the
  game's languages where Natural Earth has them.
- **Big rivers you can only cross at bridges.** The big rivers are real water, 32 m wide like D-Day's (38 m for the
  Danube and the Volga), with their beds cut into the relief. **13 bridges** carry the roads across them. Both Vistula bridges at Warsaw are open to
  infantry and vehicles.
- **Causeways** link the big islands to the mainland, because R.U.S.E. has no navy: Dover–Calais, the North Channel,
  Øresund, the Great Belt, the Little Belt, Messina, Bonifacio, the Bosporus and Euboea. Islands without a causeway
  are closed to ground units.
- **Solid towns** (built, not yet played). The towns have their own fine-grained movement: 75 town "local maps", one for each part of the 59
  towns, in each of the game's two movement graphs. The buildings are walls and only the streets are open, the way
  they are in the game's own towns.
- **Woods closed to tanks, open to infantry** (built, not yet played). Big forests block vehicles and let infantry
  in. Roads and tracks still
  run through them, and D-Day's own clearings stay open.
- **Hiding** (built, not yet played). Infantry hide in woods, and buildings block sight and direct fire, just as on
  D-Day under the same tiles. About 74% of a wood hex hides units; on all the map's land, 35% of the cover cells hide and 3.6% block.
- **Roads and supply.** One connected road network made of D-Day's own road tiles joins every town and HQ.
  **46 supply depots** stand beside the roads (14 of them near the HQs), set back from the road the way D-Day
  places its depots.
- **27 sectors:** the larger countries one each, the small ones merged into regions (Benelux, Alpine States, Central
  Europe, Baltic States, Western Balkans, and others). They come with country labels.
- **Relief** from open elevation data, scaled to the game, with rock and snow on the high mountains.
- **Open data only.** Natural Earth, AWS Terrain Tiles and ESA WorldCover, pinned file by file in
  [`data/raw-manifest.sha256`](data/raw-manifest.sha256).

## Status (v0.2.0)

Players on Steam have played v0.1.0, alone and with friends: the map loads in BATTLES and the frame rate is fine.
Please report what you find, using [docs/TESTING.md](docs/TESTING.md).

**New in v0.2.0 (build "v2_full7"), from those reports; built and checked offline, not yet played:**

- units can no longer cross the sea: straits and the shallow strip along the coasts are closed;
- mountains are closed to vehicles (rock and mountain forests): tanks cross a range on its roads, infantry can climb;
- tanks can no longer hide in the woods no D-Day tile covers (mountain forests, wooded coasts and river banks): they
  are closed to vehicles like D-Day's own forests.

Still from v0.1.0: all 13 bridges open, solid towns (buildings closed, streets open), big woods closed to vehicles,
hiding in woods.

The release builds with **0 errors**. Its engine build fingerprint is **`FZNG-BD8M`** on the current Steam version
of the game.

**Known risks and limits:**

- **75 local maps in each movement graph.** No shipped map has more than 48 (CompassRose), so this is untried in the
  game.
- One movement circle has 43 links; the most on any shipped map is 37.
- The vehicles' movement graph uses 92 % of its 16-bit lists: there is little room for more closures.
- A few roads enter a town without a "way in" circle at the town's rim.
- Berlin's HQ stands on mended ground beside the town, not inside it.
- The map's game type stays the 3 v 3 one of the D-Day scenario it is built on (now with 8 starting points); a
  4 v 4 game type has not been tried.
- A full 4 v 4 online game with 8 human players has not been reported yet.
- The build prints one warning: D-Day's own buildings, which the map erases, may leave their ground closed to units
  (invisible obstacles). Every build since v2_full3 has printed it; its effect in the game has not been checked.

## Requirements

- **R.U.S.E. on Steam, owned and installed.** The build only reads your game. It never changes the Steam folder, and
  it writes the modded copy into a folder you choose.
- **Windows 10 or 11, 64-bit**, with 8 GB of RAM or more. Plan for about 3 GB of disk for the modded copy (about
  6 GB if it is on a different drive from the game), plus up to about 2 GB for the tools, data and caches.
- **Git for Windows** and **Python 3.12 (64-bit)**. The Python packages are pinned in
  [`requirements.txt`](requirements.txt): numpy, scipy and pillow.
- **The patched R.U.S.E. 2.0 engine.** This repository includes it as a git submodule
  ([`RUSE-2.0-Project`](https://github.com/sneadtristen6/R.U.S.E-2.0-Project), pinned at commit `353690c`), and
  [`patches/ruse20-engine-all.patch`](patches/ruse20-engine-all.patch) is applied to it by the setup script.
  The stock engine, R.U.S.E. Launcher and RUSE Studio **cannot** build this map.

## Quick start

The full guide, with every option and a troubleshooting section, is in **[docs/BUILDING.md](docs/BUILDING.md)**.

```powershell
git clone --recurse-submodules https://github.com/DrakenRolle/RUSE_OdeToJoyMod.git
cd RUSE_OdeToJoyMod
powershell -ExecutionPolicy Bypass -File tools\setup.ps1          # engine submodule + patch + .venv

# downloads ~180 MB of open data, generates mod\OdeToJoy from it and your game, and builds the copy
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Instance D:\Games\RUSE-OdeToJoy
```

Generating the map takes about 4 minutes. The first engine build on a PC then takes about 20 minutes, because the
engine works out the ground and the movement and caches them. Later builds take about 4 to 6 minutes. `D:\Games\RUSE-OdeToJoy` is only an example: use any folder
outside the Steam install, ideally on the same drive as the game.

## Playing

1. Start Steam and sign in with the account that owns R.U.S.E.
2. Start `RUSE.exe` **in the instance folder**, or run `tools\start-game.bat "D:\Games\RUSE-OdeToJoy"`.
3. In **BATTLES**, pick **(8) Europe (Ode to Joy) (4v4)**. In other game languages the map is called, for example,
   *Europa (Ode an die Freude)* or *Europe (Ode à la joie)*.

Your normal Steam install stays as it was. Start R.U.S.E. from Steam as usual to play without the map.

**Multiplayer:** every player must own R.U.S.E., build their own copy, and end up with **the same build**. At the end
of a build the engine prints a `fingerprint:` and, when it wrote an instance, a `join code:`. When these match
between players, everyone has the same build. Building the same release (or the same commit with the same
data) on the same game version gives the same fingerprint. See [docs/BUILDING.md](docs/BUILDING.md#6-multiplayer).

## How it works

1. **Open data → groundwork.** [`generator/fetch_data.py`](generator/fetch_data.py) downloads Natural Earth, AWS
   Terrain Tiles and ESA WorldCover, and checks them against the manifest. The generator projects them onto the map,
   scales the relief to the game, traces land and sea, cuts the big rivers into the relief, and picks towns, HQs and
   sectors.
2. **Hex plan.** [`generator/europa/hexplan.py`](generator/europa/hexplan.py) lays D-Day's hex lattice over the
   18 x 12 cells. Each land hex gets a D-Day tile of its class (farmland, woods, mountain forest, marsh or bank,
   town), turned in 60° steps. Road hexes get road tiles chosen by which of their edges the road crosses, so the
   roads form one network through the hex edges, joining the towns and HQs.
3. **Dressing.** [`hexdress.py`](generator/europa/hexdress.py) and [`ddaytiles.py`](generator/europa/ddaytiles.py)
   place D-Day's own scenery blocks **by reference** (block numbers and positions, never copies) and stamp each hex
   with its tile's own ground picture. [`collision.py`](generator/europa/collision.py) writes the towns' local maps,
   the woods' blocks and the cover grid. [`seablocks.py`](generator/europa/seablocks.py) and
   [`rivers.py`](generator/europa/rivers.py) keep units off the sea and the rivers.
4. **Mod folder.** [`generator/build_v2.py`](generator/build_v2.py) writes all of this as a mod in the R.U.S.E. 2.0
   format (TOML files, a heightmap PNG and a cover PNG) into `mod/OdeToJoy`.
5. **Engine build.** The patched R.U.S.E. 2.0 engine reads your installed game, applies the mod and writes a
   complete modded copy (an *instance*) into a folder of your choice. Unchanged game files are hard-linked when the
   folder is on the same drive. This is where the game's own data is used, on your PC only.

**What the engine patch adds** ([`patches/ruse20-engine-all.patch`](patches/ruse20-engine-all.patch), against
engine commit `353690c`, 24 changed and 9 new files, with tests):

- maps bigger than every shipped one, drawn at D-Day's cost per cell; D-Day's own ground tiles are kept so they can
  be stamped elsewhere;
- hex-shaped ground stamps (`shape = "hex"`);
- scenery sections that place the copied map's own blocks by reference (`block = N`), with real scenery-grid counts;
- a coarser movement lattice for big maps (`movement_pitch`, `movement_least`), so the 16-bit movement graph fits;
- a cover picture (`cover.toml` `[picture]`);
- towns with their own movement (`movement.toml` `[[local_map]]`);
- mended road crossings (`Graph.mend_roads`), water-atlas sharing, and more.

The engine's own format reference, with these additions, is `RUSE-2.0-Project/docs/MOD_FORMAT.md` once the patch is
applied. The design notes for this map are in [docs/v2-design.md](docs/v2-design.md).

## Repository layout

| Path | What |
| --- | --- |
| [`generator/build_v2.py`](generator/build_v2.py) | The map generator for the current (v2) map. Writes `mod/OdeToJoy` and, with `--check` or `--instance`, runs the engine build. |
| [`generator/europa/`](generator/europa/) | The generator's modules: `config.py` (every fixed choice), `hexplan.py`, `hexdress.py`, `ddaytiles.py`, `collision.py`, `rivers.py`, `relief.py`, `seablocks.py`, `roads.py`, `sectors_plan.py`, `fetch.py`, `landcover.py`, … |
| [`generator/fetch_data.py`](generator/fetch_data.py) | Downloads the open data into `data/raw` and checks it against the manifest. |
| [`generator/render_images.py`](generator/render_images.py) | Draws the README pictures in `docs/images` from a finished build. |
| [`generator/build_map.py`](generator/build_map.py) | **Legacy:** the old v1 generator (36 x 24 cells, never good in the game). It stays because `build_v2.py` uses some of its helpers. |
| `generator/nav_budget.py`, `nav_budget2.py`, `preview.py` | Small v1-era measuring and preview tools. |
| [`tools/`](tools/) | `setup.ps1` / `setup.py` (engine submodule, patch, `.venv`), `build.ps1` (data, map and instance in one go), `make_instance.py` (an instance from a mod folder you generated), `start-game.bat`, `start-studio.bat` (RUSE Studio from the patched engine). |
| [`patches/ruse20-engine-all.patch`](patches/ruse20-engine-all.patch) | Our changes to the R.U.S.E. 2.0 engine. |
| `RUSE-2.0-Project/` | The R.U.S.E. 2.0 engine, a git submodule pinned at `353690c`. |
| [`data/dday/`](data/dday/) | Facts measured on D-Day (tile tables, tile classes, depot spots): numbers and the game's own names only. The research scripts that measured them are in `data/dday/scripts/`. |
| [`data/raw-manifest.sha256`](data/raw-manifest.sha256) | The SHA-256 of every open-data file the release was made from. |
| [`docs/`](docs/) | [BUILDING.md](docs/BUILDING.md), [TESTING.md](docs/TESTING.md), [v2-design.md](docs/v2-design.md), and the README pictures. |

Not in the repository, and made by the steps above: `.venv/`, `data/raw/` (downloaded), `build/` (caches, some of
them read from your game), `mod/` (the generated mod, made on your PC and never attached to a release) and the
instances.

## Credits and licences

- **Code:** the generator, the tools and the engine patch are licensed under the
  **GNU General Public License v3.0** ([LICENSE](LICENSE)). The generator uses the GPL-3.0 R.U.S.E. 2.0 engine as a
  library, and the patch modifies it.
- **Engine:** the [R.U.S.E. 2.0 Project](https://github.com/sneadtristen6/R.U.S.E-2.0-Project) by sneadtristen6 and
  contributors, GPL-3.0.
- **Data:** Natural Earth (public domain); Terrain Tiles on AWS (SRTM, GMTED, ETOPO1, EU-DEM and others, see the
  attribution notes); ESA WorldCover 10 m 2021 v200 (CC BY 4.0). The full attributions are in [NOTICE.md](NOTICE.md)
  and in the mod's `CREDITS.toml`.

## Disclaimer

R.U.S.E. is a game by Eugen Systems, published by Ubisoft. All rights in the game belong to them. This is an
unofficial, non-commercial fan project, and it is not affiliated with or endorsed by Eugen Systems or Ubisoft.

**This repository and its releases contain no game files.** They contain no textures, models, packs, scripts or
pictures from the game. The map refers to the game's own assets by name and number, and it only works when the
patched engine applies it to **your own copy** of R.U.S.E. You need to own the game on Steam.

For the same reason, the releases attach no ready-made mod. The generated mod's cover picture and its towns' movement
are laid out from D-Day's own cover and walkability under each tile, read from your installed game while the map is
generated. So every player generates the mod on their own PC ([docs/BUILDING.md](docs/BUILDING.md)) instead of
downloading it.
