# Changelog

All notable changes to Ode to Joy are listed here. Versions follow [Semantic Versioning](https://semver.org).

## [0.2.0] – 2026-12-19

Fixes from the first playtests on Steam (build "v2_full7", engine build fingerprint `FZNG-BD8M`):

- **Units could cross the sea.** Water narrower than about 280 m (55 km real) counted as land, and a 60 m strip of
  shallow water ran along every coast. Now only water narrower than 120 m counts as land, the strip is 30 m wide, and
  smaller sea blocks close the straits: 0.01 % of the water more than 60 m from land is left to units.
- **Mountains were passable.** The mountains' rock hexes and the mountain forests are now closed to vehicles, like
  D-Day's forests: tanks cross a mountain range on its roads. Infantry still climb them.
- **Tanks hid in woods.** The wooded hexes no D-Day tile covers (mountain forests, wooded coasts and river banks)
  hid units but were open to vehicles, so whole tank groups stood unseen in them. They are now closed to vehicles.
- Tracks through the woods now also reach ground that the closures would leave reachable only through a town.
- The vehicles' movement graph now uses 92 % of its 16-bit lists (71 % before); the infantry's 44 %.

## [0.1.0] – 2026-12-02

This is the first release: the **v2 map**, "Europe (Ode to Joy)", an 8-player (4 v 4) BATTLES map for R.U.S.E.
The map files are the build the author calls "v2_full5". The engine build fingerprint is `1M9E-JBJH` on the current
Steam version of the game.

### The map

- 18 x 12 cells (1.5 times D-Day in each direction, about 22.7 x 15.1 km in game), dressed with D-Day's own hex tiles
  laid by reference on D-Day's hex lattice. Each hex is 227 m across.
- Europe from the Atlantic to the Volga, with the British Isles, southern Scandinavia, Turkey and the Levant. North
  Africa is left off the map.
- 8 HQs: London, Paris, Madrid and Rome (West) against Berlin, Warsaw, Vienna and Moscow (East).
- 59 towns, built from D-Day's town clusters, with names in the game's languages.
- Big rivers that are real water (32 m wide, 38 m for the Danube and the Volga) and can only be crossed at 13
  bridges. Causeways link the big islands to the mainland.
- One road network of D-Day's road tiles, and 46 supply depots beside the roads.
- 27 sectors (countries, and regions made of the small ones), relief from open elevation data, and forests from ESA
  WorldCover.

### Fixed in build v2_full5 (since v2_full3, the last build played in game)

- **Bridges:** both Vistula bridges at Warsaw were closed and are now open. All 13 bridges are open in both movement
  graphs (infantry and vehicles).
- **Solid towns:** towns now have their own movement (75 town local maps in each graph). Buildings are closed (99.6%)
  and the streets are open.
- **Woods:** big forests are closed to vehicles only. Infantry can still enter them, roads and tracks run through
  them, and D-Day's clearings stay open.
- **Hiding:** units now hide in woods. The cover grid is square and centred like on every shipped map, and it is laid
  from D-Day's own cover under each tile (about 74% of a wood hex hides).

### Building and repository

- `generator/build_v2.py` generates the mod and runs the engine build (`--check`, `--instance`, `--movement-check`,
  `--game`, `--fresh`).
- `patches/ruse20-engine-all.patch`: the changes this map needs in the R.U.S.E. 2.0 engine, against the pinned engine
  commit `353690c`. This one patch replaces the older partial patches.
- `tools/setup.ps1` (engine submodule, patch, Python environment), `tools/build.ps1` (data, map and instance in one
  go), `tools/make_instance.py` (an instance from a mod folder you generated), `tools/start-game.bat` and
  `tools/start-studio.bat`.
- `generator/fetch_data.py` and `data/raw-manifest.sha256`: the open data is downloaded and checked file by file.
  Natural Earth is pinned to v5.1.2. A fresh clone gives a mod folder identical to the one this release was made
  from.
- `data/dday/v2_depot_spots.json` freezes the depot spots that the release was built with.
- The generator and the D-Day research scripts find the game folder through `RUSE_GAME_DIR`, `--game` or Steam, with
  no fixed default path. (The engine patch's own tests that read the game still default to the author's folder: set
  `RUSE_GAME` for them, see docs/BUILDING.md.)
- No ready-made mod is attached to the release, only the engine patch. The generated mod's cover picture and its
  towns' movement are laid out from D-Day's own data under each tile, so every player generates the mod on their own
  PC from their own copy of the game (docs/BUILDING.md).

### Known issues and untested points

- 75 local maps in each movement graph is more than any shipped map has (48, on CompassRose). It has not been tried
  in the game yet.
- One movement circle has 43 links; the most on any shipped map is 37.
- A shallow strip along the coasts is walkable.
- A few roads enter a town without a "way in" circle at the town's rim.
- Berlin's HQ stands on mended ground beside the town.
- The map's game type stays the 3 v 3 one of the D-Day scenario it is built on (now with 8 starting points).
- Everything listed under "Fixed in build v2_full5" was built and checked offline, but it has not been played yet.
- A full 4 v 4 online game with 8 human players has not been reported yet.
- The build prints one warning: D-Day's own buildings, which the map erases, may leave their ground closed to units
  (invisible obstacles). Every build since v2_full3 has printed it; its effect in the game has not been checked.
- The first engine build on a PC takes about 20 minutes, because it fills a cold cache.

[0.1.0]: https://github.com/DrakenRolle/RUSE_OdeToJoyMod/releases/tag/v0.1.0
