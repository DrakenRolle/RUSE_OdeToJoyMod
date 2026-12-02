# D-Day measuring scripts (research, not part of the build)

These scripts measured the facts in `data/dday/` (`tile_table.json`, `tile_classes.json`, `dday_depots.json`) and the
numbers in [`docs/v2-design.md`](../../../docs/v2-design.md). They did so by reading the game's D-Day map
(`M04_Cotentin`) **read only**, through the R.U.S.E. 2.0 engine's library (`rusemod`). The map generator does not run
them; it only reads the committed JSON files.

To run one again you need your own installed R.U.S.E. and the patched engine (`tools/setup.ps1`):

```powershell
$env:PYTHONPATH = "$PWD\RUSE-2.0-Project\src"
$env:RUSE_GAME_DIR = "E:\SteamLibrary\steamapps\common\R.U.S.E"   # only if Steam can't tell where the game is
.venv\Scripts\python data\dday\scripts\dday_tiles.py
```

They find the game through `RUSE_GAME_DIR` (or the engine's `RUSE_GAME`), else through Steam (`_game.py`); there is
no fixed default path. They are quick research tools, kept as they were used. Some of them depend on what an earlier one wrote (for example
`descs.pkl`, `blocks.pkl` or `places.pkl`), and two (`coast_share.py`, `s13_pieces.py`) look at outputs of the
generator.

**Game data:** several scripts write intermediate files beside themselves, and some of those hold raw data read from
the game (for example `dday_scenery.bin`, D-Day's scenery member, and the `*.pkl` / `*.npy` dumps). The repository's
`.gitignore` keeps them out. Never commit or share them.
