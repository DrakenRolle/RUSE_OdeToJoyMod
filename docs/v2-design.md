# Europe v2: 18 × 12 cells, looking like D-Day

These are the results of the 2026-11-07 research: four read-only investigations of the game's own files, done before
v2 was built. The scripts that did the measuring are in [`data/dday/scripts/`](../data/dday/scripts/), and the facts
the generator uses are in `data/dday/*.json`. This is the plan as it was written then. Some numbers changed during the
build: the released map has 59 towns, 46 depots and 13 bridges (see the [README](../README.md) and the
[CHANGELOG](../CHANGELOG.md)).

## Why v1 looked bad

| What v1 showed in the game | Cause (measured) |
|---|---|
| No trees | The scenery grid records count each cell's objects per view distance: close byte 2 ≈ n/64, middle byte 2 ≈ n/65, far byte 2 ≈ n/29. Our grown cells kept a placeholder 1. A forest cell holds 20–60× more trees at far range than its record claims; towns mostly fit. Second suspect: bigmap doubled `TStaticLevelBuildManager.CaseSize` to 327,680, while every shipped map uses 81,920. |
| Pixelated, flat ground | `swatch:dday:*` textures are 20–46 m squares, repeated and mirrored, inside a 9.85 m-pixel area mask. |
| Ugly depots | Depots stood on the road line with no rotation. D-Day places each one 46 m off a straight road, its local −y side facing the road. |

## How D-Day is dressed

- **Hex tiles.** D-Day is built from hexagonal landscape tiles on an exact hex grid: a = 226.831 m (58,976.1 map units)
  centre to centre, neighbours at 30°/90°/150°. Centres are (5,005.3, −16,583.9) + i·(0, 58,976.1) + j·(51,074.8, 29,488.0).
- **Tile set.** 843 tile references: 100 distinct (81 single hexes, 19 multi-hex). Each is turned in 60° steps, never
  mirrored, at scale 1.0. A tile holds 2.7–20 k objects (plants, stones, stickers, trees, props).
- **Roads.** These are part of the tiles: 58 of 81 single hexes carry asphalt. Edge crossings sit at the edge
  midpoints, so the tiles fit together like Wang tiles. Towns are tiles too (about 18 town hexes).
- **Ground picture.** Each tile's picture belongs to that tile. The seams between hexes are hard edges.
- **Scale.** 15.2 M placements in 10.3 MB, about 0.68 B per object, because everything is a nested reference.

## The v2 plan

1. **Engine patches**
   - (a) Real grid counts: per cell and per distance, from the final scenery's object masks and places.
   - (b) `STATIC_MOST = 72`, so `CaseSize` stays 81,920 on 18 × 12.
   - (c) Referenced sections: `[[section]] block = <D-Day block>`, placed by reference, costing about 30 B per place.
     D-Day's own top references are hidden by sinking them, not erased, so its blocks stay.
   - (d) `grow_tiles` keeps D-Day's own picture tiles in their 12 × 8 cells, so stamps can read them. `div_map` grows
     too. Stamps get a `hex` footprint and `edge = "none"`.
   - (e) The erase no longer re-opens water: list the types instead of `what = vegetation/building`, or order the
     cleared opens before the mod's blocks.
   - (f) Road model: pieces of 8,000 map units, D-Day's old pieces dropped when the roads are taken out, and
     `StripError` turned into a warning.
2. **Generator**
   - **Grid.** D-Day's hex grid over 18 × 12 cells: 116 × 67 = 7,772 sites. Each land hex gets a D-Day tile of its
     class (farmland, forest, marsh/bank, town), turned in 60° steps, with a hex stamp of that tile's own picture.
   - **Roads.** Paths through hex edge midpoints (a Steiner tree joining 60 towns and 8 HQs), using road tiles chosen
     by their edge set (straight 96/116/117/125, bends 108/69/115/114/123, T 111/68/109, Y 204/122, crossroads
     211/208/110/182, dead ends 112/155). `roads.toml` follows the tiles' own road centrelines.
   - **Coasts and banks.** Hexes not fully dry get D-Day clumps (990, 416, 415, 309, 300, sand 327) on a ~60 m
     jittered grid, only where dry.
   - **Rivers.** Natural Earth scalerank ≤ 5, plus Rhône, Po, Duero, Don, Dniester and Garonne: about 95 game km.
     They are 32 m wide (D-Day's own). The water level sits 2 m under the banks; the bed is cut 7.5 m deep with a
     12 m levee. Water is drawn as line strokes with `block = false`, and units are kept out by `movement.toml`
     circles of 18.5 m every 18.5 m. Bridges stand at straight, square-on crossings, using D-Day's three kinds with
     stretch 0.9–2.0.
   - **Movement budget.** At pitch 300 m and least 40 m: lattice 15,250 + sea ~2,100 + rivers ~8,400 + ~62 per
     bridge ≈ 35 k of 65,535 list entries.
   - **Depots.** About 150, 46 m off straight roads, turned to face them. Each is dressed with a section copied from
     the 120 m square around D-Day depot item 18 (2879749, 1789658; rotation 2.597), with its footprint and road band
     left out.
3. **Test first.** A small test map checks the core risks in the game before the whole map is built: trees visible,
   referenced tiles, hex stamps, river with a bridge, depot, town hexes.
