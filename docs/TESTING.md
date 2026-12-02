# Testing the map in the game

This checklist covers what v0.1.0 has not yet confirmed in the game, most important first. Build your copy first
([BUILDING.md](BUILDING.md)). Then start `RUSE.exe` **in the instance folder** (or run
`tools\start-game.bat "<instance folder>"`), not the game from Steam.

When something is wrong, please note:

- **where:** the nearest town, or the sector;
- **what:** what you did and what you saw;
- **when it crashed:** while loading, in the game, or when leaving;
- **the build:** the `fingerprint:` your build printed.

Screenshots help. Keep them for the bug report, though: they are pictures of the game, so they don't go into the
repository.

## 1. The map loads

- [ ] In **BATTLES**, the map is listed as **(8) Europe (Ode to Joy) (4v4)** (in German: *Europa (Ode an die
      Freude)*).
- [ ] A skirmish against one AI starts, with your HQ in London, Paris, Madrid or Rome.
- [ ] After the game, go back to the menu and load a shipped map (for example D-Day or Tunisia). It loads normally.

## 2. The 8 HQs

- [ ] In a lobby with 8 places, every player gets an HQ. West: London, Paris, Madrid, Rome. East: Berlin, Warsaw,
      Vienna, Moscow.
- [ ] **Berlin:** the HQ stands beside the town, not inside it, on ground the build had to mend (give back to the
      movement graph). Check that units can leave it by road in every direction and that trucks reach the nearby
      depots.

## 3. Solid towns

The towns have their own fine-grained movement now. This is the biggest untried point: 75 town local maps per
movement graph, against at most 48 on any shipped map.

- [ ] Units drive **through the streets** of a town and don't pass through houses (try Paris, London and a small
      town such as Bern or Tirana).
- [ ] Ordering a unit **onto a house** sends it to the nearest street, and the game does not crash.
- [ ] Infantry can enter and garrison buildings as usual.
- [ ] Roads that come into a town lead into its streets. A few roads enter without a "way in" at the town's rim, so
      watch for units that stop at a town's edge or take a long way round.

## 4. Woods: tanks out, infantry in

- [ ] Tanks and trucks **cannot drive into a big forest**. They go round it, or follow the roads and tracks through
      it.
- [ ] Infantry **can** walk into the same forest.
- [ ] Nothing gets stuck in a clearing: units ordered into one can get out again.

## 5. Hiding

- [ ] Infantry in a wood are **hidden** from an enemy that is more than about 100 m away. Good places: the woods east
      of Seville, or around Sofia.
- [ ] Buildings block sight and direct fire across a town.
- [ ] Recon units and planes reveal hidden units as usual.

## 6. Rivers and bridges

- [ ] The big rivers cannot be crossed except on the **13 bridges**.
- [ ] **Warsaw:** both Vistula bridges are open to infantry and to vehicles, in both directions.
- [ ] Units stay on a bridge's deck, don't fall into the river, and don't get stuck at the bridge ends.
- [ ] The causeways (for example Dover–Calais and the Øresund) carry units between the islands and the mainland.

## 7. Coasts, roads and supply

- [ ] Units cannot drive into the sea. A shallow strip along the coast is walkable; that is known, but report places
      where units get stuck there.
- [ ] Trucks fetch supplies from the depots along the roads, and units follow the roads.
- [ ] Units don't stop at invisible obstacles in open country. The build warns that the ground under D-Day's own
      buildings, which the map erases, may stay closed to units; report where this happens.
- [ ] R.U.S.E. cards act on one country or region at a time (the 27 sectors).

## 8. Looks and performance

- [ ] **Zoomed out** to the map table, the relief is visible: the Alps, Pyrenees, Carpathians and Scandinavia.
- [ ] **Zoomed in**, fields, woods and towns look like D-Day's, with trees in the woods, far from D-Day's own corner too
      (Russia, Turkey, Spain, Italy).
- [ ] Town and country names are shown on the map.
- [ ] **Frame rate** while scrolling and zooming: smooth, jerky or unplayable? Also check it in a long game with many
      units.

## 9. With 8 players (4 v 4)

- [ ] An online lobby with 8 human players starts, and everyone has the same build: compare the `fingerprint:` and
      `join code:` each player's build printed.
- [ ] A full 4 v 4 game runs to the end without desyncs or crashes.
