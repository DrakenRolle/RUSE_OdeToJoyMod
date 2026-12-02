# Notices and attributions

Ode to Joy, a Europe map for R.U.S.E.: the generator, the tools and the engine patch in this repository.
Copyright (C) 2026 DrakenRolle.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, version 3 ([LICENSE](LICENSE)). It is distributed in the hope
that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See the GNU General Public License for more details.

## The engine

- **R.U.S.E. 2.0 Project** by sneadtristen6 and contributors, https://github.com/sneadtristen6/R.U.S.E-2.0-Project,
  licensed GPL-3.0-only. It is included as a git submodule (`RUSE-2.0-Project`, commit
  `353690c7c9345f194ef354586270ea5f2ac3642c`) and is not copied into this repository. The generator imports it as a
  library (`rusemod`).
- `patches/ruse20-engine-all.patch` modifies that engine. It is a derivative work and is licensed under the same
  GPL-3.0. The engine's own third-party notices are in `RUSE-2.0-Project/THIRD_PARTY_NOTICES.md`.

## The open data the map is made from

The generator downloads these with `generator/fetch_data.py`. They are not stored in this repository.
`data/raw-manifest.sha256` lists the exact files. The mod that the generator writes on your PC carries a short form
of these attributions in its `CREDITS.toml`; this file has them in full.

- **Natural Earth** (https://www.naturalearthdata.com), 1:10m vectors, release v5.1.2, from
  github.com/nvkelso/natural-earth-vector. Coast, borders (`admin_0_countries_deu`, the borders as Germany
  recognises them), rivers, lakes, populated places and regions. **Public domain.**
  "Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com."
- **Terrain Tiles on AWS** (https://registry.opendata.aws/terrain-tiles/), Terrarium encoding, zoom 7. Elevation.
  This is open data that Mapzen/Tilezen (joerd) combined from many sources. **Modified:** the generator resamples it
  onto the map and scales the heights to the game. The required attribution, quoted word for word (the whole list)
  from https://github.com/tilezen/joerd/blob/master/docs/attribution.md:

  ```
  * ArcticDEM terrain data DEM(s) were created from DigitalGlobe, Inc., imagery and
    funded under National Science Foundation awards 1043681, 1559691, and 1542736;
  * Australia terrain data © Commonwealth of Australia (Geoscience Australia) 2017;
  * Austria terrain data © offene Daten Österreichs – Digitales Geländemodell (DGM)
    Österreich;
  * Canada terrain data contains information licensed under the Open Government
    Licence – Canada;
  * Europe terrain data produced using Copernicus data and information funded by the
    European Union - EU-DEM layers;
  * Global ETOPO1 terrain data U.S. National Oceanic and Atmospheric Administration
  * Mexico terrain data source: INEGI, Continental relief, 2016;
  * New Zealand terrain data Copyright 2011 Crown copyright (c) Land Information New
    Zealand and the New Zealand Government (All rights reserved);
  * Norway terrain data © Kartverket;
  * United Kingdom terrain data © Environment Agency copyright and/or database right
    2015. All rights reserved;
  * United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data
    courtesy of the U.S. Geological Survey.
  ```

- **ESA WorldCover 10 m 2021 v200** (https://esa-worldcover.org), the coarsest overview of each 3° tile. Land cover.
  Licensed under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
  "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover
  consortium."
  **Modified:** the generator resamples the land cover onto the map and classifies it into the map's own ground and
  hex classes (farmland, woods, marsh and others).

## The game

R.U.S.E. is a game by Eugen Systems, published by Ubisoft. All rights in the game, its data and its names belong to
them. This project is unofficial and non-commercial. It is not affiliated with or endorsed by Eugen Systems or
Ubisoft.

No game files are in this repository or its releases. `data/dday/` holds only facts measured on the game's D-Day map:
tile numbers, coordinates, counts and the game's own type and object names. These are meaningful only when applied to
an owned copy of the game. The build reads the player's own installed copy, and it writes the modded copy on the
player's PC.

The releases attach no ready-made mod folder. The generated mod's cover picture and its towns' movement are laid out
from D-Day's own cover and walkability under each tile, read from the player's installed game while the map is
generated, so every player generates the mod on their own PC instead of downloading it.
