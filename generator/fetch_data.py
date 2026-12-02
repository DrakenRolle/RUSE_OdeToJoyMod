"""Downloads the open data the map is made from into data/raw, then checks it against data/raw-manifest.sha256 (the
files the released map was made from: the same files give the same map).

  - Natural Earth 1:10m vectors (public domain), release v5.1.2: 14 layers, ~150 MB (europa/fetch.py);
  - AWS Terrain Tiles, Terrarium encoding (open data), zoom 7 over Europe: 570 tiles, ~32 MB (europa/fetch.py);
  - ESA WorldCover 2021 v200 (CC BY 4.0), the coarsest overview of each 3 x 3 degree tile, read by HTTP range
    requests: 253 tiles, ~9 MB (europa/landcover.py).

Each file is downloaded once; files already there are kept (delete one to fetch it again).

    python fetch_data.py                    # download what is missing, then check
    python fetch_data.py --check            # only check
    python fetch_data.py --write-manifest   # (maintainers) write the manifest from the files in data/raw

Exit 0: every file there and as the manifest says; 1: files missing (a download failed: run it again); 2: files
there but different from the manifest (the data changed upstream: the map will differ from the release, and players
with different builds can't play together).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from europa import config as C
from europa import fetch
from europa import landcover as L

MANIFEST = C.DATA / "raw-manifest.sha256"


def wanted() -> list[Path]:
    """Every file in data/raw the generator reads, sorted."""
    files = [C.RAW / "ne" / f"{n}.geojson" for n in fetch.NE_LAYERS]
    files += [fetch.terrarium_path(z, x, y) for z, x, y in fetch.terrarium_tiles()]
    files.append(L.DIR / "esa_worldcover_grid.geojson")
    files += [L.DIR / f"{name}.png" for name, _w, _n in L.tiles_needed()]
    return sorted(set(files))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(C.RAW).as_posix()


def write_manifest() -> int:
    files = wanted()
    missing = [p for p in files if not p.is_file()]
    if missing:
        print(f"{len(missing)} file(s) missing, no manifest written: {[rel(p) for p in missing[:10]]}")
        return 1
    lines = [f"{sha256(p)}  {rel(p)}" for p in files]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{MANIFEST}: {len(lines)} file(s)")
    return 0


def check() -> int:
    if not MANIFEST.is_file():
        print(f"no manifest ({MANIFEST}): nothing to check against")
        return 0
    expect = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            expect[name.strip()] = digest
    missing, differ = [], []
    for name, digest in sorted(expect.items()):
        p = C.RAW / name
        if not p.is_file():
            missing.append(name)
        elif sha256(p) != digest:
            differ.append(name)
    ok = len(expect) - len(missing) - len(differ)
    print(f"data/raw: {ok} of {len(expect)} file(s) as the manifest says, {len(missing)} missing, "
          f"{len(differ)} different")
    if missing:
        print("  missing (a download failed? run fetch_data.py again): " + ", ".join(missing[:10])
              + (" ..." if len(missing) > 10 else ""))
        return 1
    if differ:
        print("  different from the files the released map was made from (the map built from them will differ, and "
              "its join code too): " + ", ".join(differ[:10]) + (" ..." if len(differ) > 10 else ""))
        return 2
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="only check data/raw against the manifest")
    ap.add_argument("--write-manifest", action="store_true", help="write data/raw-manifest.sha256 from data/raw")
    args = ap.parse_args()
    if args.write_manifest:
        return write_manifest()
    if not args.check:
        print("Natural Earth and elevation tiles ...", flush=True)
        fetch.fetch_all()
        print("ESA WorldCover ...", flush=True)
        L.fetch_all()
    return check()


if __name__ == "__main__":
    sys.exit(main())
