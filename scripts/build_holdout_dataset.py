#!/usr/bin/env python3
"""Build a copy of the merged YOLO dataset with reference test sites held out.

Nothing is copied or deleted: the output folder holds symbolic links to the
kept images and labels of the source dataset, so the source stays untouched
and Ultralytics writes its label caches into the output folder.

A crop is held out when
  * its source image footprint (SWISSIMAGE tile from the filename, flight
    image from the GeoTIFF header) comes within --buffer-m of a reference tile
    (or within --wide-buffer-m of a tile named in --wide-buffer-tiles),
  * or it appears in a crop-matching CSV (match_crops_to_tiles.py) with a
    score >= --match-threshold (for sources without coordinates, e.g. Einari),
    or could not be matched (mostly padding) and --hold-out-unchecked is set.
Sources without coordinates and without a matching CSV are kept and reported.

--drop-random-crops N builds a size-matched control: after the rules above,
whole source images farther than --drop-min-distance-m from every reference
tile are removed in random order until at least N more crops (or boxes, with
--drop-unit boxes) are gone.

Writes data.yaml, holdout_report.json and held_out_crops.csv to --output-dir.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re
from pathlib import Path

import rasterio
from shapely.geometry import box

SWISSIMAGE_RE = re.compile(r"swissimage-dop10_(\d{4})_(\d{4})-(\d{4})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dataset", type=Path, required=True, help="Merged dataset with source_manifest.csv")
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="Folder of reference shapefiles named after their SWISSIMAGE tile")
    parser.add_argument("--flight-raster-dir", type=Path, required=True, help="Folder with the flight-image GeoTIFFs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--buffer-m", type=float, default=100.0)
    parser.add_argument("--wide-buffer-m", type=float, default=0.0,
                        help="Larger exclusion radius for the tiles in --wide-buffer-tiles")
    parser.add_argument("--wide-buffer-tiles", nargs="*", default=[],
                        help="Reference tiles (<year>_<E>-<N>) that get --wide-buffer-m")
    parser.add_argument("--match-csv", type=Path, nargs="*", default=[], help="Outputs of match_crops_to_tiles.py")
    parser.add_argument("--match-threshold", type=float, default=0.9)
    parser.add_argument("--hold-out-unchecked", action="store_true",
                        help="Also hold out crops the matcher skipped (too little real image)")
    parser.add_argument("--drop-random-crops", type=int, default=0,
                        help="Also remove random far-away source images until this many extra crops are gone")
    parser.add_argument("--drop-unit", choices=("crops", "boxes"), default="crops")
    parser.add_argument("--drop-min-distance-m", type=float, default=20000.0)
    parser.add_argument("--drop-seed", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    return parser.parse_args()


def tile_box(name: str):
    match = SWISSIMAGE_RE.search(name)
    if not match:
        return None
    east, north = int(match.group(2)) * 1000, int(match.group(3)) * 1000
    return box(east, north, east + 1000, north + 1000)


def flight_box(name: str, raster_dir: Path):
    path = raster_dir / (name if name.endswith(".tif") else f"{name}.tif")
    if not path.is_file():
        return None
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 2056:
            raise ValueError(f"{path} is not in EPSG:2056")
        return box(*src.bounds)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"{args.output_dir} is not empty; remove it first")

    sites = {}
    for shp in sorted(args.reference_dir.glob("*.shp")):
        footprint = tile_box(shp.stem)
        if footprint is None:
            raise SystemExit(f"Cannot parse a SWISSIMAGE tile from {shp.name}")
        sites[shp.stem] = footprint
    wide = {name for name in sites if any(key in name for key in args.wide_buffer_tiles)}
    if len(wide) != len(args.wide_buffer_tiles):
        raise SystemExit(f"--wide-buffer-tiles matched {sorted(wide)}")
    zone = {name: geom.buffer(max(args.wide_buffer_m, args.buffer_m) if name in wide else args.buffer_m)
            for name, geom in sites.items()}

    matched = {}
    for match_csv in args.match_csv:
        with match_csv.open() as handle:
            for row in csv.DictReader(handle):
                if row["group"] != "crop":
                    continue
                if float(row["score"]) >= args.match_threshold:
                    matched[os.path.basename(row["crop"])] = (f"image match {float(row['score']):.3f} with {row['tile']}")
                elif not row["tile"] and args.hold_out_unchecked:
                    matched[os.path.basename(row["crop"])] = (
                        f"not checkable by image matching (valid fraction {row['valid_fraction']})")

    with (args.source_dataset / "source_manifest.csv").open() as handle:
        manifest = [row for row in csv.DictReader(handle) if row["final_split"] in args.splits]

    footprints, unresolved = {}, set()
    for name in sorted({row["source_tiff"] for row in manifest if row["source_tiff"]}):
        geom = tile_box(name) or flight_box(name, args.flight_raster_dir)
        if geom is None:
            unresolved.add(name)
        footprints[name] = geom
    if unresolved:
        raise SystemExit(f"No footprint for source images: {sorted(unresolved)}")

    dropped = set()
    if args.drop_random_crops:
        crops_per_source = collections.Counter()
        for row in manifest:
            if row["source_tiff"] and row["final_split"] != "test":
                crops_per_source[row["source_tiff"]] += 1 if args.drop_unit == "crops" else int(row["bbox_count"])
        pool = sorted(name for name, geom in footprints.items() if geom is not None
                      and crops_per_source[name]
                      and min(geom.distance(site) for site in sites.values()) > args.drop_min_distance_m)
        random.Random(args.drop_seed).shuffle(pool)
        total = 0
        for name in pool:
            if total >= args.drop_random_crops:
                break
            dropped.add(name)
            total += crops_per_source[name]
        if total < args.drop_random_crops:
            raise SystemExit(f"Only {total} {args.drop_unit} available for random removal")

    held_out, kept = [], collections.Counter()
    removed = collections.Counter()
    boxes = collections.Counter()
    excluded_sources = {}
    for row in manifest:
        source, split, image = row["source_dataset"], row["final_split"], row["output_image"]
        reason = ""
        geom = footprints.get(row["source_tiff"])
        if geom is not None:
            hits = sorted(name for name, area in zone.items() if geom.intersects(area))
            if hits:
                own_tile = row["source_tiff"].removesuffix(".tif") in sites
                reason = ("crop of reference tile" if own_tile else "source image within buffer of") + ": " + ",".join(hits)
                excluded_sources[row["source_tiff"]] = {"reference_tiles": hits, "bounds": list(geom.bounds)}
        elif image in matched:
            reason = matched[image]
        if not reason and row["source_tiff"] in dropped:
            reason = "random size-matched removal"
        if reason:
            held_out.append({"image": image, "split": split, "source_dataset": source,
                             "source_tiff": row["source_tiff"], "boxes": row["bbox_count"], "reason": reason})
            removed[(source, split)] += 1
            boxes[("removed", split)] += int(row["bbox_count"])
            continue
        for kind in ("images", "labels"):
            stem = image if kind == "images" else Path(image).with_suffix(".txt").name
            src = args.source_dataset / kind / split / stem
            dst = args.output_dir / kind / split / stem
            if kind == "labels" and not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src, dst)
        kept[(source, split)] += 1
        boxes[("kept", split)] += int(row["bbox_count"])

    (args.output_dir / "data.yaml").write_text(
        f"path: {args.output_dir}\n"
        + "".join(f"{split}: images/{split}\n" for split in args.splits)
        + "names:\n  0: dead\n"
    )
    with (args.output_dir / "held_out_crops.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(held_out[0]) if held_out else ["image"])
        writer.writeheader()
        writer.writerows(held_out)
    no_location = sorted({row["source_dataset"] for row in manifest if not row["source_tiff"]})
    report = {
        "source_dataset": str(args.source_dataset),
        "reference_tiles": {name: list(geom.bounds) for name, geom in sites.items()},
        "buffer_m": args.buffer_m,
        "wide_buffer_m": args.wide_buffer_m,
        "wide_buffer_tiles": sorted(wide),
        "drop_random_crops": args.drop_random_crops,
        "drop_unit": args.drop_unit,
        "drop_min_distance_m": args.drop_min_distance_m,
        "drop_seed": args.drop_seed,
        "randomly_dropped_sources": sorted(dropped),
        "match_csv": [str(p) for p in args.match_csv],
        "match_threshold": args.match_threshold,
        "hold_out_unchecked": args.hold_out_unchecked,
        "matched_crops": len(matched),
        "sources_without_coordinates": {
            name: ("checked by image matching" if args.match_csv and name == "Einari_clean" else "kept unchecked")
            for name in no_location
        },
        "held_out_crops": {f"{s}/{sp}": n for (s, sp), n in sorted(removed.items())},
        "kept_crops": {f"{s}/{sp}": n for (s, sp), n in sorted(kept.items())},
        "boxes": {f"{k}/{sp}": n for (k, sp), n in sorted(boxes.items())},
        "excluded_source_images": excluded_sources,
    }
    (args.output_dir / "holdout_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("held_out_crops", "kept_crops", "boxes", "matched_crops",
                                             "sources_without_coordinates")}, indent=2))
    print(f"excluded source images: {len(excluded_sources)}")


if __name__ == "__main__":
    main()
