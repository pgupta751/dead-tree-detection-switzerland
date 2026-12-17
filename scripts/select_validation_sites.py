#!/usr/bin/env python3
"""Select diverse validation sites (500 m cells) across Swiss forest.

Step `candidates` (CPU): cut Switzerland into 500 m cells aligned with the
1 km SWISSIMAGE tiles, keep cells that are at least --min-forest swissTLM3D
forest, have leaf-on SWISSIMAGE imagery (newest year up to --max-year whose
leaf-on footprint contains the cell: leafless broadleaves look like dead
trees, so leaf-off images are not used) and lie away
from the training labels (any class of the 48k label file, --train-buffer-m),
the 9 test tiles (--test-buffer-m) and the Sihlwald dev site
(--sihlwald-buffer-m). Each cell gets its biogeographic region. A random pool
of --pool-per-region cells per region is drawn, its open-ground share is
measured (share of forest pixels with NFI canopy height < 1 m: gaps, rock,
scree, bare ground inside forest), as is its detail loss (how much the image
changes when resampled to 25 cm and back; near zero where SWISSIMAGE is 25 cm
natively, as over parts of the Alps), and each pool cell's image is written as
a GeoTIFF for a detector run.

Step `select` (after the detector has run on the pool): stratified random
sampling by region. The pool cells of each region are put in a random order
(fixed --seed); the first --sites-per-region become sites and the next
--spares become spares, used in drawn order only if a site turns out to be
unusable. Predicted dead-tree density per forest hectare (forest and height
filters, conf --confidence), open-ground share and detail loss are reported
for every cell but play no part in the choice. Writes sites.gpkg/.csv and
pool.csv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from score_reference_locations import p90  # noqa: E402

CELL = 500
TILE_RE = re.compile(r"swissimage-dop10_(\d{4})_(\d{4})-(\d{4})_0\.1_2056\.tif$")
CH_BOUNDS = (2480000, 1070000, 2840000, 1300000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    cand = sub.add_parser("candidates")
    cand.add_argument("--forest", type=Path, required=True)
    cand.add_argument("--regions", type=Path, required=True)
    cand.add_argument("--labels", type=Path, required=True, help="48k training label shapefile")
    cand.add_argument("--test-dir", type=Path, required=True, help="Folder of test-tile shapefiles")
    cand.add_argument("--sihlwald", type=Path, required=True)
    cand.add_argument("--tile-root", type=Path, required=True)
    cand.add_argument("--vhm", type=Path, required=True)
    cand.add_argument("--leaf-on-dir", type=Path, required=True,
                      help="Folder with RGB_<year>_boundary_exact.shp leaf-on footprints")
    cand.add_argument("--output-dir", type=Path, required=True)
    cand.add_argument("--min-forest", type=float, default=0.5)
    cand.add_argument("--max-year", type=int, default=2024)
    cand.add_argument("--train-buffer-m", type=float, default=1000)
    cand.add_argument("--test-buffer-m", type=float, default=2000)
    cand.add_argument("--sihlwald-buffer-m", type=float, default=1000)
    cand.add_argument("--pool-per-region", type=int, default=50)
    cand.add_argument("--seed", type=int, default=20261102)
    sel = sub.add_parser("select")
    sel.add_argument("--output-dir", type=Path, required=True, help="Output of `candidates`")
    sel.add_argument("--pred-dir", type=Path, required=True, help="<cell>_predictions.gpkg for the pool")
    sel.add_argument("--forest", type=Path, required=True)
    sel.add_argument("--vhm", type=Path, required=True)
    sel.add_argument("--confidence", type=float, default=0.5)
    sel.add_argument("--sites-per-region", type=int, default=3)
    sel.add_argument("--spares", type=int, default=2)
    sel.add_argument("--seed", type=int, default=20261102)
    return parser.parse_args()


def forest_fraction(forest_path: Path) -> pd.DataFrame:
    """Forest share of every 500 m cell, rasterised at 10 m in 50 km chunks."""
    rows, chunk, res = [], 50_000, 10
    for x0 in range(CH_BOUNDS[0], CH_BOUNDS[2], chunk):
        for y0 in range(CH_BOUNDS[1], CH_BOUNDS[3], chunk):
            forest = gpd.read_file(forest_path, bbox=(x0, y0, x0 + chunk, y0 + chunk))
            if forest.empty:
                continue
            n = chunk // res
            grid = rasterize(((g, 1) for g in forest.to_crs(2056).geometry), out_shape=(n, n),
                             transform=from_origin(x0, y0 + chunk, res, res), dtype="uint8")
            k = CELL // res
            share = grid.reshape(n // k, k, n // k, k).mean(axis=(1, 3))
            for r, c in zip(*np.nonzero(share)):
                rows.append({"x": x0 + c * CELL, "y": y0 + chunk - (r + 1) * CELL, "forest": float(share[r, c])})
            print(f"chunk {x0} {y0}: {len(forest)} forest polygons", flush=True)
    return pd.DataFrame(rows)


def tile_years(tile_root: Path, max_year: int) -> dict[int, set[tuple[int, int]]]:
    """Per year, the 1 km tiles with SWISSIMAGE imagery."""
    years: dict[int, set[tuple[int, int]]] = {}
    for year_dir in sorted(p for p in tile_root.iterdir() if p.name.isdigit() and int(p.name) <= max_year):
        years[int(year_dir.name)] = {(int(m[2]), int(m[3])) for m in map(TILE_RE.match, (f.name for f in year_dir.iterdir()))
                                     if m}
    return years


def newest_leaf_on_year(gdf: gpd.GeoDataFrame, years: dict, leaf_on_dir: Path) -> pd.Series:
    """Newest year with imagery whose leaf-on footprint (RGB_<year>_boundary_exact.shp) contains the cell."""
    out = pd.Series(np.nan, index=gdf.index)
    tiles = [(int(x // 1000), int(y // 1000)) for x, y in zip(gdf.x, gdf.y)]
    for year in sorted(years, reverse=True):
        mask_file = leaf_on_dir / f"RGB_{year}_boundary_exact.shp"
        if not mask_file.exists():
            continue
        leaf_on = gpd.read_file(mask_file).to_crs(2056).geometry.union_all()
        todo = out.isna().to_numpy() & np.array([t in years[year] for t in tiles])
        inside = shapely.within(gdf.geometry.to_numpy()[todo], leaf_on)
        out.iloc[np.flatnonzero(todo)[inside]] = year
        print(year, int(inside.sum()), "cells take this year", flush=True)
    return out


def detail_loss(rgb: np.ndarray) -> float:
    """Mean grey-level change when the image is resampled to 25 cm and back.

    Near zero for imagery that was 25 cm natively (nothing finer to lose).
    """
    grey = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = grey.shape
    small = cv2.resize(grey, (round(w / 2.5), round(h / 2.5)), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return float(np.abs(grey - back).mean())


def tile_path(root: Path, year: int, x: float, y: float) -> Path:
    e, n = int(x // 1000), int(y // 1000)
    return root / str(year) / f"swissimage-dop10_{year}_{e}-{n}_0.1_2056.tif"


def open_ground_share(forest_path: Path, vhm, cell) -> float:
    forest = gpd.read_file(forest_path, bbox=cell.bounds).to_crs(2056)
    window = from_bounds(*cell.bounds, vhm.transform)
    heights = vhm.read(1, window=window, boundless=True, fill_value=np.nan).astype(np.float64)
    mask = rasterize(((g, 1) for g in forest.geometry), out_shape=heights.shape,
                     transform=vhm.window_transform(window), dtype="uint8").astype(bool)
    valid = mask & np.isfinite(heights) & (heights > -100)
    return float((heights[valid] < 1.0).mean()) if valid.any() else np.nan


def candidates(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.output_dir / "forest_cells.csv"  # the forest step takes ~1 h; reuse it
    if cache.exists():
        cells = pd.read_csv(cache)
    else:
        cells = forest_fraction(args.forest)
        cells = cells[cells.forest >= args.min_forest]
        cells.to_csv(cache, index=False)
    gdf = gpd.GeoDataFrame(cells, geometry=[box(x, y, x + CELL, y + CELL) for x, y in zip(cells.x, cells.y)],
                           crs=2056)
    gdf["year"] = newest_leaf_on_year(gdf, tile_years(args.tile_root, args.max_year), args.leaf_on_dir)
    gdf = gdf.dropna(subset=["year"]).astype({"year": int})
    print(len(gdf), "forest cells with leaf-on imagery", flush=True)

    labels = gpd.read_file(args.labels).to_crs(2056)
    tests = [box(int(m[2]) * 1000, int(m[3]) * 1000, int(m[2]) * 1000 + 1000, int(m[3]) * 1000 + 1000)
             for m in (re.search(r"swissimage-dop10_(\d{4})_(\d{4})-(\d{4})", p.name)
                       for p in args.test_dir.glob("*.shp"))]
    sihlwald = gpd.read_file(args.sihlwald).to_crs(2056).geometry.union_all()
    excluded = gpd.GeoSeries(
        list(labels.geometry.centroid.buffer(args.train_buffer_m))
        + [t.buffer(args.test_buffer_m) for t in tests] + [sihlwald.buffer(args.sihlwald_buffer_m)], crs=2056)
    hit = gpd.sjoin(gdf[["geometry"]], gpd.GeoDataFrame(geometry=excluded), predicate="intersects").index
    gdf = gdf.drop(index=hit.unique())
    print(len(gdf), "after exclusions", flush=True)

    regions = gpd.read_file(args.regions).to_crs(2056)[["DERegionNa", "geometry"]]
    centres = gpd.GeoDataFrame(geometry=gdf.geometry.centroid, crs=2056)
    gdf["region"] = gpd.sjoin(centres, regions, how="left", predicate="within").groupby(level=0).DERegionNa.first()
    gdf = gdf.dropna(subset=["region"])
    gdf["cell"] = [f"{y}_{int(x)}-{int(yy)}" for x, yy, y in zip(gdf.x, gdf.y, gdf.year)]
    gdf.to_file(args.output_dir / "candidates.gpkg", layer="candidates")
    print(gdf.groupby("region").size().to_string(), flush=True)

    pool = pd.concat([g.sample(min(len(g), args.pool_per_region), random_state=args.seed)
                      for _, g in gdf.groupby("region")])
    image_dir = args.output_dir / "pool_images"
    image_dir.mkdir(exist_ok=True)
    with rasterio.open(args.vhm) as vhm:
        shares, detail = [], []
        for row in pool.itertuples():
            shares.append(open_ground_share(args.forest, vhm, row.geometry))
            with rasterio.open(tile_path(args.tile_root, row.year, row.x, row.y)) as src:
                window = from_bounds(*row.geometry.bounds, src.transform).round_offsets().round_lengths()
                profile = src.profile.copy()
                profile.update(driver="GTiff", width=window.width, height=window.height, count=3,
                               transform=src.window_transform(window), compress="deflate", tiled=True,
                               blockxsize=512, blockysize=512, photometric="RGB")
                rgb = src.read([1, 2, 3], window=window)
                with rasterio.open(image_dir / f"{row.cell}.tif", "w", **profile) as dst:
                    dst.write(rgb)
            detail.append(detail_loss(np.moveaxis(rgb, 0, -1)))
            print(row.cell, f"open ground {shares[-1]:.3f} detail loss {detail[-1]:.2f}", flush=True)
    pool["open_ground"] = shares
    pool["detail_loss"] = detail
    pool.to_file(args.output_dir / "pool.gpkg", layer="pool")


def select(args: argparse.Namespace) -> None:
    pool = gpd.read_file(args.output_dir / "pool.gpkg")
    vhm = rasterio.open(args.vhm)
    density = []
    for row in pool.itertuples():
        preds = gpd.read_file(args.pred_dir / f"{row.cell}_predictions.gpkg").to_crs(2056)
        preds = preds[preds.score >= args.confidence]
        forest = gpd.read_file(args.forest, bbox=row.geometry.bounds).to_crs(2056).geometry.union_all()
        preds = preds[preds.geometry.centroid.within(forest)]
        heights = np.array([p90(vhm, g) for g in preds.geometry])
        n = int((~(heights <= 1.0)).sum()) if len(preds) else 0
        density.append(n / (row.forest * CELL * CELL / 1e4))
    pool["dead_per_ha"] = density
    picks = []
    for region, g in pool.groupby("region"):
        order = g.sample(frac=1, random_state=args.seed)  # random order; the drawn order is kept
        for rank, (_, pick) in enumerate(order.head(args.sites_per_region + args.spares).iterrows(), 1):
            picks.append({**pick.to_dict(), "role": "site" if rank <= args.sites_per_region else "spare",
                          "draw_rank": rank})
    sites = gpd.GeoDataFrame(picks, geometry="geometry", crs=2056)
    sites.to_file(args.output_dir / "sites.gpkg", layer="sites")
    sites.drop(columns="geometry").round(3).to_csv(args.output_dir / "sites.csv", index=False)
    pool.drop(columns="geometry").round(3).to_csv(args.output_dir / "pool.csv", index=False)
    print(sites[["region", "role", "draw_rank", "cell", "forest", "open_ground", "detail_loss",
                 "dead_per_ha"]].round(3).to_string(index=False))


def main() -> int:
    args = parse_args()
    {"candidates": candidates, "select": select}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
