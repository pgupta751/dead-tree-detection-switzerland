#!/usr/bin/env python3
"""Score dead-tree locations and counts on the reference tiles.

Reads the per-tile prediction GeoPackages written by evaluate_reference_sites.py.
A prediction is a correct detection when its box centre lies inside a reference
crown (or within --tolerance-m of it); each crown can be claimed once, highest
score first. Reports, per tile and pooled, at several confidence cut-offs:
detections, true crowns, matched, precision, recall, F1 and the count ratio
(predicted / true number of dead trees).

With --forest/--vhm the pipeline's filters are applied first, as in the
Sihlwald run: drop boxes whose centre is outside forest, and boxes whose
90th-percentile canopy height is <= --vhm-threshold-m.

With --regions (CSV: tile, region, group) a summary is added per region, per
group (e.g. sites near training data vs the rest) and as a macro average over
regions, so that a region with many crowns does not dominate. 95% confidence
intervals come from a spatial block bootstrap: each tile is cut into
--block-m squares, which are resampled with replacement within each tile.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box

TILE_RE = re.compile(r"swissimage-dop10_(\d{4})_(\d{4})-(\d{4})")
METRICS = ["precision", "recall", "f1", "count_ratio"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidences", type=float, nargs="+", default=[0.1, 0.25, 0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--tolerance-m", type=float, default=0.0)
    parser.add_argument("--min-label-area-m2", type=float, default=0.5)
    parser.add_argument("--forest", type=Path, help="Forest polygons (e.g. swissTLM3D forest GeoPackage)")
    parser.add_argument("--vhm", type=Path, help="Canopy height raster")
    parser.add_argument("--vhm-threshold-m", type=float, default=1.0)
    parser.add_argument("--vhm-mode", choices=("p90box", "centre"), default="p90box",
                        help="p90box: drop if the 90th-percentile height in the box <= threshold (default); "
                             "centre: drop if the mean height in a --vhm-centre-m square at the box centre "
                             "< threshold (Sperber et al. 2026: 1 m2, 5 m)")
    parser.add_argument("--vhm-centre-m", type=float, default=1.0)
    parser.add_argument("--regions", type=Path, help="CSV with columns tile (<year>_<E>-<N>), region, group")
    parser.add_argument("--block-m", type=float, default=100.0, help="Block size of the spatial bootstrap")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap replicates (0 = no intervals)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def centre_mean(vhm, geom, side: float) -> float:
    c = geom.centroid
    h = side / 2
    data = vhm.read(1, window=from_bounds(c.x - h, c.y - h, c.x + h, c.y + h, vhm.transform), boundless=True,
                    fill_value=np.nan).astype(np.float64)
    if vhm.nodata is not None:
        data[data == vhm.nodata] = np.nan
    data[data < -100] = np.nan
    return float(np.nanmean(data)) if np.isfinite(data).any() else np.nan


def p90(vhm, geom) -> float:
    data = vhm.read(1, window=from_bounds(*geom.bounds, vhm.transform), boundless=True,
                    fill_value=np.nan).astype(np.float64)
    if vhm.nodata is not None:
        data[data == vhm.nodata] = np.nan
    data[data < -100] = np.nan
    return float(np.nanpercentile(data, 90)) if np.isfinite(data).any() else np.nan


def match(preds: gpd.GeoDataFrame, crowns: gpd.GeoDataFrame, tolerance: float) -> np.ndarray:
    """Greedy one-to-one matching of box centres to crown polygons; True per matched prediction."""
    targets = crowns.geometry.buffer(tolerance) if tolerance > 0 else crowns.geometry
    index = targets.sindex
    taken: set[int] = set()
    matched = np.zeros(len(preds), dtype=bool)
    order = np.argsort(-preds.score.to_numpy(), kind="stable")
    centres = preds.geometry.centroid.to_numpy()
    for i in order:
        for j in index.query(centres[i], predicate="intersects"):
            if int(j) not in taken:
                taken.add(int(j))
                matched[i] = True
                break
    return matched


def block_ids(points, tile, block_m: float) -> np.ndarray:
    """Index of the block (row-major, --block-m squares) each point falls in, clipped to the tile."""
    n = int(round((tile.bounds[2] - tile.bounds[0]) / block_m))
    x = np.array([p.x for p in points]) if len(points) else np.zeros(0)
    y = np.array([p.y for p in points]) if len(points) else np.zeros(0)
    col = np.clip(((x - tile.bounds[0]) // block_m).astype(int), 0, n - 1)
    row = np.clip(((y - tile.bounds[1]) // block_m).astype(int), 0, n - 1)
    return row * n + col


def add_metrics(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    tp, pred, true = df[f"matched{suffix}"], df[f"predicted{suffix}"], df[f"true{suffix}"]
    precision = tp / np.maximum(pred, 1)
    recall = tp / np.maximum(true, 1)
    df[f"precision{suffix}"] = precision
    df[f"recall{suffix}"] = recall
    df[f"f1{suffix}"] = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    df[f"count_ratio{suffix}"] = pred / np.maximum(true, 1)
    return df


def metrics(tp, pred, true) -> dict[str, np.ndarray]:
    tp, pred, true = (np.asarray(v, dtype=np.float64) for v in (tp, pred, true))
    precision = tp / np.maximum(pred, 1)
    recall = tp / np.maximum(true, 1)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / np.maximum(precision + recall, 1e-12),
            "count_ratio": pred / np.maximum(true, 1)}


def summarise(blocks: dict, regions: pd.DataFrame, confidences, n_boot: int, seed: int) -> pd.DataFrame:
    """Per tile, region, group, all tiles and macro over regions, with bootstrap intervals.

    blocks[(tile, cut)] = (pred, matched, true) counts per block. Each replicate
    resamples the blocks of every tile independently; all levels are computed
    from the same replicates, so their intervals are consistent.
    """
    rng = np.random.default_rng(seed)
    tiles = list(regions.tile)
    n_blocks = len(next(iter(blocks.values()))[0])
    draws = {t: rng.integers(0, n_blocks, size=(n_boot, n_blocks)) for t in tiles}
    rows = []
    for cut in confidences:
        point, boot = {}, {}
        for t in tiles:
            counts = blocks[(t, cut)]
            point[t] = [c.sum() for c in counts]
            boot[t] = [c[draws[t]].sum(axis=1) for c in counts] if n_boot else None

        def level(kind: str, name: str, members: list[str]) -> dict[str, dict[str, np.ndarray]]:
            sums = np.sum([point[t] for t in members], axis=0)
            row = {"level": kind, "name": name, "confidence": cut, "tiles": len(members),
                   "true": int(sums[2]), "predicted": int(sums[0]), "matched": int(sums[1])}
            est = metrics(sums[1], sums[0], sums[2])
            reps = metrics(*(np.sum([boot[t][k] for t in members], axis=0) for k in (1, 0, 2))) if n_boot else None
            for m in METRICS:
                row[m] = float(est[m])
                if n_boot:
                    row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(reps[m], [2.5, 97.5])
            rows.append(row)
            return {"est": est, "reps": reps}

        for t in tiles:
            level("tile", t, [t])
        per_region = {r: level("region", r, list(g.tile)) for r, g in regions.groupby("region", sort=False)}
        for g, members in regions.groupby("group", sort=False):
            level("group", g, list(members.tile))
        level("all", "all tiles (pooled)", tiles)
        macro = {"level": "macro", "name": f"mean over {len(per_region)} regions", "confidence": cut,
                 "tiles": len(tiles)}
        for m in METRICS:
            macro[m] = float(np.mean([v["est"][m] for v in per_region.values()]))
            if n_boot:
                reps = np.mean([v["reps"][m] for v in per_region.values()], axis=0)
                macro[f"{m}_lo"], macro[f"{m}_hi"] = np.percentile(reps, [2.5, 97.5])
        rows.append(macro)
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vhm = rasterio.open(args.vhm) if args.vhm else None
    rows, blocks = [], {}
    for shp in sorted(args.reference_dir.glob("*.shp")):
        year, east, north = TILE_RE.search(shp.stem).groups()
        key = f"{year}_{east}-{north}"
        tile = box(int(east) * 1000, int(north) * 1000, int(east) * 1000 + 1000, int(north) * 1000 + 1000)
        crowns = gpd.read_file(shp).to_crs(2056)
        crowns = crowns[crowns.geometry.area >= args.min_label_area_m2].reset_index(drop=True)
        preds = gpd.read_file(args.eval_dir / f"{shp.stem}_predictions.gpkg").to_crs(2056)
        n_raw = len(preds)
        if args.forest:
            forest = gpd.read_file(args.forest, bbox=tile.bounds).to_crs(2056)
            area = forest.geometry.union_all() if len(forest) else None
            preds = preds[[area is not None and area.contains(c) for c in preds.geometry.centroid]]
        if vhm is not None:
            if args.vhm_mode == "centre":
                heights = np.array([centre_mean(vhm, g, args.vhm_centre_m) for g in preds.geometry])
                preds = preds[~(heights < args.vhm_threshold_m)]
            else:
                heights = np.array([p90(vhm, g) for g in preds.geometry])
                preds = preds[~(heights <= args.vhm_threshold_m)]
        n_blocks = int(round(1000 / args.block_m)) ** 2
        crown_block = block_ids(crowns.geometry.representative_point().to_numpy(), tile, args.block_m)
        true_per_block = np.bincount(crown_block, minlength=n_blocks)
        for cut in args.confidences:
            kept = preds[preds.score >= cut]
            hit = match(kept, crowns, args.tolerance_m)
            pred_block = block_ids(kept.geometry.centroid.to_numpy(), tile, args.block_m)
            blocks[(key, cut)] = (np.bincount(pred_block, minlength=n_blocks),
                                  np.bincount(pred_block[hit], minlength=n_blocks), true_per_block)
            rows.append({"tile": shp.stem, "year": year, "confidence": cut, "true": len(crowns),
                         "predicted": len(kept), "matched": int(hit.sum()), "raw_before_filters": n_raw})
        print(f"scored {shp.stem}: {n_raw} raw, {len(preds)} after filters", flush=True)

    df = add_metrics(pd.DataFrame(rows))
    df.round(4).to_csv(args.output_dir / "location_metrics_per_tile.csv", index=False)
    pooled = add_metrics(df.groupby("confidence")[["true", "predicted", "matched"]].sum())
    pooled = pooled.round(4).reset_index()
    pooled.to_csv(args.output_dir / "location_metrics_pooled.csv", index=False)
    (args.output_dir / "settings.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=2))
    print(pooled.to_string(index=False))

    if args.regions:
        regions = pd.read_csv(args.regions, dtype=str)
        scored = {k for k, _ in blocks}
        if set(regions.tile) != scored:
            raise SystemExit(f"--regions tiles {sorted(set(regions.tile))} do not match scored tiles {sorted(scored)}")
        summary = summarise(blocks, regions, args.confidences, args.bootstrap, args.seed).round(4)
        summary.to_csv(args.output_dir / "location_metrics_summary.csv", index=False)
        show = [c for c in ["level", "name", "confidence", "true", "predicted", "f1", "f1_lo", "f1_hi",
                            "count_ratio", "count_ratio_lo", "count_ratio_hi"] if c in summary]
        print(summary[(summary.confidence == 0.5) & (summary.level != "tile")][show].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
