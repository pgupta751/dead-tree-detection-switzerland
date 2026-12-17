#!/usr/bin/env python3
"""Score dead-tree detections on the two validation sets.

Units:
  sites  the 12 reviewed 500 m sites (data/validation_labels/validation_sites_reference.gpkg):
         labels = `dead`, `unsure` boxes are ignored, scored area = `area` (site x forest)
  vd     the held-out tiles of Luca's fully labelled Vaud set (role = validation in
         --vd-split): labels = all crowns, scored area = 1 km tile x forest

Detections (<pred-dir>/<image>_predictions.gpkg, from external_poland.py detect)
are kept when their box centre lies in the scored area; then, per variant,
  height  none | p90 > --vhm-threshold-m (NFI VHM 2025, as in the pipeline)
          | <name> >= H m: mean height in the 1 m2 at the box centre, for each
            --centre-vhm NAME=RASTER and H in --centre-thresholds (Sperber et al. 2026)
  tree    none | TreeFlow tree score >= t (best crown containing the box centre)
  conf    detection score >= c
A detection is correct when its centre lies in an unclaimed label (one-to-one,
highest score first; score_reference_locations.match). Unmatched detections
whose centre lies in an `unsure` box are dropped (neither right nor wrong).
Labels count when their centre lies in the scored area.

Writes <output-dir>/<set>_per_unit.csv, <set>_pooled.csv (per model, summed over
units), <set>_region_mean.csv (per model, mean over regions of the region-pooled
metrics) and <set>_seed_mean.csv (both summaries averaged over --pred-dir models).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_reference_locations import add_metrics, centre_mean, match, p90  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402

SITE_RE = re.compile(r"^(\w+?)_(\d+)_(\d{4})_(\d+)-(\d+)$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", choices=["sites", "vd"], required=True)
    p.add_argument("--pred-dir", type=Path, nargs="+", required=True, help="One folder per model/seed")
    p.add_argument("--tree-dir", type=Path, required=True, help="<image>/detections.gpkg (TreeFlow)")
    p.add_argument("--forest", type=Path, required=True)
    p.add_argument("--vhm", type=Path, required=True)
    p.add_argument("--vhm-threshold-m", type=float, default=1.0)
    p.add_argument("--centre-vhm", nargs="*", default=[], metavar="NAME=RASTER",
                   help="extra height rasters for the centre-mean rule, e.g. stereo=<tif> lidar=<tif>")
    p.add_argument("--centre-thresholds", type=float, nargs="+", default=[3.0, 5.0, 8.0])
    p.add_argument("--reference", type=Path, help="sites: validation_sites_reference.gpkg")
    p.add_argument("--vd-labels", type=Path, help="vd: folder of Luca's Vaud shapefiles")
    p.add_argument("--vd-split", type=Path, help="vd: vd_fully_labelled_split.csv")
    p.add_argument("--confidences", type=float, nargs="+", default=[0.25, 0.3, 0.4, 0.5, 0.6, 0.7])
    p.add_argument("--tree-thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    p.add_argument("--units", nargs="+", help="Score only these units (site names / Vaud tiles <E>-<N>)")
    p.add_argument("--vd-all", action="store_true", help="vd: all tiles in --vd-split, not only role = validation")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def units(args: argparse.Namespace) -> list[dict]:
    """Per scored unit: image name, region, scored area, labels, ignore boxes."""
    out = []
    if args.set == "sites":
        dead = gpd.read_file(args.reference, layer="dead")
        unsure = gpd.read_file(args.reference, layer="unsure")
        for row in gpd.read_file(args.reference, layer="area").itertuples():
            m = SITE_RE.match(row.site)
            out.append({"unit": row.site, "image": f"{m[3]}_{m[4]}-{m[5]}", "region": row.region,
                        "area": row.geometry, "labels": dead[dead.site == row.site],
                        "ignore": unsure[unsure.site == row.site]})
    else:
        split = pd.read_csv(args.vd_split)
        for row in (split if args.vd_all else split[split.role == "validation"]).itertuples():
            e, n = map(int, row.tile.split("-"))
            tile = box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000)
            forest = gpd.read_file(args.forest, bbox=tile.bounds).to_crs(2056).geometry.union_all()
            labels = gpd.read_file(args.vd_labels / f"arbres_secs_entrainement_{e}_{n}.shp").to_crs(2056)
            out.append({"unit": row.tile, "image": f"swissimage-dop10_2023_{e}-{n}_0.1_2056", "region": row.region,
                        "area": tile.intersection(forest), "labels": labels, "ignore": labels.iloc[:0]})
    if args.units:
        out = [u for u in out if u["unit"] in set(args.units)]
    for u in out:
        u["labels"] = u["labels"][u["labels"].geometry.centroid.within(u["area"])].reset_index(drop=True)
    return out


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    centre = {k: rasterio.open(v) for k, v in (x.split("=", 1) for x in args.centre_vhm)}
    with rasterio.open(args.vhm) as vhm:
        for u in units(args):
            trees = gpd.read_file(args.tree_dir / u["image"] / "detections.gpkg", layer="detections").to_crs(2056)
            for pred_dir in args.pred_dir:
                preds = gpd.read_file(pred_dir / f"{u['image']}_predictions.gpkg").to_crs(2056)
                preds = preds[preds.geometry.centroid.within(u["area"])].reset_index(drop=True)
                preds["p90"] = [p90(vhm, g) for g in preds.geometry]
                preds["tree_score"] = tree_scores(preds, trees) if len(preds) else []
                heights = {"none": preds, f"p90>{args.vhm_threshold_m:g}m": preds[preds.p90 > args.vhm_threshold_m]}
                for name, src in centre.items():
                    hc = np.array([centre_mean(src, g, 1.0) for g in preds.geometry])
                    for H in args.centre_thresholds:
                        heights[f"{name}>={H:g}m"] = preds[~(hc < H)]
                for hname, h in heights.items():
                    for tname, t in [("none", None)] + [(f">={t:g}", t) for t in args.tree_thresholds]:
                        kt = h if t is None else h[h.tree_score >= t]
                        for c in args.confidences:
                            kept = kt[kt.score >= c].reset_index(drop=True)
                            hit = match(kept, u["labels"], 0.0)
                            ignored = 0
                            if len(u["ignore"]) and (~hit).any():
                                miss = gpd.GeoDataFrame(geometry=kept.geometry[~hit].centroid, crs=2056)
                                ignored = int(miss.within(u["ignore"].geometry.union_all()).sum())
                            rows.append({"model": pred_dir.name, "unit": u["unit"], "region": u["region"],
                                         "height_filter": hname, "tree_filter": tname, "confidence": c,
                                         "true": len(u["labels"]), "predicted": len(kept) - ignored,
                                         "matched": int(hit.sum()), "ignored": ignored})
            print(u["unit"], len(u["labels"]), "labels", flush=True)
    df = add_metrics(pd.DataFrame(rows))
    df.round(4).to_csv(args.output_dir / f"{args.set}_per_unit.csv", index=False)
    keys = ["model", "height_filter", "tree_filter", "confidence"]
    cnt = ["true", "predicted", "matched"]
    pooled = add_metrics(df.groupby(keys)[cnt].sum()).reset_index()
    region = add_metrics(df.groupby(keys + ["region"])[cnt].sum()).reset_index()
    region_mean = region.groupby(keys)[["precision", "recall", "f1", "count_ratio"]].mean().reset_index()
    pooled.round(4).to_csv(args.output_dir / f"{args.set}_pooled.csv", index=False)
    region_mean.round(4).to_csv(args.output_dir / f"{args.set}_region_mean.csv", index=False)
    var = ["height_filter", "tree_filter", "confidence"]
    m = ["precision", "recall", "f1", "count_ratio"]
    seed = pooled.groupby(var)[m].mean().join(region_mean.groupby(var)[m].mean(), rsuffix="_region_mean")
    seed = seed.join(region_mean.groupby(var)["f1"].std().rename("f1_region_mean_sd_over_seeds"))
    seed.round(3).to_csv(args.output_dir / f"{args.set}_seed_mean.csv")
    print(seed.round(3).sort_values("f1_region_mean", ascending=False).head(15).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
