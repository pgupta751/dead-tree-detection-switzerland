#!/usr/bin/env python3
"""Filter dead-tree detections with a general tree detector.

For every box in <eval-dir>/<tile>_predictions.gpkg (written by
evaluate_reference_sites.py) the tree score is the highest detector_score of
the tree boxes (TreeFlow `treeflow detection predict`, one run per tile in
<tree-dir>/<tile>/detections.gpkg, all scores kept) that contain the box
centre; 0 if none does. Writes, per tree-score threshold, a new evaluation
folder holding only the boxes at or above it (same file names, so
score_reference_locations.py runs on it unchanged), plus the tree score of
every box in <label>_tree_scores.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--tree-dir", type=Path, required=True, help="Folder with <tile>/detections.gpkg")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    return parser.parse_args()


def tree_scores(preds: gpd.GeoDataFrame, trees: gpd.GeoDataFrame) -> pd.Series:
    centres = gpd.GeoDataFrame(geometry=preds.geometry.centroid, crs=preds.crs)
    hits = gpd.sjoin(centres, trees[["detector_score", "geometry"]], predicate="within")
    return hits.groupby(level=0).detector_score.max().reindex(preds.index, fill_value=0.0)


def main() -> int:
    args = parse_args()
    outs = {t: args.output_root / f"{args.label}_tree{t:g}" for t in args.thresholds}
    for out in outs.values():
        out.mkdir(parents=True, exist_ok=True)
    rows = []
    for gpkg in sorted(args.eval_dir.glob("*_predictions.gpkg")):
        stem = gpkg.name.removesuffix("_predictions.gpkg")
        preds = gpd.read_file(gpkg).to_crs(2056)
        trees = gpd.read_file(args.tree_dir / stem / "detections.gpkg", layer="detections").to_crs(2056)
        preds["tree_score"] = tree_scores(preds, trees) if len(preds) else []
        for thr, out in outs.items():
            preds[preds.tree_score >= thr].to_file(out / gpkg.name, layer="predictions")
        rows.append(preds.drop(columns="geometry").assign(tile=stem))
        print(stem, len(preds), "boxes", flush=True)
    pd.concat(rows).to_csv(args.output_root / f"{args.label}_tree_scores.csv", index=False)
    for thr, out in outs.items():
        (out / "tree_filter.json").write_text(json.dumps({"tree_threshold": thr, "source_eval": str(args.eval_dir),
                                                          "tree_dir": str(args.tree_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
