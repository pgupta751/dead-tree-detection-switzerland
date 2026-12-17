#!/usr/bin/env python3
"""Evaluate a detector on fully labelled SWISSIMAGE reference tiles.

Each reference shapefile is named after its 1 km SWISSIMAGE tile
(swissimage-dop10_<year>_<E>-<N>_0.1_2056) and delineates every deadwood
crown in it. The tile is run through SAHI with the given best_params.json,
the polygons become ground-truth boxes, and the scoring reuses
sahi_grid_search.area_metrics (greedy matching at IoU 0.5, COCO mAP) so the
numbers are comparable with yixizhou's parameter search. Recall and precision
at IoU 0.3 are added because crown outlines and boxes rarely line up tightly.

No forest mask or height filter is applied: this scores the raw detector.
For a multi-class model, --keep-class picks the class that is scored (e.g. 0
= dead); --per-class-merge merges overlapping slice predictions per class
instead of across classes.
Writes metrics.csv / metrics.json and one GeoPackage of predictions per tile.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sahi_grid_search import area_metrics, ranked_matches, prediction_arrays  # noqa: E402

TILE_RE = re.compile(r"swissimage-dop10_(\d{4})_(\d{4})-(\d{4})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--best-params", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--tile-root", type=Path, required=True, help="Folder with <year>/<tile>.tif")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="", help="Name of the model in the outputs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confidences", type=float, nargs="+", default=[0.25, 0.5, 0.7],
                        help="Extra confidence cut-offs at which to report precision/recall (IoU 0.5)")
    parser.add_argument("--keep-class", type=int, default=None,
                        help="Score only predictions of this class id (multi-class models)")
    parser.add_argument("--per-class-merge", action="store_true",
                        help="Merge overlapping slice predictions per class instead of across classes")
    parser.add_argument("--min-label-area-m2", type=float, default=0.5,
                        help="Drop degenerate reference polygons smaller than this")
    return parser.parse_args()


def counts_at(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou: float) -> tuple[float, float]:
    tp, fp = ranked_matches(pred, scores, gt, iou)
    precision = tp.sum() / max(tp.sum() + fp.sum(), 1e-12)
    recall = tp.sum() / max(len(gt), 1e-12)
    return float(precision), float(recall)


def main() -> int:
    args = parse_args()
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from ultralytics import settings

    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings.update({"weights_dir": str(args.weights.parent),
                     "runs_dir": str(args.output_dir / "ultralytics_runs")})
    params = json.loads(args.best_params.read_text())["best_parameters"]
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(args.weights),
        confidence_threshold=params["confidence_threshold"], device=args.device,
        image_size=max(params["slice_height"], params["slice_width"]),
    )

    rows = []
    for shp in sorted(args.reference_dir.glob("*.shp")):
        year, east, north = TILE_RE.search(shp.stem).groups()
        tif = args.tile_root / year / f"{shp.stem}.tif"
        labels = gpd.read_file(shp).to_crs(2056)
        labels = labels[labels.geometry.area >= args.min_label_area_m2]
        with rasterio.open(tif) as src:
            image = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            inverse = ~src.transform
            transform, crs = src.transform, src.crs
        gt = []
        for minx, miny, maxx, maxy in labels.geometry.bounds.itertuples(index=False):
            c1, r1 = inverse * (minx, maxy)
            c2, r2 = inverse * (maxx, miny)
            gt.append([c1, r1, c2, r2])
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)

        started = time.perf_counter()
        result = get_sliced_prediction(
            image=image, detection_model=model,
            slice_height=params["slice_height"], slice_width=params["slice_width"],
            overlap_height_ratio=params["overlap_height_ratio"],
            overlap_width_ratio=params["overlap_width_ratio"],
            perform_standard_pred=params.get("perform_standard_pred", False),
            postprocess_type=params["postprocess_type"],
            postprocess_match_metric=params["postprocess_match_metric"],
            postprocess_match_threshold=params["postprocess_match_threshold"],
            postprocess_class_agnostic=not args.per_class_merge, auto_slice_resolution=False,
            verbose=0, progress_bar=False, batch_size=args.batch_size,
            confidence_threshold=params["confidence_threshold"],
        )
        seconds = time.perf_counter() - started
        if args.keep_class is not None:
            result.object_prediction_list = [p for p in result.object_prediction_list
                                             if p.category.id == args.keep_class]
        pred, scores = prediction_arrays(result)

        metrics = area_metrics(pred, scores, gt)
        p30, r30 = counts_at(pred, scores, gt, 0.3)
        row = {"model": args.label, "tile": shp.stem, "year": year,
               **{k: round(v, 4) for k, v in metrics.items()},
               "precision_iou30": round(p30, 4), "recall_iou30": round(r30, 4)}
        for cut in args.confidences:
            keep = scores >= cut
            p_cut, r_cut = counts_at(pred[keep], scores[keep], gt, 0.5)
            row.update({f"pred_c{cut:g}": int(keep.sum()), f"precision_c{cut:g}": round(p_cut, 4),
                        f"recall_c{cut:g}": round(r_cut, 4)})
        row["seconds"] = round(seconds, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)

        geoms = [box(*(transform * (x1, y2)), *(transform * (x2, y1))) for x1, y1, x2, y2 in pred]
        gpd.GeoDataFrame({"score": scores}, geometry=geoms, crs=crs).to_file(
            args.output_dir / f"{shp.stem}_predictions.gpkg", layer="predictions")

    gt_total = sum(r["gt"] for r in rows)
    pred_total = sum(r["pred"] for r in rows)
    pooled = {
        "tiles": len(rows), "gt": gt_total, "pred": pred_total,
        # Box-weighted pooling of per-tile precision/recall at IoU 0.5 and 0.3.
        "recall": round(sum(r["recall"] * r["gt"] for r in rows) / gt_total, 4),
        "precision": round(sum(r["precision"] * r["pred"] for r in rows) / max(pred_total, 1), 4),
        "recall_iou30": round(sum(r["recall_iou30"] * r["gt"] for r in rows) / gt_total, 4),
        "precision_iou30": round(sum(r["precision_iou30"] * r["pred"] for r in rows) / max(pred_total, 1), 4),
        **{key: value for cut in args.confidences for key, value in {
            f"recall_c{cut:g}": round(sum(r[f"recall_c{cut:g}"] * r["gt"] for r in rows) / gt_total, 4),
            f"precision_c{cut:g}": round(sum(r[f"precision_c{cut:g}"] * r[f"pred_c{cut:g}"] for r in rows)
                                         / max(sum(r[f"pred_c{cut:g}"] for r in rows), 1), 4),
        }.items()},
        "macro_map50": round(float(np.mean([r["map50"] for r in rows])), 4),
        "macro_map50_95": round(float(np.mean([r["map50_95"] for r in rows])), 4),
    }
    with (args.output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(
        {"model": args.label, "weights": str(args.weights), "best_params": params,
         "pooled": pooled, "tiles": rows}, indent=2))
    print("POOLED " + json.dumps(pooled), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
