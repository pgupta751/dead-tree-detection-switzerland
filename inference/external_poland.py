#!/usr/bin/env python3
"""Score dead-tree detectors on the fully labelled Polish aerial dataset.

Dataset: /cluster/project/form/prgupta/data/external/poland_dead_trees (166
orthophoto cut-outs, 25 cm, binary dead-tree masks; see its README).

`prepare` upsamples each RGB image to 10 cm (the detector's training scale),
writes it as a GeoTIFF in a made-up EPSG:2056 frame (images carry no
georeference; each gets its own 10 km offset), and turns the mask into one
polygon per connected blob (a dead crown or a cluster of touching crowns).

`detect` runs a YOLO model with SAHI over every image (settings as in
evaluate_reference_sites.py).

`score` optionally adds the tree-detector filter, then scores locations the
same way as score_reference_locations.py: a detection is correct when its box
centre lies in an unclaimed blob, one-to-one. No forest or height filter
(no georeference). Clusters count as one tree, so recall and counts are
approximate; precision is not affected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import box, shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_reference_locations import add_metrics, match  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402

SOURCE_RES, TARGET_RES = 0.25, 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--min-blob-m2", type=float, default=0.5)
    det = sub.add_parser("detect")
    det.add_argument("--image-dir", type=Path, required=True)
    det.add_argument("--weights", type=Path, required=True)
    det.add_argument("--best-params", type=Path, required=True)
    det.add_argument("--output-dir", type=Path, required=True)
    det.add_argument("--device", default="cuda:0")
    det.add_argument("--batch-size", type=int, default=32)
    sc = sub.add_parser("score")
    sc.add_argument("--image-dir", type=Path, required=True)
    sc.add_argument("--pred-dir", type=Path, required=True, nargs="+", help="One folder per model/seed")
    sc.add_argument("--output-csv", type=Path, required=True)
    sc.add_argument("--tree-dir", type=Path, help="Folder with <image>/detections.gpkg (TreeFlow)")
    sc.add_argument("--tree-thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    sc.add_argument("--confidences", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.6, 0.7])
    return parser.parse_args()


def prepare(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scale = SOURCE_RES / TARGET_RES
    rows = []
    for i, rgb_path in enumerate(sorted((args.dataset / "RGB_images").glob("RGB_*.png"))):
        name = rgb_path.stem.removeprefix("RGB_")
        image = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(args.dataset / "masks" / f"mask_{name}.png"), cv2.IMREAD_UNCHANGED)
        mask = (mask if mask.ndim == 2 else mask[..., 0]) > 0
        h, w = image.shape[:2]
        left, top = 2_000_000.0 + (i % 40) * 10_000.0, 1_300_000.0 - (i // 40) * 10_000.0
        up = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
        profile = dict(driver="GTiff", width=up.shape[1], height=up.shape[0], count=3, dtype="uint8",
                       crs="EPSG:2056", transform=from_origin(left, top, TARGET_RES, TARGET_RES),
                       photometric="RGB", compress="deflate", tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(args.output_dir / f"{name}.tif", "w", **profile) as dst:
            dst.write(np.moveaxis(up, -1, 0))
        blobs = [shape(geom) for geom, value in shapes(mask.astype(np.uint8), mask=mask, connectivity=8,
                                                        transform=from_origin(left, top, SOURCE_RES, SOURCE_RES))]
        labels = gpd.GeoDataFrame({"image": [name] * len(blobs)}, geometry=blobs, crs=2056)
        labels = labels[labels.area >= args.min_blob_m2]
        labels.to_file(args.output_dir / f"{name}_labels.gpkg", layer="labels")
        rows.append({"image": name, "width_m": w * SOURCE_RES, "height_m": h * SOURCE_RES, "blobs": len(labels)})
        print(name, len(labels), "blobs", flush=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "images.csv", index=False)


def detect(args: argparse.Namespace) -> None:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from sahi_grid_search import prediction_arrays

    args.output_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads(args.best_params.read_text())["best_parameters"]
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(args.weights),
        confidence_threshold=params["confidence_threshold"], device=args.device,
        image_size=max(params["slice_height"], params["slice_width"]))
    for tif in sorted(args.image_dir.glob("*.tif")):
        out = args.output_dir / f"{tif.stem}_predictions.gpkg"
        if out.exists():
            continue
        with rasterio.open(tif) as src:
            image = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            transform, crs = src.transform, src.crs
        result = get_sliced_prediction(
            image=image, detection_model=model,
            slice_height=params["slice_height"], slice_width=params["slice_width"],
            overlap_height_ratio=params["overlap_height_ratio"],
            overlap_width_ratio=params["overlap_width_ratio"],
            perform_standard_pred=params.get("perform_standard_pred", False),
            postprocess_type=params["postprocess_type"],
            postprocess_match_metric=params["postprocess_match_metric"],
            postprocess_match_threshold=params["postprocess_match_threshold"],
            postprocess_class_agnostic=True, auto_slice_resolution=False,
            verbose=0, progress_bar=False, batch_size=args.batch_size,
            confidence_threshold=params["confidence_threshold"])
        pred, scores = prediction_arrays(result)
        geoms = [box(*(transform * (x1, y2)), *(transform * (x2, y1))) for x1, y1, x2, y2 in pred]
        gpd.GeoDataFrame({"score": scores}, geometry=geoms, crs=crs).to_file(out, layer="predictions")
        print(tif.stem, len(pred), "detections", flush=True)


def score(args: argparse.Namespace) -> None:
    rows = []
    names = [p.stem for p in sorted(args.image_dir.glob("*.tif"))]
    for pred_dir in args.pred_dir:
        for name in names:
            labels = gpd.read_file(args.image_dir / f"{name}_labels.gpkg")
            preds = gpd.read_file(pred_dir / f"{name}_predictions.gpkg").reset_index(drop=True)
            filters = {"none": None}
            if args.tree_dir:
                trees = gpd.read_file(args.tree_dir / name / "detections.gpkg", layer="detections").to_crs(2056)
                preds["tree_score"] = tree_scores(preds, trees) if len(preds) else []
                filters.update({f"tree>={t:g}": t for t in args.tree_thresholds})
            for filt, thr in filters.items():
                kept_tree = preds if thr is None else preds[preds.tree_score >= thr]
                for cut in args.confidences:
                    kept = kept_tree[kept_tree.score >= cut]
                    hit = match(kept, labels, 0.0)
                    rows.append({"model": pred_dir.name, "image": name, "tree_filter": filt, "confidence": cut,
                                 "true": len(labels), "predicted": len(kept), "matched": int(hit.sum())})
    df = add_metrics(pd.DataFrame(rows))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(args.output_csv, index=False)
    keys = ["model", "tree_filter", "confidence"]
    pooled = add_metrics(df.groupby(keys)[["true", "predicted", "matched"]].sum()).round(3).reset_index()
    pooled.to_csv(args.output_csv.with_name(args.output_csv.stem + "_pooled.csv"), index=False)
    mean = pooled.groupby(["tree_filter", "confidence"])[["precision", "recall", "f1", "count_ratio"]].mean().round(3)
    mean.to_csv(args.output_csv.with_name(args.output_csv.stem + "_seed_mean.csv"))
    print(mean.to_string())


def main() -> int:
    args = parse_args()
    {"prepare": prepare, "detect": detect, "score": score}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
