#!/usr/bin/env python3
"""Grid-search SAHI inference parameters on the three LabelMe test areas."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


OVERLAPS = (0.10, 0.20, 0.30, 0.40)
CONFIDENCES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
POSTPROCESS_TYPES = ("GREEDYNMM", "NMM")
MATCH_METRICS = ("IOS", "IOU")
MATCH_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)
SLICE_SIZE = 320

RESULT_FIELDS = (
    "combo_id",
    "overlap",
    "confidence",
    "postprocess",
    "match_metric",
    "match_threshold",
    "slice_size",
    "weights",
    "images_evaluated",
    "total_gt",
    "total_pred",
    "macro_map50_95",
    "macro_map50",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "inference_seconds",
    "status",
    "error",
    "per_area_json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    grid = subparsers.add_parser("grid", help="Run one deterministic grid shard")
    grid.add_argument("--weights", type=Path, required=True)
    grid.add_argument("--data-dir", type=Path, default=Path("data/Three_Test_Areas"))
    grid.add_argument("--output-dir", type=Path, required=True)
    grid.add_argument("--device", default="cuda:0")
    grid.add_argument("--shard-id", type=int, default=0)
    grid.add_argument("--num-shards", type=int, default=1)
    grid.add_argument("--batch-size", type=int, default=16)
    grid.add_argument("--limit", type=int, default=None, help="Limit combinations for a smoke test")
    grid.add_argument("--image-limit", type=int, default=None, help="Limit areas for a smoke test")

    aggregate = subparsers.add_parser("aggregate", help="Merge shard CSVs and choose the best grid point")
    aggregate.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def all_combinations() -> list[dict[str, Any]]:
    combinations = []
    for overlap, confidence, postprocess, metric, match_threshold in itertools.product(
        OVERLAPS,
        CONFIDENCES,
        POSTPROCESS_TYPES,
        MATCH_METRICS,
        MATCH_THRESHOLDS,
    ):
        combo_id = (
            f"ov{overlap:.2f}_conf{confidence:.2f}_{postprocess}_"
            f"{metric}_mt{match_threshold:.2f}"
        )
        combinations.append(
            {
                "combo_id": combo_id,
                "overlap": overlap,
                "confidence": confidence,
                "postprocess": postprocess,
                "match_metric": metric,
                "match_threshold": match_threshold,
            }
        )
    return combinations


def load_labelme_boxes(json_path: Path) -> np.ndarray:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    boxes: list[list[float]] = []
    for shape in payload.get("shapes", []):
        if shape.get("shape_type") != "rectangle" or len(shape.get("points", [])) < 2:
            continue
        (x1, y1), (x2, y2) = shape["points"][:2]
        boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def discover_areas(data_dir: Path) -> list[tuple[Path, np.ndarray]]:
    areas = []
    for image_path in sorted(data_dir.glob("*.png")):
        if "overlay" in image_path.stem.lower():
            continue
        label_path = image_path.with_suffix(".json")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing LabelMe annotation for {image_path}: {label_path}")
        areas.append((image_path, load_labelme_boxes(label_path)))
    if not areas:
        raise FileNotFoundError(f"No PNG/JSON area pairs found under {data_dir}")
    return areas


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float64)
    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0.0, None)
    intersection = wh[..., 0] * wh[..., 1]
    area1 = np.prod(np.clip(boxes1[:, 2:] - boxes1[:, :2], 0.0, None), axis=1)
    area2 = np.prod(np.clip(boxes2[:, 2:] - boxes2[:, :2], 0.0, None), axis=1)
    union = area1[:, None] + area2[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def ranked_matches(
    pred_boxes: np.ndarray,
    scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="stable")
    ious = box_iou(pred_boxes[order], gt_boxes)
    matched_gt: set[int] = set()
    true_positive = np.zeros(len(order), dtype=np.float64)
    false_positive = np.zeros(len(order), dtype=np.float64)
    for index in range(len(order)):
        if len(gt_boxes) == 0:
            false_positive[index] = 1.0
            continue
        candidate_order = np.argsort(-ious[index])
        matched = False
        for gt_index in candidate_order:
            if ious[index, gt_index] < iou_threshold:
                break
            if int(gt_index) not in matched_gt:
                matched_gt.add(int(gt_index))
                true_positive[index] = 1.0
                matched = True
                break
        if not matched:
            false_positive[index] = 1.0
    return true_positive, false_positive


def average_precision(
    pred_boxes: np.ndarray,
    scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
) -> float:
    if len(gt_boxes) == 0:
        return math.nan
    if len(pred_boxes) == 0:
        return 0.0
    tp, fp = ranked_matches(pred_boxes, scores, gt_boxes, iou_threshold)
    tp_cumulative = np.cumsum(tp)
    fp_cumulative = np.cumsum(fp)
    recall = tp_cumulative / len(gt_boxes)
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    # COCO-style 101-point interpolated AP.
    interpolated = []
    for recall_level in np.linspace(0.0, 1.0, 101):
        values = precision[recall >= recall_level]
        interpolated.append(float(values.max()) if len(values) else 0.0)
    return float(np.mean(interpolated))


def area_metrics(pred_boxes: np.ndarray, scores: np.ndarray, gt_boxes: np.ndarray) -> dict[str, float]:
    thresholds = np.arange(0.50, 0.96, 0.05)
    aps = [average_precision(pred_boxes, scores, gt_boxes, float(t)) for t in thresholds]
    tp, fp = ranked_matches(pred_boxes, scores, gt_boxes, 0.50)
    tp_count = float(tp.sum())
    fp_count = float(fp.sum())
    fn_count = float(max(len(gt_boxes) - tp_count, 0.0))
    precision = tp_count / max(tp_count + fp_count, 1e-12)
    recall = tp_count / max(tp_count + fn_count, 1e-12)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "map50_95": float(np.nanmean(aps)),
        "map50": float(aps[0]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gt": float(len(gt_boxes)),
        "pred": float(len(pred_boxes)),
    }


def prediction_arrays(result: Any) -> tuple[np.ndarray, np.ndarray]:
    boxes: list[list[float]] = []
    scores: list[float] = []
    for prediction in result.object_prediction_list:
        boxes.append([float(value) for value in prediction.bbox.to_xyxy()])
        scores.append(float(prediction.score.value))
    return (
        np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        np.asarray(scores, dtype=np.float64),
    )


def completed_ids(csv_path: Path) -> set[str]:
    if not csv_path.is_file():
        return set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return {row["combo_id"] for row in csv.DictReader(handle) if row.get("status") == "ok"}


def append_row(csv_path: Path, row: dict[str, Any]) -> None:
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in RESULT_FIELDS})


def run_grid(args: argparse.Namespace) -> int:
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Require num_shards >= 1 and 0 <= shard_id < num_shards")
    weights = args.weights.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights do not exist: {weights}")
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_csv = shard_dir / f"shard_{args.shard_id:03d}.csv"

    areas = discover_areas(data_dir)
    if args.image_limit is not None:
        areas = areas[: args.image_limit]
    combinations = all_combinations()[args.shard_id :: args.num_shards]
    if args.limit is not None:
        combinations = combinations[: args.limit]
    done = completed_ids(shard_csv)

    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from ultralytics import settings

    # Prevent Ultralytics/SAHI prediction helpers from inheriting unwritable
    # global defaults such as /cluster/home/runs.
    settings.update(
        {
            "datasets_dir": str(data_dir),
            "weights_dir": str(weights.parent),
            "runs_dir": str(output_dir / "ultralytics_runs" / f"shard_{args.shard_id:03d}"),
        }
    )

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=min(CONFIDENCES),
        device=args.device,
        image_size=SLICE_SIZE,
    )

    print(
        json.dumps(
            {
                "event": "grid_start",
                "total_grid_combinations": len(all_combinations()),
                "shard_id": args.shard_id,
                "num_shards": args.num_shards,
                "assigned": len(combinations),
                "already_completed": len(done),
                "areas": [path.name for path, _ in areas],
                "weights": str(weights),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    for sequence, params in enumerate(combinations, start=1):
        if params["combo_id"] in done:
            continue
        started = time.perf_counter()
        row: dict[str, Any] = {**params, "slice_size": SLICE_SIZE, "weights": str(weights)}
        try:
            per_area: dict[str, dict[str, float]] = {}
            for image_path, gt_boxes in areas:
                result = get_sliced_prediction(
                    image=str(image_path),
                    detection_model=detection_model,
                    slice_height=SLICE_SIZE,
                    slice_width=SLICE_SIZE,
                    overlap_height_ratio=params["overlap"],
                    overlap_width_ratio=params["overlap"],
                    perform_standard_pred=False,
                    postprocess_type=params["postprocess"],
                    postprocess_match_metric=params["match_metric"],
                    postprocess_match_threshold=params["match_threshold"],
                    postprocess_class_agnostic=True,
                    auto_slice_resolution=False,
                    verbose=0,
                    progress_bar=False,
                    batch_size=args.batch_size,
                    confidence_threshold=params["confidence"],
                )
                pred_boxes, scores = prediction_arrays(result)
                per_area[image_path.stem] = area_metrics(pred_boxes, scores, gt_boxes)

            metric_names = ("map50_95", "map50", "precision", "recall", "f1")
            for metric_name in metric_names:
                row[f"macro_{metric_name}"] = float(
                    np.mean([metrics[metric_name] for metrics in per_area.values()])
                )
            row.update(
                images_evaluated=len(per_area),
                total_gt=int(sum(metrics["gt"] for metrics in per_area.values())),
                total_pred=int(sum(metrics["pred"] for metrics in per_area.values())),
                inference_seconds=time.perf_counter() - started,
                status="ok",
                error="",
                per_area_json=json.dumps(per_area, sort_keys=True),
            )
        except Exception as error:  # Persist failures so long array jobs remain auditable.
            row.update(
                images_evaluated=0,
                total_gt=0,
                total_pred=0,
                inference_seconds=time.perf_counter() - started,
                status="error",
                error=f"{type(error).__name__}: {error}",
                per_area_json="{}",
            )
        append_row(shard_csv, row)
        print(
            f"[{sequence}/{len(combinations)}] {row['combo_id']} status={row['status']} "
            f"mAP50-95={row.get('macro_map50_95', 'NA')} seconds={row['inference_seconds']:.2f}",
            flush=True,
        )
    print(f"GRID_SHARD_COMPLETE path={shard_csv}", flush=True)
    return 0


def run_aggregate(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    shard_files = sorted((output_dir / "shards").glob("shard_*.csv"))
    if not shard_files:
        raise FileNotFoundError(f"No shard CSV files found under {output_dir / 'shards'}")
    by_id: dict[str, dict[str, str]] = {}
    for shard_file in shard_files:
        with shard_file.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    by_id[row["combo_id"]] = row
    if not by_id:
        raise RuntimeError("No successful grid-search rows were found")
    expected = len(all_combinations())
    if len(by_id) != expected:
        raise RuntimeError(
            f"Refusing to freeze partial grid results: found {len(by_id)} successful "
            f"combinations, expected {expected}"
        )

    ranked = sorted(
        by_id.values(),
        key=lambda row: (
            float(row["macro_map50_95"]),
            float(row["macro_f1"]),
            -float(row["inference_seconds"]),
        ),
        reverse=True,
    )
    combined_csv = output_dir / "all_results.csv"
    with combined_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(ranked)

    best = ranked[0]
    best_payload = {
        "ranking_rule": ["macro_map50_95 desc", "macro_f1 desc", "inference_seconds asc"],
        "completed_combinations": len(ranked),
        "expected_combinations": expected,
        "model_weights": best["weights"],
        "best_parameters": {
            "slice_height": SLICE_SIZE,
            "slice_width": SLICE_SIZE,
            "overlap_height_ratio": float(best["overlap"]),
            "overlap_width_ratio": float(best["overlap"]),
            "confidence_threshold": float(best["confidence"]),
            "postprocess_type": best["postprocess"],
            "postprocess_match_metric": best["match_metric"],
            "postprocess_match_threshold": float(best["match_threshold"]),
            "perform_standard_pred": False,
        },
        "best_metrics": {
            key: float(best[key])
            for key in (
                "macro_map50_95",
                "macro_map50",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "inference_seconds",
            )
        },
        "top_10_combo_ids": [row["combo_id"] for row in ranked[:10]],
    }
    best_json = output_dir / "best_params.json"
    best_json.write_text(json.dumps(best_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(best_payload, indent=2, sort_keys=True))
    print(f"AGGREGATE_COMPLETE results={combined_csv} best={best_json}")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "grid":
        return run_grid(args)
    return run_aggregate(args)


if __name__ == "__main__":
    raise SystemExit(main())
