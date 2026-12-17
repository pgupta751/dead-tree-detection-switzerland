#!/usr/bin/env python3
"""Merge five prepared dead-tree datasets with source-aware leakage controls."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box


STANDARD_SPLITS = ("train", "val", "test")
OUTPUT_SPLITS = ("train", "val", "test", "test_external", "test_hard_negative")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
NEGATIVE_GROUP_PATTERN = re.compile(r"_r[+-]?\d+_c[+-]?\d+$")
YEAR_PATTERN = re.compile(r"(20\d{2})")


@dataclass
class SwissGroup:
    key: str
    source_tiff: str
    source_path: Path
    year: str
    patches: list[str]
    boxes: int
    origins: Counter[str]
    split: str = ""


@dataclass(frozen=True)
class PlannedSample:
    source_dataset: str
    source_split: str
    image: Path
    label: Path
    final_split: str
    expected_class: int | None
    is_negative: bool
    source_tiff: str
    year: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sihlwald-boundary", required=True, type=Path)
    parser.add_argument("--swiss-val-ratio", type=float, default=0.15)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def image_paths(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def paired_images(root: Path, split: str | None) -> list[tuple[Path, Path]]:
    image_dir = root / "images" if split is None else root / "images" / split
    label_dir = root / "labels" if split is None else root / "labels" / split
    images = image_paths(image_dir)
    labels = sorted(label_dir.glob("*.txt"))
    if {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError(f"Image/label mismatch: {root}, split={split}")
    return [(image, label_dir / f"{image.stem}.txt") for image in images]


def year_from_name(name: str) -> str:
    match = YEAR_PATTERN.search(name)
    return match.group(1) if match else "unknown"


def negative_group(image_stem: str) -> str:
    group = NEGATIVE_GROUP_PATTERN.sub("", image_stem)
    if group == image_stem:
        raise ValueError(f"Cannot parse source TIFF group from negative image: {image_stem}")
    return group


def negative_group_assignments(negative_root: Path) -> dict[str, str]:
    assignments: dict[str, str] = {}
    final_mapping = {
        "train": "train",
        "val": "val",
        "test": "test_hard_negative",
    }
    for source_split, final_split in final_mapping.items():
        for image, _ in paired_images(negative_root, source_split):
            group = negative_group(image.stem)
            previous = assignments.setdefault(group, final_split)
            if previous != final_split:
                raise ValueError(f"Negative source group crosses splits: {group}")
    return assignments


def read_swiss_groups(swiss_root: Path) -> tuple[dict[str, SwissGroup], dict[str, str]]:
    patch_rows = list(
        csv.DictReader((swiss_root / "patches.csv").open(newline="", encoding="utf-8"))
    )
    annotation_rows = list(
        csv.DictReader((swiss_root / "annotations.csv").open(newline="", encoding="utf-8"))
    )
    patch_to_group: dict[str, str] = {}
    group_patches: dict[str, list[str]] = defaultdict(list)
    group_source_tiff: dict[str, str] = {}
    group_source_path: dict[str, Path] = {}
    for row in patch_rows:
        patch = row["patch"]
        key = Path(row["source_tiff"]).stem
        if patch in patch_to_group:
            raise ValueError(f"Duplicate Swiss patch metadata: {patch}")
        patch_to_group[patch] = key
        group_patches[key].append(patch)
        group_source_tiff[key] = row["source_tiff"]
        group_source_path[key] = Path(row["source_path"])

    group_boxes: Counter[str] = Counter()
    group_origins: dict[str, Counter[str]] = defaultdict(Counter)
    for row in annotation_rows:
        key = Path(row["source_tiff"]).stem
        group_boxes[key] += 1
        group_origins[key][row["origin"]] += 1

    groups: dict[str, SwissGroup] = {}
    for key in sorted(group_patches):
        groups[key] = SwissGroup(
            key=key,
            source_tiff=group_source_tiff[key],
            source_path=group_source_path[key],
            year=year_from_name(key),
            patches=sorted(group_patches[key]),
            boxes=group_boxes[key],
            origins=group_origins[key],
        )
    if len(groups) != 263 or len(patch_to_group) != 12_100:
        raise ValueError(
            f"Unexpected Swiss metadata size: groups={len(groups)}, patches={len(patch_to_group)}"
        )
    return groups, patch_to_group


def verify_swiss_outside_sihlwald(
    groups: dict[str, SwissGroup], boundary_path: Path
) -> None:
    boundary_frame = gpd.read_file(boundary_path)
    if boundary_frame.empty:
        raise ValueError("Sihlwald boundary is empty")
    boundary_cache: dict[str, object] = {}
    overlaps: list[str] = []
    for group in groups.values():
        if not group.source_path.is_file():
            raise FileNotFoundError(group.source_path)
        with rasterio.open(group.source_path) as source:
            crs_key = str(source.crs)
            if crs_key not in boundary_cache:
                boundary_cache[crs_key] = boundary_frame.to_crs(source.crs).geometry.union_all()
            if box(*source.bounds).intersects(boundary_cache[crs_key]):
                overlaps.append(group.source_tiff)
    if overlaps:
        raise RuntimeError(
            f"Swiss training sources overlap Sihlwald and must be excluded: {overlaps}"
        )


def group_vector(
    group: SwissGroup,
    years: list[str],
    origins: list[str],
) -> np.ndarray:
    values = [len(group.patches), group.boxes]
    values.extend(len(group.patches) if group.year == year else 0 for year in years)
    values.extend(group.boxes if group.year == year else 0 for year in years)
    values.extend(group.origins[origin] for origin in origins)
    return np.asarray(values, dtype=np.float64)


def assign_swiss_groups(
    groups: dict[str, SwissGroup],
    negative_assignments: dict[str, str],
    val_ratio: float,
) -> dict[str, object]:
    if not 0 < val_ratio < 1:
        raise ValueError("Swiss validation ratio must be in (0, 1)")
    for key, group in groups.items():
        if key in negative_assignments:
            group.split = negative_assignments[key]

    eligible = [
        group for group in groups.values() if group.split != "test_hard_negative"
    ]
    years = sorted({group.year for group in eligible})
    origins = sorted({origin for group in eligible for origin in group.origins})
    vectors = {group.key: group_vector(group, years, origins) for group in eligible}
    total = sum(vectors.values(), np.zeros(len(next(iter(vectors.values())))))
    target = total * val_ratio
    scales = np.maximum(target, 1.0)
    weights = np.asarray(
        [4.0, 4.0]
        + [1.5] * len(years)
        + [1.0] * len(years)
        + [0.75] * len(origins),
        dtype=np.float64,
    )

    forced_val = {group.key for group in eligible if group.split == "val"}
    forced_train = {group.key for group in eligible if group.split == "train"}
    movable = sorted(
        group.key for group in eligible
        if group.key not in forced_val and group.key not in forced_train
    )
    selected = set(forced_val)
    current = sum((vectors[key] for key in selected), np.zeros_like(total))

    def loss(vector: np.ndarray) -> float:
        return float(np.sum(weights * ((vector - target) / scales) ** 2))

    # Deterministic local optimization. Source groups are indivisible; the
    # objective balances patches, boxes, years, and annotation origins.
    while True:
        baseline = loss(current)
        best_loss = baseline
        best_action: tuple[str, str, str] | tuple[str, str] | None = None
        unselected = [key for key in movable if key not in selected]
        removable = sorted(selected - forced_val)
        for key in unselected:
            candidate_loss = loss(current + vectors[key])
            if candidate_loss < best_loss - 1e-12:
                best_loss = candidate_loss
                best_action = ("add", key)
        for key in removable:
            candidate_loss = loss(current - vectors[key])
            if candidate_loss < best_loss - 1e-12:
                best_loss = candidate_loss
                best_action = ("remove", key)
        for remove_key in removable:
            without = current - vectors[remove_key]
            for add_key in unselected:
                candidate_loss = loss(without + vectors[add_key])
                if candidate_loss < best_loss - 1e-12:
                    best_loss = candidate_loss
                    best_action = ("swap", remove_key, add_key)
        if best_action is None:
            break
        if best_action[0] == "add":
            key = best_action[1]
            selected.add(key)
            current += vectors[key]
        elif best_action[0] == "remove":
            key = best_action[1]
            selected.remove(key)
            current -= vectors[key]
        else:
            remove_key, add_key = best_action[1], best_action[2]
            selected.remove(remove_key)
            selected.add(add_key)
            current += vectors[add_key] - vectors[remove_key]

    for group in groups.values():
        if group.split == "test_hard_negative":
            continue
        if group.key in forced_train:
            group.split = "train"
        else:
            group.split = "val" if group.key in selected else "train"

    return {
        "target_val_ratio": val_ratio,
        "optimization_loss": loss(current),
        "eligible_patches": int(total[0]),
        "eligible_boxes": int(total[1]),
        "actual_val_patches": int(current[0]),
        "actual_val_boxes": int(current[1]),
        "actual_val_patch_ratio": float(current[0] / total[0]),
        "actual_val_box_ratio": float(current[1] / total[1]),
        "years": years,
        "origins": origins,
    }


def read_and_remap_label(label: Path, expected_class: int | None) -> list[str]:
    output: list[str] = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 5 YOLO fields")
        class_id = int(fields[0])
        if expected_class is None:
            raise ValueError(f"Negative sample has a non-empty label: {label}")
        if class_id != expected_class:
            raise ValueError(
                f"{label}:{line_number}: expected class {expected_class}, found {class_id}"
            )
        x, y, width, height = map(float, fields[1:])
        if not (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < width <= 1
            and 0 < height <= 1
            and x - width / 2 >= -1e-6
            and y - height / 2 >= -1e-6
            and x + width / 2 <= 1 + 1e-6
            and y + height / 2 <= 1 + 1e-6
        ):
            raise ValueError(f"{label}:{line_number}: invalid YOLO bbox")
        output.append(f"0 {x:.8f} {y:.8f} {width:.8f} {height:.8f}")
    if expected_class is None and output:
        raise AssertionError("Negative output unexpectedly contains labels")
    return output


def build_plan(
    datasets_root: Path,
    swiss_groups: dict[str, SwissGroup],
    swiss_patch_groups: dict[str, str],
) -> list[PlannedSample]:
    plan: list[PlannedSample] = []

    def add_dataset(
        dataset_name: str,
        source_splits: tuple[str, ...],
        split_mapping: dict[str, str],
        expected_class: int | None,
        is_negative: bool = False,
    ) -> None:
        dataset_root = datasets_root / dataset_name
        for source_split in source_splits:
            for image, label in paired_images(dataset_root, source_split):
                source_tiff = negative_group(image.stem) if is_negative else ""
                plan.append(
                    PlannedSample(
                        source_dataset=dataset_name,
                        source_split=source_split,
                        image=image,
                        label=label,
                        final_split=split_mapping[source_split],
                        expected_class=expected_class,
                        is_negative=is_negative,
                        source_tiff=source_tiff,
                        year=year_from_name(image.name),
                    )
                )

    add_dataset(
        "Dead_Tree_dataset_320", ("test",), {"test": "test"}, expected_class=0
    )
    add_dataset(
        "Einari_clean",
        STANDARD_SPLITS,
        {"train": "train", "val": "val", "test": "test_external"},
        expected_class=0,
    )
    add_dataset(
        "Germany",
        STANDARD_SPLITS,
        {"train": "train", "val": "val", "test": "test_external"},
        expected_class=6,
    )
    add_dataset(
        "YOLO_WhiteObject_320_negative",
        STANDARD_SPLITS,
        {"train": "train", "val": "val", "test": "test_hard_negative"},
        expected_class=None,
        is_negative=True,
    )

    swiss_root = datasets_root / "Swiss"
    for image, label in paired_images(swiss_root, None):
        if image.stem not in swiss_patch_groups:
            raise KeyError(f"Swiss patch is absent from metadata: {image.stem}")
        group_key = swiss_patch_groups[image.stem]
        group = swiss_groups[group_key]
        plan.append(
            PlannedSample(
                source_dataset="Swiss",
                source_split="unsplit",
                image=image,
                label=label,
                final_split=group.split,
                expected_class=0,
                is_negative=False,
                source_tiff=group.source_tiff,
                year=group.year,
            )
        )
    return plan


def summarize_plan(plan: list[PlannedSample]) -> tuple[dict[str, object], dict[Path, list[str]]]:
    split_images: Counter[str] = Counter()
    split_boxes: Counter[str] = Counter()
    split_negative_images: Counter[str] = Counter()
    source_split_images: dict[str, Counter[str]] = defaultdict(Counter)
    remapped: dict[Path, list[str]] = {}
    for sample in plan:
        lines = read_and_remap_label(sample.label, sample.expected_class)
        remapped[sample.label] = lines
        split_images[sample.final_split] += 1
        split_boxes[sample.final_split] += len(lines)
        split_negative_images[sample.final_split] += int(sample.is_negative)
        source_split_images[sample.source_dataset][sample.final_split] += 1
    summary = {
        "images": len(plan),
        "boxes": sum(split_boxes.values()),
        "split_images": dict(split_images),
        "split_boxes": dict(split_boxes),
        "split_negative_images": dict(split_negative_images),
        "source_split_images": {
            source: dict(counts) for source, counts in sorted(source_split_images.items())
        },
    }
    return summary, remapped


def write_yaml(path: Path, output: Path, test_directory: str) -> None:
    path.write_text(
        "\n".join(
            (
                f"path: {output}",
                "train: images/train",
                "val: images/val",
                f"test: images/{test_directory}",
                "names:",
                "  0: dead",
                "",
            )
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    datasets_root = args.datasets_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    boundary = args.sihlwald_boundary.expanduser().resolve()
    swiss_groups, swiss_patch_groups = read_swiss_groups(datasets_root / "Swiss")
    verify_swiss_outside_sihlwald(swiss_groups, boundary)
    negative_assignments = negative_group_assignments(
        datasets_root / "YOLO_WhiteObject_320_negative"
    )
    swiss_split_summary = assign_swiss_groups(
        swiss_groups, negative_assignments, args.swiss_val_ratio
    )
    plan = build_plan(datasets_root, swiss_groups, swiss_patch_groups)
    plan_summary, remapped_labels = summarize_plan(plan)
    expected_source_counts = {
        "Dead_Tree_dataset_320": 107,
        "Einari_clean": 1_499,
        "Germany": 212,
        "YOLO_WhiteObject_320_negative": 1_248,
        "Swiss": 12_100,
    }
    actual_source_counts = Counter(sample.source_dataset for sample in plan)
    if dict(actual_source_counts) != expected_source_counts:
        raise RuntimeError(
            f"Unexpected source counts: {dict(actual_source_counts)} != {expected_source_counts}"
        )
    if plan_summary["images"] != 15_166 or plan_summary["boxes"] != 31_479:
        raise RuntimeError(f"Unexpected aggregate totals: {plan_summary}")

    audit = {
        "output": str(output),
        "primary_test_policy": "Sihlwald only",
        "class_mapping": "all positives -> class 0 dead; white-object labels -> empty",
        "swiss_sihlwald_overlapping_source_tiffs": 0,
        "swiss_split": swiss_split_summary,
        **plan_summary,
    }
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    staging = output.with_name(f"{output.name}.building")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")
    for split in OUTPUT_SPLITS:
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)

    prefixes = {
        "Dead_Tree_dataset_320": "sihlwald",
        "Einari_clean": "einari",
        "Germany": "germany",
        "YOLO_WhiteObject_320_negative": "negative",
        "Swiss": "swiss",
    }
    manifest_fields = (
        "output_image",
        "final_split",
        "source_dataset",
        "source_split",
        "source_image",
        "source_label",
        "source_tiff",
        "year",
        "is_negative",
        "bbox_count",
        "source_class",
        "output_class",
    )
    used_names: set[str] = set()
    with (staging / "source_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        for number, sample in enumerate(plan, 1):
            output_stem = f"{prefixes[sample.source_dataset]}__{sample.image.stem}"
            output_name = f"{output_stem}.png"
            if output_name in used_names:
                raise RuntimeError(f"Merged filename collision: {output_name}")
            used_names.add(output_name)
            destination_image = staging / "images" / sample.final_split / output_name
            destination_label = staging / "labels" / sample.final_split / f"{output_stem}.txt"
            shutil.copy2(sample.image, destination_image)
            lines = remapped_labels[sample.label]
            destination_label.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            writer.writerow(
                {
                    "output_image": output_name,
                    "final_split": sample.final_split,
                    "source_dataset": sample.source_dataset,
                    "source_split": sample.source_split,
                    "source_image": sample.image,
                    "source_label": sample.label,
                    "source_tiff": sample.source_tiff,
                    "year": sample.year,
                    "is_negative": int(sample.is_negative),
                    "bbox_count": len(lines),
                    "source_class": "empty" if sample.expected_class is None else sample.expected_class,
                    "output_class": "empty" if sample.expected_class is None else 0,
                }
            )
            if number % 1_000 == 0 or number == len(plan):
                print(f"Merged {number:,}/{len(plan):,} images", flush=True)

    write_yaml(staging / "data.yaml", output, "test")
    write_yaml(staging / "data_external.yaml", output, "test_external")
    write_yaml(staging / "data_hard_negative.yaml", output, "test_hard_negative")
    (staging / "summary.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "README.md").write_text(
        "\n".join(
            (
                "# Merged dead-tree YOLO dataset (320 px)",
                "",
                "- Primary test (`images/test`) contains only Sihlwald samples.",
                "- Swiss samples are split by indivisible source-TIFF groups, balanced by year and origin.",
                "- Swiss samples sharing a source TIFF with white-object negatives follow the same split.",
                "- `test_external` contains held-out Einari and Germany positives.",
                "- `test_hard_negative` contains held-out white-object negatives and Swiss positives from the same TIFF groups.",
                "- All positive labels use class 0 (`dead`); negative label files are empty.",
                "- Use validation, never the Sihlwald test, for model and inference-parameter selection.",
                "- See source_manifest.csv for complete provenance.",
                "",
            )
        ),
        encoding="utf-8",
    )
    staging.rename(output)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
