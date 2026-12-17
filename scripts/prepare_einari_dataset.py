#!/usr/bin/env python3
"""Deduplicate, merge labels, remap, and re-split the Einari YOLO dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SPLITS = ("train", "val", "test")
YEAR_PATTERN = re.compile(r"_(20\d{2})_")


@dataclass(frozen=True)
class SourceRecord:
    split: str
    image: Path
    label: Path
    year: str
    digest: str


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class MergedSample:
    digest: str
    year: str
    sources: list[SourceRecord]
    boxes: list[Box]
    raw_box_count: int
    output_name: str
    split: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--bbox-iou-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20260722)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover(source: Path) -> list[SourceRecord]:
    records: list[SourceRecord] = []
    for split in SPLITS:
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image/label directories")
        images = sorted(image_dir.glob("*.png"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in label_dir.glob("*.txt")}
        if image_stems != label_stems:
            raise ValueError(f"Image/label mismatch in source split {split}")
        for image in images:
            match = YEAR_PATTERN.search(image.name)
            if not match:
                raise ValueError(f"Cannot determine year from {image.name}")
            with Image.open(image) as opened:
                if opened.size != (320, 320) or opened.mode != "RGB":
                    raise ValueError(f"Unexpected image profile for {image}: {opened.size}/{opened.mode}")
            records.append(
                SourceRecord(
                    split=split,
                    image=image,
                    label=label_dir / f"{image.stem}.txt",
                    year=match.group(1),
                    digest=sha256(image),
                )
            )
    if not records:
        raise ValueError("No Einari source samples found")
    return records


def read_boxes(label: Path) -> list[Box]:
    boxes: list[Box] = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 5 YOLO fields")
        class_id = int(fields[0])
        if class_id != 6:
            raise ValueError(f"{label}:{line_number}: expected class 6, found {class_id}")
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
        boxes.append(Box(x, y, width, height))
    return boxes


def iou(first: Box, second: Box) -> float:
    first_x1 = first.x - first.width / 2
    first_y1 = first.y - first.height / 2
    first_x2 = first.x + first.width / 2
    first_y2 = first.y + first.height / 2
    second_x1 = second.x - second.width / 2
    second_y1 = second.y - second.height / 2
    second_x2 = second.x + second.width / 2
    second_y2 = second.y + second.height / 2
    intersection = max(0.0, min(first_x2, second_x2) - max(first_x1, second_x1)) * max(
        0.0, min(first_y2, second_y2) - max(first_y1, second_y1)
    )
    union = first.area + second.area - intersection
    return intersection / union if union else 0.0


def mean_box(boxes: list[Box]) -> Box:
    count = len(boxes)
    return Box(
        sum(box.x for box in boxes) / count,
        sum(box.y for box in boxes) / count,
        sum(box.width for box in boxes) / count,
        sum(box.height for box in boxes) / count,
    )


def merge_group_boxes(records: list[SourceRecord], threshold: float) -> tuple[list[Box], int]:
    all_boxes = [box for record in records for box in read_boxes(record.label)]
    raw_count = len(all_boxes)
    clusters: list[list[Box]] = []
    # At this deliberately high threshold, overlapping crowns remain distinct;
    # only essentially duplicate annotations of the same crown are reconciled.
    for box in all_boxes:
        matches = [
            (iou(box, mean_box(cluster)), index)
            for index, cluster in enumerate(clusters)
            if iou(box, mean_box(cluster)) >= threshold
        ]
        if matches:
            _, best_index = max(matches)
            clusters[best_index].append(box)
        else:
            clusters.append([box])
    return [mean_box(cluster) for cluster in clusters], raw_count


def build_unique_samples(records: list[SourceRecord], threshold: float) -> list[MergedSample]:
    groups: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        groups[record.digest].append(record)
    samples: list[MergedSample] = []
    used_names: set[str] = set()
    for digest, sources in sorted(groups.items()):
        sources.sort(key=lambda record: (record.split, record.image.name))
        years = {record.year for record in sources}
        if len(years) != 1:
            raise ValueError(f"Identical image assigned to multiple years: {sources}")
        boxes, raw_count = merge_group_boxes(sources, threshold)
        year = next(iter(years))
        output_name = f"einari_{year}_{digest[:16]}.png"
        if output_name in used_names:
            raise RuntimeError(f"Output filename collision: {output_name}")
        used_names.add(output_name)
        samples.append(
            MergedSample(digest, year, sources, boxes, raw_count, output_name)
        )
    return samples


def split_counts(size: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    raw = [size * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw]
    for index in sorted(range(3), key=lambda i: (raw[i] - counts[i], -i), reverse=True)[
        : size - sum(counts)
    ]:
        counts[index] += 1
    if size >= 3:
        for index in range(3):
            if counts[index] == 0:
                donor = max(range(3), key=lambda i: counts[i])
                counts[donor] -= 1
                counts[index] += 1
    return counts[0], counts[1], counts[2]


def assign_splits(
    samples: list[MergedSample],
    ratios: tuple[float, float, float],
    seed: int,
) -> None:
    by_year: dict[str, list[MergedSample]] = defaultdict(list)
    for sample in samples:
        by_year[sample.year].append(sample)
    random_generator = random.Random(seed)
    for year in sorted(by_year):
        year_samples = sorted(by_year[year], key=lambda sample: sample.digest)
        random_generator.shuffle(year_samples)
        train_count, val_count, _ = split_counts(len(year_samples), ratios)
        for index, sample in enumerate(year_samples):
            if index < train_count:
                sample.split = "train"
            elif index < train_count + val_count:
                sample.split = "val"
            else:
                sample.split = "test"


def write_label(path: Path, boxes: list[Box]) -> None:
    lines = [
        f"0 {box.x:.8f} {box.y:.8f} {box.width:.8f} {box.height:.8f}"
        for box in boxes
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def create_preview(output: Path, maximum_per_split: int = 4) -> Path:
    selected: list[tuple[str, Path]] = []
    for split in SPLITS:
        selected.extend(
            (split, path)
            for path in sorted((output / "images" / split).glob("*.png"))[:maximum_per_split]
        )
    crop_size = 320
    columns = 3
    caption_height = 24
    rows = math.ceil(len(selected) / columns)
    canvas = Image.new("RGB", (columns * crop_size, rows * (crop_size + caption_height)), "white")
    canvas_draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for number, (split, image_path) in enumerate(selected):
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = output / "labels" / split / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            _, x, y, width, height = line.split()
            x, y, width, height = map(float, (x, y, width, height))
            x1 = round((x - width / 2) * crop_size)
            y1 = round((y - height / 2) * crop_size)
            x2 = round((x + width / 2) * crop_size)
            y2 = round((y + height / 2) * crop_size)
            draw.rectangle((x1, y1, x2, y2), outline=(235, 70, 235), width=3)
        column, row = number % columns, number // columns
        left, top = column * crop_size, row * (crop_size + caption_height)
        canvas.paste(image, (left, top))
        canvas_draw.text(
            (left + 4, top + crop_size + 5), f"{split}: {image_path.stem[:35]}", fill="black", font=font
        )
    preview = output / "preview_montage.png"
    canvas.save(preview, compress_level=3)
    return preview


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1")
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("Every split ratio must be positive")
    if not 0 < args.bbox_iou_threshold <= 1:
        raise ValueError("--bbox-iou-threshold must be in (0, 1]")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    staging = output.with_name(f"{output.name}.building")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")

    records = discover(source)
    samples = build_unique_samples(records, args.bbox_iou_threshold)
    assign_splits(samples, ratios, args.seed)
    for split in SPLITS:
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)

    manifest_fields = (
        "output_image",
        "new_split",
        "year",
        "sha256",
        "source_files",
        "source_splits",
        "source_file_count",
        "source_box_count",
        "merged_box_count",
    )
    split_images: Counter[str] = Counter()
    split_boxes: Counter[str] = Counter()
    year_split_images: dict[str, Counter[str]] = defaultdict(Counter)
    with (staging / "dedup_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        for number, sample in enumerate(sorted(samples, key=lambda item: item.output_name), 1):
            image_destination = staging / "images" / sample.split / sample.output_name
            label_destination = staging / "labels" / sample.split / f"{Path(sample.output_name).stem}.txt"
            shutil.copy2(sample.sources[0].image, image_destination)
            write_label(label_destination, sample.boxes)
            writer.writerow(
                {
                    "output_image": sample.output_name,
                    "new_split": sample.split,
                    "year": sample.year,
                    "sha256": sample.digest,
                    "source_files": ";".join(record.image.name for record in sample.sources),
                    "source_splits": ";".join(record.split for record in sample.sources),
                    "source_file_count": len(sample.sources),
                    "source_box_count": sample.raw_box_count,
                    "merged_box_count": len(sample.boxes),
                }
            )
            split_images[sample.split] += 1
            split_boxes[sample.split] += len(sample.boxes)
            year_split_images[sample.year][sample.split] += 1
            if number % 250 == 0 or number == len(samples):
                print(f"Wrote {number:,}/{len(samples):,} unique images", flush=True)

    yaml_lines = [
        f"path: {output}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: dead",
    ]
    (staging / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    duplicate_groups = sum(len(sample.sources) > 1 for sample in samples)
    summary = {
        "source": str(source),
        "output": str(output),
        "seed": args.seed,
        "split_ratios": {split: ratio for split, ratio in zip(SPLITS, ratios)},
        "split_method": "deterministic year-stratified split after content deduplication",
        "bbox_merge_iou_threshold": args.bbox_iou_threshold,
        "source_images": len(records),
        "unique_images": len(samples),
        "duplicate_image_groups_merged": duplicate_groups,
        "duplicate_files_removed": len(records) - len(samples),
        "source_boxes": sum(sample.raw_box_count for sample in samples),
        "output_boxes": sum(len(sample.boxes) for sample in samples),
        "near_duplicate_boxes_merged": sum(
            sample.raw_box_count - len(sample.boxes) for sample in samples
        ),
        "source_class": 6,
        "output_class": 0,
        "split_images": dict(split_images),
        "split_boxes": dict(split_boxes),
        "year_split_images": {
            year: dict(counts) for year, counts in sorted(year_split_images.items())
        },
    }
    (staging / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "README.md").write_text(
        "\n".join(
            (
                "# Clean Einari dead-tree dataset",
                "",
                "- Exact duplicate images are represented once.",
                "- Labels from duplicate copies are combined; near-identical boxes are merged at IoU >= 0.90.",
                "- Source class 6 is remapped to class 0 (dead).",
                "- Unique images are deterministically split 70/15/15, stratified by acquisition year.",
                f"- Reproducibility seed: {args.seed}.",
                "- See dedup_manifest.csv for source-to-output provenance.",
                "",
            )
        ),
        encoding="utf-8",
    )
    preview = create_preview(staging)
    staging.rename(output)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Preview: {output / preview.name}", flush=True)


if __name__ == "__main__":
    main()
