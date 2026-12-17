#!/usr/bin/env python3
"""Convert every image in Dead_Tree_dataset to one bbox-guided 320 px test crop."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SOURCE_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument(
        "--minimum-retained-area",
        type=float,
        default=0.5,
        help="Minimum retained bbox-area ratio for a center-contained box.",
    )
    return parser.parse_args()


def discover_samples(source: Path) -> list[tuple[str, Path, Path]]:
    samples: list[tuple[str, Path, Path]] = []
    seen_names: set[str] = set()
    for split in SOURCE_SPLITS:
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing source split directories for {split}")
        image_paths = sorted(
            path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        for image_path in image_paths:
            if image_path.name in seen_names:
                raise ValueError(f"Duplicate image basename across splits: {image_path.name}")
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label for {image_path}")
            seen_names.add(image_path.name)
            samples.append((split, image_path, label_path))

        label_stems = {path.stem for path in label_dir.glob("*.txt")}
        image_stems = {path.stem for path in image_paths}
        extras = label_stems - image_stems
        if extras:
            raise ValueError(f"Labels without images in {split}: {sorted(extras)[:10]}")
    if not samples:
        raise ValueError("No source images found")
    return samples


def read_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    boxes: list[Box] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields")
        class_text, xc_text, yc_text, width_text, height_text = fields
        class_id = int(class_text)
        xc, yc, box_width, box_height = map(
            float, (xc_text, yc_text, width_text, height_text)
        )
        x1 = max(0.0, (xc - box_width / 2) * width)
        y1 = max(0.0, (yc - box_height / 2) * height)
        x2 = min(float(width), (xc + box_width / 2) * width)
        y2 = min(float(height), (yc + box_height / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{label_path}:{line_number}: invalid bbox")
        boxes.append(Box(class_id, x1, y1, x2, y2))
    return boxes


def retained_fraction(box: Box, left: int, top: int, crop_size: int) -> float:
    intersection_width = max(0.0, min(box.x2, left + crop_size) - max(box.x1, left))
    intersection_height = max(0.0, min(box.y2, top + crop_size) - max(box.y1, top))
    return intersection_width * intersection_height / box.area


def is_center_inside(box: Box, left: int, top: int, crop_size: int) -> bool:
    return left <= box.cx < left + crop_size and top <= box.cy < top + crop_size


def choose_crop(
    boxes: list[Box],
    width: int,
    height: int,
    crop_size: int,
    minimum_retained_area: float,
) -> tuple[int, int]:
    max_left = width - crop_size
    max_top = height - crop_size
    if max_left < 0 or max_top < 0:
        raise ValueError(f"Image {width}x{height} is smaller than {crop_size}x{crop_size}")
    if max_left == 0 and max_top == 0:
        return 0, 0
    if not boxes:
        return 0, 0

    lefts = np.arange(max_left + 1, dtype=np.float64)[None, :]
    tops = np.arange(max_top + 1, dtype=np.float64)[:, None]
    shape = (max_top + 1, max_left + 1)
    kept_counts = np.zeros(shape, dtype=np.int16)
    full_counts = np.zeros(shape, dtype=np.int16)
    retained_sums = np.zeros(shape, dtype=np.float64)

    for box in boxes:
        horizontal = np.maximum(
            0.0,
            np.minimum(lefts + crop_size, box.x2) - np.maximum(lefts, box.x1),
        )
        vertical = np.maximum(
            0.0,
            np.minimum(tops + crop_size, box.y2) - np.maximum(tops, box.y1),
        )
        fractions = vertical * horizontal / box.area
        center_inside = (
            (lefts <= box.cx)
            & (box.cx < lefts + crop_size)
            & (tops <= box.cy)
            & (box.cy < tops + crop_size)
        )
        kept = center_inside & (fractions >= minimum_retained_area)
        full = (
            (lefts <= box.x1)
            & (box.x2 <= lefts + crop_size)
            & (tops <= box.y1)
            & (box.y2 <= tops + crop_size)
        )
        kept_counts += kept
        full_counts += full
        retained_sums += np.where(center_inside, fractions, 0.0)

    candidates = kept_counts == kept_counts.max()
    best_full = full_counts[candidates].max()
    candidates &= full_counts == best_full
    best_retained = retained_sums[candidates].max()
    candidates &= np.isclose(retained_sums, best_retained, rtol=0.0, atol=1e-10)

    # Resolve exact score ties using the bbox distribution, not the image centre.
    mean_cx = sum(box.cx for box in boxes) / len(boxes)
    mean_cy = sum(box.cy for box in boxes) / len(boxes)
    distances = (lefts + crop_size / 2 - mean_cx) ** 2 + (
        tops + crop_size / 2 - mean_cy
    ) ** 2
    best_distance = distances[candidates].min()
    candidates &= np.isclose(distances, best_distance, rtol=0.0, atol=1e-10)
    top, left = np.argwhere(candidates)[0]
    return int(left), int(top)


def transform_boxes(
    boxes: list[Box],
    left: int,
    top: int,
    crop_size: int,
    minimum_retained_area: float,
) -> tuple[list[str], int, int]:
    lines: list[str] = []
    full_count = 0
    clipped_count = 0
    for box in boxes:
        fraction = retained_fraction(box, left, top, crop_size)
        if not is_center_inside(box, left, top, crop_size) or fraction < minimum_retained_area:
            continue
        x1 = max(float(left), box.x1) - left
        y1 = max(float(top), box.y1) - top
        x2 = min(float(left + crop_size), box.x2) - left
        y2 = min(float(top + crop_size), box.y2) - top
        if x2 <= x1 or y2 <= y1:
            continue
        is_full = fraction >= 1.0 - 1e-10
        full_count += int(is_full)
        clipped_count += int(not is_full)
        xc = ((x1 + x2) / 2) / crop_size
        yc = ((y1 + y2) / 2) / crop_size
        box_width = (x2 - x1) / crop_size
        box_height = (y2 - y1) / crop_size
        lines.append(
            f"{box.class_id} {xc:.8f} {yc:.8f} {box_width:.8f} {box_height:.8f}"
        )
    return lines, full_count, clipped_count


def create_preview(output: Path, maximum: int = 12) -> Path:
    image_paths = sorted((output / "images" / "test").glob("*.png"))[:maximum]
    crop_size = Image.open(image_paths[0]).size[0]
    columns = 3
    rows = (len(image_paths) + columns - 1) // columns
    caption_height = 24
    canvas = Image.new(
        "RGB", (columns * crop_size, rows * (crop_size + caption_height)), "white"
    )
    canvas_draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for number, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = output / "labels" / "test" / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            _, xc, yc, width, height = line.split()
            xc, yc, width, height = map(float, (xc, yc, width, height))
            x1 = round((xc - width / 2) * crop_size)
            y1 = round((yc - height / 2) * crop_size)
            x2 = round((xc + width / 2) * crop_size)
            y2 = round((yc + height / 2) * crop_size)
            draw.rectangle((x1, y1, x2, y2), outline=(235, 70, 235), width=3)
        column, row = number % columns, number // columns
        x = column * crop_size
        y = row * (crop_size + caption_height)
        canvas.paste(image, (x, y))
        canvas_draw.text((x + 4, y + crop_size + 5), image_path.stem[:45], fill="black", font=font)
    preview_path = output / "preview_montage.png"
    canvas.save(preview_path, compress_level=3)
    return preview_path


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not 0.0 < args.minimum_retained_area <= 1.0:
        raise ValueError("--minimum-retained-area must be in (0, 1]")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    staging = output.with_name(f"{output.name}.building")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")

    samples = discover_samples(source)
    image_output = staging / "images" / "test"
    label_output = staging / "labels" / "test"
    image_output.mkdir(parents=True)
    label_output.mkdir(parents=True)

    manifest_path = staging / "crop_manifest.csv"
    manifest_fields = (
        "image",
        "source_split",
        "source_width",
        "source_height",
        "crop_left",
        "crop_top",
        "original_boxes",
        "kept_boxes",
        "full_boxes",
        "clipped_boxes",
        "dropped_boxes",
    )
    original_total = kept_total = full_total = clipped_total = 0
    split_counts: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
        writer.writeheader()
        for number, (split, image_path, label_path) in enumerate(samples, 1):
            with Image.open(image_path) as source_image:
                width, height = source_image.size
                boxes = read_boxes(label_path, width, height)
                left, top = choose_crop(
                    boxes,
                    width,
                    height,
                    args.crop_size,
                    args.minimum_retained_area,
                )
                lines, full_count, clipped_count = transform_boxes(
                    boxes,
                    left,
                    top,
                    args.crop_size,
                    args.minimum_retained_area,
                )
                crop = source_image.crop(
                    (left, top, left + args.crop_size, top + args.crop_size)
                ).convert("RGB")
                destination_image = image_output / f"{image_path.stem}.png"
                crop.save(destination_image, compress_level=3)

            destination_label = label_output / f"{image_path.stem}.txt"
            destination_label.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            kept_count = len(lines)
            dropped_count = len(boxes) - kept_count
            writer.writerow(
                {
                    "image": destination_image.name,
                    "source_split": split,
                    "source_width": width,
                    "source_height": height,
                    "crop_left": left,
                    "crop_top": top,
                    "original_boxes": len(boxes),
                    "kept_boxes": kept_count,
                    "full_boxes": full_count,
                    "clipped_boxes": clipped_count,
                    "dropped_boxes": dropped_count,
                }
            )
            original_total += len(boxes)
            kept_total += kept_count
            full_total += full_count
            clipped_total += clipped_count
            split_counts[split] += 1
            class_counts.update(box.class_id for box in boxes)
            print(
                f"[{number}/{len(samples)}] {image_path.name}: crop=({left},{top}), "
                f"boxes={len(boxes)}->{kept_count}, full={full_count}",
                flush=True,
            )

    (staging / "data.yaml").write_text(
        f"path: {output}\ntest: images/test\nnames:\n  0: dead\n",
        encoding="utf-8",
    )
    summary = {
        "source": str(source),
        "output": str(output),
        "crop_size": args.crop_size,
        "resize_used": False,
        "crop_strategy": (
            "maximize retained bbox count, then fully contained bbox count, then retained area"
        ),
        "minimum_retained_bbox_area": args.minimum_retained_area,
        "images": len(samples),
        "source_split_images": dict(split_counts),
        "original_boxes": original_total,
        "kept_boxes": kept_total,
        "fully_contained_boxes": full_total,
        "clipped_boxes": clipped_total,
        "dropped_boxes": original_total - kept_total,
        "bbox_retention_rate": kept_total / original_total if original_total else 1.0,
        "source_class_counts": {str(key): value for key, value in sorted(class_counts.items())},
    }
    (staging / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "README.md").write_text(
        "\n".join(
            (
                "# Dead Tree dataset — bbox-guided 320 px test crops",
                "",
                "- Every source image produces exactly one 320 x 320 crop.",
                "- No image resizing is used.",
                "- All former train/val/test samples are placed in the test split.",
                "- Crop windows maximize retained bbox count before bbox completeness and area.",
                f"- Bboxes retain at least {args.minimum_retained_area:.0%} of their original area and must have their centre inside the crop.",
                "- See crop_manifest.csv for every crop window and per-image retention statistics.",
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
