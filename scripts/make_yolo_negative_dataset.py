#!/usr/bin/env python3
"""Copy a YOLO image dataset while replacing every annotation with an empty label."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def count_source_labels(label_path: Path, classes: Counter[int]) -> int:
    count = 0
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields")
        classes[int(fields[0])] += 1
        count += 1
    return count


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    staging = output.with_name(f"{output.name}.building")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")

    split_names = [
        split.name for split in (source / "images").iterdir() if split.is_dir()
    ]
    ordered_splits = [split for split in ("train", "val", "test") if split in split_names]
    ordered_splits.extend(sorted(set(split_names) - set(ordered_splits)))
    if not ordered_splits:
        raise ValueError(f"No image splits found under {source / 'images'}")

    split_counts: dict[str, int] = {}
    source_label_count = 0
    source_class_counts: Counter[int] = Counter()
    seen_names: set[str] = set()
    for split in ordered_splits:
        source_images = source / "images" / split
        source_labels = source / "labels" / split
        if not source_labels.is_dir():
            raise FileNotFoundError(f"Missing label directory: {source_labels}")
        destination_images = staging / "images" / split
        destination_labels = staging / "labels" / split
        destination_images.mkdir(parents=True)
        destination_labels.mkdir(parents=True)

        image_paths = sorted(
            path for path in source_images.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        image_stems = {path.stem for path in image_paths}
        label_stems = {path.stem for path in source_labels.glob("*.txt")}
        if image_stems != label_stems:
            raise ValueError(
                f"Image/label mismatch in {split}: "
                f"missing labels={sorted(image_stems - label_stems)[:10]}, "
                f"extra labels={sorted(label_stems - image_stems)[:10]}"
            )
        for image_path in image_paths:
            if image_path.name in seen_names:
                raise ValueError(f"Duplicate image basename across splits: {image_path.name}")
            seen_names.add(image_path.name)
            label_path = source_labels / f"{image_path.stem}.txt"
            source_label_count += count_source_labels(label_path, source_class_counts)
            shutil.copy2(image_path, destination_images / image_path.name)
            (destination_labels / f"{image_path.stem}.txt").write_bytes(b"")
        split_counts[split] = len(image_paths)
        print(f"{split}: copied {len(image_paths):,} images and wrote empty labels", flush=True)

    yaml_lines = [f"path: {output}"]
    yaml_lines.extend(f"{split}: images/{split}" for split in ordered_splits)
    yaml_lines.extend(("names:", "  0: dead"))
    (staging / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary = {
        "source": str(source),
        "output": str(output),
        "purpose": "hard-negative images for dead-tree detection",
        "images": sum(split_counts.values()),
        "split_images": split_counts,
        "source_label_boxes_removed": source_label_count,
        "source_class_counts": {
            str(class_id): count for class_id, count in sorted(source_class_counts.items())
        },
        "output_label_files": sum(split_counts.values()),
        "output_label_boxes": 0,
        "images_modified": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "README.md").write_text(
        "\n".join(
            (
                "# White-object hard-negative dataset",
                "",
                "- Images are byte-identical copies of YOLO_WhiteObject_320.",
                "- Every image has a same-stem, zero-byte YOLO label file.",
                "- Former class-7 white-object boxes are deliberately removed.",
                "- These images teach the dead-tree detector that the selected white objects are background.",
                "- Dataset splits are preserved.",
                "",
            )
        ),
        encoding="utf-8",
    )
    staging.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
