#!/usr/bin/env python3
"""Build the 27,299-object Swiss Dead Tree YOLO dataset on another computer.

Install dependencies once:
    pip install numpy rasterio pillow

Then edit only the CONFIGURATION block below and run this file.
"""

from __future__ import annotations

# =============================================================================
# CONFIGURATION — EDIT ONLY THIS BLOCK
# =============================================================================

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = Path("/cluster/scratch/yixizhou/Dead_Tree_Detection_Sihlwald")

# Full path to the source .shp file. The matching .dbf/.shx/.prj files must be
# beside it and have the same basename.
SHAPEFILE_PATH = (
    REPOSITORY_ROOT
    / "data"
    / "Data_Swiss_NDVI_XY_enlarged_48097_LF_MB_ZX.shp"
)

# Directories containing source TIFFs. Add as many directories as needed.
# On Windows, for example: Path(r"Y:\Dead\raster\01_switzerland")
MISSING_SWISSIMAGE_DIR = SCRATCH_ROOT / "source_imagery" / "missing_swissimage"
TIFF_ROOTS = [
    Path("/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/Dead/raster/01_switzerland"),
    MISSING_SWISSIMAGE_DIR,
]

# Output dataset. No train/val/test split is created.
OUTPUT_DIR = (
    SCRATCH_ROOT
    / "datasets"
    / "YOLO_8bit_RGB_320_NoSplit"
)

PATCH_SIZE = 320

# Standalone single-class YOLO datasets should use 0. Set this to 6 only if the
# labels must remain compatible with an existing seven-class 0–6 dataset.
YOLO_CLASS_ID = 0

# High-bit-depth source imagery uses 12-bit values stored in UInt16. Divide
# those values by 16 first (the original conversion rule). Native UInt8
# SWISSIMAGE is kept unchanged. The result is then clipped and saved as uint8.
HIGH_BIT_DEPTH_DIVISOR = 16.0
PIXEL_CLIP_MIN = 0
PIXEL_CLIP_MAX = 255

# If a required public SWISSIMAGE file is missing, download it automatically.
AUTO_DOWNLOAD_MISSING_SWISSIMAGE = True
DOWNLOAD_DIR = MISSING_SWISSIMAGE_DIR

# False is correct when TIFFs are directly inside TIFF_ROOTS. Enable only if
# they are stored in nested subdirectories.
SEARCH_TIFF_ROOTS_RECURSIVELY = False

# True is required for the first run with this corrected /16 conversion so
# previously generated overexposed PNGs are replaced. After that successful
# run, change to False if you only need interrupted-run resume behavior.
OVERWRITE_EXISTING_IMAGES = True

# Some source records may point to a TIFF that does not actually contain the
# object's centre. When True, skip only those bad objects, continue processing
# the rest, and record every skipped object in skipped_objects.csv.
SKIP_OBJECTS_OUTSIDE_RASTER = True

# Set a positive number (for example 2) for a quick test; 0 processes all 263.
MAX_TIFFS_FOR_TEST = 0

# True performs all filtering/grid planning but writes no images or labels.
AUDIT_ONLY = False

# Helpful when launching by double-click on Windows.
PAUSE_AT_END = False

# =============================================================================
# END CONFIGURATION
# =============================================================================

import csv
import json
import math
import os
import re
import struct
import sys
import traceback
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass

try:
    import numpy as np
    import rasterio
    from PIL import Image, ImageDraw, ImageFont
    from rasterio.enums import ColorInterp
    from rasterio.windows import Window
except ImportError as exc:
    raise SystemExit(
        f"Missing Python dependency: {exc}\n"
        "Install dependencies with:\n"
        "    pip install numpy rasterio pillow"
    ) from exc


EXPECTED_OBJECT_COUNT = 27_299

# Non-Einari ClassInt=6 records that spatially intersect Einari polygons on a
# different TIFF. Record IDs correspond to the 1-based Shapefile record order.
SPATIAL_OVERLAP_EXCLUDED_RECORDS = {
    855,
    856,
    857,
    858,
    861,
    863,
    864,
    865,
    866,
    868,
    869,
    871,
    872,
    873,
    874,
    875,
    876,
    877,
    2512,
    5476,
    5477,
    5478,
    5479,
    27696,
}


@dataclass(frozen=True)
class Attribute:
    record_id: int
    origin: str
    tiff: str


@dataclass(frozen=True)
class PixelBox:
    record_id: int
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


def normalize_tiff_key(value: str) -> str:
    name = Path(value.replace("\\", "/")).name.lower()
    if name.endswith(".tiff"):
        return name[:-5]
    if name.endswith(".tif"):
        return name[:-4]
    return name


def safe_stem(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", normalize_tiff_key(value))


def shapefile_base() -> Path:
    path = SHAPEFILE_PATH.expanduser().resolve()
    return path.with_suffix("")


def validate_configuration() -> None:
    base = shapefile_base()
    missing = [str(base.with_suffix(suffix)) for suffix in (".shp", ".shx", ".dbf") if not base.with_suffix(suffix).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Shapefile component(s): {missing}")
    if PATCH_SIZE <= 0:
        raise ValueError("PATCH_SIZE must be positive")
    if YOLO_CLASS_ID < 0:
        raise ValueError("YOLO_CLASS_ID cannot be negative")
    if not 0 <= PIXEL_CLIP_MIN < PIXEL_CLIP_MAX <= 255:
        raise ValueError("Pixel clipping must satisfy 0 <= min < max <= 255")
    if HIGH_BIT_DEPTH_DIVISOR <= 0:
        raise ValueError("HIGH_BIT_DEPTH_DIVISOR must be positive")


def read_filtered_attributes() -> dict[int, Attribute]:
    dbf_path = shapefile_base().with_suffix(".dbf")
    with dbf_path.open("rb") as handle:
        header = handle.read(32)
        record_count, header_length, record_length = struct.unpack("<IHH", header[4:12])
        fields: dict[str, tuple[int, int]] = {}
        offset = 1
        while True:
            descriptor = handle.read(32)
            if descriptor[0] == 13:
                break
            name = descriptor[:11].split(b"\0")[0].decode("latin1")
            length = descriptor[16]
            fields[name] = offset, length
            offset += length
        for required in ("ClassInt", "Origin", "Tiff"):
            if required not in fields:
                raise KeyError(f"Required DBF field is missing: {required}")

        handle.seek(header_length)
        rows: dict[int, dict[str, str]] = {}
        for record_id in range(1, record_count + 1):
            raw = handle.read(record_length)
            if raw[:1] == b"*":
                continue

            def value(name: str) -> str:
                start, length = fields[name]
                return raw[start : start + length].decode("latin1").strip()

            rows[record_id] = {
                "ClassInt": value("ClassInt"),
                "Origin": value("Origin"),
                "Tiff": value("Tiff"),
            }

    all_dead = {
        record_id: row
        for record_id, row in rows.items()
        if int(float(row["ClassInt"])) == 6
    }
    einari_records = {
        record_id: row
        for record_id, row in all_dead.items()
        if row["Origin"].strip().lower() == "einari"
    }
    einari_tiffs = {normalize_tiff_key(row["Tiff"]) for row in einari_records.values()}

    kept: dict[int, Attribute] = {}
    removed_einari_tiff = 0
    removed_spatial = 0
    for record_id, row in all_dead.items():
        if row["Origin"].strip().lower() == "einari":
            continue
        if normalize_tiff_key(row["Tiff"]) in einari_tiffs:
            removed_einari_tiff += 1
            continue
        if record_id in SPATIAL_OVERLAP_EXCLUDED_RECORDS:
            removed_spatial += 1
            continue
        kept[record_id] = Attribute(record_id, row["Origin"], row["Tiff"])

    print(
        "Filter audit: "
        f"all ClassInt=6: {len(all_dead):,}; "
        f"Origin=Einari: {len(einari_records):,}; "
        f"other labels on Einari TIFFs: {removed_einari_tiff:,}; "
        f"cross-TIFF spatial overlaps: {removed_spatial:,}; "
        f"kept: {len(kept):,}",
        flush=True,
    )
    if len(kept) != EXPECTED_OBJECT_COUNT:
        raise RuntimeError(
            f"Filtering produced {len(kept):,} records; expected {EXPECTED_OBJECT_COUNT:,}. "
            "Do not continue until the source Shapefile/version is checked."
        )
    return kept


def read_world_bboxes(wanted: set[int]) -> dict[int, tuple[float, float, float, float]]:
    result: dict[int, tuple[float, float, float, float]] = {}
    with shapefile_base().with_suffix(".shp").open("rb") as handle:
        handle.read(100)
        while True:
            record_header = handle.read(8)
            if not record_header:
                break
            record_id, content_words = struct.unpack(">II", record_header)
            payload = handle.read(content_words * 2)
            if record_id not in wanted:
                continue
            if struct.unpack("<i", payload[:4])[0] == 0:
                continue
            result[record_id] = struct.unpack("<4d", payload[4:36])
    missing = wanted - result.keys()
    if missing:
        raise RuntimeError(f"Missing geometry for {len(missing)} records: {sorted(missing)[:10]}")
    return result


def iter_tiff_paths(root: Path):
    root = root.expanduser()
    if not root.is_dir():
        print(f"WARNING: TIFF root is unavailable and will be skipped: {root}", flush=True)
        return
    if SEARCH_TIFF_ROOTS_RECURSIVELY:
        for current_root, _, filenames in os.walk(root):
            for filename in filenames:
                if Path(filename).suffix.lower() in {".tif", ".tiff"}:
                    yield Path(current_root) / filename
    else:
        # os.scandir avoids a separate network stat call for every SMB entry.
        with os.scandir(root) as entries:
            for entry in entries:
                if Path(entry.name).suffix.lower() in {".tif", ".tiff"}:
                    yield root / entry.name


def build_tiff_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root in TIFF_ROOTS:
        for path in iter_tiff_paths(root) or ():
            index.setdefault(normalize_tiff_key(path.name), path)
    return index


def swissimage_download_url(key: str) -> str | None:
    suffix = "_0.1_2056"
    if not key.startswith("swissimage-dop10_") or not key.endswith(suffix):
        return None
    item_id = key[: -len(suffix)]
    filename = f"{key}.tif"
    return f"https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/{item_id}/{filename}"


def download_missing_tiffs(missing_keys: list[str], index: dict[str, Path]) -> None:
    if not missing_keys:
        return
    if not AUTO_DOWNLOAD_MISSING_SWISSIMAGE:
        raise FileNotFoundError(f"Missing {len(missing_keys)} TIFF(s): {missing_keys[:10]}")
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for number, key in enumerate(missing_keys, 1):
        url = swissimage_download_url(key)
        if url is None:
            raise FileNotFoundError(f"Cannot auto-download non-SWISSIMAGE TIFF: {key}")
        destination = DOWNLOAD_DIR / f"{key}.tif"
        print(f"Downloading missing TIFF {number}/{len(missing_keys)}: {destination.name}", flush=True)
        temporary = destination.with_suffix(".tif.part")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(destination)
        index[key] = destination


def world_to_pixel_boxes(
    record_ids: list[int],
    world_bboxes: dict[int, tuple[float, float, float, float]],
    transform,
) -> list[PixelBox]:
    if abs(transform.b) > 1e-12 or abs(transform.d) > 1e-12 or transform.a <= 0 or transform.e >= 0:
        raise ValueError(f"Unsupported rotated/flipped raster transform: {transform}")
    boxes: list[PixelBox] = []
    for record_id in record_ids:
        xmin, ymin, xmax, ymax = world_bboxes[record_id]
        x1 = (xmin - transform.c) / transform.a
        x2 = (xmax - transform.c) / transform.a
        y1 = (ymax - transform.f) / transform.e
        y2 = (ymin - transform.f) / transform.e
        boxes.append(PixelBox(record_id, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    return boxes


def best_grid_offset(boxes: list[PixelBox], axis: str) -> int:
    best_offset = 0
    best_cut_count = sys.maxsize
    for offset in range(PATCH_SIZE):
        cut_count = 0
        for box in boxes:
            low, center, high = (
                (box.x1, box.cx, box.x2) if axis == "x" else (box.y1, box.cy, box.y2)
            )
            tile = math.floor((center - offset) / PATCH_SIZE)
            tile_low = offset + tile * PATCH_SIZE
            if low < tile_low or high > tile_low + PATCH_SIZE:
                cut_count += 1
        if cut_count < best_cut_count:
            best_cut_count = cut_count
            best_offset = offset
    return best_offset


def assign_tiles(boxes: list[PixelBox], offset_x: int, offset_y: int):
    tiles: dict[tuple[int, int], list[PixelBox]] = defaultdict(list)
    for box in boxes:
        col = math.floor((box.cx - offset_x) / PATCH_SIZE)
        row = math.floor((box.cy - offset_y) / PATCH_SIZE)
        tiles[(row, col)].append(box)
    return dict(tiles)


def rgb_band_indexes(source) -> tuple[int, int, int]:
    interpretations = list(source.colorinterp)
    try:
        return (
            interpretations.index(ColorInterp.red) + 1,
            interpretations.index(ColorInterp.green) + 1,
            interpretations.index(ColorInterp.blue) + 1,
        )
    except ValueError:
        if source.count < 3:
            raise ValueError(f"Raster has only {source.count} band(s)")
        return 1, 2, 3


def read_patch_rgb8(source, band_indexes: tuple[int, int, int], left: int, top: int) -> np.ndarray:
    data = source.read(
        band_indexes,
        window=Window(left, top, PATCH_SIZE, PATCH_SIZE),
        boundless=True,
        fill_value=0,
    )
    # The non-SWISSIMAGE source rasters store 12-bit RGB values in UInt16.
    # Their established 8-bit conversion is value / 16. Native SWISSIMAGE is
    # already UInt8 and must not be divided again.
    if data.dtype.itemsize > 1:
        data = data.astype(np.float32) / HIGH_BIT_DEPTH_DIVISOR
    data = np.clip(data, PIXEL_CLIP_MIN, PIXEL_CLIP_MAX).astype(np.uint8)
    return np.moveaxis(data, 0, 2)


def clipped_yolo_box(box: PixelBox, left: int, top: int):
    x1 = max(0.0, min(PATCH_SIZE, box.x1 - left))
    y1 = max(0.0, min(PATCH_SIZE, box.y1 - top))
    x2 = max(0.0, min(PATCH_SIZE, box.x2 - left))
    y2 = max(0.0, min(PATCH_SIZE, box.y2 - top))
    clipped = box.x1 < left or box.y1 < top or box.x2 > left + PATCH_SIZE or box.y2 > top + PATCH_SIZE
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError(f"Record {box.record_id} has no area in its assigned patch")
    return (
        ((x1 + x2) / 2) / PATCH_SIZE,
        ((y1 + y2) / 2) / PATCH_SIZE,
        width / PATCH_SIZE,
        height / PATCH_SIZE,
        clipped,
    )


def write_dataset_metadata(output: Path) -> None:
    names = ["unused"] * (YOLO_CLASS_ID + 1)
    names[YOLO_CLASS_ID] = "Dead Tree"
    yaml_lines = [f"path: {output}", "train: images", f"nc: {len(names)}", "names:"]
    yaml_lines.extend(f"  {number}: {name}" for number, name in enumerate(names))
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "\n".join(
            (
                "# Swiss Dead Tree YOLO 320 (unsplit)",
                "",
                "- Source filter: ClassInt=6",
                "- Removed: Origin=Einari, all TIFFs used by Einari, and 24 cross-TIFF spatial overlaps",
                "- Expected source objects: 27,299",
                f"- Patch size: {PATCH_SIZE} x {PATCH_SIZE}",
                f"- YOLO class: {YOLO_CLASS_ID} (Dead Tree); annotations.csv retains original_class=6",
                f"- Pixel conversion: high-bit-depth / {HIGH_BIT_DEPTH_DIVISOR:g}; native UInt8 unchanged; clip [{PIXEL_CLIP_MIN}, {PIXEL_CLIP_MAX}]",
                "- Dataset split: none",
                "- Each source object is assigned to exactly one patch by its center",
                "- Per-raster grid offsets minimize boundary clipping",
                "- Objects whose centers fall outside their assigned TIFF are listed in skipped_objects.csv",
                "",
            )
        ),
        encoding="utf-8",
    )


def create_preview(output: Path, maximum: int = 12) -> Path | None:
    image_paths = sorted((output / "images").glob("*.png"))[:maximum]
    if not image_paths:
        return None
    columns = 3
    caption_height = 24
    rows = math.ceil(len(image_paths) / columns)
    canvas = Image.new("RGB", (columns * PATCH_SIZE, rows * (PATCH_SIZE + caption_height)), "white")
    draw_canvas = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = output / "labels" / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            class_id, xc, yc, width, height = line.split()
            xc, yc, width, height = map(float, (xc, yc, width, height))
            x1 = round((xc - width / 2) * PATCH_SIZE)
            y1 = round((yc - height / 2) * PATCH_SIZE)
            x2 = round((xc + width / 2) * PATCH_SIZE)
            y2 = round((yc + height / 2) * PATCH_SIZE)
            draw.rectangle((x1, y1, x2, y2), outline="black", width=7)
            draw.rectangle((x1, y1, x2, y2), outline=(235, 70, 235), width=4)
            draw.rectangle((x1, max(0, y1 - 16), x1 + 43, max(16, y1)), fill=(235, 70, 235))
            draw.text((x1 + 2, max(0, y1 - 14)), f"class {class_id}", fill="white", font=font)
        col, row = index % columns, index // columns
        x, y = col * PATCH_SIZE, row * (PATCH_SIZE + caption_height)
        canvas.paste(image, (x, y))
        draw_canvas.text((x + 4, y + PATCH_SIZE + 5), image_path.stem[:48], fill="black", font=font)
    path = output / "preview_montage.png"
    canvas.save(path, compress_level=3)
    return path


def run() -> None:
    validate_configuration()
    attributes = read_filtered_attributes()
    world_bboxes = read_world_bboxes(set(attributes))

    by_tiff: dict[str, list[int]] = defaultdict(list)
    display_name: dict[str, str] = {}
    for record_id, attribute in attributes.items():
        key = normalize_tiff_key(attribute.tiff)
        by_tiff[key].append(record_id)
        display_name.setdefault(key, attribute.tiff)

    index = build_tiff_index()
    missing = sorted(set(by_tiff) - index.keys())
    download_missing_tiffs(missing, index)
    still_missing = sorted(set(by_tiff) - index.keys())
    if still_missing:
        raise FileNotFoundError(f"Still missing {len(still_missing)} TIFF(s): {still_missing[:10]}")

    tiff_keys = sorted(by_tiff)
    if MAX_TIFFS_FOR_TEST > 0:
        tiff_keys = tiff_keys[:MAX_TIFFS_FOR_TEST]
    print(
        f"Required TIFFs: {len(by_tiff):,}; processing: {len(tiff_keys):,}; "
        f"output: {OUTPUT_DIR}",
        flush=True,
    )

    output = OUTPUT_DIR.expanduser().resolve()
    images_dir, labels_dir = output / "images", output / "labels"
    if not AUDIT_ONLY:
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        write_dataset_metadata(output)

    annotation_file = patch_file = skipped_file = None
    annotation_writer = patch_writer = skipped_writer = None
    if not AUDIT_ONLY:
        annotation_file = (output / "annotations.csv").open("w", newline="", encoding="utf-8")
        patch_file = (output / "patches.csv").open("w", newline="", encoding="utf-8")
        skipped_file = (output / "skipped_objects.csv").open("w", newline="", encoding="utf-8")
        annotation_fields = [
            "patch", "record_id", "origin", "source_tiff", "source_path", "original_class",
            "yolo_class", "source_x1", "source_y1", "source_x2", "source_y2",
            "yolo_x_center", "yolo_y_center", "yolo_width", "yolo_height", "bbox_clipped",
        ]
        patch_fields = [
            "patch", "source_tiff", "source_path", "left", "top", "grid_offset_x",
            "grid_offset_y", "object_count",
        ]
        skipped_fields = [
            "record_id", "reason", "origin", "source_tiff", "source_path",
            "center_x_pixels", "center_y_pixels", "raster_width", "raster_height",
            "world_xmin", "world_ymin", "world_xmax", "world_ymax",
        ]
        annotation_writer = csv.DictWriter(annotation_file, fieldnames=annotation_fields)
        patch_writer = csv.DictWriter(patch_file, fieldnames=patch_fields)
        skipped_writer = csv.DictWriter(skipped_file, fieldnames=skipped_fields)
        annotation_writer.writeheader()
        patch_writer.writeheader()
        skipped_writer.writeheader()

    total_objects = total_patches = total_clipped = oversized = total_skipped = 0
    profiles = Counter()
    per_tiff = []
    try:
        # A 2 GiB GDAL cache helps reuse scanline/tile blocks for adjacent patches.
        with rasterio.Env(GDAL_CACHEMAX=2 * 1024 * 1024 * 1024):
            for tiff_number, key in enumerate(tiff_keys, 1):
                source_path = index[key]
                with rasterio.open(source_path) as source:
                    boxes = world_to_pixel_boxes(by_tiff[key], world_bboxes, source.transform)
                    outside_boxes = [
                        box
                        for box in boxes
                        if box.cx < 0 or box.cy < 0 or box.cx >= source.width or box.cy >= source.height
                    ]
                    if outside_boxes and not SKIP_OBJECTS_OUTSIDE_RASTER:
                        outside_ids = [box.record_id for box in outside_boxes]
                        raise ValueError(
                            f"{source_path.name}: object centers outside raster: {outside_ids[:10]}"
                        )
                    if outside_boxes:
                        outside_ids = {box.record_id for box in outside_boxes}
                        for box in outside_boxes:
                            xmin, ymin, xmax, ymax = world_bboxes[box.record_id]
                            if skipped_writer:
                                skipped_writer.writerow(
                                    {
                                        "record_id": box.record_id,
                                        "reason": "object_center_outside_assigned_raster",
                                        "origin": attributes[box.record_id].origin,
                                        "source_tiff": display_name[key],
                                        "source_path": source_path,
                                        "center_x_pixels": f"{box.cx:.6f}",
                                        "center_y_pixels": f"{box.cy:.6f}",
                                        "raster_width": source.width,
                                        "raster_height": source.height,
                                        "world_xmin": f"{xmin:.6f}",
                                        "world_ymin": f"{ymin:.6f}",
                                        "world_xmax": f"{xmax:.6f}",
                                        "world_ymax": f"{ymax:.6f}",
                                    }
                                )
                        total_skipped += len(outside_boxes)
                        boxes = [box for box in boxes if box.record_id not in outside_ids]
                        print(
                            f"WARNING: {source_path.name}: skipped {len(outside_boxes)} object(s) "
                            "whose centers are outside this raster; see skipped_objects.csv",
                            flush=True,
                        )
                    band_indexes = rgb_band_indexes(source)
                    profiles[(source.width, source.height, source.count, source.dtypes[band_indexes[0] - 1])] += 1
                    oversized += sum(
                        box.x2 - box.x1 > PATCH_SIZE or box.y2 - box.y1 > PATCH_SIZE for box in boxes
                    )
                    offset_x = best_grid_offset(boxes, "x")
                    offset_y = best_grid_offset(boxes, "y")
                    tiles = assign_tiles(boxes, offset_x, offset_y)
                    stem = safe_stem(display_name[key])
                    tiff_clipped = 0

                    for (row, col), tile_boxes in sorted(tiles.items()):
                        left = offset_x + col * PATCH_SIZE
                        top = offset_y + row * PATCH_SIZE
                        patch_name = f"{stem}__r{row:+05d}_c{col:+05d}"
                        image_path = images_dir / f"{patch_name}.png"
                        label_path = labels_dir / f"{patch_name}.txt"
                        lines = []
                        for box in sorted(tile_boxes, key=lambda item: item.record_id):
                            xc, yc, width, height, clipped = clipped_yolo_box(box, left, top)
                            tiff_clipped += int(clipped)
                            lines.append(f"{YOLO_CLASS_ID} {xc:.8f} {yc:.8f} {width:.8f} {height:.8f}")
                            if annotation_writer:
                                annotation_writer.writerow(
                                    {
                                        "patch": patch_name,
                                        "record_id": box.record_id,
                                        "origin": attributes[box.record_id].origin,
                                        "source_tiff": display_name[key],
                                        "source_path": source_path,
                                        "original_class": 6,
                                        "yolo_class": YOLO_CLASS_ID,
                                        "source_x1": f"{box.x1:.6f}",
                                        "source_y1": f"{box.y1:.6f}",
                                        "source_x2": f"{box.x2:.6f}",
                                        "source_y2": f"{box.y2:.6f}",
                                        "yolo_x_center": f"{xc:.8f}",
                                        "yolo_y_center": f"{yc:.8f}",
                                        "yolo_width": f"{width:.8f}",
                                        "yolo_height": f"{height:.8f}",
                                        "bbox_clipped": int(clipped),
                                    }
                                )

                        if not AUDIT_ONLY:
                            if OVERWRITE_EXISTING_IMAGES or not image_path.exists():
                                rgb = read_patch_rgb8(source, band_indexes, left, top)
                                Image.fromarray(rgb, mode="RGB").save(image_path, compress_level=3)
                            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                            patch_writer.writerow(
                                {
                                    "patch": patch_name,
                                    "source_tiff": display_name[key],
                                    "source_path": source_path,
                                    "left": left,
                                    "top": top,
                                    "grid_offset_x": offset_x,
                                    "grid_offset_y": offset_y,
                                    "object_count": len(tile_boxes),
                                }
                            )

                total_objects += len(boxes)
                total_patches += len(tiles)
                total_clipped += tiff_clipped
                per_tiff.append(
                    {
                        "tiff": display_name[key], "objects": len(boxes), "patches": len(tiles),
                        "clipped": tiff_clipped, "offset_x": offset_x, "offset_y": offset_y,
                    }
                )
                print(
                    f"[{tiff_number}/{len(tiff_keys)}] {source_path.name} | "
                    f"objects={total_objects:,}, patches={total_patches:,}, clipped={total_clipped:,}",
                    flush=True,
                )
    finally:
        if annotation_file:
            annotation_file.close()
        if patch_file:
            patch_file.close()
        if skipped_file:
            skipped_file.close()

    summary = {
        "audit_only": AUDIT_ONLY,
        "processed_tiffs": len(tiff_keys),
        "objects": total_objects,
        "skipped_objects": total_skipped,
        "patches": total_patches,
        "clipped_bboxes": total_clipped,
        "oversized_bboxes": oversized,
        "patch_size": PATCH_SIZE,
        "yolo_class": YOLO_CLASS_ID,
        "profiles": [
            {"width": p[0], "height": p[1], "bands": p[2], "dtype": p[3], "tiff_count": count}
            for p, count in profiles.items()
        ],
        "per_tiff": per_tiff,
    }
    if AUDIT_ONLY:
        print(json.dumps({k: v for k, v in summary.items() if k != "per_tiff"}, indent=2))
        return

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    image_count = len(list(images_dir.glob("*.png")))
    label_paths = list(labels_dir.glob("*.txt"))
    label_line_count = sum(
        sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())
        for path in label_paths
    )
    if image_count != total_patches or len(label_paths) != total_patches:
        raise RuntimeError(
            f"Image/label count mismatch: images={image_count}, labels={len(label_paths)}, expected={total_patches}"
        )
    expected_label_count = EXPECTED_OBJECT_COUNT - total_skipped
    if MAX_TIFFS_FOR_TEST == 0 and label_line_count != expected_label_count:
        raise RuntimeError(
            f"Expected {expected_label_count:,} YOLO labels after skipping "
            f"{total_skipped:,} invalid object(s), found {label_line_count:,}"
        )
    preview = create_preview(output)
    print(
        f"DONE: images={image_count:,}; label files={len(label_paths):,}; "
        f"YOLO boxes={label_line_count:,}; skipped objects={total_skipped:,}; preview={preview}",
        flush=True,
    )


def main() -> None:
    try:
        run()
    except Exception:
        traceback.print_exc()
        if PAUSE_AT_END:
            input("\nFAILED. Press Enter to close...")
        raise SystemExit(1)
    if PAUSE_AT_END:
        input("\nCompleted successfully. Press Enter to close...")


if __name__ == "__main__":
    main()
