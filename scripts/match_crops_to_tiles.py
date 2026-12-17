#!/usr/bin/env python3
"""Find dataset crops that were cut from given orthophoto tiles.

Used to keep held-out reference tiles out of training when a source dataset
(e.g. Einari_clean) carries no coordinates. Every crop is compared against
every tile with normalised cross-correlation on a downsampled grey image, at
several scales in case the crop was resized. Writes one CSV row per crop with
the best score, tile and scale; high scores mean "this crop shows that tile".

Positive control: pass crops known to come from the tiles via --control-list;
their scores show what a true match looks like.
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling

TILES: dict[str, np.ndarray] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--crop-list", type=Path, required=True, help="Text file, one crop image path per line")
    parser.add_argument("--control-list", type=Path, help="Crops known to come from the tiles (positive control)")
    parser.add_argument("--tiles", type=Path, nargs="+", required=True, help="Tile GeoTIFFs to search")
    parser.add_argument("--output", type=Path, required=True, help="CSV of best match per crop")
    parser.add_argument("--downsample", type=int, default=4, help="Tile and crop downsampling factor")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5, 2.0],
                        help="Ground extent of a crop relative to 320 native pixels")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    return parser.parse_args()


def grey(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def load_tile(path: Path, downsample: int) -> np.ndarray:
    with rasterio.open(path) as src:
        shape = (3, src.height // downsample, src.width // downsample)
        data = src.read([1, 2, 3], out_shape=shape, resampling=Resampling.average)
    return grey(np.moveaxis(data, 0, -1).astype(np.float32))


def init_worker(tile_paths: list[str], downsample: int) -> None:
    for path in tile_paths:
        TILES[Path(path).stem] = load_tile(Path(path), downsample)


def match_one(job: tuple[str, str, int, list[float]]) -> dict[str, object]:
    crop_path, group, downsample, scales = job
    bgr = cv2.imread(crop_path, cv2.IMREAD_COLOR)
    # Crops at a source-image edge are padded with pure black strips; the sharp
    # black/image edge would otherwise match any road or field edge in a tile.
    # Match only the largest padding-free rectangle (masked matching is too slow).
    valid = bgr.max(axis=2) > 0
    cols = longest_run(valid.mean(axis=0) > 0.5)
    rows = longest_run(valid[:, cols[0]:cols[1]].all(axis=1))
    cols = longest_run(valid[rows[0]:rows[1]].all(axis=0))
    best = {"crop": crop_path, "group": group, "score": -1.0, "tile": "", "scale": 0.0,
            "valid_fraction": round(float((rows[1] - rows[0]) * (cols[1] - cols[0]) / valid.size), 3)}
    if best["valid_fraction"] < 0.25:
        return best
    crop = grey(bgr[rows[0]:rows[1], cols[0]:cols[1], ::-1].astype(np.float32))
    for scale in scales:
        height = max(8, round(crop.shape[0] * scale / downsample))
        width = max(8, round(crop.shape[1] * scale / downsample))
        template = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        if template.std() < 1e-3:
            continue
        for name, tile in TILES.items():
            score = float(cv2.matchTemplate(tile, template, cv2.TM_CCOEFF_NORMED).max())
            if score > best["score"]:
                best.update(score=round(score, 4), tile=name, scale=scale)
    return best


def longest_run(flags: np.ndarray) -> tuple[int, int]:
    """Start and end (exclusive) of the longest run of True values."""
    best, start = (0, 0), None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def read_list(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    cv2.setNumThreads(1)
    jobs = [(p, "crop", args.downsample, args.scales) for p in read_list(args.crop_list)]
    jobs += [(p, "control", args.downsample, args.scales) for p in read_list(args.control_list)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker,
                             initargs=([str(t) for t in args.tiles], args.downsample)) as pool, \
            args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["crop", "group", "score", "tile", "scale", "valid_fraction"])
        writer.writeheader()
        for done, row in enumerate(pool.map(match_one, jobs, chunksize=4), 1):
            writer.writerow(row)
            if done % 200 == 0:
                print(f"matched {done}/{len(jobs)}", flush=True)
    print(f"wrote {args.output} ({len(jobs)} crops)")


if __name__ == "__main__":
    main()
