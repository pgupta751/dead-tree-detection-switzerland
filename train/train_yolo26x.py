#!/usr/bin/env python3
"""Train YOLO26x on the merged 320 px dead-tree dataset."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import SETTINGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolo26x.pt")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", required=True, help="Ultralytics device, e.g. 0 or 0,1")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--aug", choices=("yixizhou", "sperber"), default="yixizhou",
                        help="sperber: Sperber et al. 2026 (PFG) -- no free rotation, no vertical flip, "
                             "hue 0.01 / saturation 0.3 / brightness 0.1, translate 0.1 (pair with the "
                             "_rot90 dataset, which holds their +-90 degree copies)")
    return parser.parse_args()


def visible_device_count(device: str) -> int:
    return len([value for value in device.split(",") if value.strip()])


def main() -> int:
    args = parse_args()
    data = args.data.expanduser().resolve()
    project = args.project.expanduser().resolve()
    project.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model).expanduser().resolve()
    # Keep every Ultralytics-managed artifact on scratch. This also ensures that
    # the small model downloaded by Ultralytics' AMP self-check is writable.
    SETTINGS.update(
        {
            "datasets_dir": str(data.parent),
            "weights_dir": str(model_path.parent),
            "runs_dir": str(project),
        }
    )

    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start a GPU training job")

    requested_gpus = visible_device_count(args.device)
    available_gpus = torch.cuda.device_count()
    if available_gpus < requested_gpus:
        raise RuntimeError(
            f"Requested {requested_gpus} GPU(s) via --device={args.device}, "
            f"but PyTorch sees only {available_gpus}"
        )

    gpu_names = [torch.cuda.get_device_name(i) for i in range(available_gpus)]
    if any("RTX PRO 6000" not in name.upper() for name in gpu_names[:requested_gpus]):
        raise RuntimeError(
            "This run requires RTX Pro 6000 GPUs, but Slurm allocated: "
            + ", ".join(gpu_names[:requested_gpus])
        )

    environment = {
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_device_count": available_gpus,
        "cuda_devices": gpu_names,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "data": str(data),
        "model": str(model_path),
        "project": str(project),
        "name": args.name,
        "mode": args.mode,
    }
    print("TRAINING_ENVIRONMENT=" + json.dumps(environment, sort_keys=True), flush=True)

    # The same augmentation policy is used in smoke and formal modes. Aerial crowns
    # have no preferred up direction, while modest HSV jitter represents differences
    # in illumination, sensors, and colour balance between acquisition years.
    train_args: dict[str, object] = {
        "data": str(data),
        "imgsz": args.imgsz,
        "device": args.device,
        "project": str(project),
        "name": args.name,
        "exist_ok": False,
        "seed": args.seed,
        "deterministic": True,
        "optimizer": "auto",
        "amp": True,
        "plots": True,
        "hsv_h": 0.015,
        "hsv_s": 0.50,
        "hsv_v": 0.40,
        "degrees": 180.0,
        "translate": 0.05,
        "scale": 0.15,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.50,
        "fliplr": 0.50,
        "mosaic": 0.50,
        "mixup": 0.0,
        "copy_paste": 0.0,
    }

    if args.aug == "sperber":
        # Shadows keep a plausible direction (no 180-degree turns, no up-down flips) and
        # pixels are never resampled by free rotation; gentler colour jitter. Mosaic,
        # scale and the schedule stay as in the baseline so only these settings change.
        train_args.update(hsv_h=0.01, hsv_s=0.30, hsv_v=0.10, degrees=0.0, translate=0.10, flipud=0.0, fliplr=0.50)

    if args.mode == "smoke":
        train_args.update(
            epochs=1,
            batch=args.batch or 8,
            workers=args.workers if args.workers is not None else 4,
            fraction=0.01,
            cache=False,
            val=True,
            save=True,
        )
    else:
        train_args.update(
            epochs=300,
            patience=50,
            batch=args.batch or 128,
            workers=args.workers if args.workers is not None else 8,
            cache="ram",
            val=True,
            save=True,
            save_period=10,
            close_mosaic=20,
        )

    print("TRAINING_ARGUMENTS=" + json.dumps(train_args, sort_keys=True), flush=True)
    model = YOLO(str(model_path))
    results = model.train(**train_args)
    print(f"TRAINING_COMPLETE save_dir={results.save_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
