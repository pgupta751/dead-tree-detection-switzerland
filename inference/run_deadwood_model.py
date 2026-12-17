#!/usr/bin/env python3
"""Run the deadtrees.earth deadwood segmentation model (Mohring et al. 2025),
as used by Luca Ferrari, over GeoTIFFs and save the deadwood polygons.

Imports the model code read-only from Luca's checkout (--model-repo, which
also holds the weights) and uses our own config (--config) so the probability
threshold can differ from his default 0.5. Needs the `deadwood` venv
(/cluster/project/form/prgupta/envs/deadwood: segmentation_models_pytorch 0.3.3).
Writes <output-dir>/<image stem>_deadwood.gpkg (layer `deadwood`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import rasterio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-repo", type=Path,
                        default=Path("/cluster/project/form/ferrarilu/Mortality_mapping/deadtreesmodels-main"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.model_repo))
    from deadwood.deadwood_inference import DeadwoodInference

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = DeadwoodInference(config_path=str(args.config))
    for tif in args.images:
        out = args.output_dir / f"{tif.stem}_deadwood.gpkg"
        if out.exists():
            continue
        polygons = model.inference_deadwood(str(tif))
        with rasterio.open(tif) as src:
            crs = src.crs
        gdf = gpd.GeoDataFrame(geometry=list(polygons), crs=crs).explode(index_parts=False)
        gdf.to_file(out, layer="deadwood")
        print(tif.stem, len(gdf), "deadwood polygons", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
