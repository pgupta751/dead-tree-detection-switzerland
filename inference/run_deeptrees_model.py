#!/usr/bin/env python3
"""Run Luca's new combined SegFormer-B3 model (background / tree cover / deadwood, argmax per pixel) over GeoTIFFs.

Imports Luca's code read-only from --model-repo (/cluster/project/form/prgupta/Deeptrees: inference/combined_inference.py,
weights/mitb3_seed200_ckpt_epoch_6_best_macro_f1.safetensors). His utils import a logger from deadtrees.earth's
`archive.shared` package, which is not part of the copy; a stub with the same names is put in place (logging only).
Needs the `deeptrees` venv (/cluster/project/form/prgupta/envs/deeptrees: sihlwald + transformers 4.46.3).
Writes <output-dir>/<image stem>_deadwood.gpkg with layers `deadwood` and `treecover` (same name and layer as
run_deadwood_model.py, so the scoring scripts can use either model's folder).
"""
from __future__ import annotations

import argparse, logging, sys, types
from pathlib import Path

import geopandas as gpd
import rasterio


def stub_archive_logger():
    class _Enum:
        def __getattr__(self, name): return name
    lg = logging.getLogger('deeptrees')
    mods = {'archive': types.ModuleType('archive'), 'archive.shared': types.ModuleType('archive.shared'),
            'archive.shared.logger': types.ModuleType('archive.shared.logger'), 'archive.shared.logging': types.ModuleType('archive.shared.logging')}
    mods['archive.shared.logger'].logger = types.SimpleNamespace(**{k: (lambda *a, _f=getattr(lg, k), **kw: _f(a[0] if a else ''))
                                                                     for k in ('debug', 'info', 'warning', 'error')})
    L = mods['archive.shared.logging']
    L.LogContext = lambda *a, **kw: None; L.LogCategory = _Enum(); L.UnifiedLogger = object; L.SupabaseHandler = object
    sys.modules.update(mods)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--model-repo', type=Path, default=Path('/cluster/project/form/prgupta/Deeptrees'))
    p.add_argument('--weights', type=Path, default=None, help='default: <model-repo>/weights/<CHECKPOINT_NAME> (v1.0 as given by Luca)')
    p.add_argument('--images', type=Path, nargs='+', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    stub_archive_logger(); sys.path.insert(0, str(a.model_repo))
    from inference.combined_inference import CombinedInference, CHECKPOINT_NAME
    a.output_dir.mkdir(parents=True, exist_ok=True)
    model = CombinedInference(model_path=str(a.weights or a.model_repo / 'weights' / CHECKPOINT_NAME))
    for tif in a.images:
        out = a.output_dir / f'{tif.stem}_deadwood.gpkg'
        if out.exists(): continue
        dw, tc = model.inference(str(tif))
        with rasterio.open(tif) as src: crs = src.crs
        tmp = out.with_suffix('.partial.gpkg'); tmp.unlink(missing_ok=True)
        for name, polys in (('deadwood', dw), ('treecover', tc)):
            gpd.GeoDataFrame(geometry=list(polys), crs=crs).explode(index_parts=False).to_file(tmp, layer=name)
        tmp.rename(out)
        print(tif.stem, len(dw), 'deadwood /', len(tc), 'treecover polygons', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
