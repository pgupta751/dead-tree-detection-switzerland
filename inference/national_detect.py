"""National map (R3), step 2 (GPU): YOLO26x + SAHI on every forest km² square of a work unit (10 x 10 km block
x image year; scripts/national_units.py), with the validated settings (full precision, same SAHI parameters).
Data loading (after Felix Hammer's advice): the unit's tiles plus the same-year ring around it are copied to
node-local $TMPDIR first and read from a local VRT. Tile borders: each square is predicted with a halo of
HALO m and a detection is kept only by the square that contains its box centre, so every tree is counted once.
Output (atomic, resumable): <out>/<unit>.gpkg (layer detections: score, e, n, year, unit) and <unit>.done
Usage: national_detect.py --units units.csv --squares squares.csv --task-id I --num-tasks N --out DIR
       (or --unit 2610_1110_2023 for one unit)
"""
import argparse, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box
SD = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/swissimage10cm')
HALO = 19.2   # = one SAHI slice step (320 px x (1 - 0.4 overlap) x 0.1 m), so the slice grid inside the square matches the validation runs

def tif(y, e, n): return SD / str(y) / f'swissimage-dop10_{y}_{e}-{n}_0.1_2056.tif'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--units', type=Path); ap.add_argument('--squares', type=Path, required=True)
    ap.add_argument('--unit'); ap.add_argument('--task-id', type=int, default=0); ap.add_argument('--num-tasks', type=int, default=1)
    ap.add_argument('--weights', type=Path, required=True); ap.add_argument('--best-params', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--batch-size', type=int, default=32)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(a.squares)
    units = [a.unit] if a.unit else sorted(pd.read_csv(a.units).unit)[a.task_id::a.num_tasks]
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    import sys; sys.path.insert(0, str(Path(__file__).parent)); from sahi_grid_search import prediction_arrays
    p = json.loads(a.best_params.read_text())['best_parameters']
    model = AutoDetectionModel.from_pretrained(model_type='ultralytics', model_path=str(a.weights), confidence_threshold=p['confidence_threshold'],
                                               device='cuda:0', image_size=max(p['slice_height'], p['slice_width']))
    tmp = Path(os.environ.get('TMPDIR', '/tmp')) / 'national_stage'
    for unit in units:
        if (a.out / f'{unit}.done').exists(): continue
        blk_e, blk_n, year = (int(x) for x in unit.split('_'))
        sq = S[(S.block == f'{blk_e}_{blk_n}') & (S.year == year)][['e', 'n']].values.tolist()
        t0 = time.time(); stage = tmp / unit; stage.mkdir(parents=True, exist_ok=True)
        need = {(e + de, n + dn) for e, n in sq for de in (-1, 0, 1) for dn in (-1, 0, 1)}
        local = []
        for e, n in sorted(need):
            src = tif(year, e, n)
            if src.exists():
                dst = stage / src.name
                if not dst.exists(): shutil.copy(src, dst)
                local.append(str(dst))
        vrt = stage / 'unit.vrt'; subprocess.run(['gdalbuildvrt', '-q', str(vrt)] + local, check=True); t1 = time.time()
        rows = []
        with rasterio.open(vrt) as src:
            for e, n in sq:
                x0, y0 = e * 1000, n * 1000
                win = from_bounds(x0 - HALO, y0 - HALO, x0 + 1000 + HALO, y0 + 1000 + HALO, src.transform)
                img = np.moveaxis(src.read([1, 2, 3], window=win, boundless=True, fill_value=0), 0, -1)
                tr = src.window_transform(win)
                res = get_sliced_prediction(image=img, detection_model=model, slice_height=p['slice_height'], slice_width=p['slice_width'],
                                            overlap_height_ratio=p['overlap_height_ratio'], overlap_width_ratio=p['overlap_width_ratio'],
                                            perform_standard_pred=p.get('perform_standard_pred', False), postprocess_type=p['postprocess_type'],
                                            postprocess_match_metric=p['postprocess_match_metric'], postprocess_match_threshold=p['postprocess_match_threshold'],
                                            postprocess_class_agnostic=True, auto_slice_resolution=False, verbose=0, progress_bar=False,
                                            batch_size=a.batch_size, confidence_threshold=p['confidence_threshold'])
                pred, scores = prediction_arrays(res)
                for (x1, y1, x2, y2), s in zip(pred, scores):
                    (wx1, wy2), (wx2, wy1) = tr * (x1, y1), tr * (x2, y2)
                    cx, cy = (wx1 + wx2) / 2, (wy1 + wy2) / 2
                    if x0 <= cx < x0 + 1000 and y0 <= cy < y0 + 1000:      # centre ownership
                        rows.append(dict(score=float(s), e=e, n=n, year=year, unit=unit, geometry=box(wx1, wy1, wx2, wy2)))
        g = gpd.GeoDataFrame(rows, geometry='geometry', crs=2056) if rows else gpd.GeoDataFrame(columns=['score', 'e', 'n', 'year', 'unit', 'geometry'], geometry='geometry', crs=2056)
        part = a.out / f'{unit}.gpkg.part'; g.to_file(part, layer='detections', driver='GPKG'); part.rename(a.out / f'{unit}.gpkg')
        (a.out / f'{unit}.done').write_text(json.dumps(dict(squares=len(sq), detections=len(g), stage_s=round(t1 - t0, 1), detect_s=round(time.time() - t1, 1))))
        shutil.rmtree(stage, ignore_errors=True)
        print(unit, len(sq), 'squares', len(g), 'detections', f'stage {t1 - t0:.0f}s detect {time.time() - t1:.0f}s', flush=True)

if __name__ == '__main__':
    main()
