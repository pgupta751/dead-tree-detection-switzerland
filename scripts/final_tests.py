"""Final tests before freezing the pipeline (adoption rule: Vaud F1 gain >= 0.01 and every seed improves).

1  Seed combination: weighted box fusion of the three YOLO26x seeds per tile (boxes of different seeds with IoU >= 0.55
   are merged; fused box = confidence-weighted mean of the boxes, fused confidence = sum of confidences / 3). The fused
   detections go through the current pipeline (tree >= 0.2, DTE-aerial v1.1 deadwood, two tiers, overlap 0.8).
   Because fused confidences are calibrated differently, the tier boundary and the second-tier share are chosen by
   leave-one-tile-out rotation on the Vaud validation set for the fused model AND for each single seed (same grid).
   'Every seed improves' = the fused model beats each single seed.
2  Aspect-ratio filter: current pipeline + drop boxes with aspect ratio > 1.5 (Beloiu et al. / Zhou post-processing).
   Fixed current settings; 3 seeds.
Vaud validation set: noValSites seeds; national validation set: noRefSites seeds (settings chosen on all 7 Vaud tiles).
Output: outputs/final_tests/{seed_fusion.csv, aspect.csv}; fused predictions in SCR/final_tests/fused_{vaud,national}/.
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1, SCR = cs['features'], cs['counts'], cs['f1'], cs['SCR']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
RE = REPO / 'outputs/reference_sites_eval'; OUT = REPO / 'outputs/final_tests'; OUT.mkdir(parents=True, exist_ok=True)
FUSED = SCR / 'final_tests'
S3 = ('s42', 's1', 's2')
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
SRC = {'vaud': {s: ARC / f'predictions_vd/noValSites_{s}' for s in S3},
       'national': {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}}
img = lambda st, k: f'swissimage-dop10_2023_{k}_0.1_2056' if st == 'vaud' else k
GRID = list(itertools.product([0.3, 0.4, 0.45, 0.5, 0.6], [0.2, 0.3, 0.4]))


def wbf(frames, thr=0.55, n=3):
    b = pd.concat(frames, ignore_index=True); b = b[b.score >= 0.1].sort_values('score', ascending=False).reset_index(drop=True)
    bb = np.array([g.bounds for g in b.geometry]); sc = b.score.to_numpy(); used = np.zeros(len(b), bool); out = []
    for i in range(len(b)):
        if used[i]: continue
        x0, y0, x1, y1 = bb[i]; ix0 = np.maximum(x0, bb[:, 0]); iy0 = np.maximum(y0, bb[:, 1]); ix1 = np.minimum(x1, bb[:, 2]); iy1 = np.minimum(y1, bb[:, 3])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        iou = inter / ((x1 - x0) * (y1 - y0) + (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]) - inter)
        m = (iou >= thr) & ~used; used |= m; w = sc[m]
        c = (bb[m] * w[:, None]).sum(0) / w.sum(); out.append(dict(score=min(w.sum() / n, 1.0), geometry=box(*c)))
    return gpd.GeoDataFrame(out, crs=2056)


def rule(p, cb=0.45, t2=0.4, aspect=False):
    k = (p.tree >= 0.2) & (((p.score >= cb) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < cb) & (p.share >= t2)))
    if aspect:
        b = p.geometry.bounds; w, h = b.maxx - b.minx, b.maxy - b.miny; k = k & (np.maximum(w / h, h / w) <= 1.5)
    return k.to_numpy()


def load(st, folder):
    return {k: features('vaud' if st == 'vaud' else 'luca', k, Path(folder) / f'{img(st, k)}_predictions.gpkg') for k in (VT if st == 'vaud' else LU)}


# build fused predictions
for st in ('vaud', 'national'):
    d = FUSED / f'fused_{st}'; d.mkdir(parents=True, exist_ok=True)
    for k in (VT if st == 'vaud' else LU):
        f = d / f'{img(st, k)}_predictions.gpkg'
        if f.exists(): continue
        wbf([gpd.read_file(SRC[st][s] / f'{img(st, k)}_predictions.gpkg').to_crs(2056) for s in S3]).to_file(f, layer='predictions')
    print('fused', st, flush=True)

models = {s: {st: load(st, SRC[st][s]) for st in SRC} for s in S3}
models['fused'] = {st: load(st, FUSED / f'fused_{st}') for st in SRC}
rows = []
for m, U in models.items():
    C = {(k, g): dict(counts(u, rule(u['pr'], *g), u['pr'].score.to_numpy()), seed=m) for k, u in U['vaud'].items() for g in GRID}
    held = []
    for t in VT:
        best = max(GRID, key=lambda g: f1([C[(k, g)] for k in VT if k != t]).f1); held.append(C[(t, best)])
    allbest = max(GRID, key=lambda g: f1([C[(k, g)] for k in VT]).f1)
    nat = f1([dict(counts(u, rule(u['pr'], *allbest), u['pr'].score.to_numpy()), seed=m) for u in U['national'].values()])
    v = f1(held); rows.append(dict(model=m, vaud_rotation_f1=v.f1, vaud_precision=v.precision, vaud_recall=v.recall, vaud_count=v.count_ratio,
                                    chosen_on_all_vaud=str(allbest), national_f1=nat.f1, national_count=nat.count_ratio))
    print(rows[-1], flush=True)
F = pd.DataFrame(rows).round(3); F.to_csv(OUT / 'seed_fusion.csv', index=False); print(F.to_string(index=False))

rows = []
for s in S3:
    for st in ('vaud', 'national'):
        for asp in (False, True):
            v = f1([dict(counts(u, rule(u['pr'], aspect=asp), u['pr'].score.to_numpy()), seed=s) for u in models[s][st].values()])
            rows.append(dict(seed=s, set=st, aspect_filter=asp, f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio))
A = pd.DataFrame(rows).round(3); A.to_csv(OUT / 'aspect.csv', index=False)
print(A.pivot_table(index=['set', 'seed'], columns='aspect_filter', values='f1').to_string())
print(A.groupby(['set', 'aspect_filter'])[['f1', 'precision', 'recall', 'count']].mean().round(3).to_string())
