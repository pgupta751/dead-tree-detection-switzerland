"""[all 9 national tiles, deadwood swap only] Consistency check of the nationwide inputs before the R3 run: final pipeline on the validation tiles whose
image year equals the year in Khatereh's plan (7 Vaud tiles + national 2023_2611-1116), 3 seeds, scored as in
the report. Variants: report (DTE-aerial v1.1 masks + our TreeFlow boxes) | Luca's nationwide DTE-aerial v1.0
polygons + our boxes | Luca's polygons + Khatereh's nationwide boxes (= nationwide setup).
Luca: /cluster/project/form/prgupta/data/national/deadwood_dte_aerial_v1.0/<year>/swissimage_<year>_deadwood_merged.gpkg
Output: outputs/national_inputs_check/{per_seed.csv, summary.csv}
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
from tree_filter_detections import tree_scores  # noqa: E402
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
LUCA = Path('/cluster/project/form/prgupta/data/national/deadwood_dte_aerial_v1.0')
KB = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection/results/swissimage10cm_crowns')
OUT = REPO / 'outputs/national_inputs_check/all_national'; OUT.mkdir(parents=True, exist_ok=True)
RE = REPO / 'outputs/reference_sites_eval'; NR = {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
import os
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
UNITS = [('national', 'luca', k, int(k.split('_')[1])) for k in LU]

def bbox(tk, m=50):
    e, n = map(int, tk.split('-')); return (e * 1000 - m, n * 1000 - m, e * 1000 + 1000 + m, n * 1000 + 1000 + m)
def ktrees(tk, year):
    e, n = map(int, tk.split('-'))
    g = gpd.read_file(KB / f'{year}/blocks/{e // 10 * 10}_{n // 10 * 10}_detections_score020_nms.gpkg', layer='detections', bbox=bbox(tk))
    return g[g.keep.astype(bool)].to_crs(2056)
def share(p, dw):
    if not len(p) or not len(dw): return np.zeros(len(p))
    i, k = dw.sindex.query(p.geometry, predicate='intersects')
    ar = shapely.area(shapely.intersection(p.geometry.values[i], dw.geometry.values[k]))
    return np.bincount(i, ar, minlength=len(p)) / p.geometry.area.values
def final(p, t, s):
    return ((p[t] >= 0.2) & (((p.score >= 0.45) & (p[s] >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p[s] >= 0.4)))).to_numpy()

rows = []
for st, kind, key, yr in UNITS:
    tk = key if st == 'vaud' else key.split('_')[2]
    dw = gpd.read_file(LUCA / f'{yr}/swissimage_{yr}_deadwood_merged.gpkg', layer='deadwood', bbox=bbox(tk)).to_crs(2056)
    dw['geometry'] = dw.geometry.make_valid()
    for s in ('s42', 's1', 's2'):
        f = (ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{key}_0.1_2056_predictions.gpkg') if st == 'vaud' else NR[s] / f'{key}_predictions.gpkg'
        u = cs['features'](kind, key, f); p = u['pr']
        p['share_l'] = share(p, dw)
        for name, t, sh in (('report: v1.1 + our trees', 'tree', 'share'), ('Luca v1.0 + our trees', 'tree', 'share_l')):
            rows.append(dict(cs['counts'](u, final(p, t, sh), p.score.to_numpy()), set=st, tile=tk, seed=s, variant=name))
    print(st, tk, len(dw), 'deadwood polygons', flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / 'per_seed.csv', index=False); summ = []
for st in ('national',):
    for v in R.variant.unique():
        rr = [r for r in rows if r['set'] == st and r['variant'] == v]
        m = cs['f1'](rr); per = {s: round(cs['f1']([r for r in rr if r['seed'] == s]).f1, 3) for s in ('s42', 's1', 's2')}
        summ.append(dict(set=st, variant=v, f1=round(m.f1, 3), precision=round(m.precision, 3), recall=round(m.recall, 3), count=round(m.count_ratio, 3), **per))
S = pd.DataFrame(summ); S.to_csv(OUT / 'summary.csv', index=False); print(S.to_string(index=False))

import sys as _s
sys.path.insert(0, str(REPO / 'inference'))
from score_reference_locations import add_metrics
T = add_metrics(R.groupby(['variant', 'tile'])[['true', 'predicted', 'matched']].sum()).reset_index()
print(T.pivot(index='tile', columns='variant', values='f1').round(3).to_string()); print(T.pivot(index='tile', columns='variant', values='count_ratio').round(2).to_string())
