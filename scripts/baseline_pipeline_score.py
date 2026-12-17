"""Clean baseline for the report: the earlier post-processing vs the current pipeline, on the same detection runs and with
the same scoring (forest-only, centre in crown, one-to-one, region mean, 3 seeds; scripts/combined_score_rotation.py).

A  earlier pipeline as published (Beloiu et al., 2026): confidence >= 0.2, forest, overlap clean-up 0.8
B  earlier pipeline as run: A + aspect-ratio filter (drop boxes with aspect > 1.5) + height filter (drop boxes whose
   90th-percentile NFI LiDAR 2025 vegetation height is <= 1 m)
A45 as A but confidence >= 0.45 (a stricter single cut-off)
T  A + tree check only (no deadwood check)
T45 A45 + tree check (development order: baseline -> + tree check -> + deadwood check)
C  current pipeline: tree >= 0.2, DTE-aerial v1.1 deadwood, two tiers (0.45 / 0.1; 0.2-0.45 / 0.4), overlap clean-up 0.8
Vaud validation set: noValSites seeds 42/1/2; national validation set: noRefSites seeds 42/1/2.
Output: outputs/baseline_pipeline/{summary.csv, per_seed.csv}.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1, SCR = cs['features'], cs['counts'], cs['f1'], cs['SCR']
cs['DW'] = SCR / 'deadwood_tree_boxes/deeptrees_b3_v11'
VHM = rasterio.open('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/canopyheightmodels/vhm_lidar_2025/landesforstinventar-vegetationshoehenmodell_lidar_2025_2056.tif')
OUT = REPO / 'outputs/baseline_pipeline'; OUT.mkdir(parents=True, exist_ok=True)


def p90(g):
    d = VHM.read(1, window=from_bounds(*g.bounds, VHM.transform), boundless=True, fill_value=np.nan).astype(float)
    if VHM.nodata is not None: d[d == VHM.nodata] = np.nan
    return np.nanpercentile(d, 90) if np.isfinite(d).any() else np.nan


def rules(p):
    b = p.geometry.bounds; w, h = b.maxx - b.minx, b.maxy - b.miny; aspect = np.maximum(w / h, h / w)
    A = (p.score >= 0.2).to_numpy()
    B = A & (aspect <= 1.5).to_numpy() & ~(p.h90 <= 1).to_numpy()
    C = ((p.tree >= 0.2) & (((p.score >= 0.45) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p.share >= 0.4)))).to_numpy()
    A45 = (p.score >= 0.45).to_numpy()
    T = (p.tree >= 0.2).to_numpy() & A
    T45 = (p.tree >= 0.2).to_numpy() & A45
    return dict(A=A, A45=A45, T=T, T45=T45, B=B, C=C)


sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); vt = list(sp[sp.role == 'validation'].tile)
ld = {'s42': REPO / 'outputs/reference_sites_eval/noRefSites_unseen_sites', 's1': REPO / 'outputs/reference_sites_eval/baseline_s1',
      's2': REPO / 'outputs/reference_sites_eval/baseline_s2'}
luca = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
rows = []
for st, keys in (('Vaud validation', vt), ('National validation', luca)):
    for s in ('s42', 's1', 's2'):
        res = {k: [] for k in ('A', 'A45', 'T', 'T45', 'B', 'C')}
        for k in keys:
            if st.startswith('Vaud'):
                u = features('vaud', k, SCR / f'validation_eval/predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg')
            else:
                u = features('luca', k, ld[s] / f'{k}_predictions.gpkg')
            p = u['pr']; p['h90'] = [p90(g) if sc >= 0.2 else np.nan for g, sc in zip(p.geometry, p.score)]
            for name, keep in rules(p).items(): res[name].append(dict(counts(u, keep, p.score.to_numpy()), seed=s))
        for name, r in res.items():
            v = f1(r); rows.append(dict(set=st, version=name, seed=s, f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio))
        print(st, s, flush=True)
R = pd.DataFrame(rows); R.round(3).to_csv(OUT / 'per_seed.csv', index=False)
S = R.groupby(['set', 'version']).agg(f1=('f1', 'mean'), f1_min=('f1', 'min'), f1_max=('f1', 'max'), precision=('precision', 'mean'),
                                       recall=('recall', 'mean'), count=('count', 'mean')).round(3)
S.to_csv(OUT / 'summary.csv'); print(S.to_string())
