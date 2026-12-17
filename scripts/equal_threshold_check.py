"""Clean 'equal confidence threshold' comparison for report 3.1: conf >= 0.45 alone vs conf >= 0.45 + tree check
+ deadwood share >= 0.1 (first tier only, no second tier), same detections/scoring as scripts/baseline_tuned.py.
Output: outputs/baseline_pipeline/equal_threshold.csv; equal_threshold_removed.csv (share of correct and false detections at
confidence >= 0.45 that each rule removes, counts pooled over tiles and seeds per region, then averaged over regions as all scores; Table S8)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1 = cs['features'], cs['counts'], cs['f1']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
RE = REPO / 'outputs/reference_sites_eval'; S3 = ('s42', 's1', 's2')
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
NR = {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}
R = {'conf>=0.2 (all candidates)': lambda p: p.score >= 0.2, 'conf>=0.45': lambda p: p.score >= 0.45, '+ tree': lambda p: (p.score >= 0.45) & (p.tree >= 0.2),
     '+ tree + deadwood (first tier only)': lambda p: (p.score >= 0.45) & (p.tree >= 0.2) & (p.share >= 0.1),
     'full pipeline': lambda p: (p.tree >= 0.2) & (((p.score >= 0.45) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p.share >= 0.4)))}
rows, pooled = [], []
for st, kind, keys in (('vaud', 'vaud', VT), ('national', 'luca', LU)):
    for s in S3:
        res = {k: [] for k in R}
        for k in keys:
            f = ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg' if st == 'vaud' else NR[s] / f'{k}_predictions.gpkg'
            u = features(kind, k, f)
            for n, fn in R.items(): res[n].append(dict(counts(u, fn(u['pr']).to_numpy(), u['pr'].score.to_numpy()), seed=s))
        for n, r in res.items():
            pooled += [dict(set=st, rule=n, seed=s, region=x['region'], matched=x['matched'], predicted=x['predicted']) for x in r]
            v = f1(r); rows.append(dict(set=st, rule=n, seed=s, f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio))
D = pd.DataFrame(rows); D.round(4).to_csv(REPO / 'outputs/baseline_pipeline/equal_threshold.csv', index=False)
print(D.groupby(['set', 'rule'], sort=False)[['f1', 'precision', 'recall', 'count']].mean().round(3).to_string())
P = pd.DataFrame(pooled).groupby(['set', 'region', 'rule'], sort=False)[['matched', 'predicted']].sum().reset_index(); P['false'] = P.predicted - P.matched
out = []
for (st, rg), g in P.groupby(['set', 'region'], sort=False):
    for ref in ('conf>=0.45', 'conf>=0.2 (all candidates)'):  # equal threshold (Table S8); all candidates (full pipeline, abstract)
        b = g[g.rule == ref].iloc[0]
        for _, r in g.iterrows():
            out.append(dict(set=st, region=rg, reference=ref, rule=r.rule, correct_removed=1 - r.matched / b.matched, false_removed=1 - r['false'] / b['false']))
O = pd.DataFrame(out); O.round(4).to_csv(REPO / 'outputs/baseline_pipeline/equal_threshold_removed_by_region.csv', index=False)
O = O.groupby(['set', 'reference', 'rule'], sort=False)[['correct_removed', 'false_removed']].mean().reset_index().round(4)  # region mean, as all scores
O.to_csv(REPO / 'outputs/baseline_pipeline/equal_threshold_removed.csv', index=False); print(O.to_string())
