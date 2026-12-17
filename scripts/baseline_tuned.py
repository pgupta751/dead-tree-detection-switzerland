"""Fair baselines for Table 3: the earlier post-processing (confidence cut-off, forest, overlap clean-up 0.8) and the same
plus the tree check, with the confidence cut-off TUNED on the Vaud validation set like the settings of the full pipeline.
Cut-off grid 0.20-0.80 (step 0.05). Two ways: (a) chosen on all 7 Vaud tiles (as the full pipeline's settings), applied
to Vaud and national; (b) leave-one-tile-out rotation on Vaud. 3 seeds pooled for choosing; scores per seed.
Same detections and scoring as scripts/baseline_pipeline_score.py. Output: outputs/baseline_pipeline/tuned.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1, SCR = cs['features'], cs['counts'], cs['f1'], cs['SCR']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
RE = REPO / 'outputs/reference_sites_eval'; S3 = ('s42', 's1', 's2'); CUTS = np.round(np.arange(0.2, 0.81, 0.05), 2)
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
NR = {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}
U = {('vaud', s, k): features('vaud', k, ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg') for s in S3 for k in VT}
U.update({('national', s, k): features('luca', k, NR[s] / f'{k}_predictions.gpkg') for s in S3 for k in LU})
print('loaded', flush=True)
rows = []
for name, tree in (('earlier post-processing', False), ('+ tree check', True)):
    C = {(key, c): dict(counts(u, ((u['pr'].score >= c) & ((u['pr'].tree >= 0.2) if tree else True)).to_numpy(), u['pr'].score.to_numpy()), seed=key[1])
         for key, u in U.items() for c in CUTS}
    vk = [k for k in U if k[0] == 'vaud']; nk = [k for k in U if k[0] == 'national']
    best = max(CUTS, key=lambda c: f1([C[(k, c)] for k in vk]).f1)
    for st, keys in (('vaud', vk), ('national', nk)):
        for s in S3:
            v = f1([C[(k, best)] for k in keys if k[1] == s])
            rows.append(dict(version=name, way='chosen on all Vaud tiles', cut=best, set=st, seed=s, f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio))
    held = []
    for t in VT:  # rotation
        b = max(CUTS, key=lambda c: f1([C[(k, c)] for k in vk if k[2] != t]).f1)
        held += [C[(k, b)] for k in vk if k[2] == t]
    for s in S3:
        v = f1([r for r in held if r['seed'] == s])
        rows.append(dict(version=name, way='rotation', cut=np.nan, set='vaud', seed=s, f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio))
R = pd.DataFrame(rows); R.round(4).to_csv(REPO / 'outputs/baseline_pipeline/tuned.csv', index=False)
print(R.groupby(['version', 'way', 'set']).agg(cut=('cut', 'first'), f1=('f1', 'mean'), f1_min=('f1', 'min'), f1_max=('f1', 'max'),
                                                 precision=('precision', 'mean'), recall=('recall', 'mean'), count=('count', 'mean')).round(3).to_string())
