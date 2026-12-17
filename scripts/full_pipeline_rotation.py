"""Fair (leave-one-tile-out) Vaud score of the full pipeline, so the report can show rotation scores for every Vaud number
whose thresholds were chosen on Vaud (baselines: outputs/baseline_pipeline/tuned.csv, way='rotation').
Joint grid of the five thresholds as in outputs/deeptrees_deadwood/full_grid_new_v1.1_grid.csv (1,500 combinations):
tier boundary cb, lowest confidence kept fl, deadwood share confident tier t1, less confident tier t2, tree score tt.
For each of the 7 Vaud validation tiles: the combination with the highest F1 on the other 6 tiles (3 seeds pooled) is
applied to it. Same detections and scoring as scripts/baseline_tuned.py (region means, forest only, overlap clean-up 0.8).
Output: outputs/baseline_pipeline/full_rotation.csv (per seed), full_rotation_folds.csv (pick per fold),
full_rotation_fixed_check.csv (fixed final setting from the same table, should equal the grid: F1 0.763).
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1 = cs['features'], cs['counts'], cs['f1']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
OUT = REPO / 'outputs/baseline_pipeline'; S3 = ('s42', 's1', 's2')
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
U = {(s, k): features('vaud', k, ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg') for s in S3 for k in VT}
print('loaded', flush=True)
GRID = list(itertools.product([0.3, 0.4, 0.45, 0.5, 0.6], [0.1, 0.15, 0.2, 0.25], [0.0, 0.01, 0.02, 0.05, 0.1], [0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3]))
FINAL = (0.45, 0.2, 0.1, 0.4, 0.2)  # grounded setting (scripts/threshold_rotation_picks.py)

def keep(u, cb, fl, t1, t2, tt):
    p = u['pr']
    return ((p.tree >= tt) & (((p.score >= cb) & (p.share >= t1)) | ((p.score >= fl) & (p.score < cb) & (p.share >= t2)))).to_numpy()

C = {}
for n, g in enumerate(GRID):
    for key, u in U.items():
        C[(key, g)] = dict(counts(u, keep(u, *g), u['pr'].score.to_numpy()), seed=key[0])
    if n % 100 == 0: print(n, flush=True)
fixed = [dict(seed=s, **f1([C[((s, k), FINAL)] for k in VT]).to_dict()) for s in S3]
pd.DataFrame(fixed).round(4).to_csv(OUT / 'full_rotation_fixed_check.csv', index=False)
held, picks = [], []
for t in VT:
    others = [(s, k) for s in S3 for k in VT if k != t]
    best = max(GRID, key=lambda g: f1([C[(key, g)] for key in others]).f1)
    picks.append(dict(tile=t, cb=best[0], fl=best[1], t1=best[2], t2=best[3], tt=best[4], same_as_final=best == FINAL))
    held += [C[((s, t), best)] for s in S3]
rows = [dict(seed=s, **f1([r for r in held if r['seed'] == s]).to_dict()) for s in S3]
R = pd.DataFrame(rows); R.round(4).to_csv(OUT / 'full_rotation.csv', index=False); pd.DataFrame(picks).to_csv(OUT / 'full_rotation_folds.csv', index=False)
print('fixed final setting:', pd.DataFrame(fixed)[['precision', 'recall', 'f1', 'count_ratio']].mean().round(3).to_dict())
print('rotation:', R[['precision', 'recall', 'f1', 'count_ratio']].mean().round(3).to_dict(), 'f1 range', R.f1.min().round(3), R.f1.max().round(3))
print(pd.DataFrame(picks).to_string(index=False))
