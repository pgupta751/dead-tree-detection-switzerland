"""Thresholds for the final pipeline, chosen on the 7 Vaud validation tiles (3 seeds pooled), stepwise in the order the
pipeline was built, each step with the earlier picks fixed: (1) tier 1 = confidence >= cb with deadwood share >= t1
(tree >= 0.2), (2) second tier = fl <= confidence < cb with share >= t2, (3) tree score tt, restricted to >= 0.2 (the
nationwide tree-crown product only contains crowns scored >= 0.2). The value used for the national validation set and the
nationwide map is the one with the highest F1 on all seven tiles ('chosen'); the leave-one-tile-out fold picks are recorded
for reference ('fold_picks'; the most frequent fold pick equals 'chosen' at every step).
Output: outputs/baseline_pipeline/threshold_rotation_picks.csv
"""
import sys, itertools, collections
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1 = cs['features'], cs['counts'], cs['f1']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
S3 = ('s42', 's1', 's2'); sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
U = {(s, k): features('vaud', k, ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg') for s in S3 for k in VT}
rows = []
def step(name, grid, keepf):
    C = {(key, g): dict(counts(u, keepf(u, g), u['pr'].score.to_numpy()), seed=key[0]) for key, u in U.items() for g in grid}
    best = max(grid, key=lambda g: f1([C[((s, k), g)] for s in S3 for k in VT]).f1)  # highest F1 on all seven tiles
    picks = [max(grid, key=lambda g: f1([C[((s, k), g)] for s in S3 for k in VT if k != t]).f1) for t in VT]
    rows.append(dict(step=name, chosen=str(best), f1_all_tiles=round(f1([C[((s, k), best)] for s in S3 for k in VT]).f1, 4),
                     fold_picks='; '.join(map(str, picks)), folds_agreeing=picks.count(best)))
    print(name, '->', best, '| fold picks', picks, flush=True)
    return best
def rule(p, cb, t1, fl=None, t2=None, tt=0.2):
    k = (p.score >= cb) & (p.share >= t1)
    if fl is not None: k |= (p.score >= fl) & (p.score < cb) & (p.share >= t2)
    return ((p.tree >= tt) & k).to_numpy()
cb, t1 = step('tier 1 (confidence, share)', list(itertools.product([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6], [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2])),
              lambda u, g: rule(u['pr'], g[0], g[1]))
fl, t2 = step('tier 2 (lowest confidence, share)', list(itertools.product([0.1, 0.15, 0.2, 0.25, 0.3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])),
              lambda u, g: rule(u['pr'], cb, t1, g[0], g[1]))
tt = step('tree score (>= 0.2: lowest score in the nationwide tree-crown product)', [0.2, 0.3, 0.4], lambda u, g: rule(u['pr'], cb, t1, fl, t2, g))
pd.DataFrame(rows).to_csv(REPO / 'outputs/baseline_pipeline/threshold_rotation_picks.csv', index=False)
print('FINAL cb', cb, 't1', t1, 'fl', fl, 't2', t2, 'tt', tt)

# Fair Vaud score of exactly this procedure: for each held-out tile, the three steps are run on the other six tiles only,
# and the resulting setting is applied to the held-out tile. Output: outputs/baseline_pipeline/sequential_rotation.csv
G1 = list(itertools.product([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6], [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2]))
G2 = list(itertools.product([0.1, 0.15, 0.2, 0.25, 0.3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])); G3 = [0.2, 0.3, 0.4]
cache = {}
def cnt(key, g):
    if (key, g) not in cache: cache[(key, g)] = dict(counts(U[key], rule(U[key]['pr'], *g), U[key]['pr'].score.to_numpy()), seed=key[0])
    return cache[(key, g)]
held, per_tile = [], []
for t in VT:
    tr = [(s, k) for s in S3 for k in VT if k != t]
    a = max(G1, key=lambda g: f1([cnt(key, (g[0], g[1])) for key in tr]).f1)
    b = max(G2, key=lambda g: f1([cnt(key, (a[0], a[1], g[0], g[1])) for key in tr]).f1)
    c = max(G3, key=lambda g: f1([cnt(key, (a[0], a[1], b[0], b[1], g)) for key in tr]).f1)
    held += [cnt((s, t), (a[0], a[1], b[0], b[1], c)) for s in S3]; print('fold', t, a, b, c, flush=True)
    per_tile += [dict(tile=t, seed=s, true=cnt((s, t), (a[0], a[1], b[0], b[1], c))['true'], **f1([cnt((s, t), (a[0], a[1], b[0], b[1], c))]).to_dict()) for s in S3]
R = pd.DataFrame([dict(seed=s, **f1([r for r in held if r['seed'] == s]).to_dict()) for s in S3]); R.round(4).to_csv(REPO / 'outputs/baseline_pipeline/sequential_rotation.csv', index=False)
print('SEQUENTIAL ROTATION', R[['precision', 'recall', 'f1', 'count_ratio']].mean().round(3).to_dict(), 'range', R.f1.min().round(3), R.f1.max().round(3))

# Held-out score per Vaud tile (Table S2): each tile scored with the setting chosen on the other six, mean over seeds.
pd.DataFrame(per_tile).round(4).to_csv(REPO / 'outputs/baseline_pipeline/vaud_per_tile_heldout_per_seed.csv', index=False)
PT = pd.DataFrame(per_tile).groupby('tile')[['true', 'precision', 'recall', 'f1', 'count_ratio']].mean().round(3)
PT.to_csv(REPO / 'outputs/baseline_pipeline/vaud_per_tile_heldout.csv'); print(PT.to_string())
