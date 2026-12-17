"""Supplement tables for the report (advisor feedback 2026-12-14): every test with P, R, F1, count ratio, seeds and
its own reference value; per-tile results; threshold sensitivity; training data; nationwide inputs; equal threshold.
Table numbers follow the report (S3-S4, the comparison with Sperber et al. 2026, use data that are not public).
All values are read from existing output files (no new model runs). Output: outputs/supplement/S*.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O = R / 'outputs'; OUT = O / 'supplement'; OUT.mkdir(exist_ok=True)
EN = {'Jura': 'Jura', 'Mittelland': 'Plateau', 'Alpennordflanke': 'Northern Alps', 'Westliche Zentralalpen': 'Western Central Alps',
      'Östliche Zentralalpen': 'Eastern Central Alps', 'Alpensüdflanke': 'Southern Alps'}
f3 = lambda x: f'{x:.3f}' if pd.notna(x) else '–'

# ---------------- S1: all tests ----------------
ps = pd.read_csv(O / 'experiments_rescored/per_seed.csv')
base = {('national', 'noRefSites'): 'Baseline (all training data except national set)',
        ('national', 'noValSites'): 'Baseline (without Vaud validation tiles)', ('vaud', 'noValSites'): 'Baseline (without Vaud validation tiles)'}
rows = []
for (grp, exp, st, split), g in ps.groupby(['group', 'experiment', 'set', 'split'], sort=False):
    if grp == 'Baseline': continue
    b = ps[(ps.experiment == base[(st, split)]) & (ps.set == st) & ps.seed.isin(g.seed)]
    ref = b.f1.mean()
    rows.append(dict(group=grp, test=exp, set=st, seeds=len(g), precision=g.precision.mean(), recall=g.recall.mean(), f1=g.f1.mean(),
                     count_ratio=g['count'].mean(), reference_f1=ref, delta_f1=g.f1.mean() - ref, scoring='final pipeline'))
fu = pd.read_csv(O / 'final_tests/seed_fusion.csv'); sd = fu[fu.model != 'fused']; fz = fu[fu.model == 'fused'].iloc[0]
rows.append(dict(group='Detector', test='Three detector models fused (weighted box fusion)', set='vaud', seeds=3, precision=fz.vaud_precision, recall=fz.vaud_recall,
                 f1=fz.vaud_rotation_f1, count_ratio=fz.vaud_count, reference_f1=sd.vaud_rotation_f1.max(), delta_f1=fz.vaud_rotation_f1 - sd.vaud_rotation_f1.max(),
                 scoring='final pipeline, settings by rotation; reference = best single model'))
asp = pd.read_csv(O / 'final_tests/aspect.csv')
for st in ('vaud', 'national'):
    a = asp[(asp.set == st) & asp.aspect_filter]; b = asp[(asp.set == st) & ~asp.aspect_filter]
    rows.append(dict(group='Post-processing', test='Aspect-ratio filter (> 1.5)', set=st, seeds=3, precision=a.precision.mean(), recall=a.recall.mean(), f1=a.f1.mean(),
                     count_ratio=a['count'].mean(), reference_f1=b.f1.mean(), delta_f1=a.f1.mean() - b.f1.mean(), scoring='final pipeline'))
for name, f in (('Deadwood model: earlier deadtrees.earth model (Möhring et al., 2025)', 'full_grid_old_summary.csv'),
                ('Deadwood model: DTE-aerial v1.0', 'full_grid_new_v1.0_summary.csv'), ('Deadwood model: DTE-aerial v1.1 (used)', 'full_grid_new_v1.1_summary.csv')):
    s = pd.read_csv(O / 'deeptrees_deadwood' / f); s = s[s.variant == 'current settings'].iloc[0]
    rows.append(dict(group='Post-processing', test=name, set='vaud', seeds=3, precision=s.vaud_precision, recall=s.vaud_recall, f1=s.vaud_rotation_f1,
                     count_ratio=s.vaud_count, reference_f1=np.nan, delta_f1=np.nan, scoring='final pipeline settings'))
    rows.append(dict(group='Post-processing', test=name, set='national', seeds=3, precision=np.nan, recall=np.nan, f1=s.luca_f1, count_ratio=np.nan,
                     reference_f1=np.nan, delta_f1=np.nan, scoring='final pipeline settings (national annotations made with the earlier model as visual reference)'))
cs = pd.read_csv(O / 'combined_score/rotation_summary.csv')
for st, lab in (('vaud (rotation)', 'vaud'), ('luca (fit on 7 Vaud tiles)', 'national')):
    c = cs[(cs.set == st) & (cs.rule == 'combined')].iloc[0]; t = cs[(cs.set == st) & (cs.rule == 'two-tier')].iloc[0]
    rows.append(dict(group='Post-processing', test='Combined score (logistic regression of confidence, deadwood share, tree score, box size)', set=lab, seeds=3,
                     precision=c.precision, recall=c.recall, f1=c.f1, count_ratio=c.count_ratio, reference_f1=t.f1, delta_f1=c.f1 - t.f1,
                     scoring='earlier deadwood model; reference = two-tier rule, same scoring'))
for name, f1v, fa, ok in (('Image classifier re-checking each detection (v1, DINOv3 ViT-L)', 0.657, 0.73, 0.94),
                          ('Image classifier, v2 (trained on detector mistakes)', 0.589, 0.44, 0.73)):
    rows.append(dict(group='Post-processing', test=name, set='national', seeds=3, precision=np.nan, recall=np.nan, f1=f1v, count_ratio=np.nan, reference_f1=np.nan,
                     delta_f1=np.nan, scoring=f'earlier pipeline (confidence 0.5, height filter); kept {ok:.0%} of correct and {fa:.0%} of false detections'))
rows.append(dict(group='Training data', test='Masked training chips (as Beloiu et al., 2026)', set='masked chips', seeds=1, precision=0.946, recall=0.938, f1=0.942,
                 count_ratio=np.nan, reference_f1=np.nan, delta_f1=np.nan, scoring='Swiss validation chips, masked as in training'))
rows.append(dict(group='Training data', test='Masked training chips (as Beloiu et al., 2026)', set='national', seeds=1, precision=np.nan, recall=np.nan, f1=0.13,
                 count_ratio=9.0, reference_f1=np.nan, delta_f1=np.nan, scoring='full tiles, raw detector (no checks); count ratio about 9'))
S1 = pd.DataFrame(rows); S1.round(3).to_csv(OUT / 'S1_all_tests.csv', index=False)

# ---------------- S2: per tile ----------------
pt = pd.read_csv(O / 'results_final/per_tile.csv'); pt['region'] = pt.region.map(EN).fillna(pt.region)
pt['tile'] = pt.tile.str.replace('swissimage-dop10_', '').str.replace('_0.1_2056', '')
# Vaud tiles: held-out scores (each tile scored with the thresholds chosen on the other six; scripts/threshold_rotation_picks.py)
ho = pd.read_csv(O / 'baseline_pipeline/vaud_per_tile_heldout.csv').rename(columns={'count_ratio': 'count'}).set_index('tile')
for c in ('f1', 'precision', 'recall', 'count'):
    m = pt.set == 'vaud'; pt.loc[m, c] = pt.loc[m, 'tile'].map(ho[c]).values
pt.round(3).to_csv(OUT / 'S2_per_tile.csv', index=False)

# ---------------- S5: threshold sensitivity ----------------
g = pd.read_csv(O / 'deeptrees_deadwood/full_grid_new_v1.1_grid.csv')
cur = dict(cb=0.45, fl=0.2, t1=0.1, t2=0.4, tt=0.2)
NAME = dict(cb='Tier boundary (confidence)', fl='Lowest confidence kept', t1='Deadwood share, confident tier', t2='Deadwood share, less confident tier', tt='Tree score')
rows = []
for p in cur:
    m = np.ones(len(g), bool)
    for q, v in cur.items():
        if q != p: m &= np.isclose(g[q], v)
    for _, r in g[m].sort_values(p).iterrows():
        rows.append(dict(parameter=NAME[p], value=r[p], used=bool(np.isclose(r[p], cur[p])), vaud_precision=r.precision, vaud_recall=r.recall, vaud_f1=r.f1,
                         vaud_count=r.count_ratio, national_f1=r.luca_f1))
pd.DataFrame(rows).round(3).to_csv(OUT / 'S5_threshold_sensitivity.csv', index=False)

# ---------------- S6: training data ----------------
N = Path('/cluster/project/form/prgupta/data/Sihlwald/datasets/DeadTree_Merged_320_noRefSites/labels')
SRC = dict(swiss='Swiss NFI and manual annotations (SWISSIMAGE 2017–2023)', einari='Swiss annotations, set "Einari" (SWISSIMAGE)', germany='Germany, Bavaria (Ecke et al., 2024)',
           negative='Negative chips with bright non-tree objects')
rows = []
for split in ('train', 'val'):
    for f in (N / split).glob('*.txt'):
        k = f.name.split('__')[0]; n = sum(1 for _ in open(f)); rows.append(dict(split=split, source=k, boxes=n))
T = pd.DataFrame(rows).groupby(['source', 'split']).agg(chips=('boxes', 'size'), dead_trees=('boxes', 'sum')).unstack('split').fillna(0).astype(int)
T.columns = [f'{a}_{b}' for a, b in T.columns]; T.index = T.index.map(SRC); T.loc['Total'] = T.sum()
T['share_dead_trees_train'] = (100 * T.dead_trees_train / T.loc['Total', 'dead_trees_train']).round(1); T.to_csv(OUT / 'S6_training_data.csv')

# ---------------- S7: nationwide inputs ----------------
a = pd.read_csv(O / 'national_inputs_check/summary.csv'); b = pd.read_csv(O / 'national_inputs_check/all_national/summary.csv')
a['tiles'] = a.set.map({'vaud': '7 Vaud', 'national': '1 national (2023)'}); b['tiles'] = '9 national'
pd.concat([a, b]).to_csv(OUT / 'S7_nationwide_inputs.csv', index=False)

# ---------------- S8: equal threshold ----------------
e = pd.read_csv(O / 'baseline_pipeline/equal_threshold.csv')
e.groupby(['set', 'rule'], sort=False)[['f1', 'precision', 'recall', 'count']].mean().round(3).to_csv(OUT / 'S8_equal_threshold.csv')
for f in sorted(OUT.glob('S*.csv')): print('==', f.name); print(pd.read_csv(f).head(40).to_string(index=False)[:3500])
