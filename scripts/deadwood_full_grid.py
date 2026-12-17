"""Same full rule grid for every deadwood model, chosen by rotation on the Vaud validation tiles (fair comparison).

Rule: tree >= tt and ((conf >= cb and share >= t1) or (fl <= conf < cb and share >= t2)), then overlap clean-up 0.8.
Grid: cb (tier boundary) x fl (confidence floor) x t1 x t2 x tt (tree check) = 5 x 4 x 5 x 5 x 3 = 1,500 settings.
Vaud: for each of the 7 validation tiles the setting is chosen on the other 6 (3 seeds pooled) and scored on it.
Luca: setting chosen on all 7 Vaud tiles, reported only (labels were partly guided by the old deadwood model, so not
a fair judge between deadwood models). Same scoring as scripts/combined_score_rotation.py (forest only).
Usage: deadwood_full_grid.py <mask name> <deadwood dir>. Env VD_PRED / LUCA_PRED = prediction folder templates with {s} (seed) to score other models. WIDE=1: wider grid (6 x 4 x 8 x 5 x 4 = 3,840), name suffix _wide. Output: outputs/deeptrees_deadwood/full_grid_<name>_{summary,grid}.csv.
"""
import itertools, os, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1, SCR = cs['features'], cs['counts'], cs['f1'], cs['SCR']
name, cs['DW'] = sys.argv[1], Path(sys.argv[2])
OUT = REPO / 'outputs/deeptrees_deadwood'; OUT.mkdir(parents=True, exist_ok=True)
import os
if os.environ.get('WIDE'):  # wider grid: best settings hit the edges (tier-1 share 0.1, boundary 0.6, tree 0.1) for the new models
    CB = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7]; FL = [0.1, 0.15, 0.2, 0.25]; T1 = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]; T2 = [0.1, 0.2, 0.3, 0.4, 0.5]; TT = [0.0, 0.1, 0.2, 0.3]
    name += '_wide'
else:
    CB = [0.3, 0.4, 0.45, 0.5, 0.6]; FL = [0.1, 0.15, 0.2, 0.25]; T1 = [0.0, 0.01, 0.02, 0.05, 0.1]; T2 = [0.1, 0.2, 0.3, 0.4, 0.5]; TT = [0.1, 0.2, 0.3]
SETS = list(itertools.product(CB, FL, T1, T2, TT)); CUR = (0.45, 0.2, 0.1, 0.4, 0.2)
assert CUR in SETS


def rule(u, cb, fl, t1, t2, tt):
    p = u['pr']
    return ((p.tree >= tt) & (((p.score >= cb) & (p.share >= t1)) | ((p.score >= fl) & (p.score < cb) & (p.share >= t2)))).to_numpy()


sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); vt = list(sp[sp.role == 'validation'].tile)
ld = {'s42': REPO / 'outputs/reference_sites_eval/noRefSites_unseen_sites', 's1': REPO / 'outputs/reference_sites_eval/baseline_s1',
      's2': REPO / 'outputs/reference_sites_eval/baseline_s2'}
V, L = [], []
for t in vt:
    for s in ('s42', 's1', 's2'):
        vd = Path(os.environ['VD_PRED'].format(s=s)) if os.environ.get('VD_PRED') else SCR / f'validation_eval/predictions_vd/noValSites_{s}'
        u = features('vaud', t, vd / f'swissimage-dop10_2023_{t}_0.1_2056_predictions.gpkg'); u.update(tile=t, seed=s); V.append(u)
for k in sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp')):
    for s, d in ld.items():
        d = Path(os.environ['LUCA_PRED'].format(s=s)) if os.environ.get('LUCA_PRED') else d
        u = features('luca', k, d / f'{k}_predictions.gpkg'); u.update(tile=k, seed=s); L.append(u)
print(name, 'features done', flush=True)
C = {}
for i, k in enumerate(SETS):
    for u in V + L: C[(id(u), k)] = dict(counts(u, rule(u, *k), u['pr'].score.to_numpy()), seed=u['seed'])
    if i % 100 == 0: print(i, flush=True)
score = lambda units, k: f1([C[(id(u), k)] for u in units])
seedf1 = lambda rows: {s: round(f1([r for r in rows if r['seed'] == s]).f1, 3) for s in ('s42', 's1', 's2')}
G = pd.DataFrame([dict(cb=k[0], fl=k[1], t1=k[2], t2=k[3], tt=k[4], **score(V, k).to_dict()) for k in SETS])
G['luca_f1'] = [score(L, k).f1 for k in SETS]; G = G.sort_values('f1', ascending=False).round(4)
G.to_csv(OUT / f'full_grid_{name}_grid.csv', index=False)
tile_f1 = {t: {k: score([u for u in V if u['tile'] != t], k).f1 for k in SETS} for t in vt}  # fit on the other 6
res = []
for vname, sets in (('current settings', [CUR]), ('full grid, chosen by rotation', SETS)):
    held, picks = [], []
    for t in vt:
        best = max(sets, key=lambda k: tile_f1[t][k]); picks.append(best); held += [C[(id(u), best)] for u in V if u['tile'] == t]
    hv = f1(held); allbest = max(sets, key=lambda k: score(V, k).f1); lr = [C[(id(u), allbest)] for u in L]; lv = f1(lr)
    res.append(dict(mask=name, variant=vname, vaud_rotation_f1=hv.f1, vaud_precision=hv.precision, vaud_recall=hv.recall, vaud_count=hv.count_ratio,
                    **{f'vaud_{s}': v for s, v in seedf1(held).items()}, chosen_on_all_vaud=str(allbest), luca_f1=lv.f1,
                    **{f'luca_{s}': v for s, v in seedf1(lr).items()}, picks='; '.join(map(str, picks))))
S = pd.DataFrame(res).round(3); S.to_csv(OUT / f'full_grid_{name}_summary.csv', index=False); print(S.T.to_string()); print(G.head(10).to_string(index=False))
