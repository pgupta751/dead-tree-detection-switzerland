"""Accuracy of the tree check in our task (report 2.3, advisor comment on TreeFlow): among YOLO candidates with
confidence >= 0.2 inside the forest mask, the share of candidates on an annotated dead tree (centre inside an
annotation) and of the other candidates that the tree check (TreeFlow score < 0.2) removes. Three seeds pooled;
Vaud: noValSites models, national: noRefSites models (same inputs as the reported results).
Output: outputs/baseline_pipeline/tree_check_effect.csv"""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); vtiles = list(sp[sp.role == 'validation'].tile)
rows = []
for t in vtiles:
    for s in ('s42', 's1', 's2'):
        u = cs['features']('vaud', t, ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{t}_0.1_2056_predictions.gpkg')
        rows.append(u['pr'].assign(set='vaud', tile=t, seed=s)[['set', 'tile', 'seed', 'score', 'tree', 'y']])
ldirs = {'s42': REPO / 'outputs/reference_sites_eval/noRefSites_unseen_sites', 's1': REPO / 'outputs/reference_sites_eval/baseline_s1',
         's2': REPO / 'outputs/reference_sites_eval/baseline_s2'}
for shp in sorted((REPO / 'data/reference_sites_luca').glob('*.shp')):
    for s, d in ldirs.items():
        u = cs['features']('luca', shp.stem, d / f'{shp.stem}_predictions.gpkg')
        rows.append(u['pr'].assign(set='national', tile=shp.stem, seed=s)[['set', 'tile', 'seed', 'score', 'tree', 'y']])
P = pd.concat(rows); P = P[P.score >= 0.2]; P['removed'] = P.tree < 0.2
out = []
for name, g in list(P.groupby('set')) + [('both', P)]:
    out.append(dict(set=name, on_dead_tree=int((g.y == 1).sum()), other=int((g.y == 0).sum()),
                    removed_on_dead_tree=round(g[g.y == 1].removed.mean(), 4), removed_other=round(g[g.y == 0].removed.mean(), 4)))
O = pd.DataFrame(out); O.to_csv(REPO / 'outputs/baseline_pipeline/tree_check_effect.csv', index=False); print(O.to_string())
