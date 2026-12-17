"""Stricter checks for low-confidence detections (two tiers) on top of the current best pipeline.

Tier 1: YOLO conf >= 0.45, tree >= 0.2, deadwood share >= 0.02 (current pipeline).
Tier 2: c_low <= conf < 0.45 kept only with deadwood share >= s_low and TreeFlow tree score >= t_low.
Then the overlap clean-up (drop boxes >= 80% inside a higher-scoring kept box). Grid over c_low, s_low, t_low,
plus 'off' (tier 1 only = current pipeline). 3 seeds. Vaud: setting chosen on 6 tiles, scored on the 7th
(rotation over the 7 validation tiles); Luca's tiles: setting chosen on all 7 Vaud tiles.
Output: outputs/two_tier_check/.
"""
import argparse, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'inference'))
from score_reference_locations import match, add_metrics  # noqa: E402
from score_validation import units as vd_units  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402
SCR = Path('/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald')
FOREST = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/masks/forest_mask/swisstlm3d_forest_latest.gpkg')
DW = SCR / 'deadwood_tree_boxes/deadwood_p05'
TF = REPO / 'outputs/reference_sites_eval/tree_filter_hplus_chain_1024_all_v1'
out = REPO / 'outputs/two_tier_check'; out.mkdir(parents=True, exist_ok=True)
SETTINGS = [('off', None, None, None)] + [(f'c{c}_s{s}_t{t}', c, s, t) for c, s, t in
                                         itertools.product([0.2, 0.3], [0.1, 0.2, 0.3, 0.5], [0.2, 0.4, 0.6])]


def contain_keep(d, X=0.8):
    order = np.argsort(-d.score.to_numpy(), kind='stable'); keep = np.zeros(len(d), bool); kept = []
    G = d.geometry.to_numpy(); A = d.geometry.area.to_numpy()
    for i in order:
        if any(G[i].intersects(G[j]) and G[i].intersection(G[j]).area / A[i] >= X for j in kept): continue
        keep[i] = True; kept.append(i)
    return keep


units = []
ns = argparse.Namespace(set='vd', vd_split=REPO / 'data/validation_tiles/vd_fully_labelled_split.csv', vd_all=False, units=None,
                        forest=FOREST, vd_labels=REPO / 'data/export_deadtrees_fully_handlabelled_VD')
for u in vd_units(ns):
    units.append(('vaud', u['unit'], u['region'], u['labels'], u['image'], u['area'],
                  {s: SCR / f'validation_eval/predictions_vd/noValSites_{s}' for s in ('s42', 's1', 's2')}, SCR / 'validation_eval/trees_vd_hplus_chain_1024_all_v1'))
reg = pd.read_csv(REPO / 'data/reference_sites_luca/site_regions.csv', dtype=str); reg = dict(zip(reg.tile, reg.region))
for shp in sorted((REPO / 'data/reference_sites_luca').glob('*.shp')):
    _, year, en = shp.stem.split('_')[:3]; e, n = map(int, en.split('-'))
    tile = box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000)
    area = tile.intersection(gpd.read_file(FOREST, bbox=tile.bounds).to_crs(2056).geometry.union_all())
    lab = gpd.read_file(shp).to_crs(2056); lab = lab[lab.area >= 0.5].reset_index(drop=True)
    units.append(('luca', shp.stem, reg[f'{year}_{en}'], lab, shp.stem, area,
                  {'s42': TF / 'noRefSites_unseen_sites_tree0.2', 's1': TF / 'baseline_s1_tree0.2', 's2': TF / 'baseline_s2_tree0.2'},
                  SCR / 'tree_detector/hplus_chain_1024_all_v1'))
rows = []
for st, unit, region, labels, img, area, pdirs, tdir in units:
    trees = gpd.read_file(tdir / img / 'detections.gpkg', layer='detections').to_crs(2056)
    d = gpd.read_file(DW / f'{img}_deadwood.gpkg', layer='deadwood').to_crs(2056); dw = d.geometry.make_valid().union_all() if len(d) else None
    for seed, pdir in pdirs.items():
        pr = gpd.read_file(pdir / f'{img}_predictions.gpkg').to_crs(2056)
        pr = pr[(pr.score >= 0.2) & pr.geometry.centroid.within(area)].reset_index(drop=True)
        pr['tree'] = tree_scores(pr, trees) if len(pr) else []
        pr = pr[pr.tree >= 0.2].reset_index(drop=True)
        pr['share'] = (pr.geometry.intersection(dw).area / pr.geometry.area).values if dw is not None and len(pr) else 0.0
        t1 = (pr.score >= 0.45) & (pr.share >= 0.02)
        for name, c, s, t in SETTINGS:
            k = t1 if c is None else t1 | ((pr.score >= c) & (pr.score < 0.45) & (pr.share >= s) & (pr.tree >= t))
            y = pr[k].reset_index(drop=True); y = y[contain_keep(y)].reset_index(drop=True) if len(y) > 1 else y
            h = match(y, labels, 0.0) if len(y) else []
            rows.append(dict(set=st, unit=unit, region=region, seed=seed, setting=name, true=len(labels), predicted=len(y), matched=int(np.sum(h))))
    print(st, unit, flush=True)
D = pd.DataFrame(rows); D.to_csv(out / 'per_unit.csv', index=False)


def rm(d):
    R = add_metrics(d.groupby(['seed', 'region'])[['true', 'predicted', 'matched']].sum()).reset_index()
    return R.groupby('seed')[['precision', 'recall', 'f1', 'count_ratio']].mean().mean()


V, L = D[D.set == 'vaud'], D[D.set == 'luca']; tiles = sorted(V.unit.unique())
res = []
for arm, names in (('current (tier 1 only)', ['off']), ('two tiers', [x[0] for x in SETTINGS if x[0] != 'off'])):
    g = V[V.setting.isin(names)]; held, picks = [], []
    for t in tiles:
        best = max(names, key=lambda n: rm(g[(g.unit != t) & (g.setting == n)]).f1); picks.append(best)
        held.append(g[(g.unit == t) & (g.setting == best)])
    hv = rm(pd.concat(held)); allbest = max(names, key=lambda n: rm(g[g.setting == n]).f1)
    lv = rm(L[L.setting == allbest])
    res.append(dict(arm=arm, vaud_rotation_f1=hv.f1, vaud_precision=hv.precision, vaud_recall=hv.recall, vaud_count_ratio=hv.count_ratio,
                    chosen_on_vaud=allbest, luca_f1=lv.f1, luca_precision=lv.precision, luca_recall=lv.recall, rotation_picks='; '.join(picks)))
O = pd.DataFrame(res).round(3); O.to_csv(out / 'summary.csv', index=False); print(O.drop(columns='rotation_picks').to_string(index=False))
G = pd.DataFrame([dict(setting=n, **rm(V[V.setting == n]).round(3).to_dict()) for n in V.setting.unique()]).sort_values('f1', ascending=False)
G.to_csv(out / 'vaud_grid_same_tiles.csv', index=False); print(G.head(8).to_string(index=False))
