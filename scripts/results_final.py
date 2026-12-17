"""Results with the frozen pipeline (report sections 3.3 errors, 3.4 regions). Same detections and scoring as
scripts/baseline_pipeline_score.py, rule C (tree >= 0.2; deadwood two tiers 0.45/0.1 and 0.2-0.45/0.4; overlap 0.8).
Vaud: noValSites seeds 42/1/2; national: noRefSites seeds 42/1/2.
Outputs (outputs/results_final/): per_region.csv, per_tile.csv, recall_by_size.csv, recall_by_density.csv, false_positives.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features = cs['features']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
RE = REPO / 'outputs/reference_sites_eval'; S3 = ('s42', 's1', 's2'); OUT = REPO / 'outputs/results_final'; OUT.mkdir(exist_ok=True)
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
NR = {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}


def final(u):
    p = u['pr']; keep = ((p.tree >= 0.2) & (((p.score >= 0.45) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p.share >= 0.4)))).to_numpy()
    sc = p.score.to_numpy(); idx = np.where(keep)[0]; idx = idx[np.argsort(-sc[idx], kind='stable')]; kept = set(); fin = []
    for i in idx:
        if any(j in kept and r >= 0.8 for j, r in u['pairs'][i]): continue
        kept.add(i); fin.append(i)
    y = p.iloc[fin].reset_index(drop=True); lab = u['lab']
    # one-to-one match, decreasing confidence; record which label each prediction took
    taken = {}; hit = np.zeros(len(y), bool); inside = np.zeros(len(y), bool)
    c = y.geometry.centroid.to_numpy(); si = lab.sindex
    for i in np.argsort(-y.score.to_numpy(), kind='stable'):
        js = si.query(c[i], predicate='intersects'); inside[i] = len(js) > 0
        for j in js:
            if int(j) not in taken: taken[int(j)] = i; hit[i] = True; break
    d = gpd.GeoSeries(c, crs=2056).distance(lab.geometry.union_all()).to_numpy() if len(lab) and len(y) else np.full(len(y), np.inf)
    lab = lab.copy(); lab['found'] = [j in taken for j in range(len(lab))]; lab['area_m2'] = lab.area
    cen = lab.geometry.centroid; lab['neigh10'] = [int((cen.distance(g) <= 10).sum()) - 1 for g in cen]
    fp = pd.DataFrame(dict(inside_labelled=inside[~hit], dist=d[~hit]))
    return dict(predicted=len(y), matched=int(hit.sum()), true=len(lab)), lab, fp


rows, labs, fps = [], [], []
for st, kind, keys in (('vaud', 'vaud', VT), ('national', 'luca', LU)):
    for s in S3:
        for k in keys:
            f = (ARC / f'predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg') if st == 'vaud' else NR[s] / f'{k}_predictions.gpkg'
            u = features(kind, k, f); c, lab, fp = final(u)
            rows.append(dict(set=st, seed=s, tile=k, region=u['region'], **c))
            labs.append(lab[['area_m2', 'neigh10', 'found']].assign(set=st, seed=s, tile=k))
            fps.append(fp.assign(set=st, seed=s, tile=k))
        print(st, s, flush=True)
T = pd.DataFrame(rows); L = pd.concat(labs); F = pd.concat(fps)


def met(d):
    P = d.matched / max(d.predicted, 1); R = d.matched / max(d.true, 1)
    return pd.Series(dict(true=d.true, predicted=d.predicted, precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), count=d.predicted / max(d.true, 1)))


reg = T.groupby(['set', 'region', 'seed'])[['true', 'predicted', 'matched']].sum().apply(met, axis=1).reset_index()
reg = reg.groupby(['set', 'region']).agg(tiles=('true', 'size'), true=('true', 'mean'), f1=('f1', 'mean'), f1_min=('f1', 'min'), f1_max=('f1', 'max'),
                                         precision=('precision', 'mean'), recall=('recall', 'mean'), count=('count', 'mean')).reset_index()
reg['tiles'] = reg.apply(lambda r: T[(T.set == r.set) & (T.region == r.region)].tile.nunique(), axis=1)
reg.round(3).to_csv(OUT / 'per_region.csv', index=False)
til = T.groupby(['set', 'tile', 'region', 'seed'])[['true', 'predicted', 'matched']].sum().apply(met, axis=1).reset_index()
til.groupby(['set', 'tile', 'region'])[['true', 'f1', 'precision', 'recall', 'count']].mean().round(3).to_csv(OUT / 'per_tile.csv')
bins = [0, 2, 5, 10, 20, 1e9]; names = ['< 2', '2-5', '5-10', '10-20', '> 20']
L['size'] = pd.cut(L.area_m2, bins, labels=names, right=False)
L['density'] = pd.cut(L.neigh10, [-1, 0, 2, 5, 10, 1e9], labels=['0', '1-2', '3-5', '6-10', '> 10'])
for col, fn in (('size', 'recall_by_size'), ('density', 'recall_by_density')):
    g = L.groupby(['set', col], observed=True).agg(crowns=('found', 'size'), recall=('found', 'mean'), missed=('found', lambda x: (~x).sum()))
    g['crowns'] //= 3; g['missed'] = (g.missed / 3).round(0); g['share_of_crowns'] = g.crowns / g.groupby('set').crowns.transform('sum')
    g['share_of_misses'] = g.missed / g.groupby('set').missed.transform('sum'); g.round(3).to_csv(OUT / f'{fn}.csv')
F['cat'] = np.select([F.inside_labelled, F.dist <= 3], ['second box on a labelled crown', 'within 3 m of a labelled crown'], 'elsewhere')
fpc = F.groupby(['set', 'cat']).size().unstack(fill_value=0); (fpc.T / fpc.sum(axis=1)).T.round(3).assign(n_per_seed=fpc.sum(axis=1) / 3).to_csv(OUT / 'false_positives.csv')
for f in ('per_region', 'recall_by_size', 'recall_by_density', 'false_positives'): print(f); print(pd.read_csv(OUT / f'{f}.csv').to_string(index=False))
print(pd.read_csv(OUT / 'per_tile.csv').to_string(index=False))
