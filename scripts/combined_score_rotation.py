"""Combined score (logistic regression on YOLO conf, deadwood share, tree score, box size, conf x share), fitted
by rotation on the 7 Vaud validation tiles: for each tile, the formula and its keep cut-off are fitted on the
other 6 tiles (3 seeds pooled) and applied to the held-out tile. Luca's tiles: formula and cut fitted on all 7
Vaud validation tiles. Current SAHI settings and models (Vaud: noValSites seeds 42/1/2; Luca: noRefSites).
Compared, in the same scoring (labels and detections inside forest, centre in crown, region-mean F1, overlap
clean-up 0.8), with the current pipeline and the two-tier rule. Second attempt after the training-tile fit
(scripts/combined_score.py) failed; both are reported. Output: outputs/combined_score/rotation_*.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'inference'))
from score_reference_locations import match, add_metrics  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402
SCR = Path('/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald')
DW = SCR / 'deadwood_tree_boxes/deadwood_p05'
OUT = REPO / 'outputs/combined_score'; OUT.mkdir(parents=True, exist_ok=True)
src = open(REPO / 'scripts/sahi_recheck_score.py').read().split("\np = argparse.ArgumentParser")[0]
srs = {'__file__': str(REPO / 'scripts/sahi_recheck_score.py')}; exec(compile(src, 'srs', 'exec'), srs); unit = srs['unit']
CUTS = np.round(np.arange(0.2, 0.81, 0.025), 3)


def features(kind, key, pred_file):
    img, lab, area, trees, dw, region = unit(kind, key)
    pr = gpd.read_file(pred_file).to_crs(2056)
    pr = pr[(pr.score >= 0.1) & pr.geometry.centroid.within(area)].reset_index(drop=True)
    pr['tree'] = tree_scores(pr, trees).values if len(pr) else []
    dwp = gpd.read_file(DW / f'{img}_deadwood.gpkg', layer='deadwood').to_crs(2056).geometry.make_valid()
    if len(pr) and len(dwp):  # per-polygon intersections via a spatial index (same result as the merged polygon, much faster)
        i, k = dwp.sindex.query(pr.geometry, predicate='intersects')
        ar = shapely.area(shapely.intersection(pr.geometry.values[i], dwp.values[k]))
        pr['share'] = np.bincount(i, ar, minlength=len(pr)) / pr.geometry.area.values
    else:
        pr['share'] = 0.0
    pr['area'] = pr.geometry.area
    j = gpd.sjoin(gpd.GeoDataFrame(geometry=pr.geometry.centroid, crs=2056), lab[['geometry']], predicate='within') if len(lab) and len(pr) else None
    pr['y'] = pr.index.isin(j.index).astype(int) if j is not None else 0
    # containment pairs once: for each box i, (j, share of i inside j)
    pairs = [[] for _ in range(len(pr))]
    if len(pr) > 1:
        a, b = pr.sindex.query(pr.geometry, predicate='intersects'); m = a != b; a, b = a[m], b[m]
        G = pr.geometry.to_numpy(); r = shapely.area(shapely.intersection(G[a], G[b])) / shapely.area(G[a])
        for i, k, x in zip(a, b, r):
            if x >= 0.8: pairs[i].append((k, x))  # only pairs that can trigger the 0.8 clean-up
    return dict(region=region, lab=lab, pr=pr, pairs=pairs)


def X(df):
    c = df.score.clip(1e-4, 1 - 1e-4); lc = np.log(c / (1 - c))
    return np.c_[lc, df.share, df.tree, np.log(df.area.clip(0.1)), lc * df.share]


def counts(u, keep, score):
    idx = np.where(keep)[0]; idx = idx[np.argsort(-score[idx], kind='stable')]; kept = set(); fin = []
    for i in idx:
        if any(j in kept and r >= 0.8 for j, r in u['pairs'][i]): continue
        kept.add(i); fin.append(i)
    y = u['pr'].iloc[fin].copy(); y['score'] = score[fin]; y = y.reset_index(drop=True)
    h = match(y, u['lab'], 0.0) if len(y) else []
    return dict(region=u['region'], true=len(u['lab']), predicted=len(y), matched=int(np.sum(h)))


def f1(rows):
    D = pd.DataFrame(rows); R = add_metrics(D.groupby(['seed', 'region'])[['true', 'predicted', 'matched']].sum()).reset_index()
    return R.groupby('seed')[['precision', 'recall', 'f1', 'count_ratio']].mean().mean()


def fit(units):
    T = pd.concat([u['pr'] for u in units], ignore_index=True)
    sc = StandardScaler().fit(X(T)); lr = LogisticRegression(max_iter=1000).fit(sc.transform(X(T)), T.y)
    prob = lambda u: lr.predict_proba(sc.transform(X(u['pr'])))[:, 1] if len(u['pr']) else np.zeros(0)
    P = [prob(u) for u in units]
    best = max(CUTS, key=lambda c: f1([dict(counts(u, p >= c, p), seed=u['seed']) for u, p in zip(units, P)]).f1)
    return prob, best, dict(zip(['logit(conf)', 'share', 'tree', 'log area', 'conf x share'], np.round(lr.coef_[0], 3)))


RULES = {'current': lambda u: ((u['pr'].score >= 0.45) & (u['pr'].tree >= 0.2) & (u['pr'].share >= 0.02)).to_numpy(),
         'two-tier': lambda u: ((u['pr'].tree >= 0.2) & (((u['pr'].score >= 0.45) & (u['pr'].share >= 0.02)) |
                                                       ((u['pr'].score >= 0.2) & (u['pr'].share >= 0.3)))).to_numpy()}
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); vtiles = list(sp[sp.role == 'validation'].tile)
V = []
for t in vtiles:
    for s in ('s42', 's1', 's2'):
        u = features('vaud', t, SCR / f'validation_eval/predictions_vd/noValSites_{s}' / f'swissimage-dop10_2023_{t}_0.1_2056_predictions.gpkg')
        u.update(tile=t, seed=s); V.append(u)
    print('features vaud', t, flush=True)
L = []
ldirs = {'s42': REPO / 'outputs/reference_sites_eval/noRefSites_unseen_sites', 's1': REPO / 'outputs/reference_sites_eval/baseline_s1',
         's2': REPO / 'outputs/reference_sites_eval/baseline_s2'}
for shp in sorted((REPO / 'data/reference_sites_luca').glob('*.shp')):
    for s, d in ldirs.items():
        u = features('luca', shp.stem, d / f'{shp.stem}_predictions.gpkg'); u.update(tile=shp.stem, seed=s); L.append(u)
    print('features luca', shp.stem, flush=True)

res, picks = {k: [] for k in ['current', 'two-tier', 'combined']}, []
for t in vtiles:
    prob, cut, w = fit([u for u in V if u['tile'] != t]); picks.append(dict(held_out=t, cut=cut, **w))
    for u in [u for u in V if u['tile'] == t]:
        p = prob(u); res['combined'].append(dict(counts(u, p >= cut, p), seed=u['seed']))
        for name, rule in RULES.items(): res[name].append(dict(counts(u, rule(u), u['pr'].score.to_numpy()), seed=u['seed']))
    print('held out', t, 'cut', cut, w, flush=True)
prob, cut, w = fit(V)
lres = {'combined': [dict(counts(u, prob(u) >= cut, prob(u)), seed=u['seed']) for u in L]}
for name, rule in RULES.items(): lres[name] = [dict(counts(u, rule(u), u['pr'].score.to_numpy()), seed=u['seed']) for u in L]
rows = [dict(set='vaud (rotation)', rule=k, **f1(v).round(3).to_dict()) for k, v in res.items()]
rows += [dict(set='luca (fit on 7 Vaud tiles)', rule=k, **f1(v).round(3).to_dict()) for k, v in lres.items()]
S = pd.DataFrame(rows); S.to_csv(OUT / 'rotation_summary.csv', index=False); pd.DataFrame(picks).to_csv(OUT / 'rotation_folds.csv', index=False)
print('fit on all 7 Vaud tiles: cut', cut, w); print(S.to_string(index=False))
