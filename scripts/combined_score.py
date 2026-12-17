"""One combined score from YOLO confidence, deadwood share and TreeFlow tree score (logistic regression).

Training data: out-of-fold predictions on the 12 complete Vaud training tiles at the SAHI setting chosen by the
re-check (outputs/sahi_recheck/best.json; predictions in sahi_recheck/pred/<combo>/). Candidates: centre in
forest, YOLO conf >= 0.1. Target: centre inside a labelled dead crown. Features: logit(conf), deadwood share,
tree score, log box area, logit(conf) x share. The keep cut-off on the predicted probability is chosen on the
same training tiles (region-mean F1 after the overlap clean-up, probability as the ranking score).
Evaluation (nothing fitted there): Vaud validation tiles (noValSites, 3 seeds) and Luca's tiles (noRefSites, 3
seeds), with the winning SAHI setting, against the current pipeline (conf >= 0.45, share >= 0.02) and the
two-tier rule (plus conf 0.2-0.45 with share >= 0.3). Output: outputs/combined_score/.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'inference')); sys.path.insert(0, str(REPO / 'scripts'))
from score_reference_locations import match, add_metrics  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402
SCR = Path('/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald')
OUT = REPO / 'outputs/combined_score'; OUT.mkdir(parents=True, exist_ok=True)
W = SCR / 'sahi_recheck'
best = json.loads((REPO / 'outputs/sahi_recheck/best.json').read_text()); combo = best['combo']
import importlib.util  # reuse tile loading + overlap clean-up from the SAHI re-check scorer without running its CLI
spec = importlib.util.spec_from_file_location('srs', REPO / 'scripts/sahi_recheck_score.py'); src = open(spec.origin).read()
src = src.split("\np = argparse.ArgumentParser")[0]; srs = {'__file__': spec.origin}; exec(compile(src, spec.origin, 'exec'), srs)
unit, contain_keep = srs['unit'], srs['contain_keep']


def features(kind, key, pred_file):
    img, lab, area, trees, dw, region = unit(kind, key)
    pr = gpd.read_file(pred_file).to_crs(2056)
    pr = pr[(pr.score >= 0.1) & pr.geometry.centroid.within(area)].reset_index(drop=True)
    pr['tree'] = tree_scores(pr, trees).values if len(pr) else []
    pr['share'] = (pr.geometry.intersection(dw).area / pr.geometry.area).values if dw is not None and len(pr) else 0.0
    pr['area'] = pr.geometry.area
    if len(lab) and len(pr):
        j = gpd.sjoin(gpd.GeoDataFrame(geometry=pr.geometry.centroid, crs=2056), lab[['geometry']], predicate='within')
        pr['y'] = pr.index.isin(j.index).astype(int)
    else:
        pr['y'] = 0
    pr['region'] = region; pr['key'] = key
    return pr, lab


def X(df):
    lc = np.log(df.score.clip(1e-4, 1 - 1e-4) / (1 - df.score.clip(1e-4, 1 - 1e-4)))
    return np.c_[lc, df.share, df.tree, np.log(df.area.clip(0.1)), lc * df.share]


def evaluate(units, rules):
    """units: list of (region, labels, candidates); rules: name -> function(df) -> (keep mask, ranking score)."""
    rows = []
    for region, lab, pr in units:
        for name, f in rules.items():
            k, s = f(pr); y = pr[k].copy(); y['score'] = s[k]; y = y.reset_index(drop=True)
            y = y[contain_keep(y)].reset_index(drop=True) if len(y) > 1 else y
            h = match(y, lab, 0.0) if len(y) else []
            rows.append(dict(rule=name, region=region, true=len(lab), predicted=len(y), matched=int(np.sum(h))))
    R = add_metrics(pd.DataFrame(rows).groupby(['rule', 'region'])[['true', 'predicted', 'matched']].sum()).reset_index()
    return R.groupby('rule')[['precision', 'recall', 'f1', 'count_ratio']].mean()


# 1. fit on the 12 complete Vaud training tiles (out-of-fold)
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv')
train = [t for t in sp[sp.role == 'train'].tile if t not in srs['PARTLY_LABELLED']]
tr_units, frames = [], []
for t in train:
    pr, lab = features('vaud', t, W / 'pred' / combo / f'swissimage-dop10_2023_{t}_0.1_2056_predictions.gpkg')
    tr_units.append((unit('vaud', t)[5], lab, pr)); frames.append(pr)
T = pd.concat(frames, ignore_index=True)
sc = StandardScaler().fit(X(T)); lr = LogisticRegression(max_iter=1000).fit(sc.transform(X(T)), T.y)
names = ['logit(conf)', 'deadwood share', 'tree score', 'log box area', 'logit(conf) x share']
coef = dict(zip(names, np.round(lr.coef_[0], 3))); print('candidates', len(T), 'positives', int(T.y.sum()), 'standardised weights', coef)
prob = lambda df: lr.predict_proba(sc.transform(X(df)))[:, 1] if len(df) else np.zeros(0)
for u in tr_units: u[2]['p'] = prob(u[2])
cuts = np.round(np.arange(0.2, 0.81, 0.025), 3)
grid = evaluate(tr_units, {f'p>={c}': (lambda df, c=c: ((df.p >= c).to_numpy(), df.p.to_numpy())) for c in cuts})
cut = float(grid.f1.idxmax().split('>=')[1]); print('cut chosen on training tiles:', cut, 'F1', round(grid.f1.max(), 3))
(OUT / 'model.json').write_text(json.dumps(dict(sahi_combo=combo, weights_standardised=coef, cut=cut,
                                                scaler_mean=sc.mean_.tolist(), scaler_scale=sc.scale_.tolist(),
                                                coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0])), indent=2))
grid.round(4).to_csv(OUT / 'train_cut_grid.csv')

# 2. evaluate on Vaud validation and Luca's tiles, 3 seeds, winning SAHI setting
rules = {
    'current (conf>=0.45, share>=0.02)': lambda df: (((df.score >= 0.45) & (df.tree >= 0.2) & (df.share >= 0.02)).to_numpy(), df.score.to_numpy()),
    'two-tier (+ conf 0.2-0.45 with share>=0.3)': lambda df: (((df.tree >= 0.2) & (((df.score >= 0.45) & (df.share >= 0.02)) |
                                                                                   ((df.score >= 0.2) & (df.share >= 0.3)))).to_numpy(), df.score.to_numpy()),
    f'combined score (p>={cut})': lambda df: ((prob(df) >= cut), prob(df)),
}
res = []
for st in ('vaud', 'luca'):
    keys = list(sp[sp.role == 'validation'].tile) if st == 'vaud' else [s.stem for s in sorted((REPO / 'data/reference_sites_luca').glob('*.shp'))]
    for seed in ('s42', 's1', 's2'):
        units = []
        for k in keys:
            img = f'swissimage-dop10_2023_{k}_0.1_2056' if st == 'vaud' else k
            pr, lab = features(st, k, W / 'confirm' / f'{st}_{seed}' / f'{img}_predictions.gpkg')
            units.append((unit(st, k)[5], lab, pr))
        e = evaluate(units, rules).reset_index(); e['set'] = st; e['seed'] = seed; res.append(e); print('evaluated', st, seed, flush=True)
E = pd.concat(res); E.round(4).to_csv(OUT / 'eval_per_seed.csv', index=False)
S = E.groupby(['set', 'rule'])[['precision', 'recall', 'f1', 'count_ratio']].mean().round(3)
S.to_csv(OUT / 'summary.csv'); print(S.to_string())
