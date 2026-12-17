"""Score SAHI setting combinations with the full current pipeline (forest centre, TreeFlow tree >= 0.2,
deadwood share >= 0.02, YOLO conf >= c, overlap clean-up 0.8), region-mean F1 (box centre in labelled crown).

  choose  --pred-root R: R/<combo>/<image>_predictions.gpkg for the complete Vaud training tiles (out-of-fold
          models); grid over combos x conf. Writes choose.csv (best conf per combo) and best.json.
  confirm --pred NAME=DIR...: Vaud validation tiles and/or Luca's tiles; prints F1 per NAME at the conf of
          best.json (and at 0.45). NAME = <set>_<arm>_<seed>, set in {vaud, luca}.
Output: outputs/sahi_recheck/.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'inference'))
from score_reference_locations import match, add_metrics  # noqa: E402
from tree_filter_detections import tree_scores  # noqa: E402
SCR = Path('/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald')
FOREST = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/masks/forest_mask/swisstlm3d_forest_latest.gpkg')
DW = SCR / 'deadwood_tree_boxes/deadwood_p05'
OUT = REPO / 'outputs/sahi_recheck'; OUT.mkdir(parents=True, exist_ok=True)
PARTLY_LABELLED = ['2547-1149', '2563-1134']
CONFS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]


def contain_keep(d, X=0.8):
    order = np.argsort(-d.score.to_numpy(), kind='stable'); keep = np.zeros(len(d), bool); kept = []
    G = d.geometry.to_numpy(); A = d.geometry.area.to_numpy()
    for i in order:
        if any(G[i].intersects(G[j]) and G[i].intersection(G[j]).area / A[i] >= X for j in kept): continue
        keep[i] = True; kept.append(i)
    return keep


_cache = {}


def unit(kind, key):
    """Labels, scored area, trees, deadwood union, region for one tile (cached)."""
    if (kind, key) in _cache: return _cache[(kind, key)]
    if kind == 'vaud':
        sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv').set_index('tile')
        e, n = map(int, key.split('-')); img = f'swissimage-dop10_2023_{key}_0.1_2056'
        lab = gpd.read_file(REPO / f'data/export_deadtrees_fully_handlabelled_VD/arbres_secs_entrainement_{e}_{n}.shp').to_crs(2056)
        tdir, region, minarea = SCR / 'validation_eval/trees_vd_hplus_chain_1024_all_v1', sp.loc[key, 'region'], 0
    else:
        img = key; _, year, en = key.split('_')[:3]; e, n = map(int, en.split('-'))
        lab = gpd.read_file(REPO / f'data/reference_sites_luca/{key}.shp').to_crs(2056)
        reg = pd.read_csv(REPO / 'data/reference_sites_luca/site_regions.csv', dtype=str); region = dict(zip(reg.tile, reg.region))[f'{year}_{en}']
        tdir, minarea = SCR / 'tree_detector/hplus_chain_1024_all_v1', 0.5
    tile = box(e * 1000, n * 1000, e * 1000 + 1000, n * 1000 + 1000)
    area = tile.intersection(gpd.read_file(FOREST, bbox=tile.bounds).to_crs(2056).geometry.union_all())
    lab = lab[(lab.area >= minarea) & lab.geometry.centroid.within(area)].reset_index(drop=True)
    trees = gpd.read_file(tdir / img / 'detections.gpkg', layer='detections').to_crs(2056)
    d = gpd.read_file(DW / f'{img}_deadwood.gpkg', layer='deadwood').to_crs(2056)
    _cache[(kind, key)] = (img, lab, area, trees, d.geometry.make_valid().union_all() if len(d) else None, region)
    return _cache[(kind, key)]


def score_tile(kind, key, pred_file):
    img, lab, area, trees, dw, region = unit(kind, key)
    pr = gpd.read_file(pred_file).to_crs(2056)
    pr = pr[(pr.score >= min(CONFS)) & pr.geometry.centroid.within(area)].reset_index(drop=True)
    pr['tree'] = tree_scores(pr, trees) if len(pr) else []
    pr = pr[pr.tree >= 0.2].reset_index(drop=True)
    pr['share'] = (pr.geometry.intersection(dw).area / pr.geometry.area).values if dw is not None and len(pr) else 0.0
    pr = pr[pr.share >= 0.02].reset_index(drop=True)
    out = []
    for c in CONFS:
        y = pr[pr.score >= c].reset_index(drop=True); y = y[contain_keep(y)].reset_index(drop=True) if len(y) > 1 else y
        h = match(y, lab, 0.0) if len(y) else []
        out.append(dict(region=region, conf=c, true=len(lab), predicted=len(y), matched=int(np.sum(h))))
    return out


def region_mean(rows, keys):
    R = add_metrics(pd.DataFrame(rows).groupby(keys + ['region'])[['true', 'predicted', 'matched']].sum()).reset_index()
    return R.groupby(keys)[['precision', 'recall', 'f1', 'count_ratio']].mean().reset_index()


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest='step', required=True)
c = sub.add_parser('choose'); c.add_argument('--pred-root', type=Path, required=True)
f = sub.add_parser('confirm'); f.add_argument('--pred', nargs='+', required=True)
a = p.parse_args()
if a.step == 'choose':
    sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv')
    tiles = [t for t in sp[sp.role == 'train'].tile if t not in PARTLY_LABELLED]
    rows = []
    for combo in sorted(x.name for x in a.pred_root.iterdir() if x.is_dir()):
        for t in tiles:
            pf = a.pred_root / combo / f'swissimage-dop10_2023_{t}_0.1_2056_predictions.gpkg'
            if not pf.exists(): raise SystemExit(f'missing {pf}')
            rows += [dict(r, combo=combo, tile=t) for r in score_tile('vaud', t, pf)]
        print('scored', combo, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'choose_per_tile.csv', index=False)
    M = region_mean(rows, ['combo', 'conf'])
    B = M.loc[M.groupby('combo').f1.idxmax()].sort_values('f1', ascending=False)
    B.round(4).to_csv(OUT / 'choose.csv', index=False); print(B.round(3).to_string(index=False))
    best = B.iloc[0]; (OUT / 'best.json').write_text(json.dumps(dict(combo=best.combo, conf=float(best.conf), f1=float(best.f1)), indent=2))
else:
    best = json.loads((OUT / 'best.json').read_text()); rows = []
    for x in a.pred:
        name, d = x.split('=', 1); st, arm, seed = name.split('_')
        keys = ([t for t in pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv').query("role == 'validation'").tile]
                if st == 'vaud' else [s.stem for s in sorted((REPO / 'data/reference_sites_luca').glob('*.shp'))])
        for k in keys:
            img = f'swissimage-dop10_2023_{k}_0.1_2056' if st == 'vaud' else k
            rows += [dict(r, set=st, arm=arm, seed=seed) for r in score_tile(st, k, Path(d) / f'{img}_predictions.gpkg')]
        print('scored', name, flush=True)
    M = region_mean(rows, ['set', 'arm', 'seed', 'conf'])
    S = M.groupby(['set', 'arm', 'conf'])[['precision', 'recall', 'f1', 'count_ratio']].mean().reset_index()
    S.round(4).to_csv(OUT / 'confirm.csv', index=False)
    print('chosen on Vaud training tiles:', best)
    print(S[S.conf.isin([0.45, best['conf']])].round(3).to_string(index=False))
