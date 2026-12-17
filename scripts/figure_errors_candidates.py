"""Candidates for report Figure 4 (representative errors of the final pipeline, seed 42): contact sheets per error type.
Types: miss_small (annotated crown < 5 m2 not found), miss_large (>= 10 m2 not found), fp_dup (second box on a matched
crown), fp_far (false detection > 3 m from any annotated crown). Output: outputs/figure_errors/cand_<type>.png + cand.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
SD = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata'); OUT = REPO / 'outputs/figure_errors'
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
rng = np.random.default_rng(0); rows = []; G = {}
for st, kind, keys in (('vaud', 'vaud', VT), ('national', 'luca', LU)):
    for k in keys:
        f = (ARC / 'predictions_vd/noValSites_s42' / f'swissimage-dop10_2023_{k}_0.1_2056_predictions.gpkg') if st == 'vaud' else REPO / 'outputs/reference_sites_eval/noRefSites_unseen_sites' / f'{k}_predictions.gpkg'
        u = cs['features'](kind, k, f); p = u['pr']
        keep = ((p.tree >= 0.2) & (((p.score >= 0.45) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p.share >= 0.4)))).to_numpy()
        sc = p.score.to_numpy(); idx = np.where(keep)[0]; idx = idx[np.argsort(-sc[idx], kind='stable')]; kept = set(); fin = []
        for i in idx:
            if any(j in kept and r >= 0.8 for j, r in u['pairs'][i]): continue
            kept.add(i); fin.append(i)
        y = p.iloc[fin].reset_index(drop=True); lab = u['lab']; c = y.geometry.centroid.to_numpy(); si = lab.sindex; taken = {}; hit = np.zeros(len(y), bool); inside = np.zeros(len(y), bool)
        for i in np.argsort(-y.score.to_numpy(), kind='stable'):
            js = si.query(c[i], predicate='intersects'); inside[i] = len(js) > 0
            for j in js:
                if int(j) not in taken: taken[int(j)] = i; hit[i] = True; break
        d = gpd.GeoSeries(c, crs=2056).distance(lab.geometry.union_all()).to_numpy()
        img = u['pr'].attrs.get('img') if hasattr(u['pr'], 'attrs') else None
        nm = f'swissimage-dop10_2023_{k}_0.1_2056' if st == 'vaud' else k
        tif = SD / f'swissimage10cm/{nm.split("_")[1]}' / f'{nm}.tif'
        G[(st, k)] = (tif, lab, y)
        y[['score', 'geometry']].to_file(OUT / 'final_s42.gpkg', layer=f'{st}_{k}')
        for j, g in enumerate(lab.geometry):
            if j not in taken:
                a = g.area; t = 'miss_small' if a < 5 else ('miss_large' if a >= 10 else None)
                if t: rows.append(dict(type=t, set=st, tile=k, x=g.centroid.x, y=g.centroid.y, area=round(a, 1), conf=np.nan))
        for i in np.where(~hit)[0]:
            t = 'fp_dup' if inside[i] else ('fp_far' if d[i] > 3 else None)
            if t: rows.append(dict(type=t, set=st, tile=k, x=c[i].x, y=c[i].y, area=round(y.geometry.iloc[i].area, 1), conf=round(sc[fin[i]], 2), tree=round(y.tree.iloc[i], 2), share=round(y.share.iloc[i], 2)))
    print(st, flush=True)
C = pd.DataFrame(rows)
import sys as _s
if 'SAVEONLY' in __import__('os').environ: _s.exit()
S = pd.concat([g.sample(min(len(g), 30), random_state=0) for _, g in C.groupby('type')]).reset_index(drop=True); S['cid'] = S.index
S.to_csv(OUT / 'cand.csv', index=False)
W = 15
for t, g in S.groupby('type'):
    fig, axs = plt.subplots(5, 6, figsize=(18, 15))
    for ax, (_, r) in zip(axs.flat, g.iterrows()):
        tif, lab, y = G[(r.set, r.tile)]
        with rasterio.open(tif) as s:
            win = from_bounds(r.x - W, r.y - W, r.x + W, r.y + W, s.transform); im = s.read([1, 2, 3], window=win, boundless=True)
        ax.imshow(np.moveaxis(im, 0, -1), extent=(r.x - W, r.x + W, r.y - W, r.y + W))
        lab.cx[r.x - W:r.x + W, r.y - W:r.y + W].boundary.plot(ax=ax, color='cyan', lw=0.8)
        y.cx[r.x - W:r.x + W, r.y - W:r.y + W].boundary.plot(ax=ax, color='yellow', lw=0.8)
        ax.plot(r.x, r.y, '+', color='red', ms=10); ax.set_xlim(r.x - W, r.x + W); ax.set_ylim(r.y - W, r.y + W); ax.axis('off')
        ax.set_title(f'{r.cid} {r.set[:3]} {r.tile[-9:]} a{r.area} c{r.conf}', fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f'cand_{t}.png', dpi=70); plt.close(fig)
print(C.type.value_counts())
