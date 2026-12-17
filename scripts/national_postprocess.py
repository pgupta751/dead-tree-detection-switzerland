"""National map (R3), step 3 (CPU): final pipeline on the detections of one or more work units, with the
nationwide inputs checked in scripts/national_inputs_check.py:
  forest filter (centre in swissTLM3D forest within the analysis area of Khatereh's plan),
  tree check (Khatereh's nationwide TreeFlow boxes where her plan year is used, else our own TreeFlow run;
  keep==True, score >= 0.2, same model as validation),
  deadwood check (Luca Ferrari's nationwide DTE-aerial v1.0 polygons), two tiers 0.45/0.1 and 0.2-0.45/0.4,
  overlap clean-up 0.8.
Output: <out>/<unit>.gpkg (final detections) and <out>/<unit>_squares.csv (dead trees per km² square).
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
from tree_filter_detections import tree_scores  # noqa: E402
KB = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection/results/swissimage10cm_crowns')
FOREST = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/masks/forest_mask/swisstlm3d_forest_latest.gpkg')
LUCA = Path('/cluster/project/form/prgupta/data/national/deadwood_dte_aerial_v1.0')
OWN = Path('/cluster/project/form/prgupta/data/national/trees_own')

def run(unit, det_dir, out, S):
    be, bn, year = (int(x) for x in unit.split('_')); bb = (be * 1000 - 50, bn * 1000 - 50, be * 1000 + 10050, bn * 1000 + 10050)
    d = gpd.read_file(det_dir / f'{unit}.gpkg', layer='detections')
    plan = gpd.read_file(KB / 'plan_newest_leaf_on/newest_leaf_on_squares_analysis_area.gpkg', layer='squares', bbox=bb)
    plan['tile'] = plan.e.astype(int).astype(str) + '-' + plan.n.astype(int).astype(str)
    plan = plan[plan.tile.isin(set(S[(S.block == f'{be}_{bn}') & (S.year == year)].tile))]   # analysis area of this unit's squares
    forest = gpd.read_file(FOREST, bbox=bb).to_crs(2056).geometry.make_valid().union_all()
    area = forest.intersection(plan.geometry.union_all())
    d = d[(d.score >= 0.2) & d.geometry.centroid.within(area)].reset_index(drop=True)
    q = S[(S.block == f'{be}_{bn}') & (S.year == year)]
    parts = []
    kf = KB / f'{year}/blocks/{be}_{bn}_detections_score020_nms.gpkg'
    if (q.tree_source == 'khatereh').any() and kf.exists():          # Khatereh's boxes cover her plan-year squares
        k = gpd.read_file(kf, layer='detections', bbox=bb); parts.append(k[k.keep.astype(bool)].to_crs(2056)[['detector_score', 'geometry']])
    for tile in q[q.tree_source == 'own'].tile:                    # our own TreeFlow run for the other squares
        f = OWN / f'{year}/{tile}/detections.gpkg'
        if f.exists():
            o = gpd.read_file(f, layer='detections'); parts.append(o[o.keep.astype(bool)].to_crs(2056)[['detector_score', 'geometry']])
    kt = pd.concat(parts, ignore_index=True) if parts else gpd.GeoDataFrame(columns=['detector_score', 'geometry'], geometry='geometry', crs=2056)
    kt = gpd.GeoDataFrame(kt, geometry='geometry', crs=2056)
    dw = gpd.read_file(LUCA / f'{year}/swissimage_{year}_deadwood_merged.gpkg', layer='deadwood', bbox=bb).to_crs(2056)
    dw['geometry'] = dw.geometry.make_valid()
    d['tree'] = tree_scores(d, kt).values if len(d) else []
    if len(d) and len(dw):
        i, k = dw.sindex.query(d.geometry, predicate='intersects')
        d['share'] = np.bincount(i, shapely.area(shapely.intersection(d.geometry.values[i], dw.geometry.values[k])), minlength=len(d)) / d.geometry.area.values
    else: d['share'] = 0.0
    keep = ((d.tree >= 0.2) & (((d.score >= 0.45) & (d.share >= 0.1)) | ((d.score >= 0.2) & (d.score < 0.45) & (d.share >= 0.4)))).to_numpy()
    c = d[keep].sort_values('score', ascending=False, kind='stable').reset_index(drop=True)
    G = c.geometry.values; tree = shapely.STRtree(G); kept, kept_set = [], set()
    for i in range(len(c)):                                    # overlap clean-up 0.8 (greedy by confidence)
        inside = [j for j in tree.query(G[i]) if j in kept_set and shapely.area(shapely.intersection(G[i], G[j])) / G[i].area >= 0.8]
        if inside: continue
        kept.append(i); kept_set.add(i)
    fin = c.iloc[kept].copy()
    fin.to_file(out / f'{unit}.gpkg', layer='dead_trees', driver='GPKG')
    q = q[['e', 'n', 'year', 'region', 'forest_km2']].copy()
    cnt = fin.groupby(['e', 'n']).size().rename('dead_trees')
    q = q.merge(cnt, on=['e', 'n'], how='left').fillna({'dead_trees': 0}); q.to_csv(out / f'{unit}_squares.csv', index=False)
    print(unit, len(d), 'candidates in forest ->', len(fin), 'dead trees', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--det-dir', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--squares', type=Path, required=True); ap.add_argument('--units', type=Path); ap.add_argument('--unit')
    ap.add_argument('--task-id', type=int, default=0); ap.add_argument('--num-tasks', type=int, default=1)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); S = pd.read_csv(a.squares)
    for u in ([a.unit] if a.unit else sorted(pd.read_csv(a.units).unit)[a.task_id::a.num_tasks]):
        if (a.det_dir / f'{u}.done').exists() and not (a.out / f'{u}_squares.csv').exists(): run(u, a.det_dir, a.out, S)
