"""National map (R3), step 1: work units from Khatereh's plan of the newest leaf-on SWISSIMAGE year per km²
(tree_detection/results/swissimage10cm_crowns/plan_newest_leaf_on/newest_leaf_on_squares_analysis_area.gpkg).
Unit = one 10 x 10 km block x one image year (same blocks as Khatereh's crown files). Squares without
swissTLM3D forest are dropped; forest km² per square is stored (denominator of the densities).
Output: /cluster/project/form/prgupta/data/national/{squares.csv, units.csv}
"""
from pathlib import Path
import pandas as pd, geopandas as gpd, shapely
KB = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection/results/swissimage10cm_crowns')
FOREST = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/masks/forest_mask/swisstlm3d_forest_latest.gpkg')
SD = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/swissimage10cm')
OUT = Path('/cluster/project/form/prgupta/data/national')
plan = gpd.read_file(KB / 'plan_newest_leaf_on/newest_leaf_on_squares_analysis_area.gpkg', layer='squares')
plan['e'] = plan.e.astype(int); plan['n'] = plan.n.astype(int); plan['year'] = plan.use_year.astype(int)
plan['block'] = (plan.e // 10 * 10).astype(str) + '_' + (plan.n // 10 * 10).astype(str)
import sys
TAG = ''
if len(sys.argv) > 1:                       # smoke test: one block only
    plan = plan[plan.block == sys.argv[1]]; TAG = '_smoke'
rows = []
for blk, g in plan.groupby('block'):
    be, bn = map(int, blk.split('_'))
    f = gpd.read_file(FOREST, bbox=(be * 1000, bn * 1000, be * 1000 + 10000, bn * 1000 + 10000))
    fu = f.to_crs(2056).geometry.make_valid().union_all() if len(f) else None
    for r in g.itertuples():
        sq = shapely.box(r.e * 1000, r.n * 1000, r.e * 1000 + 1000, r.n * 1000 + 1000)
        aa = r.geometry.intersection(sq).area / 1e6 if r.geometry is not None else 1.0          # analysis area (below treeline) in the square
        fk = fu.intersection(sq).intersection(r.geometry).area / 1e6 if fu is not None and r.geometry is not None else 0.0
        tif = SD / str(r.year) / f'swissimage-dop10_{r.year}_{r.e}-{r.n}_0.1_2056.tif'
        rows.append(dict(e=r.e, n=r.n, year=r.year, block=blk, region=r.reg_DERegionNa, analysis_km2=round(aa, 4), forest_km2=round(fk, 4), tif_exists=tif.exists()))
    print(blk, len(g), flush=True)
S = pd.DataFrame(rows); S.to_csv(OUT / f'squares_all{TAG}.csv', index=False)
S = S[(S.forest_km2 > 0) & S.tif_exists]
S.to_csv(OUT / f'squares{TAG}.csv', index=False)
U = S.groupby(['block', 'year']).agg(squares=('e', 'size'), forest_km2=('forest_km2', 'sum')).reset_index()
U.insert(0, 'unit', U.block + '_' + U.year.astype(str)); U.to_csv(OUT / f'units{TAG}.csv', index=False)
print('squares in plan', len(plan), '| with forest and image', len(S), '| forest km2', round(S.forest_km2.sum(), 1), '| units', len(U))
print(S.groupby('year').agg(squares=('e', 'size'), forest_km2=('forest_km2', 'sum')).round(1).to_string())
