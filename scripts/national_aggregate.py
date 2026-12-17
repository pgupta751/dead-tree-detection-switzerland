"""National map (R3), step 4: aggregate the final detections (scripts/national_postprocess.py) to biogeographic regions
and to the 1 km grid, and draw Figure 5.
Density = dead trees per ha of mapped forest (swissTLM3D forest inside the analysis area). Uncertainty: the count ratio
(detections / annotated trees) of the nationwide setup varied between 0.75 and 1.18 across the regions of the two
validation sets (outputs/national/count_ratio_by_region_map_setup.csv); dividing by these bounds gives the range of the bias-corrected density.
The map combines image years 2018-2025 (newest leaf-on SWISSIMAGE per square), so it counts standing dead trees visible on
the image of each square, not dead trees of one year.
Outputs: outputs/national/{region_summary.csv, squares_density.csv, year_by_region.csv}, outputs/figures_v2/figure5_national_map.{png,pdf}
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
REPO = Path(__file__).resolve().parents[1]; NAT = Path('/cluster/project/form/prgupta/data/national')
OUT = REPO / 'outputs/national'; OUT.mkdir(parents=True, exist_ok=True); FIG = REPO / 'outputs/figures_v2'
EN = {'Jura': 'Jura', 'Mittelland': 'Plateau', 'Alpennordflanke': 'Northern Alps', 'Westliche Zentralalpen': 'Western Central Alps',
      'Östliche Zentralalpen': 'Eastern Central Alps', 'Alpensüdflanke': 'Southern Alps'}

# per-square counts; squares without a region (centre just outside the region layer) get the nearest region
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(NAT / 'final/*_squares.csv')))], ignore_index=True)
R = gpd.read_file(REPO / 'data/biogeographic_regions/N2020_Revision_BiogeoRegion.shp').to_crs(2056).dissolve('DERegionNa').reset_index()
miss = S.region.isna()
if miss.any():
    pts = gpd.GeoDataFrame(S[miss], geometry=gpd.points_from_xy(S[miss].e * 1000 + 500, S[miss].n * 1000 + 500), crs=2056)
    S.loc[miss, 'region'] = gpd.sjoin_nearest(pts, R[['DERegionNa', 'geometry']], how='left').groupby(level=0).DERegionNa.first()
S['region_en'] = S.region.map(EN); S['density_ha'] = S.dead_trees / (S.forest_km2 * 100)
S.to_csv(OUT / 'squares_density.csv', index=False)

# count ratio per validation region for the nationwide setup (DTE-aerial v1.0 product; Vaud: nationwide TreeFlow product,
# national: own TreeFlow runs), mean over the three seeds (scripts/national_inputs_check*.py)
a = pd.read_csv(REPO / 'outputs/national_inputs_check/per_seed.csv'); b = pd.read_csv(REPO / 'outputs/national_inputs_check/all_national/per_seed.csv')
x = pd.concat([a[(a.set == 'vaud') & (a.variant == 'Luca v1.0 + Khatereh trees')], b[b.variant == 'Luca v1.0 + our trees']])
g = x.groupby(['set', 'region', 'seed'])[['true', 'predicted']].sum(); g['cr'] = g.predicted / g.true
reg = g.groupby(['set', 'region']).cr.mean().round(3); reg.to_csv(OUT / 'count_ratio_by_region_map_setup.csv'); print(reg.to_string())
cr_lo, cr_hi = reg.min(), reg.max()
def summarise(g):
    d = g.dead_trees.sum(); ha = g.forest_km2.sum() * 100
    return pd.Series(dict(squares=len(g), forest_km2=g.forest_km2.sum(), dead_trees=d, density_ha=d / ha,
                          corrected_low=d / ha / cr_hi, corrected_high=d / ha / cr_lo,
                          dead_trees_low=d / cr_hi, dead_trees_high=d / cr_lo,
                          year_min=g.year.min(), year_max=g.year.max(), year_median=g.year.median()))
T = S.groupby('region_en').apply(summarise, include_groups=False)
T.loc['Switzerland'] = summarise(S)
T = T.round(3); T.to_csv(OUT / 'region_summary.csv'); print(T.to_string(), '\ncount-ratio bounds', cr_lo, cr_hi)
S.pivot_table(index='region_en', columns='year', values='forest_km2', aggfunc='sum', fill_value=0).round(1).to_csv(OUT / 'year_by_region.csv')

# hotspots: share of dead trees in the densest 5% of 1 km squares (squares with >= 10 ha forest)
big = S[S.forest_km2 >= 0.1].sort_values('density_ha', ascending=False)
top = big.head(int(round(0.05 * len(big))))
print('densest 5% of squares:', len(top), 'squares,', round(top.dead_trees.sum() / S.dead_trees.sum(), 3), 'of dead trees,',
      round(top.forest_km2.sum() / S.forest_km2.sum(), 3), 'of forest; their density >=', round(top.density_ha.min(), 1), '/ha')
print(top.groupby('region_en').size().to_string())

# Figure 5: (a) 1 km map of density, (b) density per region with the count-ratio range
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
fig = plt.figure(figsize=(6.3, 6.0), dpi=300); ax = fig.add_axes([0, 0.33, 1, 0.67])
R.plot(ax=ax, color='#f2f2f2', edgecolor='#9a9a9a', linewidth=0.5)
e0, n0 = 2480, 1070; G = np.full((1300 - n0, 2840 - e0), np.nan)
ok = S[S.forest_km2 >= 0.1]
G[ok.n.to_numpy() - n0, ok.e.to_numpy() - e0] = ok.density_ha.to_numpy()
cmap = ListedColormap(plt.get_cmap('Oranges')(np.linspace(0.15, 1.0, 256)))
vmax = float(np.nanpercentile(G, 98))
im = ax.imshow(G, origin='lower', extent=(e0 * 1000, 2840 * 1000, n0 * 1000, 1300 * 1000), cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest', zorder=2)
R.boundary.plot(ax=ax, color='#6b6b6b', linewidth=0.4, zorder=3)
ax.set_xlim(2480000, 2835000); ax.set_ylim(1072000, 1298000); ax.set_axis_off(); ax.set_aspect('equal')
ax.text(0.0, 1.0, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')
ax.plot([2790000, 2830000], [1080000, 1080000], color='#333', lw=1.2); ax.text(2810000, 1082500, '40 km', ha='center', va='bottom', fontsize=6.5)
cax = fig.add_axes([0.035, 0.375, 0.16, 0.011]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max')
cb.set_ticks([0, 5, 10]); cb.set_label('Dead trees per ha forest', fontsize=6.5); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_linewidth(0.4)

bx = fig.add_axes([0.30, 0.05, 0.62, 0.23])
order = T.drop('Switzerland').sort_values('density_ha').index.tolist() + ['Switzerland']
y = np.arange(len(order))
for i, k in enumerate(order):
    r = T.loc[k]; c = '#333333' if k == 'Switzerland' else '#c4561b'
    bx.plot([r.corrected_low, r.corrected_high], [i, i], color=c, lw=1.4, solid_capstyle='round')
    bx.plot(r.density_ha, i, 'o', ms=4.5, color=c, mec='white', mew=0.6, zorder=3)
    bx.text(r.corrected_high + 0.12, i, f'{r.density_ha:.1f}', va='center', fontsize=6.3, color='#333')
bx.set_yticks(y); bx.set_yticklabels(order); bx.set_xlim(0, float(T.corrected_high.max()) * 1.15)
bx.set_xlabel('Dead trees per ha forest', fontsize=6.5)
bx.axhline(len(order) - 1.5, color='#cccccc', lw=0.5)
for s in ('top', 'right'): bx.spines[s].set_visible(False)
bx.spines['left'].set_linewidth(0.5); bx.spines['bottom'].set_linewidth(0.5); bx.tick_params(length=2, width=0.5, labelsize=6.5)
bx.grid(axis='x', color='#eeeeee', lw=0.5); bx.set_axisbelow(True)
fig.text(0.02, 0.29, '(b)', fontsize=9, fontweight='bold', va='top')
for ext in ('png', 'pdf'): fig.savefig(FIG / f'figure5_national_map.{ext}', bbox_inches='tight')
print('saved', FIG / 'figure5_national_map.png')
