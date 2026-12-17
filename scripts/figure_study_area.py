"""Report Figure 1: Switzerland with the six biogeographic regions (FOEN, revision 2020) and the evaluation tiles
(Vaud validation set, national validation set). Simple style: muted region fills with labels,
tile markers, scale bar; adjacent national tiles (two pairs in the Eastern Central Alps) drawn side by side.
(b) Table 1 as a panel: area, forest and validation tiles per region. Output: outputs/figures_v2/figure1_study_area.{png,pdf}.
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
REPO = Path(__file__).resolve().parents[1]; OUT = REPO / 'outputs/figures_v2'; OUT.mkdir(parents=True, exist_ok=True)
r = gpd.read_file(REPO / 'data/biogeographic_regions/N2020_Revision_BiogeoRegion.shp').to_crs(2056)
R = r.dissolve('DERegionNa').reset_index()
EN = {'Jura': 'Jura', 'Mittelland': 'Plateau', 'Alpennordflanke': 'Northern Alps', 'Westliche Zentralalpen': 'Western\nCentral Alps',
      'Östliche Zentralalpen': 'Eastern\nCentral Alps', 'Alpensüdflanke': 'Southern Alps'}
COL = {'Jura': '#dfe8d2', 'Mittelland': '#f3ecd6', 'Alpennordflanke': '#d6e4ea', 'Westliche Zentralalpen': '#e9dcd2',
       'Östliche Zentralalpen': '#e2dae9', 'Alpensüdflanke': '#f1dede'}
LAB = {'Jura': (2548000, 1205000), 'Mittelland': (2640000, 1225000), 'Alpennordflanke': (2700000, 1185000),
       'Westliche Zentralalpen': (2640000, 1098000), 'Östliche Zentralalpen': (2770000, 1158000), 'Alpensüdflanke': (2712000, 1098000)}
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv')
def cen(t): e, n = map(int, t.split('-')); return e * 1000 + 500, n * 1000 + 500
vd = pd.DataFrame([dict(role=ro, x=cen(t)[0], y=cen(t)[1]) for t, ro in zip(sp.tile, sp.role)])
nat = pd.DataFrame([dict(tile=f.split('_')[-3], x=cen(f.split('_')[-3])[0], y=cen(f.split('_')[-3])[1]) for f in
                    (Path(p).stem for p in glob.glob(str(REPO / 'data/reference_sites_luca/*.shp')))]).sort_values('tile').reset_index(drop=True)
# true positions for the region join; adjacent tiles (1 km apart) are spread +-2.5 km on the map so each has its own marker
def region_of(df):
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=2056); return gpd.sjoin(g, R[['DERegionNa', 'geometry']], how='left').DERegionNa.to_numpy()
nat['region'] = region_of(nat); vd['region'] = region_of(vd)
nat['px'] = nat.x.astype(float)
for i in range(len(nat)):
    for j in range(i + 1, len(nat)):
        if abs(nat.x[i] - nat.x[j]) <= 1000 and abs(nat.y[i] - nat.y[j]) <= 1000: nat.loc[i, 'px'] -= 2500; nat.loc[j, 'px'] += 2500

fig = plt.figure(figsize=(6.3, 5.6), dpi=300); ax = fig.add_axes([0, 0.30, 1, 0.70])
for _, row in R.iterrows():
    gpd.GeoSeries([row.geometry]).plot(ax=ax, color=COL[row.DERegionNa], edgecolor='white', linewidth=0.6)
gpd.GeoSeries([R.union_all().buffer(1).buffer(-1).simplify(100)]).boundary.plot(ax=ax, color='#555', linewidth=0.6)
for k, (x, y) in LAB.items():
    ax.text(x, y, EN[k], fontsize=6.3, ha='center', va='center', color='#333', path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
tr = vd[vd.role == 'train']; va = vd[vd.role == 'validation']
ax.scatter(va.x, va.y, marker='s', s=11, facecolor='#c0392b', edgecolor='white', linewidth=0.4, zorder=4)
ax.scatter(nat.px, nat.y, marker='^', s=26, facecolor='#1f4e79', edgecolor='white', linewidth=0.5, zorder=4)
x0, y0 = 2490000, 1083000
ax.plot([x0, x0 + 50000], [y0, y0], color='#222', lw=1.2); ax.text(x0 + 25000, y0 + 3500, '50 km', ha='center', fontsize=6)
ax.set_aspect('equal'); ax.axis('off')
b = R.total_bounds; ax.set_xlim(b[0] - 5000, b[2] + 5000); ax.set_ylim(b[1] - 8000, b[3] + 5000)
h = [Line2D([], [], marker='s', ls='', ms=4, mfc='#c0392b', mec='white', label='Vaud validation set (7 tiles)'),
     Line2D([], [], marker='^', ls='', ms=5, mfc='#1f4e79', mec='white', label='National validation set (9 tiles)')]
ax.legend(handles=h, loc='upper left', bbox_to_anchor=(0.03, 1.0), fontsize=6, frameon=False, handletextpad=0.4, borderaxespad=0.2)
ax.text(0.0, 1.0, '(a)', transform=ax.transAxes, fontsize=7, fontweight='bold', va='top')
# --- (b) Table 1 panel
T1 = [('Jura', 'Jura', 4171, 190922, 46), ('Plateau', 'Mittelland', 11289, 267806, 24), ('Northern Alps', 'Alpennordflanke', 10694, 336381, 31),
      ('Western Central Alps', 'Westliche Zentralalpen', 4683, 105046, 22), ('Eastern Central Alps', 'Östliche Zentralalpen', 6618, 161096, 24),
      ('Southern Alps', 'Alpensüdflanke', 3846, 176091, 46)]
va_n = vd[vd.role == 'validation'].region.value_counts(); na_n = nat.region.value_counts()
rows = [[en, f'{a:,}', f'{f:,}', f'{c}', str(va_n.get(de, 0)), str(na_n.get(de, 0))] for en, de, a, f, c in T1]
rows.append(['Switzerland', '41,301', '1,244,285', '30', str(int(va_n.sum())), str(int(na_n.sum()))])
tx = fig.add_axes([0.04, 0.0, 0.92, 0.27]); tx.axis('off')
tb = tx.table(cellText=rows, colLabels=['Region', 'Area (km²)', 'Forest (ha)', 'Forest cover (%)', 'Vaud val. tiles', 'National val. tiles'],
              colLoc='right', cellLoc='right', loc='upper center', colWidths=[0.27, 0.13, 0.15, 0.15, 0.14, 0.16])
tb.auto_set_font_size(False); tb.set_fontsize(6); tb.scale(1, 1.15)
for (r_, c_), cell in tb.get_celld().items():
    cell.set_edgecolor('white'); cell.set_linewidth(0)
    if c_ == 0: cell._loc = 'left'; cell.get_text().set_ha('left')
    if r_ == 0: cell.get_text().set_fontweight('bold'); cell.visible_edges = 'B'; cell.set_edgecolor('#333'); cell.set_linewidth(0.6)
    elif r_ == len(rows): cell.get_text().set_fontweight('bold'); cell.visible_edges = 'T'; cell.set_edgecolor('#333'); cell.set_linewidth(0.6)
    elif c_ == 0:
        de = T1[r_ - 1][1]; cell.set_facecolor(COL[de])
tx.text(0.0, 1.02, '(b)', transform=tx.transAxes, fontsize=7, fontweight='bold', va='bottom')
fig.savefig(OUT / 'figure1_study_area.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT / 'figure1_study_area.pdf', bbox_inches='tight')
print(nat[['tile', 'region']].to_string()); print(va_n, na_n)
