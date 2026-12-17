"""Report Figure 3 (advisor feedback): effect of the pipeline steps. Top: precision, recall and F1 per step for the
Vaud and national validation sets (tuned earlier post-processing, + tree check, full pipeline; means over 3 seeds,
outputs/baseline_pipeline/{tuned,summary}.csv). Bottom: zoomed example (~28 m, Vaud validation, seed 42):
(a) candidates and annotated dead trees, (b) checks: kept / removed by tree check (T) / removed by deadwood check (D),
(c) final detections vs annotations (correct, false, missed). Window chosen automatically as an illustration: candidates
removed by each check are false alarms (the checks also remove some true dead trees; see the scores above).
Output: outputs/figures_v2/figure3_pipeline_effect.{png,pdf}
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
SD = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/swissimage10cm/2023'); OUT = REPO / 'outputs/figures_v2'
W = float(os.environ.get('W', 28)); TILES = os.environ.get('TILES', ','.join(sorted(f.name.split('_')[2] for f in (Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive') / 'predictions_vd/noValSites_s42').glob('*_predictions.gpkg')))).split(',')
YEL, RED, MAG, CYA, ORA = '#ffd60a', '#ff3b30', '#ff2bd6', '#00e5ff', '#ff9500'

def pipeline(tile):
    nm = f'swissimage-dop10_2023_{tile}_0.1_2056'
    u = cs['features']('vaud', tile, ARC / 'predictions_vd/noValSites_s42' / f'{nm}_predictions.gpkg'); p = u['pr'].copy(); lab = u['lab']
    p['tree_ok'] = p.tree >= 0.2
    p['dw_ok'] = ((p.score >= 0.45) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < 0.45) & (p.share >= 0.4))
    s = p.score.to_numpy(); idx = np.where((p.tree_ok & p.dw_ok).to_numpy())[0]; idx = idx[np.argsort(-s[idx], kind='stable')]; fin = []
    for i in idx:
        if not any(j in fin and r >= 0.8 for j, r in u['pairs'][i]): fin.append(i)
    p['final'] = False; p.loc[fin, 'final'] = True
    si = lab.sindex; taken = set(); p['tp'] = False
    for i in sorted(fin, key=lambda i: -s[i]):
        for j in si.query(p.geometry.iloc[i].centroid, predicate='intersects'):
            if int(j) not in taken: taken.add(int(j)); p.loc[i, 'tp'] = True; break
    lab = lab.assign(found=[k in taken for k in range(len(lab))])
    p['on_lab'] = [len(si.query(g.centroid, predicate='intersects')) > 0 for g in p.geometry]
    return nm, p[p.score >= 0.2].copy(), lab

best = None
for tile in TILES:
    nm, p, lab = pipeline(tile); c = p.geometry.centroid
    e, n = map(int, tile.split('-'))
    for x0 in np.arange(e * 1000, e * 1000 + 1000 - W, W / 3):
        for y0 in np.arange(n * 1000, n * 1000 + 1000 - W, W / 3):
            m = (c.x >= x0 + 2) & (c.x < x0 + W - 2) & (c.y >= y0 + 2) & (c.y < y0 + W - 2); q = p[m]
            lw = lab[lab.geometry.centroid.within(box(x0 + 2, y0 + 2, x0 + W - 2, y0 + W - 2))]
            rem = ~(q.tree_ok & q.dw_ok); nt = (~q.tree_ok & ~q.on_lab).sum(); nd = (q.tree_ok & ~q.dw_ok & ~q.on_lab).sum()
            bad = (rem & q.on_lab).sum(); tp = (q.final & q.tp).sum(); fp = (q.final & ~q.tp).sum(); miss = (~lw.found).sum()
            # illustrate what the checks are for: removed candidates are false alarms (none on an annotated crown)
            if nt >= 1 and nd >= 1 and bad == 0 and tp >= 2 and miss <= 1 and fp <= 1 and len(q) <= 12:
                sc = nt + nd + tp - 0.5 * fp - 0.5 * miss - 0.2 * len(q)
                if best is None or sc > best[0]: best = (sc, tile, nm, x0, y0)
_, tile, nm, X0, Y0 = best; print('window', tile, X0, Y0)
nm, p, lab = pipeline(tile); ext = (X0, Y0, X0 + W, Y0 + W); WB = box(*ext)
q = p[p.geometry.centroid.within(WB)]
# crowns mostly inside the window (>= half their area), plus edge crowns that contain a drawn box's centre (centre-in-crown, as in scoring)
lw = lab[(lab.intersection(WB).area >= 0.5 * lab.area) | (lab.intersects(WB) & lab.intersects(q.geometry.centroid.union_all()))]
with rasterio.open(SD / f'{nm}.tif') as s_:
    img = np.moveaxis(s_.read([1, 2, 3], window=from_bounds(*ext, s_.transform), boundless=True), 0, -1)

fig = plt.figure(figsize=(6.3, 5.0), dpi=300)
# --- bars
# Vaud: leave-one-tile-out rotation scores (thresholds chosen on 6 tiles, scored on the 7th); national: settings chosen on all 7 Vaud tiles
T = pd.read_csv(REPO / 'outputs/baseline_pipeline/tuned.csv'); T = T[((T.set == 'vaud') & (T.way == 'rotation')) | ((T.set == 'national') & (T.way == 'chosen on all Vaud tiles'))]
S = pd.read_csv(REPO / 'outputs/baseline_pipeline/per_seed.csv'); S = S[(S.version == 'C') & (S.set == 'National validation')]
FR = pd.read_csv(REPO / 'outputs/baseline_pipeline/sequential_rotation.csv')
steps = ['Baseline\n(tuned threshold)', '+ tree check\n(tuned threshold)', '+ deadwood check\n(full pipeline)']
cols = ['#bdbdbd', '#8fbf8f', '#2f6b3f']
for k, (st, ttl) in enumerate((('vaud', 'Vaud validation set'), ('national', 'National validation set'))):
    ax = fig.add_axes([0.08 + k * 0.48, 0.58, 0.42, 0.30])
    vals = [T[(T.version == 'earlier post-processing') & (T.set == st)], T[(T.version == '+ tree check') & (T.set == st)],
            FR if st == 'vaud' else S]
    for j, v in enumerate(vals):
        m = [v.precision.mean(), v.recall.mean(), v.f1.mean()]; lo = [v.precision.min(), v.recall.min(), v.f1.min()]; hi = [v.precision.max(), v.recall.max(), v.f1.max()]
        x = np.arange(3) + (j - 1) * 0.26
        ax.bar(x, m, 0.24, color=cols[j], label=steps[j] if k == 0 else None, edgecolor='white', linewidth=0.5)
        ax.errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt='none', ecolor='#333', elinewidth=0.6, capsize=1.5)
        if j == 2:
            for xx, mm in zip(x, m): ax.text(xx, mm + 0.03, f'{mm:.2f}', ha='center', fontsize=5.5)
    ax.set_xticks(range(3), ['Precision', 'Recall', 'F1']); ax.set_ylim(0, 1); ax.set_title(ttl + (' (rotation scores)' if k == 0 else ''), fontsize=7, pad=3)
    ax.tick_params(labelsize=6); ax.spines[['top', 'right']].set_visible(False); ax.yaxis.grid(True, color='#e5e5e5', lw=0.5); ax.set_axisbelow(True)
fig.legend(loc='upper center', ncol=3, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, 1.0))
# --- example panels
titles = ['(a) Candidates and annotated dead trees', '(b) Checks', '(c) Result']
axs = [fig.add_axes([0.02 + k * 0.33, 0.07, 0.30, 0.30 * 6.3 / 5.0]) for k in range(3)]
def P(x, y): return x - X0, y - Y0
def rect(ax, g, col, lw=1.4, ls='-'):
    x0, y0, x1, y1 = g.bounds; ax.add_patch(Rectangle(P(x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=lw, ls=ls))
def tag(ax, g, t, col):
    x0, y0, x1, y1 = g.bounds; ax.text(*P(x1, y1), t, color=col, fontsize=6, fontweight='bold', ha='left', va='bottom',
                                       path_effects=[pe.withStroke(linewidth=1.5, foreground='black')])
def crowns(ax, ls='-'):
    for g in lw.geometry:
        for poly in getattr(g, 'geoms', [g]):
            xs, ys = poly.exterior.xy; ax.plot(np.array(xs) - X0, np.array(ys) - Y0, color=CYA, lw=0.9, ls=ls)
for k, ax in enumerate(axs):
    ax.imshow(img, extent=(0, W, 0, W)); ax.set_xlim(0, W); ax.set_ylim(0, W); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titles[k], fontsize=6.2, pad=2, loc='left')
    ax.plot([W - 6, W - 1], [1.2, 1.2], color='white', lw=1.6, path_effects=[pe.withStroke(linewidth=2.6, foreground='black')])
    ax.text(W - 3.5, 2, '5 m', color='white', fontsize=5, ha='center', path_effects=[pe.withStroke(linewidth=1.2, foreground='black')])
crowns(axs[0])
for g in q.geometry: rect(axs[0], g, YEL)
for g, t, d in zip(q.geometry, q.tree_ok, q.dw_ok):
    if not t: rect(axs[1], g, RED); tag(axs[1], g, 'T', RED)
    elif not d: rect(axs[1], g, MAG); tag(axs[1], g, 'D', MAG)
    else: rect(axs[1], g, YEL)
for g, tp in zip(q[q.final].geometry, q[q.final].tp): rect(axs[2], g, YEL if tp else ORA)
for g, f in zip(lw.geometry, lw.found):
    for poly in getattr(g, 'geoms', [g]):
        xs, ys = poly.exterior.xy; axs[2].plot(np.array(xs) - X0, np.array(ys) - Y0, color=CYA, lw=0.9, ls='-' if f else '--')
h = [Line2D([], [], color=CYA, lw=1, label='annotated dead tree' + (' (dashed: missed)' if (~lw.found).any() else '')), Line2D([], [], color=YEL, lw=1.4, label='detection kept; correct in (c)'),
     Line2D([], [], color=RED, lw=1.4, label='T: removed by tree check'), Line2D([], [], color=MAG, lw=1.4, label='D: removed by deadwood check'),
     ] + ([Line2D([], [], color=ORA, lw=1.4, label='false detection in (c)')] if (q.final & ~q.tp).any() else [])
fig.legend(handles=h, loc='lower center', ncol=2, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, -0.01))
for e in ('png', 'pdf'): fig.savefig(OUT / f'figure3_pipeline_effect.{e}', dpi=300, bbox_inches='tight')
print('candidates', len(q), 'tree removed', int((~q.tree_ok).sum()), 'deadwood removed', int((q.tree_ok & ~q.dw_ok).sum()), 'final', int(q.final.sum()), 'correct', int((q.final & q.tp).sum()), 'missed', int((~lw.found).sum()))
