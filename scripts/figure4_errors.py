"""Report Figure 4 (advisor feedback: merge old Figs 3 and 4). (a) recall of the final pipeline by annotated crown area,
both validation sets, with the number of annotated crowns per bin (outputs/results_final/recall_by_size.csv).
(b)-(g) examples from outputs/figure_errors/cand.csv (scripts/figure_errors_candidates.py), seed 42 final detections
(outputs/figure_errors/final_s42.gpkg). Env PICK = comma-separated cid:label pairs; W = half window (m).
Each example has its own scale bar; only detections whose centre lies in the window are drawn; no-data pixels are white.
Output: outputs/figures_v2/figure4_errors.{png,pdf}
"""
import os
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from shapely.geometry import box
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
REPO = Path(__file__).resolve().parents[1]; ERR = REPO / 'outputs/figure_errors'; OUT = REPO / 'outputs/figures_v2'
SD = Path('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata')
C = pd.read_csv(ERR / 'cand_report_examples.csv').set_index('cid')  # example locations picked for the report (candidate list of the earlier thresholds), drawn with the current final detections
PICK = [p.split(':', 1) for p in os.environ.get('PICK', '94:Small crown,60:Group of touching crowns,89:Crown in shade,'
                                                      '136:Unclear grey patch,54:Unannotated dead tree,56:Unannotated snag').split(',')]
W = float(os.environ.get('W', 10)); CYA, YEL = '#00e5ff', '#ffd400'

fig = plt.figure(figsize=(6.3, 6.7), dpi=300)
# --- (a) recall by crown area
d = pd.read_csv(REPO / 'outputs/results_final/recall_by_size.csv')
order = ['< 2', '2-5', '5-10', '10-20', '> 20']; lab = ['< 2', '2–5', '5–10', '10–20', '> 20']
ax = fig.add_axes([0.08, 0.75, 0.88, 0.225]); x = np.arange(5); w = 0.38
for i, (s, name, c) in enumerate((('vaud', 'Vaud validation set', '#2a78b5'), ('national', 'National validation set', '#d9822b'))):
    r = d[d.set == s].set_index('size').loc[order]
    ax.bar(x + (i - 0.5) * (w + 0.02), r.recall, w, color=c, label=name)
    for xx, rr, n in zip(x + (i - 0.5) * (w + 0.02), r.recall, r.crowns):
        ax.text(xx, rr + 0.015, f'{rr:.2f}', ha='center', fontsize=5.2, color='#222')
        ax.text(xx, 0.02, f'n={int(n)}', ha='center', va='bottom', fontsize=4.6, color='white', rotation=90)
ax.set_xticks(x, lab); ax.set_xlabel('Annotated crown area (m²)', fontsize=6.2); ax.set_ylabel('Recall', fontsize=6.2)
ax.set_ylim(0, 1.05); ax.tick_params(labelsize=6); ax.spines[['top', 'right']].set_visible(False)
ax.yaxis.grid(True, color='#e5e5e5', lw=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=5.8, frameon=False, loc='upper left'); ax.set_title('(a) Recall by crown area', fontsize=6.6, loc='left', pad=3)

# --- (b)-(g) examples
final = {}
def dets(set_, k):
    if (set_, k) not in final: final[(set_, k)] = gpd.read_file(ERR / 'final_s42.gpkg', layer=f'{set_}_{k}')
    return final[(set_, k)]
for n, (cid, txt) in enumerate(PICK):
    r = C.loc[int(cid)]; k = r.tile
    ax = fig.add_axes([0.02 + (n % 3) * 0.33, 0.355 - (n // 3) * 0.36, 0.30, 0.30 * 6.3 / 6.7])
    if r.set == 'vaud':
        nm = f'swissimage-dop10_2023_{k}_0.1_2056'; e, nn = map(int, k.split('-'))
        L = gpd.read_file(REPO / f'data/export_deadtrees_fully_handlabelled_VD/arbres_secs_entrainement_{e}_{nn}.shp').to_crs(2056)
    else:
        nm = k; L = gpd.read_file(REPO / f'data/reference_sites_luca/{k}.shp').to_crs(2056)
    D = dets(r.set, k); ext = (r.x - W, r.y - W, r.x + W, r.y + W); WB = box(*ext)
    with rasterio.open(SD / f'swissimage10cm/{nm.split("_")[1]}' / f'{nm}.tif') as s:
        im = np.moveaxis(s.read([1, 2, 3], window=from_bounds(*ext, s.transform), boundless=True), 0, -1)
    rgba = np.dstack([im, np.where(im.max(axis=2) == 0, 0, 255).astype(np.uint8)])   # no-data -> transparent (white)
    ax.imshow(rgba, extent=(ext[0], ext[2], ext[1], ext[3]))
    Lw = L[L.geometry.centroid.within(WB.buffer(-2))]   # only crowns centred in the window (no stray edges)
    for g in Lw.geometry:
        for p in getattr(g, 'geoms', [g]):
            xs, ys = p.exterior.xy; ax.plot(xs, ys, color=CYA, lw=0.9)
    Dw = D[D.geometry.centroid.within(box(ext[0] + 0.5, ext[1] + 0.5, ext[2] - 0.5, ext[3] - 0.5))]
    for g in Dw.geometry:
        x0, y0, x1, y1 = g.bounds; ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=YEL, lw=1.1))
    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3]); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_linewidth(0.4)
    ax.set_title(f'({chr(98 + n)}) {txt}', fontsize=6.2, loc='left', pad=2)
    ax.plot([ext[2] - 6, ext[2] - 1], [ext[1] + 1.2] * 2, color='white', lw=1.6, path_effects=[pe.withStroke(linewidth=2.6, foreground='black')])
    ax.text(ext[2] - 3.5, ext[1] + 1.9, '5 m', color='white', fontsize=5, ha='center', va='bottom', path_effects=[pe.withStroke(linewidth=1.2, foreground='black')])
    print(n, cid, r.type, r.set, k, 'labels', len(Lw), 'dets', len(Dw))
# row headers: misses (b-d) and detections scored as false (e-g)
for yy, t in ((0.665, 'Missed dead trees'), (0.315, 'Detections scored as false')):
    fig.text(0.02, yy, t, fontsize=6.8, fontweight='bold', ha='left', va='bottom')
h = [Line2D([], [], color=CYA, lw=1, label='Annotated dead tree'), Rectangle((0, 0), 1, 1, fill=False, ec=YEL, lw=1, label='Detection (final pipeline)')]
fig.legend(handles=h, loc='lower center', ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
for e in ('png', 'pdf'): fig.savefig(OUT / f'figure4_errors.{e}', dpi=300, bbox_inches='tight')
