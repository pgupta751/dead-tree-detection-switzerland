"""Report Figure 2 (advisor feedback): workflow of the whole study, data -> detector training -> sliced inference ->
checks -> evaluation (R1, R2) and nationwide map (R3). The two independent models used by the checks enter from above.
Output: outputs/figures_v2/figure2_workflow.{png,pdf} (16 cm wide).
"""
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
REPO = Path(__file__).resolve().parents[1]; OUT = REPO / 'outputs/figures_v2'
INK, MUTED, EDGE = '#222', '#555', '#8a8a8a'
FILL = {'data': '#f2f2f2', 'step': '#ffffff', 'check': '#e3efe3', 'model': '#eaf1f7', 'out': '#fbf3dc'}

fig = plt.figure(figsize=(6.3, 3.0), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(3, 51); ax.axis('off')

def node(x, y, w, h, title, lines, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=FILL[kind], ec=EDGE, lw=0.6))
    ax.text(x + 1.2, y + h - 1.3, title, fontsize=6.2, fontweight='bold', color=INK, va='top')
    ax.text(x + 1.2, y + h - 4.6, '\n'.join(lines), fontsize=5.1, color=MUTED, va='top', linespacing=1.35)
    return x, y, w, h

def arrow(p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6, lw=0.8, color=INK, shrinkA=0, shrinkB=0, **kw))

# main chain
d = node(0.5, 19, 18.5, 16, 'Training data', ['SWISSIMAGE 10 cm RGB', '(2017–2023), 320 px chips', '22,693 annotated', 'dead trees'], 'data')
d2 = node(0.5, 4, 18.5, 12.5, 'Images to predict', ['SWISSIMAGE 10 cm RGB', 'validation sets (held out):', 'Vaud 7, national 9 tiles', 'map: all forest (2018–2025)'], 'data')
t = node(22, 19, 16, 16, 'Detector training', ['YOLO26x detector', '320 px image chips'], 'step')
s = node(22, 4, 16, 12.5, 'Detection', ['YOLO26x run on 320 px', 'slices (sliced inference,', 'SAHI), overlap 0.4', 'confidence ≥ 0.1'], 'step')
c = node(41, 4, 24, 31, 'Checks on each candidate', [], 'check')
for k, (txt, sub, y) in enumerate(zip(['1  Centre in forest', '2  Tree check', '3  Deadwood check', '4  Overlap clean-up'],
                                      ['swissTLM3D forest mask', 'TreeFlow crown score ≥ 0.2', 'DTE-aerial deadwood share', 'drop boxes inside another'],
                                      [26.2, 19.5, 12.8, 6.1])):
    ax.add_patch(FancyBboxPatch((43, y), 20, 5.2, boxstyle='round,pad=0,rounding_size=0.8', fc='white', ec=EDGE, lw=0.5))
    ax.text(44, y + 3.5, txt, fontsize=5.4, color=INK, va='center'); ax.text(46.3, y + 1.5, sub, fontsize=4.7, color=MUTED, va='center')
    if k < 3: arrow((53, y), (53, y - 1.5))
# independent models feeding the checks
m = node(41, 39.5, 24, 10.5, 'Independent models', ['pretrained, used as is', 'TreeFlow: tree crowns → check 2', 'DTE-aerial: deadwood → check 3'], 'model')
arrow((53, 39.5), (53, 35))
# outputs
e = node(69, 19, 30.5, 16, 'Evaluation (R1, R2)', ['Validation sets, centre-in-crown', 'one-to-one matching', 'precision, recall, F1, count ratio', 'data and model variants (Supplement)'], 'out')
n = node(69, 4, 30.5, 12.5, 'Nationwide map (R3)', ['31,004 mapped 1 km squares', 'dead trees per ha of forest', 'per biogeographic region'], 'out')
# arrows of the main chain
arrow((19, 27), (22, 27))                    # training data -> training
arrow((30, 19), (30, 16.5))                  # training -> inference
arrow((19, 10), (22, 10))                    # images to predict -> inference
arrow((38, 10), (41, 10))                    # inference -> checks
arrow((65, 20), (69, 25)); arrow((65, 12), (69, 10))
fig.savefig(OUT / 'figure2_workflow.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT / 'figure2_workflow.pdf', bbox_inches='tight', pad_inches=0.02)
