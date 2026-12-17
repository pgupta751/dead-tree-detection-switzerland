"""Rescore all experiments that still have predictions with the CURRENT pipeline and scoring, for the report's summary table.

Pipeline: tree >= 0.2, DTE-aerial v1.1 deadwood, two tiers (conf >= 0.45 & share >= 0.1; 0.2-0.45 & share >= 0.4),
overlap clean-up 0.8. Scoring as scripts/combined_score_rotation.py (forest only, centre in crown, one-to-one,
region mean). Reported per experiment and seed: F1 with the fixed current settings, and the best F1 over a small grid of
settings on the same tiles (tier boundary 0.3/0.4/0.45/0.5/0.6 x second-tier share 0.2/0.3/0.4), applied equally to the
baselines, so that detectors with other confidence calibration are not penalised.
Training-data and detector experiments are compared with the baseline trained on the same data split:
  noRefSites models (Vaud validation tiles were in training) -> national validation set only;
  noValSites models -> national and Vaud validation sets.
Post-processing experiments use the baseline detections of both sets (3 seeds) and add one filter to the pipeline.
Output: outputs/experiments_rescored/{per_seed.csv, summary.csv}.
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / 'inference'))
src = open(REPO / 'scripts/combined_score_rotation.py').read().split("\nRULES = {")[0]
cs = {'__file__': str(REPO / 'scripts/combined_score_rotation.py')}; exec(compile(src, 'cs', 'exec'), cs)
features, counts, f1, SCR = cs['features'], cs['counts'], cs['f1'], cs['SCR']
ARC = Path('/cluster/project/form/prgupta/data/Sihlwald/predictions_archive'); cs['DW'] = ARC / 'deadwood/deeptrees_b3_v11'
RE = REPO / 'outputs/reference_sites_eval'; OUT = REPO / 'outputs/experiments_rescored'; OUT.mkdir(parents=True, exist_ok=True)
VHM = rasterio.open('/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/canopyheightmodels/vhm_lidar_2025/landesforstinventar-vegetationshoehenmodell_lidar_2025_2056.tif')
TLM = '/cluster/project/form/prgupta/data/swisstlm3d/SWISSTLM3D_2026_LV95_LN02.gpkg'
ROCK = {'Fels', 'Fels locker', 'Lockergestein', 'Lockergestein locker', 'Felsbloecke', 'Felsbloecke locker'}
GRID = list(itertools.product([0.3, 0.4, 0.45, 0.5, 0.6], [0.2, 0.3, 0.4]))
sp = pd.read_csv(REPO / 'data/validation_tiles/vd_fully_labelled_split.csv'); VT = list(sp[sp.role == 'validation'].tile)
LU = sorted(p.stem for p in (REPO / 'data/reference_sites_luca').glob('*.shp'))
S3 = ('s42', 's1', 's2')


def rule(p, cb=0.45, t2=0.3, extra=None):
    k = (p.tree >= 0.2) & (((p.score >= cb) & (p.share >= 0.1)) | ((p.score >= 0.2) & (p.score < cb) & (p.share >= t2)))
    return (k & extra).to_numpy() if extra is not None else k.to_numpy()


def units(set_, folder):
    out = []
    for k in (VT if set_ == 'vaud' else LU):
        img = f'swissimage-dop10_2023_{k}_0.1_2056' if set_ == 'vaud' else k
        f = Path(folder) / f'{img}_predictions.gpkg'
        if not f.exists(): raise FileNotFoundError(f)
        out.append(features(set_, k, f))
    return out


def score(us, seed, extra_fn=None):
    fixed = f1([dict(counts(u, rule(u['pr'], extra=extra_fn(u) if extra_fn else None), u['pr'].score.to_numpy()), seed=seed) for u in us])
    best = max(f1([dict(counts(u, rule(u['pr'], cb, t2), u['pr'].score.to_numpy()), seed=seed) for u in us]).f1 for cb, t2 in GRID) if extra_fn is None else np.nan
    return dict(f1=fixed.f1, precision=fixed.precision, recall=fixed.recall, count=fixed.count_ratio, f1_best_grid=best)


# ---- training-data and detector experiments: (group, name, split, {seed: folder}) ----
nr = {'s42': RE / 'noRefSites_unseen_sites', 's1': RE / 'baseline_s1', 's2': RE / 'baseline_s2'}
nv_nat = {s: RE / f'noValSites_{s}' for s in S3}
nv_vd = {s: ARC / f'predictions_vd/noValSites_{s}' for s in S3}
three = lambda lab: {s: RE / f'{lab}_{s}' for s in S3}
one = lambda lab: {'s42': RE / lab}
EXP = [('Baseline', 'Baseline (all training data except national set)', 'national', nr),
       ('Training data', 'Living crowns as class', 'national', three('living_labelled')),
       ('Training data', 'Living crowns as background', 'national', three('living_unlabelled')),
       ('Training data', 'Stressed crowns as class', 'national', three('heavyclass')),
       ('Training data', 'Stressed crowns as dead', 'national', three('heavydead')),
       ('Training data', 'Without white-object negatives', 'national', three('noWhite')),
       ('Training data', 'Label cleaning: remove chips', 'national', one('lcclean_s42')),
       ('Training data', 'Label cleaning: mask', 'national', one('lcmasked_s42')),
       ('Training data', 'TreeFinder (US) mixed in', 'national', one('treefinder_mixed_s42')),
       ('Training data', 'TreeFinder pretraining + fine-tuning', 'national', one('treefinder_pretrain_s42')),
       ('Training data', 'TreeFinder, original colours', 'national', one('treefinder_rawcolour_s42')),
       ('Training data', 'Polish data, fine-tuning', 'national', one('poland_ft_s42')),
       ('Training data', 'Larger chips (640 px)', 'national', one('chips640_s42')),
       ('Training data', 'Double resolution (5 cm)', 'national', one('up2_s42')),
       ('Detector', 'YOLO26x, Sperber augmentation', 'national', one('sperber_rot90_yolo26x_s42')),
       ('Detector', 'YOLO26m, Sperber augmentation', 'national', one('sperber_rot90_yolo26m_s42')),
       ('Detector', 'DINOv3 ViT-H+ (tree-detector init)', 'national', one('dinov3_treedet')),
       ('Detector', 'DINOv3 ViT-H+ (tree-detector init), 5 cm', 'national', one('dinov3_r2_treedet_005_low_best')),
       ('Detector', 'DINOv3 ViT-B (SWISSIMAGE MAE)', 'national', one('dinov3_swissmae')),
       ('Detector', 'DINOv3 ViT-B (SWISSIMAGE MAE), 5 cm', 'national', one('dinov3_r2_swissmae_005_low_best')),
       ('Baseline', 'Baseline (without Vaud validation tiles)', 'national', nv_nat),
       ('Baseline', 'Baseline (without Vaud validation tiles)', 'vaud', nv_vd),
       ('Training data', 'Hard negatives', 'national', three('hardneg')),
       ('Training data', 'Hard negatives', 'vaud', {s: ARC / f'predictions_vd/hardneg_{s}' for s in S3}),
       ('Training data', 'Pseudo-labels (precision 0.9)', 'national', {'s42': ARC / 'pseudo_labels/luca_pl90'}),
       ('Training data', 'Pseudo-labels (precision 0.9)', 'vaud', {'s42': ARC / 'pseudo_labels/vd_pl90'}),
       ('Training data', 'Pseudo-labels (precision 0.8)', 'national', {'s42': ARC / 'pseudo_labels/luca_pl80'}),
       ('Training data', 'Pseudo-labels (precision 0.8)', 'vaud', {'s42': ARC / 'pseudo_labels/vd_pl80'}),
       ('Training data', 'Bavarian data (Sperber et al.)', 'national', {s: ARC / f'bavaria/luca_bav_{s}' for s in S3}),
       ('Training data', 'Bavarian data (Sperber et al.)', 'vaud', {s: ARC / f'bavaria/vd_bav_{s}' for s in S3})]
rows = []
for grp, name, st, folders in EXP:
    for s, d in folders.items():
        try:
            r = score(units(st, d), s)
        except FileNotFoundError as e:
            print('MISSING', name, st, s, e, flush=True); continue
        rows.append(dict(group=grp, experiment=name, set=st, split='noValSites' if (st == 'vaud' or 'Vaud' in name or name in
                    ('Hard negatives', 'Pseudo-labels (precision 0.9)', 'Pseudo-labels (precision 0.8)', 'Bavarian data (Sperber et al.)')) else 'noRefSites', seed=s, **r))
        print(name, st, s, round(r['f1'], 3), flush=True)


# ---- post-processing experiments: one extra filter on the baseline detections ----
def p90(g, q):
    d = VHM.read(1, window=from_bounds(*g.bounds, VHM.transform), boundless=True, fill_value=np.nan).astype(float)
    if VHM.nodata is not None: d[d == VHM.nodata] = np.nan
    return np.nanpercentile(d, q) if np.isfinite(d).any() else np.nan


def centre_max(g):
    c = g.centroid; d = VHM.read(1, window=from_bounds(c.x - 0.5, c.y - 0.5, c.x + 0.5, c.y + 0.5, VHM.transform), boundless=True, fill_value=np.nan).astype(float)
    if VHM.nodata is not None: d[d == VHM.nodata] = np.nan
    return np.nanmax(d) if np.isfinite(d).any() else np.nan


def add_aux(u):
    p = u['pr']; m = p.score >= 0.2
    p['h_p90'] = [p90(g, 90) if k else np.nan for g, k in zip(p.geometry, m)]
    p['h_max'] = [p90(g, 100) if k else np.nan for g, k in zip(p.geometry, m)]
    p['h_c'] = [centre_max(g) if k else np.nan for g, k in zip(p.geometry, m)]
    b = p.total_bounds
    bb = gpd.read_file(TLM, layer='tlm_bb_bodenbedeckung', bbox=tuple(b)); bb = bb.set_crs(2056, allow_override=True) if bb.crs is None else bb.to_crs(2056)
    rk = bb[bb.objektart.isin(ROCK)].geometry
    p['rock'] = p.geometry.centroid.within(rk.union_all()) if len(rk) else False


PP = {'Height: box p90 > 1 m': lambda u: ~(u['pr'].h_p90 <= 1), 'Height: centre >= 2 m': lambda u: ~(u['pr'].h_c < 2),
      'Height: box max >= 2 m': lambda u: ~(u['pr'].h_max < 2), 'Height: centre >= 5 m': lambda u: ~(u['pr'].h_c < 5),
      'Land cover: not on rock or scree': lambda u: ~u['pr'].rock.astype(bool)}
for st, folders in (('vaud', nv_vd), ('national', nr)):
    for s, d in folders.items():
        us = units(st, d)
        for u in us: add_aux(u)
        for name, fn in PP.items():
            r = score(us, s, fn); rows.append(dict(group='Post-processing', experiment=name, set=st, split='noValSites' if st == 'vaud' else 'noRefSites', seed=s, **r))
        # rule variants of the deadwood check
        for name, kw in (('Second tier from confidence 0.10', dict(fl=0.10)), ('Second tier from confidence 0.15', dict(fl=0.15)),
                         ('Confident detections (>= 0.8) exempt from deadwood check', dict(ex=0.8))):
            res = []
            for u in us:
                p = u['pr']; k = rule(p)
                if 'fl' in kw: k = k | ((p.tree >= 0.2) & (p.score >= kw['fl']) & (p.score < 0.45) & (p.share >= 0.4)).to_numpy()
                if 'ex' in kw: k = k | ((p.tree >= 0.2) & (p.score >= kw['ex'])).to_numpy()
                res.append(dict(counts(u, k, p.score.to_numpy()), seed=s))
            v = f1(res); rows.append(dict(group='Post-processing', experiment=name, set=st, split='noValSites' if st == 'vaud' else 'noRefSites', seed=s,
                                          f1=v.f1, precision=v.precision, recall=v.recall, count=v.count_ratio, f1_best_grid=np.nan))
        print('post-processing', st, s, flush=True)
R = pd.DataFrame(rows); R.round(4).to_csv(OUT / 'per_seed.csv', index=False)
# summary: mean/range over seeds, difference to the matching baseline (same split, same set, same seeds)
out = []
for (grp, name, st, split), g in R.groupby(['group', 'experiment', 'set', 'split'], sort=False):
    base_name = 'Baseline (all training data except national set)' if split == 'noRefSites' else 'Baseline (without Vaud validation tiles)'
    b = R[(R.experiment == base_name) & (R.set == st) & R.seed.isin(g.seed)]
    out.append(dict(group=grp, experiment=name, set=st, split=split, seeds=len(g), f1=g.f1.mean(), f1_min=g.f1.min(), f1_max=g.f1.max(),
                    precision=g.precision.mean(), recall=g.recall.mean(), count=g['count'].mean(), diff_to_baseline=g.f1.mean() - b.f1.mean(),
                    f1_best_grid=g.f1_best_grid.mean(), diff_best_grid=g.f1_best_grid.mean() - b.f1_best_grid.mean()))
O = pd.DataFrame(out).round(3); O.to_csv(OUT / 'summary.csv', index=False); pd.set_option('display.width', 250); print(O.to_string(index=False))
