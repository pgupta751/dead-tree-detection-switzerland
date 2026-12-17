# Detecting individual standing dead trees across Switzerland

Code for detecting individual standing dead trees in 10 cm aerial RGB orthophotos (SWISSIMAGE) and for the nationwide map of standing dead trees in Swiss forests.

Trained models, detections on the validation tiles and the nationwide map: https://doi.org/10.5281/zenodo.25303199

## Pipeline

1. **Detection.** A YOLO26x detector, trained on 320 px chips, runs on 320 px slices of the orthophoto with SAHI. Settings: overlap 0.4, GREEDYNMM merging (IOS 0.7), confidence ≥ 0.1. They are stored in `config/sahi_params.json`.
2. **Forest mask.** Keep detections whose centre lies in swissTLM3D forest.
3. **Tree check.** Keep detections that overlap a tree crown from the TreeFlow tree detector with score ≥ 0.2.
4. **Deadwood check.** Uses DTE-aerial deadwood polygons (Sharma et al., 2026). Keep a detection if either holds:
   - confidence ≥ 0.45 and deadwood share ≥ 0.10;
   - 0.2 ≤ confidence < 0.45 and deadwood share ≥ 0.4.
5. **Overlap clean-up.** Of two detections that overlap by ≥ 0.8, keep one.

## Repository structure

```text
config/     SAHI settings used for all results
env/        conda environment (create_env.sh, exact package lists)
train/      detector training
inference/  sliced detection, deadwood model, scoring
scripts/    training data, threshold selection, evaluation, nationwide map, figures and tables
slurm/      Slurm jobs; each records how a step was run
```

## Scripts by step

| Step | Scripts |
|---|---|
| Training data | `prepare_einari_dataset.py`, `build_swiss_dead_tree_yolo_portable.py`, `crop_dead_tree_dataset_to_320.py`, `make_yolo_negative_dataset.py`, `merge_dead_tree_datasets.py`, `build_holdout_dataset.py` (removes validation tiles + 100 m buffer) |
| Training | `train/train_yolo26x.py`, `train/train_yolo26x_noRefSites.sbatch` |
| Validation sites | `select_validation_sites.py` |
| Detection on validation tiles | `inference/external_poland.py` (Vaud), `inference/evaluate_reference_sites.py` (national) |
| Deadwood masks | `inference/run_deeptrees_model.py` (DTE-aerial), `slurm/deeptrees_masks.sbatch` |
| Scoring and threshold selection | `combined_score_rotation.py` (shared functions), `threshold_rotation_picks.py` (leave-one-tile-out), `baseline_tuned.py`, `baseline_pipeline_score.py`, `full_pipeline_rotation.py` |
| Results | `results_final.py` (Table 4, Section 3.4), `rescore_experiments.py` and `final_tests.py` (Table 3, Table S1), `tree_check_effect.py`, `equal_threshold_check.py` (Table S8), `two_tier_check.py`, `deadwood_full_grid.py` (Table S5), `national_inputs_check*.py` (Table S7), `build_supplement_tables.py` |
| Nationwide map | `national_units.py` → `inference/national_detect.py` → `slurm/national_treeflow.sbatch` → `national_postprocess.py` → `national_aggregate.py` (Table 5, Figure 5) |
| Figures | `figure_study_area.py` (Fig. 1), `figure2_workflow.py` (Fig. 2), `figure3_pipeline_effect.py` (Fig. 3), `figure_errors_candidates.py` + `figure4_errors.py` (Fig. 4) |

## Requirements

- Python 3.13, ultralytics 8.4.104, sahi 0.12.2, torch 2.11.0, geopandas, rasterio, pyogrio. Build with `env/create_env.sh`; exact versions are in `env/`.
- The deadwood step needs transformers 4.46.3 and the DTE-aerial model (Hugging Face).
- The TreeFlow tree detector (F. Hammer) is not public. The tree check needs its crowns.

## Data

- SWISSIMAGE and swissTLM3D: swisstopo.
- Biogeographic regions: opendata.swiss.
- Training annotations (Beloiu et al., 2026), validation annotations and the nationwide tree crown and deadwood runs: available from their authors on request.

## Paths

The scripts were run on the ETH Euler cluster and use absolute paths. To run them elsewhere, replace these roots:

| Path | Contents |
|---|---|
| `/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald` | this repository |
| `/cluster/project/form/prgupta/data` | training datasets, predictions, nationwide inputs |
| `/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald` | caches and intermediate files |
| `/cluster/project/form/prgupta/envs`, `.../tools` | conda environments, uv |
| `/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata` | SWISSIMAGE, swissTLM3D forest mask, canopy height models |
| `/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection` | TreeFlow model and nationwide tree crowns |
| `/cluster/project/form/prgupta/treedetection` | TreeFlow code |
| `/cluster/project/form/prgupta/Deeptrees` | DTE-aerial inference code |
| `/cluster/project/form/prgupta/yixizhou_snapshot` | earlier Sihlwald data and SAHI settings |

## Licence

MIT (see `LICENSE`). The detector is built on Ultralytics YOLO, which is licensed under AGPL-3.0.
