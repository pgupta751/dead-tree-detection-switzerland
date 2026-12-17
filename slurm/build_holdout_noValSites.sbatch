#!/bin/bash
#SBATCH --job-name=dt_holdout_noValSites
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Training set without Luca's 9 test tiles, the 1 km tiles of the 12 validation
# sites and the 7 held-out Vaud tiles (100 m buffer). Footprints from
# scripts/export_validation_labels.py; Einari crops are checked against the
# test tiles by image matching as before (no Einari tile lies within 100 m of
# the new tiles).
set -euo pipefail
REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
OUT=/cluster/project/form/prgupta/data/Sihlwald/datasets/DeadTree_Merged_320_noRefSites_noValSites
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
python -u "${REPO}/scripts/build_holdout_dataset.py" \
  --source-dataset /cluster/project/form/prgupta/yixizhou_snapshot/data_Sihlwald/datasets/DeadTree_Merged_320 \
  --reference-dir "${REPO}/data/holdout_tiles_test_and_validation" \
  --flight-raster-dir /nfs/ites-formdata.ethz.ch/mnt/formdata/euler/Dead/raster/01_switzerland \
  --output-dir "${OUT}" \
  --match-csv /cluster/project/form/prgupta/data/Sihlwald/holdout_ref_sites/einari_vs_reference_tiles.csv \
  --match-threshold 0.9 --hold-out-unchecked
python3 -c "import json; r=json.load(open('${OUT}/holdout_report.json')); print(r['held_out_crops'], r['kept_crops'], r['boxes'])"
