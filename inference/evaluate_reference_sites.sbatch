#!/bin/bash
#SBATCH --job-name=dt_eval_refsites
#SBATCH --time=02:00:00
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Score a model on Luca's 9 fully labelled SWISSIMAGE reference tiles.
# Usage: WEIGHTS=/path/best.pt LABEL=name sbatch inference/evaluate_reference_sites.sbatch
# Multi-class models: EXTRA_ARGS="--keep-class 0 [--per-class-merge]"

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
BEST_PARAMS=${BEST_PARAMS:-${YX_REPO}/sahi_grid/yolo26x_seed42_three_areas/best_params.json}
TILE_ROOT=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/swissimage10cm
: "${WEIGHTS:?set WEIGHTS}" "${LABEL:?set LABEL}"
OUTPUT_DIR=${REPO}/outputs/reference_sites_eval/${LABEL}

module purge
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}

mkdir -p "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg"
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib
export XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_eval_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

python -u "${REPO}/inference/evaluate_reference_sites.py" \
  --weights "${WEIGHTS}" \
  --best-params "${BEST_PARAMS}" \
  --reference-dir "${REPO}/data/reference_sites_luca" \
  --tile-root "${TILE_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --label "${LABEL}" \
  --device cuda:0 ${EXTRA_ARGS:-}

# SCORE=1 also runs the location/count scoring with the pipeline filters and
# the per-region summary (inference/score_reference_locations.py).
if [ "${SCORE:-0}" = "1" ]; then
  SWISSDATA=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata
  python -u "${REPO}/inference/score_reference_locations.py" \
    --eval-dir "${OUTPUT_DIR}" \
    --reference-dir "${REPO}/data/reference_sites_luca" \
    --output-dir "${OUTPUT_DIR}/locations_forest_vhm1" \
    --forest "${SWISSDATA}/masks/forest_mask/swisstlm3d_forest_latest.gpkg" \
    --vhm "${SWISSDATA}/canopyheightmodels/vhm_lidar_2025/landesforstinventar-vegetationshoehenmodell_lidar_2025_2056.tif" \
    --regions "${REPO}/data/reference_sites_luca/site_regions.csv"
fi
