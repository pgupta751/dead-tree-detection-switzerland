#!/bin/bash
#SBATCH --job-name=dt_sahi_grid
#SBATCH --time=08:00:00
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --array=0-7
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.err

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
WEIGHTS=${YX_REPO}/runs/yolo26x_seed42_aug_1pro6000_8224756/weights/best.pt
OUTPUT_DIR=${SCRATCH_ROOT}/sahi_grid/yolo26x_seed42_three_areas

module purge
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald

mkdir -p "${OUTPUT_DIR}" "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg"
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib
export XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_sahi_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export PYTHONUNBUFFERED=1

python -u "${REPO}/inference/sahi_grid_search.py" grid \
  --weights "${WEIGHTS}" \
  --data-dir "${REPO}/data/Three_Test_Areas" \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 8 \
  --batch-size 16
