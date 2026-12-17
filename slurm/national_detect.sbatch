#!/bin/bash
#SBATCH --job-name=dt_natdet
#SBATCH --time=24:00:00
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.err
# National map step 2 (GPU): detection per work unit, tiles staged to node-local $TMPDIR (inference/national_detect.py).
# Array: sbatch --array=0-(N-1) slurm/national_detect.sbatch  (N = number of tasks; each task takes every N-th unit)
# Smoke: UNIT=2610_1110_2023 SQUARES=.../squares_smoke.csv sbatch slurm/national_detect.sbatch
# Both GPU types: split the array, e.g. OFFSET=0 NUM_TASKS=32 sbatch --array=0-15 ...; OFFSET=16 NUM_TASKS=32 sbatch --gpus=rtx_pro_6000:1 --array=0-15 ...
set -euo pipefail
NAT=/cluster/project/form/prgupta/data/national; SCR=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
M=/cluster/project/form/prgupta/data/Sihlwald/models
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1 MPLCONFIGDIR=${SCR}/cache/matplotlib XDG_CACHE_HOME=${SCR}/cache/xdg YOLO_CONFIG_DIR=${SCR}/cache/yolo_cfg_nat_${SLURM_JOB_ID}
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
W=$(ls -d ${M}/yolo26x_seed42_noRefSites_formal_*/weights/best.pt | head -1)
OUT=${OUT:-${SCR}/national/detections}
COMMON="--squares ${SQUARES:-${NAT}/squares.csv} --weights ${W} --best-params ${NAT}/config/sahi_params.json --out ${OUT}"
if [ -n "${UNIT:-}" ]; then python -u inference/national_detect.py --unit ${UNIT} ${COMMON}
else python -u inference/national_detect.py --units ${NAT}/units.csv --task-id $((SLURM_ARRAY_TASK_ID + ${OFFSET:-0})) --num-tasks ${NUM_TASKS:-${SLURM_ARRAY_TASK_COUNT}} ${COMMON}; fi
