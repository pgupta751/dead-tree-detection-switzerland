#!/bin/bash
#SBATCH --job-name=dt_natpp
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.err
# National map step 3 (CPU): final pipeline per work unit (scripts/national_postprocess.py). Array like national_detect.sbatch.
set -euo pipefail
NAT=/cluster/project/form/prgupta/data/national; SCR=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
DET=${DET:-${SCR}/national/detections}; OUT=${OUT:-${NAT}/final}
COMMON="--det-dir ${DET} --out ${OUT} --squares ${SQUARES:-${NAT}/squares.csv}"
if [ -n "${UNIT:-}" ]; then python -u scripts/national_postprocess.py --unit ${UNIT} ${COMMON}
else python -u scripts/national_postprocess.py --units ${NAT}/units.csv --task-id ${SLURM_ARRAY_TASK_ID:-0} --num-tasks ${SLURM_ARRAY_TASK_COUNT:-1} ${COMMON}; fi
