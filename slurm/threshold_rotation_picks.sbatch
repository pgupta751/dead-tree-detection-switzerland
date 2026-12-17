#!/bin/bash
#SBATCH --job-name=dt_thrpick
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=12G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err
# Grounded thresholds: sequential rotation picks (scripts/threshold_rotation_picks.py).
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
python -u scripts/threshold_rotation_picks.py
