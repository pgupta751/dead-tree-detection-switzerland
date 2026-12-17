#!/bin/bash
#SBATCH --job-name=dt_comb_rot
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=12G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err
# Combined score fitted by rotation on the Vaud validation tiles (scripts/combined_score_rotation.py).
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
python -u scripts/combined_score_rotation.py
