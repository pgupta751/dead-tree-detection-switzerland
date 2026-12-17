#!/bin/bash
#SBATCH --job-name=dt_dwgrid
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --array=0-2
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.err
# Same full rule grid (tier boundary, floor, two deadwood cut-offs, tree check) for each deadwood model (scripts/deadwood_full_grid.py).
# 0 = old B5 p>0.5, 1 = new DTE-aerial v1.0 (from Luca, argmax), 2 = v1.1 (HF, argmax), 3/4 = v1.0 p>0.3/0.5,
# 5/6 = v1.1 p>0.3/0.5 (inference/run_deeptrees_prob.py), 7 = old B5 p>0.3. Submit each after its masks exist.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} PYTHONUNBUFFERED=1
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
D=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald/deadwood_tree_boxes
NAMES=(old new_v1.0 new_v1.1 new_v1.0_p03 new_v1.0_p05 new_v1.1_p03 new_v1.1_p05 old_p03)
DIRS=(${D}/deadwood_p05 ${D}/deeptrees_b3 ${D}/deeptrees_b3_v11 ${D}/deeptrees_b3_p03 ${D}/deeptrees_b3_p05 ${D}/deeptrees_b3_v11_p03 ${D}/deeptrees_b3_v11_p05 ${D}/deadwood_p03)
python -u scripts/deadwood_full_grid.py ${NAMES[$SLURM_ARRAY_TASK_ID]} ${DIRS[$SLURM_ARRAY_TASK_ID]}
