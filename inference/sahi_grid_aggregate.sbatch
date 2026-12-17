#!/bin/bash
#SBATCH --job-name=dt_sahi_merge
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
OUTPUT_DIR=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald/sahi_grid/yolo26x_seed42_three_areas

module purge
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald

python -u "${REPO}/inference/sahi_grid_search.py" aggregate --output-dir "${OUTPUT_DIR}"
