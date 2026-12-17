#!/bin/bash
#SBATCH --job-name=dt_natunits
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err
# National map step 1: work units + forest area per km² square (scripts/national_units.py).
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
cd /cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
python -u scripts/national_units.py
