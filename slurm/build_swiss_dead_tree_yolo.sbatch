#!/usr/bin/env bash
#SBATCH --job-name=build_swiss_dead_tree_yolo
#SBATCH --partition=normal.24h
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --chdir=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

set -euo pipefail

export XDG_CACHE_HOME="${TMPDIR:-/tmp}/cache_${SLURM_JOB_ID}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib_${SLURM_JOB_ID}"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR"

module purge
module load eth_proxy
module load stack/2025-06 gcc/12.2.0

source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald

python -u scripts/build_swiss_dead_tree_yolo_portable.py
