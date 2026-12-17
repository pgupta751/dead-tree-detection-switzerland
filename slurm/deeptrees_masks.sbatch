#!/bin/bash
#SBATCH --job-name=dt_deeptrees
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err
# Luca's new combined SegFormer-B3 (deadwood + tree cover) on the 21 Vaud tiles (2023) and Luca's 9 tiles,
# same images as slurm/deadwood_tree_boxes.sbatch (inference/run_deeptrees_model.py).
set -euo pipefail
REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
SCR=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
SD=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata
export PYTHONUNBUFFERED=1 TORCH_HOME=${SCR}/cache/torch MPLCONFIGDIR=${SCR}/cache/matplotlib XDG_CACHE_HOME=${SCR}/cache/xdg HF_HOME=${SCR}/cache/hf
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
cd "${REPO}"
VD=$(awk -F, 'NR>1 {print "swissimage-dop10_2023_"$1"_0.1_2056"}' data/validation_tiles/vd_fully_labelled_split.csv)
LU=$(ls data/reference_sites_luca/*.shp | xargs -n1 basename | sed 's/\.shp$//')
IMGS=()
for n in ${VD}; do IMGS+=("${SD}/swissimage10cm/2023/${n}.tif"); done
for n in ${LU}; do y=$(echo ${n} | cut -d_ -f2); IMGS+=("${SD}/swissimage10cm/${y}/${n}.tif"); done
/cluster/project/form/prgupta/envs/deeptrees/bin/python -u inference/run_deeptrees_model.py --images "${IMGS[@]}" --output-dir ${SCR}/deadwood_tree_boxes/deeptrees_b3${OUT_SUFFIX:-} ${WEIGHTS:+--weights ${WEIGHTS}}
echo done
