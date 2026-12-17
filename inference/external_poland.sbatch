#!/bin/bash
#SBATCH --job-name=dt_poland
#SBATCH --time=06:00:00
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Current pipeline on the fully labelled Polish dataset (external check):
# images upsampled 25 -> 10 cm, the 3 baseline seeds (noRefSites, seeds
# 42/1/2) with SAHI, the TreeFlow tree detector (RUN_ID, eager, one process per
# image), then scoring with and without the tree filter. No forest/height
# filter (no georeference). Writes outputs/external_poland/tree_filter_<RUN_ID>*.csv.

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
TREEFLOW_REPO=/cluster/project/form/prgupta/treedetection
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
MODELS=/cluster/project/form/prgupta/data/Sihlwald/models
DATASET=/cluster/project/form/prgupta/data/external/poland_dead_trees
RUN_ID=${RUN_ID:-hplus_chain_1024_all_v1}
IMAGES=${SCRATCH_ROOT}/external_poland/images_10cm
PREDS=${SCRATCH_ROOT}/external_poland/predictions
TREES=${SCRATCH_ROOT}/external_poland/trees_${RUN_ID}
declare -A WEIGHTS=(
  [baseline_s42]=${MODELS}/yolo26x_seed42_noRefSites_formal_16267152/weights/best.pt
  [baseline_s1]=${MODELS}/yolo26x_seed1_noRefSites_formal_17513686/weights/best.pt
  [baseline_s2]=${MODELS}/yolo26x_seed2_noRefSites_formal_17513696/weights/best.pt
)

module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
mkdir -p "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg"
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib
export XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_poland_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

[ -f "${IMAGES}/images.csv" ] || python -u "${REPO}/inference/external_poland.py" prepare \
  --dataset "${DATASET}" --output-dir "${IMAGES}"

for model in "${!WEIGHTS[@]}"; do
  python -u "${REPO}/inference/external_poland.py" detect --image-dir "${IMAGES}" \
    --weights "${WEIGHTS[${model}]}" \
    --best-params "${YX_REPO}/sahi_grid/yolo26x_seed42_three_areas/best_params.json" \
    --output-dir "${PREDS}/${model}"
done
conda deactivate

module load eth_proxy
export PATH=/cluster/project/form/prgupta/tools/uvpkg/bin:${PATH}
export UV_CACHE_DIR=/cluster/scratch/prgupta/uv_cache
export UV_PROJECT_ENVIRONMENT=/cluster/project/form/prgupta/envs/treeflow
export UV_PYTHON_INSTALL_DIR=/cluster/project/form/prgupta/tools/uv_python
export HF_HOME=${SCRATCH_ROOT}/cache/hf
export TREEFLOW_ROOT=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection/models/treeflow  # moved 2026-11-17 (euler/MOVED_FOLDERS.md)
cd "${TREEFLOW_REPO}"
for tif in "${IMAGES}"/*.tif; do
  out="${TREES}/$(basename "${tif}" .tif)"
  [ -f "${out}/detections.gpkg" ] && continue
  uv run --frozen --no-sync --extra train treeflow detection predict "${RUN_ID}" \
    --tif "${tif}" --out "${out}" \
    --gsd 0.10 --crown-max-m 12.8 --score-threshold 0.20 \
    --batch-size 8 --num-workers 0 --no-compile
done

conda activate sihlwald
python -u "${REPO}/inference/external_poland.py" score --image-dir "${IMAGES}" \
  --pred-dir "${PREDS}"/baseline_s42 "${PREDS}"/baseline_s1 "${PREDS}"/baseline_s2 \
  --tree-dir "${TREES}" \
  --output-csv "${REPO}/outputs/external_poland/tree_filter_${RUN_ID}.csv"
