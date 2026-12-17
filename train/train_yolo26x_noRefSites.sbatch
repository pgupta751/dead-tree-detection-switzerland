#!/bin/bash
#SBATCH --job-name=dt_train_noRefSites
#SBATCH --time=12:00:00
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=10G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Retrain YOLO26x with yixizhou's formal recipe on DeadTree_Merged_320 minus
# Luca's 9 reference tiles (built by scripts/build_holdout_dataset.py), so
# those tiles can serve as an unseen benchmark.

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
# DATASET=<suffix> selects another hold-out variant, e.g. DATASET=noRefSites_ECA20km
DATASET=${DATASET:-noRefSites}
# DATA=<path to data.yaml> overrides the dataset folder (DATASET then only names the run)
DATA=${DATA:-/cluster/project/form/prgupta/data/Sihlwald/datasets/DeadTree_Merged_320_${DATASET}/data.yaml}
PRETRAINED=${YX_REPO}/pretrained/yolo26x.pt
PROJECT=${SCRATCH_ROOT}/runs
SEED=${SEED:-42}
MODE=${MODE:-formal}  # MODE=smoke sbatch ... runs a 1-epoch check

module purge
module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
# gcc/12.2.0 puts an older libstdc++ on LD_LIBRARY_PATH; matplotlib from the
# env needs the env's newer one (CXXABI_1.3.15), so put the env first.
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}

# train_yolo26x.py points Ultralytics' weights_dir at the pretrained model's
# folder; copy the model so that folder is our own and writable.
mkdir -p "${SCRATCH_ROOT}/pretrained" "${PROJECT}" "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg"
cp -n "${PRETRAINED}" "${SCRATCH_ROOT}/pretrained/yolo26x.pt"
# INIT=<weights.pt> starts from another model (e.g. one pretrained on TreeFinder) instead of COCO yolo26x
MODEL=${SCRATCH_ROOT}/pretrained/yolo26x.pt
# SIZE=n|s|m|l starts from that COCO-pretrained YOLO26 instead of x (downloaded once); AUG=sperber see train_yolo26x.py
SIZE=${SIZE:-x}
AUG=${AUG:-yixizhou}
if [ "${SIZE}" != x ]; then
  MODEL=${SCRATCH_ROOT}/pretrained/yolo26${SIZE}.pt
  if [ ! -f "${MODEL}" ]; then
    module load eth_proxy
    (cd "${SCRATCH_ROOT}/pretrained" && python -c "from ultralytics import YOLO; YOLO('yolo26${SIZE}.pt')")
  fi
fi
if [ -n "${INIT:-}" ]; then MODEL=${SCRATCH_ROOT}/pretrained/init_${SLURM_JOB_ID}.pt; cp "${INIT}" "${MODEL}"; fi
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib
export XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_train_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u "${REPO}/train/train_yolo26x.py" \
  --mode "${MODE}" \
  --data "${DATA}" \
  --model "${MODEL}" \
  --project "${PROJECT}" \
  --name "yolo26${SIZE}_seed${SEED}_${DATASET}$([ "${AUG}" != yixizhou ] && echo _aug${AUG})_${MODE}_${SLURM_JOB_ID}" \
  --aug "${AUG}" \
  --imgsz "${IMGSZ:-320}" \
  $([ -n "${BATCH:-}" ] && echo --batch "${BATCH}") \
  --seed "${SEED}" \
  --device 0
