#!/bin/bash
#SBATCH --job-name=dt_score_validation
#SBATCH --time=06:00:00
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Validation scoring of a model set trained without test + validation areas
# (TAG = training-set suffix, default noRefSites_noValSites = baseline; seeds
# 42/1/2, weights in ${MODELS}/yolo26x_seed<S>_<TAG>_formal_<job>): SAHI on the 12 reviewed sites and the
# 7 held-out Vaud tiles, TreeFlow crowns on the Vaud tiles (the sites' crowns
# exist from prepare_validation_labelling.sbatch), then
# inference/score_validation.py for every height / tree / confidence variant.
# Results: outputs/validation_scores/<TAG>/.
set -euo pipefail
REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
TREEFLOW_REPO=/cluster/project/form/prgupta/treedetection
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
MODELS=/cluster/project/form/prgupta/data/Sihlwald/models
SWISSDATA=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata
FOREST=${SWISSDATA}/masks/forest_mask/swisstlm3d_forest_latest.gpkg
VHM=${SWISSDATA}/canopyheightmodels/vhm_lidar_2025/landesforstinventar-vegetationshoehenmodell_lidar_2025_2056.tif
WORK=${SCRATCH_ROOT}/validation_eval
SITE_TREES=${SCRATCH_ROOT}/validation_sites/trees_hplus_chain_1024_all_v1
VD_TREES=${WORK}/trees_vd_hplus_chain_1024_all_v1
TAG=${TAG:-noRefSites_noValSites}
SHORT=${SHORT:-noValSites}  # prediction folder prefix
OUT=${REPO}/outputs/validation_scores/${TAG}
declare -A WEIGHTS
for S in 42 1 2; do
  w=$(ls -d ${MODELS}/yolo26x_seed${S}_${TAG}_formal_*/weights/best.pt | head -1)
  WEIGHTS[${SHORT}_s${S}]=${w}
  echo "${SHORT}_s${S}: ${w}"
done

mkdir -p "${WORK}/images_sites" "${WORK}/images_vd" "${OUT}" "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg"
python3 - "${REPO}" "${WORK}" "${SCRATCH_ROOT}" "${SWISSDATA}" <<'PY'
import csv, os, re, sys
repo, work, scratch, swiss = sys.argv[1:]
pk = "/cluster/project/form/prgupta/data/validation_labelling"
for d in os.listdir(pk):
    m = re.match(r"^\w+?_([12])_(\d{4}_\d+-\d+)$", d)
    if m:
        dst = f"{work}/images_sites/{m[2]}.tif"
        if not os.path.exists(dst): os.symlink(f"{scratch}/validation_sites/pool_images/{m[2]}.tif", dst)
for r in csv.DictReader(open(f"{repo}/data/validation_tiles/vd_fully_labelled_split.csv")):
    if r["role"] == "validation":
        name = f"swissimage-dop10_2023_{r['tile']}_0.1_2056.tif"
        dst = f"{work}/images_vd/{name}"
        if not os.path.exists(dst): os.symlink(f"{swiss}/swissimage10cm/2023/{name}", dst)
PY
ls "${WORK}/images_sites" | wc -l; ls "${WORK}/images_vd" | wc -l

module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_val_${SLURM_JOB_ID} PYTHONUNBUFFERED=1
for model in "${!WEIGHTS[@]}"; do
  for set in sites vd; do
    python -u "${REPO}/inference/external_poland.py" detect --image-dir "${WORK}/images_${set}" \
      --weights "${WEIGHTS[${model}]}" \
      --best-params "${YX_REPO}/sahi_grid/yolo26x_seed42_three_areas/best_params.json" \
      --output-dir "${WORK}/predictions_${set}/${model}"
  done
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
for tif in "${WORK}"/images_vd/*.tif; do
  out="${VD_TREES}/$(basename "${tif}" .tif)"
  [ -f "${out}/detections.gpkg" ] && continue
  uv run --frozen --no-sync --extra train treeflow detection predict hplus_chain_1024_all_v1 \
    --tif "$(readlink -f "${tif}")" --out "${out}" --gsd 0.10 --crown-max-m 12.8 --score-threshold 0.20 \
    --batch-size 8 --num-workers 0 --no-compile
done
cd "${REPO}"

conda activate sihlwald
python -u inference/score_validation.py --set sites \
  --pred-dir "${WORK}"/predictions_sites/${SHORT}_s42 "${WORK}"/predictions_sites/${SHORT}_s1 "${WORK}"/predictions_sites/${SHORT}_s2 \
  --tree-dir "${SITE_TREES}" --forest "${FOREST}" --vhm "${VHM}" \
  --reference data/validation_labels/validation_sites_reference.gpkg --output-dir "${OUT}"
python -u inference/score_validation.py --set vd \
  --pred-dir "${WORK}"/predictions_vd/${SHORT}_s42 "${WORK}"/predictions_vd/${SHORT}_s1 "${WORK}"/predictions_vd/${SHORT}_s2 \
  --tree-dir "${VD_TREES}" --forest "${FOREST}" --vhm "${VHM}" \
  --vd-labels data/export_deadtrees_fully_handlabelled_VD --vd-split data/validation_tiles/vd_fully_labelled_split.csv \
  --output-dir "${OUT}"
