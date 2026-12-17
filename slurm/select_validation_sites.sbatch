#!/bin/bash
#SBATCH --job-name=dt_val_sites
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%j.err

# Validation-site selection. STEP=candidates (CPU): candidate cells, the
# per-region pool, its open-ground share and pool images. STEP=select (GPU,
# submit with --gpus=rtx_pro_6000:1 after candidates): baseline seed 42 on the
# pool images, then the stratified pick. See scripts/select_validation_sites.py.

set -euo pipefail

REPO=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald
SCRATCH_ROOT=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald
YX_REPO=/cluster/project/form/prgupta/yixizhou_snapshot/Dead_Tree_Detection_Sihlwald
SWISSDATA=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata
FOREST=${SWISSDATA}/masks/forest_mask/swisstlm3d_forest_latest.gpkg
VHM=${SWISSDATA}/canopyheightmodels/vhm_lidar_2025/landesforstinventar-vegetationshoehenmodell_lidar_2025_2056.tif
OUT=${REPO}/outputs/validation_sites
POOL_IMAGES=${SCRATCH_ROOT}/validation_sites/pool_images
STEP=${STEP:?set STEP=candidates or STEP=select}

module load stack/2025-06 gcc/12.2.0
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sihlwald
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}
mkdir -p "${SCRATCH_ROOT}/cache/matplotlib" "${SCRATCH_ROOT}/cache/xdg" "${OUT}" "$(dirname "${POOL_IMAGES}")"
export MPLCONFIGDIR=${SCRATCH_ROOT}/cache/matplotlib
export XDG_CACHE_HOME=${SCRATCH_ROOT}/cache/xdg
export YOLO_CONFIG_DIR=${SCRATCH_ROOT}/cache/yolo_config_valsites_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

if [ "${STEP}" = candidates ]; then
  # Pool images are large: keep them in scratch, linked from the output folder.
  mkdir -p "${POOL_IMAGES}"
  ln -sfn "${POOL_IMAGES}" "${OUT}/pool_images"
  python -u "${REPO}/scripts/select_validation_sites.py" candidates \
    --forest "${FOREST}" --vhm "${VHM}" \
    --regions "${REPO}/data/biogeographic_regions/N2020_Revision_BiogeoRegion.shp" \
    --labels "${REPO}/data/Data_Swiss_NDVI_XY_enlarged_48097_LF_MB_ZX.shp" \
    --test-dir "${REPO}/data/reference_sites_luca" \
    --sihlwald "${REPO}/data/Sihlwald_boundary_shapefile" \
    --leaf-on-dir "${SWISSDATA}/masks/swissimage_leaf_on_masks" \
    --tile-root "${SWISSDATA}/swissimage10cm" --output-dir "${OUT}" --pool-per-region 5
else
  python -u "${REPO}/inference/external_poland.py" detect --image-dir "${POOL_IMAGES}" \
    --weights /cluster/project/form/prgupta/data/Sihlwald/models/yolo26x_seed42_noRefSites_formal_16267152/weights/best.pt \
    --best-params "${YX_REPO}/sahi_grid/yolo26x_seed42_three_areas/best_params.json" \
    --output-dir "${SCRATCH_ROOT}/validation_sites/pool_predictions"
  python -u "${REPO}/scripts/select_validation_sites.py" select --output-dir "${OUT}" \
    --pred-dir "${SCRATCH_ROOT}/validation_sites/pool_predictions" --forest "${FOREST}" --vhm "${VHM}"
fi
