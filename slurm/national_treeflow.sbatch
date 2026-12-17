#!/bin/bash
#SBATCH --job-name=dt_nattf
#SBATCH --time=24:00:00
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G
#SBATCH --output=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.out
#SBATCH --error=/cluster/project/form/prgupta/Dead_Tree_Detection_Sihlwald/logs/%x_%A_%a.err
# National map: own TreeFlow tree boxes for squares whose image year differs from Khatereh's plan
# (data/national/treeflow_todo.csv). Same model and settings as for the validation tiles
# (hplus_chain_1024_all_v1, gsd 0.10, crown max 12.8 m, score >= 0.20, no compile). Each tile copied to $TMPDIR first.
# Array: sbatch --array=0-(N-1) slurm/national_treeflow.sbatch ; each task takes every N-th tile. Resumable.
set -euo pipefail
NAT=/cluster/project/form/prgupta/data/national; SD=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/swissdata/swissimage10cm
SCR=/cluster/scratch/prgupta/Dead_Tree_Detection_Sihlwald; OUT=${OUT:-${NAT}/trees_own}
module load stack/2025-06 gcc/12.2.0
export PATH=/cluster/project/form/prgupta/tools/uvpkg/bin:${PATH} UV_CACHE_DIR=/cluster/scratch/prgupta/uv_cache PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT=/cluster/project/form/prgupta/envs/treeflow UV_PYTHON_INSTALL_DIR=/cluster/project/form/prgupta/tools/uv_python
export HF_HOME=${SCR}/cache/hf TREEFLOW_ROOT=/nfs/ites-formdata.ethz.ch/mnt/formdata/euler/tree_detection/models/treeflow
cd /cluster/project/form/prgupta/treedetection
TASK=$(( ${SLURM_ARRAY_TASK_ID:-0} + ${OFFSET:-0} )); NT=${NUM_TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}
tail -n +2 ${TODO:-${NAT}/treeflow_todo.csv} | awk -F, -v t=${TASK} -v n=${NT} '(NR-1)%n==t {print $1","$2}' | while IFS=, read tile year; do
  out=${OUT}/${year}/${tile}; [ -f ${out}/detections.gpkg ] && continue
  src=${SD}/${year}/swissimage-dop10_${year}_${tile}_0.1_2056.tif; loc=${TMPDIR}/$(basename ${src}); cp ${src} ${loc}
  uv run --frozen --no-sync --extra train treeflow detection predict hplus_chain_1024_all_v1 \
    --tif ${loc} --out ${out} --gsd 0.10 --crown-max-m 12.8 --score-threshold 0.20 --batch-size 8 --num-workers 0 --no-compile \
    || echo "TreeFlow failed for ${year} ${tile}"
  rm -f ${loc}; rm -rf ${out}/units
done
echo done task ${TASK}
