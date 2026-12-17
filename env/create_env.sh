#!/usr/bin/env bash
# Build a personal Conda env matching the validated YOLO26/SAHI stack
# (ultralytics 8.4.104, sahi 0.12.2, torch 2.11.0 + CUDA 13.0) for users who
# cannot read the shared `dinov3` env.
#
# Usage: bash env/create_env.sh [ENV_NAME]   (default: sihlwald)
# Run on a login node, or in a Slurm job after `module load eth_proxy`.
#
# The env must live outside /cluster/home and /cluster/scratch: both contain a
# root-owned, unreadable `.git` directory, and `import ultralytics` walks up
# from its install path looking for a git repo and crashes with
# PermissionError on `.git/commondir`.
set -euo pipefail

ENV_NAME="${1:-sihlwald}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"
CACHE_ROOT="${CACHE_ROOT:-/cluster/scratch/$USER/cache}"
ENVS_DIR="${ENVS_DIR:-/cluster/project/form/$USER/envs}"
PYTHON_VERSION=3.13

export CONDA_PKGS_DIRS="${CACHE_ROOT}/conda_pkgs"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

if [[ ! -x "${MINIFORGE_DIR}/bin/conda" ]]; then
    installer="${CACHE_ROOT}/Miniforge3-Linux-x86_64.sh"
    [[ -s "$installer" ]] || curl -sSfL -o "$installer" \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$installer" -b -p "$MINIFORGE_DIR"
fi

module load stack/2025-06 gcc/12.2.0
source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"

# Register ENVS_DIR so the env can be activated by name.
conda config --show envs_dirs | grep -qF -- "$ENVS_DIR" || conda config --append envs_dirs "$ENVS_DIR"
if [[ ! -d "${ENVS_DIR}/${ENV_NAME}" ]]; then
    conda create -y -p "${ENVS_DIR}/${ENV_NAME}" -c conda-forge \
        "python=${PYTHON_VERSION}" numpy matplotlib pillow \
        rasterio geopandas pyogrio shapely
fi
conda activate "${ENVS_DIR}/${ENV_NAME}"

# Torch first, from the CUDA 13.0 index, so ultralytics does not pull a CPU build.
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130
pip install ultralytics==8.4.104 sahi==0.12.2

python - <<'EOF'
import geopandas, pyogrio, rasterio, sahi, shapely, torch, ultralytics
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("ultralytics", ultralytics.__version__, "sahi", sahi.__version__)
print("rasterio", rasterio.__version__, "geopandas", geopandas.__version__)
EOF
conda list --explicit > "$(dirname "$0")/${ENV_NAME}_conda_explicit.txt"
pip freeze > "$(dirname "$0")/${ENV_NAME}_pip_freeze.txt"
