#!/usr/bin/env bash
# Rebuild the `pcharness-mask3d` conda env from scratch. Run from the repository root:
#     bash envs/mask3d/build.sh            # env + Mask3D source + MinkowskiEngine + pointnet2
#     bash envs/mask3d/fetch.sh            # checkpoints (sha256-checked)
# Touches only: the conda env `pcharness-mask3d`, third_party/ and outputs/ (both gitignored). No sudo; pip runs
# without its cache and conda's package cache is redirected into outputs/ (delete outputs/mask3d_build afterwards
# if you like; the env does not depend on it).
# Needs: conda, git, gcc/g++ 11 (Ubuntu 22.04 system gcc 11.4 works), the CUDA 11.8 toolkit at /usr/local/cuda-11.8
# (nvcc; override with CUDA_HOME), an NVIDIA driver >= 520. Built and tested on RTX 4090 (sm_89), driver 550.
set -euo pipefail

ENV=pcharness-mask3d
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
MASK3D_COMMIT=11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5   # JonasSchult/Mask3D main, 2023-10-29
ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228       # NVIDIA/MinkowskiEngine master (v0.5.4), 2023-03-22
ARCH="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}"                 # 8.9 = RTX 4090 (needs CUDA >= 11.8); 8.6 = RTX 30xx/A6000

mkdir -p "$REPO/outputs/mask3d_build/conda_pkgs" "$REPO/third_party"
export PIP_NO_CACHE_DIR=1

# 1. env: python 3.10 + openblas (headers for MinkowskiEngine's BLAS)
CONDA_PKGS_DIRS="$REPO/outputs/mask3d_build/conda_pkgs" \
  conda create -y -n "$ENV" --override-channels -c conda-forge python=3.10 openblas=0.3.21 pip
PREFIX="$(conda run -n "$ENV" python -c 'import sys; print(sys.prefix)')"
PY="$PREFIX/bin/python"

# 2. torch 2.0.1 for CUDA 11.8 (matches nvcc 11.8 exactly), then the pinned pure-python deps
"$PY" -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install numpy==1.26.4 "setuptools<70" ninja wheel
"$PY" -m pip install torch-scatter==2.1.1 -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
"$PY" -m pip install scikit-learn==1.3.2 scipy==1.11.4 hydra-core==1.3.2 omegaconf==2.3.0

# 3. sources at pinned commits
[ -d "$REPO/third_party/Mask3D/.git" ] || git clone https://github.com/JonasSchult/Mask3D.git "$REPO/third_party/Mask3D"
git -C "$REPO/third_party/Mask3D" checkout -q "$MASK3D_COMMIT"
[ -d "$REPO/third_party/MinkowskiEngine/.git" ] || \
  git clone https://github.com/NVIDIA/MinkowskiEngine.git "$REPO/third_party/MinkowskiEngine"
git -C "$REPO/third_party/MinkowskiEngine" checkout -q "$ME_COMMIT"

# 4. MinkowskiEngine 0.5.4 (about 10 min with 16 jobs; no source patches needed on CUDA 11.8 + gcc 11 + torch 2.0)
export CUDA_HOME PATH="$CUDA_HOME/bin:$PREFIX/bin:$PATH" TORCH_CUDA_ARCH_LIST="$ARCH" MAX_JOBS="${MAX_JOBS:-16}"
(cd "$REPO/third_party/MinkowskiEngine" && "$PY" setup.py install --force_cuda --blas=openblas \
   --blas_include_dirs="$PREFIX/include" --blas_library_dirs="$PREFIX/lib")

# 5. pointnet2 CUDA ops shipped with Mask3D (furthest point sampling for the queries)
(cd "$REPO/third_party/Mask3D/third_party/pointnet2" && "$PY" setup.py install)

# 6. check
(cd "$REPO/outputs" && CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" -I -c \
  "import torch, MinkowskiEngine as ME, torch_scatter, pointnet2._ext; print('torch', torch.__version__, 'ME', ME.__version__, 'cuda', torch.cuda.is_available())")
echo "ok: env $ENV ready; now run envs/mask3d/fetch.sh"
