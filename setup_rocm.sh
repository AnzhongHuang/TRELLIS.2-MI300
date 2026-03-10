#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

ENV_NAME="${ENV_NAME:-trellis2-rocm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/rocm6.2.4}"
GPU_ARCHS_VALUE="${GPU_ARCHS:-native}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"
INSTALL_FLEX_GEMM="${INSTALL_FLEX_GEMM:-1}"
INSTALL_O_VOXEL="${INSTALL_O_VOXEL:-1}"
INSTALL_CUMESH="${INSTALL_CUMESH:-1}"
INSTALL_NVDIFFRAST="${INSTALL_NVDIFFRAST:-1}"
THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-${SCRIPT_DIR}/third_party}"
FLASH_ATTN_DIR="${FLASH_ATTN_DIR:-${THIRD_PARTY_DIR}/flash-attention}"
FLEX_GEMM_DIR="${FLEX_GEMM_DIR:-${THIRD_PARTY_DIR}/FlexGEMM}"
NVDIFFRAST_DIR="${NVDIFFRAST_DIR:-${SCRIPT_DIR}/rocm_ports/nvdiffrast}"

if ! command -v rocminfo >/dev/null 2>&1; then
    echo "rocminfo not found. Install ROCm first."
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found. Install Miniconda or Anaconda first."
    exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi

conda activate "${ENV_NAME}"

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision --index-url "${PYTORCH_INDEX_URL}"

python -m pip install \
    imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja \
    trimesh transformers gradio==6.0.1 tensorboard pandas lpips zstandard \
    scipy fast-simplification xatlas kornia timm

python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

if command -v apt >/dev/null 2>&1; then
    sudo apt install -y libjpeg-dev
fi

python -m pip install pillow-simd

if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then
    FLASH_ATTN_SOURCE="${FLASH_ATTN_DIR}"
    if [ ! -d "${FLASH_ATTN_SOURCE}" ]; then
        mkdir -p /tmp/extensions
        rm -rf /tmp/extensions/flash-attention
        git clone --recursive https://github.com/ROCm/flash-attention.git /tmp/extensions/flash-attention
        FLASH_ATTN_SOURCE="/tmp/extensions/flash-attention"
    else
        echo "Using vendored flash-attention checkout at ${FLASH_ATTN_SOURCE}"
    fi
    if [ -d "${FLASH_ATTN_SOURCE}/.git" ]; then
        git -C "${FLASH_ATTN_SOURCE}" checkout tags/v2.7.3-cktile
    fi
    pushd "${FLASH_ATTN_SOURCE}" >/dev/null
    GPU_ARCHS="${GPU_ARCHS_VALUE}" python setup.py install
    popd >/dev/null
fi

if [ "${INSTALL_FLEX_GEMM}" = "1" ]; then
    FLEX_GEMM_SOURCE="${FLEX_GEMM_DIR}"
    if [ ! -d "${FLEX_GEMM_SOURCE}" ]; then
        mkdir -p /tmp/extensions
        rm -rf /tmp/extensions/FlexGEMM
        git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM
        FLEX_GEMM_SOURCE="/tmp/extensions/FlexGEMM"
    else
        echo "Using vendored FlexGEMM checkout at ${FLEX_GEMM_SOURCE}"
    fi
    python -m pip install "${FLEX_GEMM_SOURCE}" --no-build-isolation
fi

if [ "${INSTALL_CUMESH}" = "1" ]; then
    BUILD_TARGET=rocm python -m pip install ./rocm_ports/CuMesh --no-build-isolation
fi

if [ "${INSTALL_NVDIFFRAST}" = "1" ]; then
    if [ ! -d "${NVDIFFRAST_DIR}" ]; then
        echo "Missing local nvdiffrast source at ${NVDIFFRAST_DIR}"
        echo "Keep rocm_ports/nvdiffrast in the private repo so MI300 installs do not depend on an extra clone."
        exit 1
    fi
    BUILD_TARGET=rocm python -m pip install "${NVDIFFRAST_DIR}" --no-build-isolation
fi

if [ "${INSTALL_O_VOXEL}" = "1" ]; then
    BUILD_TARGET=rocm python -m pip install ./o-voxel --no-build-isolation
fi

echo
echo "ROCm environment is ready."
echo "Activate with: conda activate ${ENV_NAME}"
echo "Then load runtime vars with: source ./rocm.env.template"
