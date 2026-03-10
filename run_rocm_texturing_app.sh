#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

ENV_NAME="${ENV_NAME:-trellis2-rocm}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found. Install Miniconda or Anaconda first."
    exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
source "${SCRIPT_DIR}/rocm.env.template"

python app_texturing.py
