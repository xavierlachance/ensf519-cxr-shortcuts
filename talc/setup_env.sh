#!/bin/bash
# One-time setup on the TALC login node, from the repo folder:
#     bash talc/setup_env.sh
# Creates .venv with PyTorch for CUDA 12.6 (as in the course environments) and caches the ImageNet
# DenseNet-121 weights now, because compute nodes may not have internet access.
set -euo pipefail
cd "$(dirname "$0")/.."

module load python/3.14.6
# The module provides python3 (plain `python` can still be the system's old Python 3.6).
PYTHON=$(command -v python3)
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "Need Python 3.12 or newer, but python3 is $("$PYTHON" --version 2>&1) at $PYTHON" >&2
    exit 1
fi
echo "Using $("$PYTHON" --version) at $PYTHON"

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv into ~/.local/bin"
    "$PYTHON" -m pip install --user --quiet uv
    export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen --extra cuda --python "$PYTHON"
.venv/bin/python -c "from torchvision.models import densenet121, DenseNet121_Weights; densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1); print('DenseNet-121 ImageNet weights cached')"
mkdir -p outputs/slurm data/nih/processed
echo "Done. Next: copy the preprocessed data into data/nih/processed/ (see README), then: bash talc/submit_pilot.sh"
