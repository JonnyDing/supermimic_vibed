#!/bin/bash
# Create the conda env and install Isaac Lab 3 kit-less into it, all from pip wheels
# (no Isaac Sim / Kit download, no Docker). Usage: tools/setup.sh [env-name]  (default: supermimic)
set -euo pipefail
cd "$(dirname "$0")/.."
ISAACLAB_COMMIT=46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
ENV=${1:-supermimic}

command -v conda >/dev/null || { echo "conda not found on PATH (install Miniconda first)"; exit 1; }
conda env list | awk '{print $1}' | grep -qx "$ENV" || conda create -y -n "$ENV" python=3.12
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"

[ -d IsaacLab ] || git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout "$ISAACLAB_COMMIT"

pip install -q -U uv
# Isaac Lab's root pyproject is the dependency source of truth: Python 3.12, PyTorch 2.11 (CUDA 13
# build), warp-lang 1.17, newton 1.8.0.dev0, usd-exchange 3.0.1 and every workspace extension as an
# editable install. The 'importers' extra adds the MJCF/URDF importers tools/mjcf_to_usd.py needs.
(cd IsaacLab && uv pip install -r pyproject.toml --extra importers)

python -c "import isaaclab, isaaclab_newton, newton, warp, torch; \
import isaacsim.asset.importer.mjcf; print('OK', torch.__version__, torch.version.cuda)"
echo "Done. Activate with: conda activate $ENV"
