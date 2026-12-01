#!/bin/bash
# Start the long-lived 'supermimic' container with one GPU and the repository mounted.
# Usage: docker/run_container.sh [GPU_INDEX] [MEMORY_LIMIT]
# SUPERMIMIC_WORKSPACE overrides the in-container mount point (run_train.sh and tools/download_data.sh read the same variable).
set -euo pipefail
GPU=${1:-0}
MEM=${2:-128g}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE=${SUPERMIMIC_WORKSPACE:-/workspace/supermimic}
docker run -d --name supermimic --gpus "\"device=${GPU}\"" --memory="$MEM" --shm-size=16g --user root \
  -e HOME=/root -e WARP_CACHE_PATH="$WORKSPACE/.cache/warp" -e MPLCONFIGDIR=/tmp/mpl \
  -e TORCHINDUCTOR_CACHE_DIR="$WORKSPACE/.cache/inductor" \
  -v "$REPO":"$WORKSPACE" -w "$WORKSPACE" supermimic:latest sleep infinity
