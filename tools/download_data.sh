#!/bin/bash
# Download the G1-retargeted LAFAN1 motions and the G1 description, then build the MJCF/USD assets.
# LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0; the Unitree G1 description is BSD-3-Clause.
set -euo pipefail
cd "$(dirname "$0")/.."
robot=g1  # this dataset only publishes G1 retargets; RP1 motions come from tools/retarget_rp1.py
workspace=${SUPERMIMIC_WORKSPACE:-/workspace/supermimic}  # where docker/run_container.sh mounts the repo
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main
urdf=g1_29dof_rev_1_0.urdf
motions=data/lafan1_${robot}
desc=data/${robot}_description
list() { curl -s "$API/$1" | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]"; }
mkdir -p "$motions" "$desc/meshes"
for f in $(list "$robot"); do curl -sfL -o "$motions/$(basename "$f")" "$HF/resolve/main/$f"; done
curl -sfL -o "$desc/$urdf" "$HF/resolve/main/robot_description/$robot/$urdf"
for f in $(list "robot_description/$robot/meshes"); do curl -sfL -o "$desc/meshes/$(basename "$f")" "$HF/resolve/main/$f"; done
echo "motions: $(ls "$motions" | wc -l) clips"
bash tools/download_ground.sh
# asset conversion runs inside the container (needs mujoco + the kit-less USD importers)
docker exec supermimic bash -c "cd $workspace && python tools/urdf_to_mjcf.py --robot $robot && python tools/mjcf_to_usd.py --robot $robot"
# vendor the model description into assets/<robot>/ (meshes are symlinked, not copied)
python3 tools/sync_robot_assets.py --robot "$robot"
