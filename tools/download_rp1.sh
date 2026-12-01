#!/usr/bin/env bash
# Fetch the PartyMimic training model and the matching RoboParty mesh release.
set -euo pipefail
cd "$(dirname "$0")/.."
robot=rp1
party=7692a7292f21af8a1b732fa2abdab31d6ecd01ac
description=19081d6f9fd5b613a304a7749f5886b30eb7a022
dest=data/${robot}_description
mkdir -p "$dest"
for path in assets/rp1_28dof_mjlab/rp1_28dof.xml assets/hhtools_robots/rp1/{rp1.urdf,robot.yaml,r2r_calibration_g1.yaml} src/partymimic/rp1/rp1_constants.py LICENSE; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/Roboparty/PartyMimic/$party/$path" -o "$dest/${path##*/}.part"
    mv "$dest/${path##*/}.part" "$dest/${path##*/}"
done
curl -fsSL --retry 3 "https://codeload.github.com/Roboparty/rp1_description/tar.gz/$description" |
    tar -xz -C "$dest" --strip-components=1 "rp1_description-$description/meshes"
# vendor the model description into assets/<robot>/ (meshes are symlinked, not copied)
python3 tools/sync_robot_assets.py --robot "$robot"
