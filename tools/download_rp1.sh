#!/usr/bin/env bash
# Fetch the PartyMimic training model and the matching RoboParty mesh release straight into
# assets/rp1/ — the single home for robot model files (data/ holds none). The tracked files are the
# URDF, MJCF, calibration, constants and license; only the STL meshes stay out of git (.gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."
robot=rp1
party=7692a7292f21af8a1b732fa2abdab31d6ecd01ac
description=19081d6f9fd5b613a304a7749f5886b30eb7a022
dest=assets/${robot}
mkdir -p "$dest"
[ -L "$dest/meshes" ] && rm "$dest/meshes"  # an old sync_robot_assets.py symlink
for path in assets/rp1_28dof_mjlab/rp1_28dof.xml assets/hhtools_robots/rp1/{rp1.urdf,robot.yaml,r2r_calibration_g1.yaml} src/partymimic/rp1/rp1_constants.py LICENSE; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/Roboparty/PartyMimic/$party/$path" -o "$dest/${path##*/}.part"
    mv "$dest/${path##*/}.part" "$dest/${path##*/}"
done
curl -fsSL --retry 3 "https://codeload.github.com/Roboparty/rp1_description/tar.gz/$description" |
    tar -xz -C "$dest" --strip-components=1 "rp1_description-$description/meshes"
echo "model description ready in $dest/ ($(ls "$dest/meshes" | wc -l) meshes)"
