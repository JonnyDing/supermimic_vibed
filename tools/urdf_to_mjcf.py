"""Compile a robot's URDF to its training MJCF with a free-floating root body (same kinematics and inertias).

    python tools/urdf_to_mjcf.py --robot g1     # data/g1_description/*.urdf -> the *.xml beside it

The source URDF defaults to the only .urdf in the robot's description, and the output to the only .xml in
data/<robot>_description (a new <stem>.xml when there is none): generation always writes to the download
directory, and tools/sync_robot_assets.py --robot <robot> vendors the result into assets/<robot>/, which is
what the profile reads. The root body MuJoCo writes first is the URDF root link; pass --root-body if that
is not the one to free.

Note: RP1's training MJCF is downloaded from PartyMimic by tools/download_rp1.sh (capsule collisions,
its own gains), so this script refuses to overwrite it; --force only if you mean to replace it.
"""

import os
import re
import sys

import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supermimic.robot_registry import add_robot_arg, description_dir, mjcf_path, urdf_path

import argparse

def generated(path: str) -> bool:
    """Does this MJCF look like it came out of this script? It always marks the body it frees."""
    try:
        with open(path) as f:
            return "floating_base_joint" in f.read()
    except OSError:
        return False


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_robot_arg(ap)
ap.add_argument("--urdf", default=None, help="source URDF (default: the only .urdf in data/<robot>_description)")
ap.add_argument("--out", default=None, help="output MJCF (default: the existing .xml in data/<robot>_description)")
ap.add_argument("--root-body", default=None, help="body to make free-floating (default: the first body in worldbody)")
ap.add_argument("--force", action="store_true", help="replace an MJCF that this script did not generate")
a = ap.parse_args()

root_dir = description_dir(a.robot)
os.makedirs(root_dir, exist_ok=True)
src = a.urdf or urdf_path(a.robot)
found = [f for f in sorted(os.listdir(root_dir)) if f.endswith(".xml")] if os.path.isdir(root_dir) else []
if len(found) > 1:
    sys.exit(f"more than one MJCF in {root_dir}: {found}; pass --out")
out = a.out or os.path.join(root_dir, found[0] if found else os.path.splitext(os.path.basename(src))[0] + ".xml")
if a.out is None and os.path.exists(out) and not generated(out):
    sys.exit(f"{out} is not a file this script generated (it is the robot's downloaded training model, and the\n"
             f"profile currently reads {mjcf_path(a.robot)}). Regenerate it anyway with --force.")
tmp = os.path.join(root_dir, f"_{a.robot}_mj.urdf")

text = open(src).read()
text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
# keep every link as its own body so the tracked link frames exist, and keep visuals for rendering
text = re.sub(
    r"<mujoco>.*?</mujoco>",
    '<mujoco><compiler meshdir="." balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>',
    text,
    flags=re.S,
)
open(tmp, "w").write(text)
model = mujoco.MjModel.from_xml_path(tmp)
mujoco.mj_saveLastXML(out, model)
os.remove(tmp)

xml = open(out).read()
m = re.search(r"<worldbody>.*?<body name=\"([^\"]+)\"", xml, flags=re.S)
root = a.root_body or (m.group(1) if m else None)
if root is None:
    # URDF root link becomes worldbody children; wrap them in a root body by hand
    sys.exit(f"no root body found in {out}; pass --root-body")
free = f'<body name="{root}"'
xml = re.sub(rf'({re.escape(free)}[^>]*>)', rf'\1\n      <freejoint name="floating_base_joint"/>', xml, count=1)
if "<freejoint" not in xml:
    sys.exit(f"body '{root}' not found; inspect " + out)
open(out, "w").write(xml)
m2 = mujoco.MjModel.from_xml_path(out)
print(f"robot {a.robot}: {src} -> {out} (free root body '{root}')")
print("nq", m2.nq, "nv", m2.nv, "nbody", m2.nbody, "ngeom", m2.ngeom, "mass", m2.body_mass.sum())
print([m2.joint(i).name for i in range(m2.njnt)])
print(f"the profile currently reads: {mjcf_path(a.robot)}")
print("next: python tools/sync_robot_assets.py --robot", a.robot, "&& python tools/mjcf_to_usd.py --robot", a.robot)
