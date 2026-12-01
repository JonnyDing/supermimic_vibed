"""Vendor a robot's model description into the project: data/<robot>_description/ -> assets/<robot>/.

The profiles read assets/<robot>/ first (see supermimic/robot_registry.py), so the code plus ~100 KB of
URDF/MJCF/calibration is self-contained; the mesh directories are symlinked instead of copied, because
tens of MB of STL do not belong in git and stay in the ignored data/. The generated USD still goes to
data/<robot>_usd/ (tools/mjcf_to_usd.py).

    python tools/sync_robot_assets.py --robot rp1            # copy the files, link the meshes
    python tools/sync_robot_assets.py --robot rp1 --check    # non-zero exit + list if assets/ is stale
"""

import argparse
import filecmp
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supermimic.robot_registry import add_robot_arg, assets_dir, description_dir, mjcf_path

SKIP = {"__pycache__"}


def drift(src: str, dst: str) -> tuple[list[str], list[str]]:
    """(files that differ or are missing, directories that need a link) between the download and the project copy."""
    bad_files, bad_dirs = [], []
    for name in sorted(os.listdir(src)):
        if name in SKIP:
            continue
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isdir(s):  # meshes: link, do not copy
            if not (os.path.islink(d) and os.path.realpath(d) == os.path.realpath(s)):
                bad_dirs.append(name)
        elif not (os.path.isfile(d) and filecmp.cmp(s, d, shallow=False)):
            bad_files.append(name)
    return bad_files, bad_dirs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_arg(ap)
    ap.add_argument("--check", action="store_true", help="report drift only; exit 1 if assets/ is not in sync")
    a = ap.parse_args()

    src = description_dir(a.robot)
    dst = assets_dir(a.robot)
    if not os.path.isdir(src):
        raise SystemExit(f"{src} does not exist; download the robot description first (tools/download_rp1.sh).")
    os.makedirs(dst, exist_ok=True)
    bad_files, bad_dirs = drift(src, dst)

    if a.check:
        if bad_files or bad_dirs:
            print(f"assets/{a.robot} is stale:\n  files: {', '.join(bad_files) or '-'}\n  links: {', '.join(bad_dirs) or '-'}")
            return 1
        print(f"assets/{a.robot} matches {src} ({len(os.listdir(dst))} entries)")
        return 0

    for name in bad_files:
        shutil.copy2(os.path.join(src, name), os.path.join(dst, name))
        print("copy", os.path.join(f"assets/{a.robot}", name))
    for name in bad_dirs:
        link, target = os.path.join(dst, name), os.path.relpath(os.path.join(src, name), dst)
        if os.path.islink(link):
            os.unlink(link)
        elif os.path.isdir(link):
            raise SystemExit(f"{link} is a real directory; delete it or move its contents to {src} first.")
        os.symlink(target, link)
        print("link", os.path.join(f"assets/{a.robot}", name), "->", target)

    if not bad_files and not bad_dirs:
        print(f"assets/{a.robot} already matches {src}")
    print("profile MJCF:", mjcf_path(a.robot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
