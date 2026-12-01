"""Convert a training MJCF to USD with the standalone Isaac Sim MJCF importer (no Kit).

    python tools/mjcf_to_usd.py --robot g1     # -> data/g1_usd
    python tools/mjcf_to_usd.py --robot rp1    # -> data/rp1_usd

Converts the MJCF the profile actually loads (supermimic/robot_registry.mjcf_path: assets/<robot>/ when
vendored there, else data/<robot>_description/); the generated USD stays in data/, which is not tracked.
"""
import os
import argparse
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
from supermimic.robot_registry import add_robot_arg, mjcf_path, usd_dir, usd_path

from pxr import Plug

import isaacsim.asset.importer.utils.impl as _iu

Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(_iu.__file__), "schemas"))
from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

parser = argparse.ArgumentParser(description=__doc__)
add_robot_arg(parser)
robot = parser.parse_args().robot
src, dst = mjcf_path(robot), usd_dir(robot)
print(f"{robot}: {src} -> {dst}")
cfg = MJCFImporterConfig(mjcf_path=os.path.normpath(src), usd_path=os.path.normpath(dst))
print(MJCFImporter(cfg).import_mjcf())
# the profiles spawn exactly this file (supermimic/robot_registry.usd_path derives it from the MJCF stem)
profile_usd = usd_path(robot)
print(f"profile USD: {profile_usd} -> " + ("found" if os.path.exists(profile_usd)
                                           else "MISSING, the importer used another layout: adjust robot_registry.usd_path"))
