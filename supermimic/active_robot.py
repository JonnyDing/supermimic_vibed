"""Resolve the process-wide robot before constructing networks or the simulator.

Everything that needs a robot dimension or an asset path imports it from here, so one ``--robot``
flag (see :mod:`supermimic.robot_registry`, applied to the environment before these imports) switches
the whole process. Import this module rather than a profile directly: it checks the profile contract
and derives the shared sizes.
"""
import os

from .robot_registry import DEFAULT, ENV_VAR, profile

ROBOT = os.environ.get(ENV_VAR, DEFAULT)
PROFILE = profile(ROBOT)

NAME = PROFILE.NAME
ROBOT_CFG = PROFILE.ROBOT_CFG
MJCF_PATH = PROFILE.MJCF_PATH
USD_PATH = PROFILE.USD_PATH
MOTION_DIR = PROFILE.MOTION_DIR
JOINT_NAMES = list(PROFILE.JOINT_NAMES)
TRACKED_BODIES = list(PROFILE.TRACKED_BODIES)
COM_BODY = PROFILE.COM_BODY
motor_params = PROFILE.motor_params
action_scale = PROFILE.action_scale
default_joint_pos_list = PROFILE.default_joint_pos_list

NUM_J = len(JOINT_NAMES)
NUM_TRACKED = len(TRACKED_BODIES)
GOAL_FRAME_DIM = 15 + 2 * NUM_J

if NAME != ROBOT:
    raise SystemExit(f"Profile supermimic/{ROBOT}.py sets NAME='{NAME}'; it must match the robot key.")
if len(set(JOINT_NAMES)) != NUM_J:
    raise SystemExit(f"{ROBOT}: JOINT_NAMES has duplicates ({NUM_J} entries).")
if len(set(TRACKED_BODIES)) != NUM_TRACKED:
    raise SystemExit(f"{ROBOT}: TRACKED_BODIES has duplicates ({NUM_TRACKED} entries).")
