"""RoboParty RP1 articulation. Gains and standing pose follow PartyMimic.

Exports the robot-profile contract of :mod:`supermimic.robot_registry`: 28 actions, 14 tracked bodies.
"""
import re
from pathlib import Path
import xml.etree.ElementTree as ET

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils import replace
from .robot import G1_CFG
from .robot_registry import motion_dir, mjcf_path, urdf_path, usd_path

NAME = "rp1"
MJCF_PATH = mjcf_path(NAME)  # assets/rp1/, falling back to data/rp1_description/
URDF_PATH = urdf_path(NAME)
USD_PATH = usd_path(NAME)  # data/rp1_usd/<mjcf stem>/<mjcf stem>.usda, written by tools/mjcf_to_usd.py
MOTION_DIR = motion_dir(NAME)
COM_BODY = "waist_yaw_link"

# (joint regex, stiffness, damping, effort limit, armature)
ACTUATORS = (
    ("waist_(roll|yaw)_joint|.*_hip_(pitch|roll)_joint|.*_knee_joint", 120.0, 7.5, 140.0, 0.0290856),
    (".*_(hip_yaw|shoulder_pitch)_joint", 35.0, 2.5, 55.0, 0.00884),
    (".*_ankle_(pitch|roll)_joint", 25.0, 1.5, 64.0, 0.006266268),
    (".*_(shoulder_(roll|yaw)|elbow|wrist_(roll|yaw|pitch))_joint", 12.5, 0.75, 32.0, 0.00313313),
)
JOINT_FRICTIONLOSS = 0.1  # the MJCF's joint damping is already robot.xml's 0.01

TRACKED_BODIES = (
    "base_link", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_yaw_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_pitch_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_pitch_link",
)  # fmt: skip

DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": 0.1,
    "left_knee_joint": -0.3, "right_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": -0.2,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_elbow_joint": -1.2, "right_elbow_joint": 1.2,
}  # fmt: skip


def actuator_of(joint: str) -> tuple[float, float, float, float]:
    for pat, *vals in ACTUATORS:
        if re.fullmatch(pat, joint):
            return tuple(vals)
    raise KeyError(joint)


# CSV columns follow the moving joints in MJCF tree order.
if Path(MJCF_PATH).parent != Path(URDF_PATH).parent:  # a half-synced assets/<robot>/ would mix versions
    raise SystemExit(f"{NAME}: MJCF {MJCF_PATH} and URDF {URDF_PATH} are in different directories; "
                     f"run tools/sync_robot_assets.py --robot {NAME}")
JOINT_NAMES = [j.attrib["name"] for j in ET.parse(MJCF_PATH).findall(".//worldbody//joint")]
limits = {j.attrib["name"]: float(j.find("limit").attrib["velocity"])
          for j in ET.parse(URDF_PATH).findall("joint") if j.find("limit") is not None}
actuators = {}
for name in JOINT_NAMES:
    kp, kd, effort, armature = actuator_of(name)
    actuators[name] = ImplicitActuatorCfg(
        joint_names_expr=[name], stiffness=kp, damping=kd, effort_limit_sim=effort,
        velocity_limit_sim=limits[name], armature=armature, friction=JOINT_FRICTIONLOSS,
    )

ROBOT_CFG = replace(
    G1_CFG,
    spawn=replace(G1_CFG.spawn, usd_path=USD_PATH),
    init_state=replace(G1_CFG.init_state, pos=(0., 0., 0.78), joint_pos=DEFAULT_JOINT_POS),
    actuators=actuators,
)


def action_scale(name):
    kp, _, effort, _ = actuator_of(name)
    return 0.25 * effort / kp


def motor_params(name):
    """(kp, kd, effort limit, armature) of a joint, the profile contract every robot exports."""
    kp, kd, effort, armature = actuator_of(name)
    return kp, kd, effort, armature


def default_joint_pos_list():
    return [next((q for pattern, q in DEFAULT_JOINT_POS.items() if re.fullmatch(pattern, name)), 0.)
            for name in JOINT_NAMES]
