"""Robot profiles: one module per robot, one shared contract, picked by ``--robot``.

Every profile module in this package exports the same names, so the rest of the code never mentions a
robot again (see :mod:`supermimic.active_robot`, which re-exports the selected one):

    NAME                    str   the ``--robot`` spelling
    MJCF_PATH               str   training MJCF: body/joint frames the differentiable FK reads
    USD_PATH                str   Isaac Lab asset converted from it by tools/mjcf_to_usd.py
    ROBOT_CFG                     Isaac Lab ArticulationCfg (spawn + init state + actuators)
    JOINT_NAMES         list[str] policy/CSV joint order (must equal the MJCF hinge order)
    TRACKED_BODIES      list[str] bodies of the tracking reward, root first
    COM_BODY                str   the body whose frame the state and observations are expressed in
    MOTION_DIR              str   default reference-motion library (CSVs, one per clip)
    motor_params(joint)         -> (kp, kd, effort_limit, armature)
    action_scale(joint)     float PD target = default_q + action_scale * action
    default_joint_pos_list() list  joint defaults in JOINT_NAMES order (the state's q - q_default offset)

To add a robot: copy an existing profile module, adjust those names, and list it in ``PROFILES``.
Its model description lives in ``assets/<name>/`` (one MJCF + one URDF + its license; ``assets/<name>/meshes``
may be a symlink, since meshes are too big for git), its motions in ``data/lafan1_<name>/`` and the
converted USD in ``data/<name>_usd/`` (generated). ``data/<name>_description/`` is the download location
and is only used when there is no ``assets/<name>/`` yet, so the light helpers below work without
importing the profile.

This module is deliberately import-light: path and CLI plumbing only, no torch and no Isaac Lab, so
tools that only need asset paths (tools/render.py, tools/plot.py, the asset converters) can use it.
"""

from __future__ import annotations

import importlib
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")
ASSETS_DIR = os.path.join(REPO, "assets")  # robot model descriptions that ship with the code

ENV_VAR = "SUPERMIMIC_ROBOT"
DEFAULT = "g1"
PROFILES = {"g1": ".robot", "rp1": ".rp1"}  # --robot name -> profile module inside the supermimic package

CONTRACT = ("NAME", "MJCF_PATH", "USD_PATH", "ROBOT_CFG", "JOINT_NAMES", "TRACKED_BODIES", "COM_BODY",
            "MOTION_DIR", "motor_params", "action_scale", "default_joint_pos_list")  # fmt: skip


def names() -> tuple[str, ...]:
    """The robots this checkout can run."""
    return tuple(PROFILES)


def module_name(robot: str) -> str:
    return PROFILES[_check(robot)]


def _check(robot: str) -> str:
    if robot not in PROFILES:
        raise SystemExit(f"Unknown robot '{robot}'. Known robots: {', '.join(names())}. "
                         f"Add a supermimic/<robot>.py profile and list it in supermimic/robot_registry.py.")
    return robot


def description_dir(robot: str) -> str:
    return os.path.join(DATA_DIR, f"{_check(robot)}_description")


def usd_dir(robot: str) -> str:
    return os.path.join(DATA_DIR, f"{_check(robot)}_usd")


def motion_dir(robot: str) -> str:
    """The default reference-motion directory of a robot (CSVs, one per clip)."""
    return os.path.join(DATA_DIR, f"lafan1_{_check(robot)}")


def usd_path(robot: str) -> str:
    """The USD a profile spawns: the Isaac importer writes <usd_dir>/<mjcf stem>/<mjcf stem>.usda."""
    stem = os.path.splitext(os.path.basename(mjcf_path(robot)))[0]
    return os.path.join(usd_dir(robot), stem, f"{stem}.usda")


def clips(robot: str) -> list[str]:
    """Clip names (CSV stems) available for a robot, sorted."""
    d = motion_dir(robot)
    if not os.path.isdir(d):
        raise SystemExit(f"No motion library for robot '{robot}': {d} does not exist. See tools/download_data.sh "
                         f"and tools/retarget_rp1.py.")
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".csv"))


def _one(dirs, ext: str, what: str) -> str:
    """The single file with this extension in the first directory that has one (dirs in preference order)."""
    for d in dirs:
        found = sorted(f for f in os.listdir(d) if f.endswith(ext)) if os.path.isdir(d) else []
        if not found:
            continue
        if len(found) > 1:
            raise SystemExit(f"Expected one {ext} file ({what}) in {d}, found {found}.")
        return os.path.join(d, found[0])
    raise SystemExit(f"No {ext} file ({what}) in {' or '.join(dirs)}. See tools/download_rp1.sh, "
                     f"tools/urdf_to_mjcf.py and tools/sync_robot_assets.py.")


def assets_dir(robot: str) -> str:
    """The model description that ships with the code: assets/<robot>/ (URDF, MJCF, calibration, LICENSE)."""
    return os.path.join(ASSETS_DIR, _check(robot))


def mjcf_path(robot: str) -> str:
    """The training MJCF. assets/<robot>/ wins over data/<robot>_description/ (meshes may be a symlink)."""
    return _one([assets_dir(robot), description_dir(robot)], ".xml", "training MJCF")


def urdf_path(robot: str) -> str:
    """The source URDF, with the same preference as mjcf_path()."""
    return _one([assets_dir(robot), description_dir(robot)], ".urdf", "source URDF")


def select(robot: str | None) -> str:
    """Set the process-wide robot. Must run before any module that imports supermimic.active_robot."""
    os.environ[ENV_VAR] = _check(robot or DEFAULT)
    return os.environ[ENV_VAR]


def add_robot_arg(parser, default: str | None = DEFAULT, help: str | None = None) -> None:
    """Add the shared ``--robot`` flag. Pair with :func:`select` (or :func:`apply`) before the heavy imports."""
    parser.add_argument("--robot", choices=names(), default=default,
                        help=help or f"robot profile to run (default: {default}); each robot has its own checkpoints and clips")


def apply(args) -> str:
    robot = select(getattr(args, "robot", None))
    if getattr(args, "motion_dir", None) is None:
        args.motion_dir = motion_dir(robot)
    return robot


def check_robot(ckpt_args, robot: str | None = None, where: str = "This checkpoint") -> str:
    """Fail early when a checkpoint belongs to another robot: network widths and gains differ per robot."""
    robot = _check(robot or os.environ.get(ENV_VAR, DEFAULT))
    trained = (ckpt_args or {}).get("robot") or DEFAULT  # runs trained before --robot existed recorded nothing (or None): all G1
    if trained != robot:
        raise SystemExit(f"{where} was trained on robot '{trained}', not '{robot}'. Every robot needs its own "
                         f"checkpoints (joint count, observation and goal widths differ): pass --robot {trained}.")
    return robot


def profile(robot: str | None = None):
    """Import a robot's profile module (needs Isaac Lab) and check it exports the contract."""
    robot = _check(robot or os.environ.get(ENV_VAR, DEFAULT))
    p = importlib.import_module(PROFILES[robot], package="supermimic")
    missing = [n for n in CONTRACT if not hasattr(p, n)]
    if missing:
        src = "supermimic/" + PROFILES[robot].lstrip(".").replace(".", "/") + ".py"
        raise SystemExit(f"Profile {src} is missing {', '.join(missing)}; "
                         f"a robot profile must export {', '.join(CONTRACT)}.")
    return p
