"""Retarget 30 Hz LAFAN1 BVHs to RP1 using GMR targets and MuJoCo differential IK.

    GMR_DIR=/path/to/GMR python tools/retarget_rp1.py --workers 8
    python tools/retarget_rp1.py --gmr /path/to/GMR [--source data/lafan1_bvh] [--dest data/lafan1_rp1]

Defaults: the GMR checkout from $GMR_DIR (else ../GMR beside this repository), BVHs from
data/lafan1_bvh, and CSVs into the RP1 motion library that the profile trains on (data/lafan1_rp1).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import os
import sys
import tempfile

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supermimic.robot_registry import DATA_DIR, mjcf_path, motion_dir

MODEL = Path(mjcf_path("rp1"))  # assets/rp1/ once vendored (tools/sync_robot_assets.py), else data/rp1_description/
BODY_MAP = {"pelvis": "base_link", "torso_link": "waist_yaw_link",
            "left_wrist_yaw_link": "left_wrist_pitch_link", "right_wrist_yaw_link": "right_wrist_pitch_link"}


def targets(path, gmr):
    # GMR's vendored reader/FK, using its LAFAN1 Y-up -> Z-up and FootMod conventions.
    sys.path.insert(0, str(gmr / "general_motion_retargeting/utils"))
    from lafan_vendor.extract import read_bvh
    from lafan_vendor.utils import quat_fk

    with path.open() as source:
        for line in source:
            if line.startswith("Frame Time:"):
                if not np.isclose(float(line.split()[-1]), 1 / 30, atol=1e-5):
                    raise ValueError(f"{path}: expected 30 Hz")
                break
    anim = read_bvh(str(path))
    quats, positions = quat_fk(anim.quats, anim.pos, anim.parents)
    cfg = json.loads((gmr / "general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json").read_text())
    basis = Rotation.from_euler("x", 90, degrees=True)
    table = cfg["ik_match_table2"]
    root = basis.apply(positions[:, anim.bones.index("Hips")] / 100)
    scale = cfg["human_scale_table"]
    ratio = 1.75 / cfg["human_height_assumption"]  # GMR LAFAN1 loader's assumed height
    pos, rot, weights = [], [], []
    for human, wp, wr, offset, quat in table.values():
        bone = human.removesuffix("Mod")
        idx = anim.bones.index(bone)
        ori_idx = anim.bones.index(bone.replace("Foot", "Toe")) if human.endswith("Mod") else idx
        ori = basis * Rotation.from_quat(quats[:, ori_idx][:, [1, 2, 3, 0]]) * Rotation.from_quat(np.roll(quat, -1))
        pos.append((root * scale["Hips"] + (basis.apply(positions[:, idx] / 100) - root) * scale[human]) * ratio + ori.apply(offset))
        rot.append(ori.as_matrix())
        weights.append([wp] * 3 + [wr] * 3)
    return ([BODY_MAP.get(n, n) for n in table], np.stack(pos, axis=1),
            np.stack(rot, axis=1), np.sqrt(weights))


def convert(job):
    path, dest, gmr = job
    names, pos, rot, weights = targets(path, gmr)
    model = mj.MjModel.from_xml_path(str(MODEL))
    data = mj.MjData(model)
    ids = [model.body(name).id for name in names]
    jac = np.zeros((len(ids), 6, model.nv))
    reg = 0.08 * np.eye(model.nv)
    data.qpos[:3] = pos[0, 0]
    data.qpos[3:7] = np.roll(Rotation.from_matrix(rot[0, 0]).as_quat(), 1)
    result = np.empty((len(pos), model.nq))
    collision = np.flatnonzero(model.geom_contype)
    radius = model.geom_size[collision, 0]
    half_length = np.where(model.geom_type[collision] == mj.mjtGeom.mjGEOM_CAPSULE,
                           model.geom_size[collision, 1], 0)
    heights = np.empty(len(pos))
    for frame, (p, r) in enumerate(zip(pos, rot)):
        # Warm-start from the preceding frame, with extra iterations for the first pose.
        for _ in range(24 if frame == 0 else 3):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for j, body in enumerate(ids):
                mj.mj_jacBody(model, data, jac[j, :3], jac[j, 3:], body)
            rr = r @ data.xmat[ids].reshape(-1, 3, 3).transpose(0, 2, 1)
            error = np.column_stack((p - data.xpos[ids], Rotation.from_matrix(rr).as_rotvec()))
            J = (jac * weights[..., None]).reshape(-1, model.nv)
            step = np.linalg.solve(J.T @ J + reg, J.T @ (weights * error).ravel())
            mj.mj_integratePos(model, data.qpos, step, min(1.0, 0.35 / max(1e-8, np.abs(step).max())))
            np.clip(data.qpos[7:], *model.jnt_range[1:].T, out=data.qpos[7:])
        result[frame] = data.qpos
        mj.mj_kinematics(model, data)
        bottom = data.geom_xpos[collision, 2] - radius - np.abs(data.geom_xmat[collision, 8]) * half_length
        heights[frame] = bottom.min()
    # A clip-wide floor estimate preserves flight height. Correct residual penetrations
    # using the lowest collision primitive, including hands and torso in floor motions.
    floor = np.clip(np.percentile(heights, 35), -0.08, 0.08)
    result[:, 2] -= np.minimum(heights, floor)
    result[:, 3:7] = result[:, [4, 5, 6, 3]]
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite retarget: {path}")
    with tempfile.NamedTemporaryFile(mode="w", dir=dest, delete=False) as tmp:
        np.savetxt(tmp, result, fmt="%.7f", delimiter=",")
    os.replace(tmp.name, dest / (path.stem + ".csv"))
    return path.name, len(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmr", type=Path,
                        default=Path(os.environ["GMR_DIR"]) if "GMR_DIR" in os.environ else ROOT.parent / "GMR",
                        help="GMR checkout (default: $GMR_DIR, else ../GMR beside this repository)")
    parser.add_argument("--source", type=Path, default=Path(DATA_DIR) / "lafan1_bvh", help="30 Hz LAFAN1 BVHs")
    parser.add_argument("--dest", type=Path, default=Path(motion_dir("rp1")), help="output CSVs: the RP1 motion library")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not (args.gmr / "general_motion_retargeting").is_dir():
        parser.error(f"{args.gmr} is not a GMR checkout (no general_motion_retargeting/ inside); "
                     f"pass --gmr <path> or set GMR_DIR")
    args.dest.mkdir(exist_ok=True, parents=True)
    files = sorted(args.source.glob("*.bvh"))
    if not files:
        parser.error(f"No BVHs in {args.source}")
    with ProcessPoolExecutor(args.workers) as pool:
        for name, frames in pool.map(convert, ((p, args.dest, args.gmr) for p in files)):
            print(name, frames, flush=True)
