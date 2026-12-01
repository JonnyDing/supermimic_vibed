"""Export a SuperMimic checkpoint for a real robot and record a sim2sim reference trace (host `supermimic` env).

Writes to --out (default deploy/assets), for the robot given by --robot (each robot needs its own checkpoint):
  policy.onnx       fp32 policy: obs_hist (1, H, obs), goal (1, goal_dim) -> action (1, num_joints)
  <clip>.npz        the reference-only goal parts per frame (goal_static) plus the strided reference rotation
                    windows (goal_window_R) the controller assembles into the live goal; also start pose, PD
                    gains, defaults and action scale
  <clip>_trace.npz  the clip rolled out in standalone Newton by tools/sim2sim_newton.py: what the robot's LowState would
                    report each step (motor q/dq, pelvis IMU quaternion and gyroscope) and the sim2sim policy actions;
                    deploy/verify.py replays it through the deploy controller

    python deploy/export.py --robot g1  --ckpt logs/lafan1_main/ckpt_014000.pt --clip dance1_subject1
    python deploy/export.py --robot rp1 --ckpt logs/rp1_lafan1_resume120000/ckpt_320000.pt --clip walk1_subject1

The artifacts follow the profile (G1: 29 actions, obs 93, goal 730; RP1: 28, 90, 710). The controller in
deploy/deploy_g1.py speaks the Unitree SDK and is G1-only; another robot needs its own low-level controller.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

from supermimic.robot_registry import add_robot_arg, clips, motion_dir, select

parser = argparse.ArgumentParser()
add_robot_arg(parser)
parser.add_argument("--ckpt", type=str, required=True)
parser.add_argument("--clip", type=str, default="dance1_subject1")
parser.add_argument("--out", type=str, default=os.path.join(REPO, "deploy", "assets"))
args = parser.parse_args()
# The robot must be in the environment before anything imports supermimic.active_robot, including sim2sim_newton.
args.robot = select(args.robot)
if args.clip not in clips(args.robot):
    parser.error(f"clip '{args.clip}' is not in {motion_dir(args.robot)}; see the names in that directory")
os.makedirs(args.out, exist_ok=True)

import numpy as np
import torch

import newton.viewer
import supermimic.networks as networks
from sim2sim_newton import Simulator
from supermimic.active_robot import JOINT_NAMES, NAME, motor_params
from supermimic.mdp import OBS_DIM
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT
from supermimic.rotations import mat_to_quat, yaw_mat


def main():
    sim = Simulator(args.ckpt, 1, newton.viewer.ViewerNull(num_frames=10**9))
    m, c = sim.motion, sim.motion.names.index(args.clip)
    sim.clip = torch.tensor([c], device=sim.dev)
    sim.clip_end = m.clip_end[sim.clip]
    sim.reset()

    # policy: fp32 on the robot (training and sim2sim run the MLPs under bf16 autocast)
    amp, networks.AMP_DTYPE = networks.AMP_DTYPE, None
    torch.onnx.export(copy.deepcopy(sim.policy).cpu(), (torch.zeros(1, sim.H, OBS_DIM), torch.zeros(1, ACTOR_GOAL_DIM)),
                      os.path.join(args.out, "policy.onnx"), input_names=["obs_hist", "goal"], output_names=["action"],
                      dynamo=False)  # fmt: skip
    networks.AMP_DTYPE = amp

    # reference of the clip, frame 0 = first frame
    kp = [motor_params(n)[0] for n in JOINT_NAMES]
    kd = [motor_params(n)[1] for n in JOINT_NAMES]
    f = torch.arange(int(m.clip_start[c]), int(m.clip_end[c]), device=sim.dev)
    # The actor goal is [q, 0.1*qd, dp, v, w | rel_ori] per strided window frame; only rel_ori needs the live
    # robot rotation (R^T @ window rotations), everything else is precomputed here (mat_to_6d = first two columns).
    fut, recorded = m.goal_frames(f)
    rec = recorded.unsqueeze(-1)
    Ht = yaw_mat(m.root_R[f]).transpose(-1, -2)
    dp = (Ht.unsqueeze(-3) @ (m.root_p[fut] - m.root_p[f].unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    goal_static = torch.cat((m.q[fut], torch.where(rec, m.qd[fut], 0.0) * 0.1, dp,
                             torch.where(rec, m.root_v_local[fut], 0.0), torch.where(rec, m.root_w_local[fut], 0.0)), -1)  # fmt: skip
    np.savez(os.path.join(args.out, f"{args.clip}.npz"), goal_static=goal_static.cpu().numpy(),
             goal_window_R=m.root_R[fut].cpu().numpy(), root_R=m.root_R[f].cpu().numpy(),
             q=m.q[f].cpu().numpy(), kp=kp, kd=kd, robot=np.array(NAME), joint_names=np.array(JOINT_NAMES),
             default_q=sim.default_q.cpu().numpy(), action_scale=sim.alpha.cpu().numpy(), hist=sim.H, control_dt=CONTROL_DT)  # fmt: skip

    # sim2sim rollout, recording the robot-side view of the state right where the policy is queried
    trace = {k: [] for k in ("q", "dq", "quat", "gyro", "action", "action_fp32")}
    policy = sim.policy

    def recorded_policy(hist, goal):
        _, R, _, w, q, qd = sim.state()
        trace["q"].append(q[0]), trace["dq"].append(qd[0])
        trace["quat"].append(mat_to_quat(R)[0]), trace["gyro"].append((R[0].T @ w[0]))  # IMU: wxyz, body-frame rate
        trace["action"].append(policy(hist, goal)[0])
        networks.AMP_DTYPE = None
        trace["action_fp32"].append(policy(hist, goal)[0])
        networks.AMP_DTYPE = amp
        return trace["action"][-1][None]

    sim.policy = recorded_policy
    while not bool(sim.done.all()):
        sim.step()
    res = sim.results()
    np.savez(os.path.join(args.out, f"{args.clip}_trace.npz"), **{k: torch.stack(v).cpu().numpy() for k, v in trace.items()},
             failed=res["n_failed"] > 0, norm_return=res["norm_return"])  # fmt: skip
    print(f"{args.clip}: {len(trace['q'])} steps, norm return {res['norm_return']:.4f}, failed {res['n_failed'] > 0} -> {args.out}")
    if NAME != "g1":
        print(f"[note] {NAME} artifacts written; deploy/deploy_g1.py and deploy/verify.py drive a Unitree G1, "
              f"so this robot still needs its own low-level controller.")  # fmt: skip


if __name__ == "__main__":
    main()
