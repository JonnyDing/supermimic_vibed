"""Checkpoint evaluation (paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

    python supermimic/evaluate.py --robot rp1 --ckpt logs/rp1_lafan1_v2/ckpt_XXXXXX.pt --motion walk1_subject1 --visualizer newton_gl
    python supermimic/evaluate.py --robot rp1 --run_dir logs/rp1_lafan1_v2 --watch

Run as a watcher: add ``--watch`` to a ``--run_dir``. ``--robot`` selects the checkpoint shape, the
motion library (data/lafan1_<robot>) and the robot profile; the two robots' checkpoints are not
interchangeable. ``XXXXXX`` stands for a checkpoint of *this* architecture: pre-rebase runs (no strided
goal, non-acceleration world model) exit with an explicit error here — evaluate them on the
``legacy/pre-rebase-main`` tag.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation
from supermimic.robot_registry import add_robot_arg, check_robot, motion_dir, select

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", type=str)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
add_robot_arg(parser)
parser.add_argument("--motion_dir", type=str, help="reference CSVs (default: data/lafan1_<robot>)")
parser.add_argument("--motion", help="play one clip by CSV stem with --ckpt")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
add_launcher_args(parser)
args = parser.parse_args()
if not args.ckpt and not args.run_dir:
    parser.error("provide --ckpt or --run_dir")
if args.motion and not args.ckpt:
    parser.error("--motion requires --ckpt")
# The robot must be chosen before supermimic.active_robot is first imported below.
args.robot = select(args.robot)
args.motion_dir = args.motion_dir or motion_dir(args.robot)
if args.run_dir and os.path.exists(os.path.join(args.run_dir, "args.json")):
    check_robot(json.load(open(os.path.join(args.run_dir, "args.json"))), args.robot, f"Run {args.run_dir}")

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import RobotKinematics
from supermimic.mdp import MAX_STEP_REWARD, OBS_DIM, MDP
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT, MotionLib
from supermimic.networks import Policy
from supermimic.active_robot import NAME, NUM_J, default_joint_pos_list

torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
kin = RobotKinematics(dev)
if args.motion:
    clip = os.path.join(args.motion_dir, args.motion + ".csv")
    if not os.path.isfile(clip):
        parser.error(f"motion file does not exist: {clip}")
    motion = MotionLib([clip], kin, dev)
else:
    motion = MotionLib.from_dir(args.motion_dir, kin, dev)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
C = len(motion.names)


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    if "goal_frames" in a_:
        raise SystemExit("This checkpoint predates the strided-goal / acceleration-only world model "
                         "(args carry goal_frames). Evaluate it on the pre-rebase code, or train anew.")
    Hh = a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=Hh).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    ids = torch.arange(C, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start.clone())
    clip_end = motion.clip_end.clone()
    ret = torch.zeros(C, device=dev)
    steps = torch.zeros(C, device=dev)
    fail_height = torch.zeros(C, device=dev)
    fail_tilt = torch.zeros(C, device=dev)
    hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    while not bool(env.done_eval.all()):
        frame_start = time.monotonic()
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi)
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = pi(hist, motion.goal(env.f, S[0], S[1])[0])
        alive = ~env.done_eval.clone()
        if record:
            from supermimic.rotations import mat_to_quat

            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
        out = env.step(a)
        if torch.any(out["term"] & alive):
            # Compare to the same next reference frame as MDP.termination.
            failed_now = out["term"] & alive
            p, R, *_ = env.state()
            fail_height[failed_now] = (p[:, 2] - motion.root_p[env.f, 2]).abs()[failed_now]
            fail_tilt[failed_now] = (R[:, 2, 2] - motion.root_R[env.f, 2, 2]).abs()[failed_now]
        if env.sim.visualizers:
            if not env.sim.is_running():
                raise SystemExit(0)
            if args.motion:
                x, y, z = S[0][0].tolist()
                env.sim.set_camera_view((x + 2.3, y - 2.3, z + 1.0), (x, y, z))
            env.sim.render()
            time.sleep(max(0, CONTROL_DT - (time.monotonic() - frame_start)))
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    norm = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((motion.clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "failed": [motion.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
        "failure_details": {
            motion.names[i]: {"seconds": round(steps[i].item() * CONTROL_DT, 2),
                              "height_error_m": round(fail_height[i].item(), 3),
                              "tilt_cos_error": round(fail_tilt[i].item(), 3)}
            for i in env.failed_eval.nonzero().flatten().tolist()
        },
        "per_clip": {motion.names[i]: round(norm[i].item(), 4) for i in range(C)},
        "robot": NAME, "motion_dir": args.motion_dir, "n_clips": C,
    }
    if record:
        np.savez_compressed(record, names=np.array(motion.names), robot=np.array(NAME), nj=NUM_J,
                            **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    env = TrackingSim(sim_cfg, C, motion, mdp, eval_mode=True)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        check_robot(ck.get("args"), args.robot, f"Checkpoint {args.ckpt}")
        res = evaluate(env, ck, args.record)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
    else:
        open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
    while True:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))
        todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
        todo = [c for c in todo if (int(os.path.basename(c)[5:11]) // 2000) % args.every == 0]
        for c in todo:
            it = int(os.path.basename(c)[5:11])
            ck = torch.load(c, map_location=dev)
            check_robot(ck.get("args"), args.robot, f"Checkpoint {c}")
            t0 = time.time()
            res = evaluate(env, ck)
            line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
            done.add(it)
        if not args.watch:
            break
        time.sleep(60)
