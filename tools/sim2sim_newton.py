"""Sim-to-sim: roll out a SuperMimic checkpoint in standalone Newton (no Isaac Lab, no Kit).

The robot (--robot) is built from its training MJCF with ``ModelBuilder.add_mjcf``; PD gains, armature
and effort limits come from the same profile that trained it (supermimic/<robot>.py), and contacts come
from Newton's CollisionPipeline. Env i tracks clip i % <clips of that robot> with the protocol of
supermimic/evaluate.py (each clip once from frame 0, friction 1.0, no noise, deterministic; failure =
training termination), so norm_return / n_failed compare to eval.csv.

    python tools/sim2sim_newton.py --robot g1  --ckpt logs/<run>/ckpt_XXXXXX.pt --headless
    python tools/sim2sim_newton.py --robot g1  --ckpt logs/<run>/ckpt_XXXXXX.pt --motion dance1_subject1
    python tools/sim2sim_newton.py --robot rp1 --ckpt logs/rp1_lafan1_v2/ckpt_XXXXXX.pt --motion walk1_subject1

Checkpoints must be from this architecture; the pre-rebase runs under logs/ exit with an explicit error
(the legacy tag ``legacy/pre-rebase-main`` still loads them).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Import-light on purpose: the robot must be in the environment before active_robot below is imported.
from supermimic.robot_registry import DEFAULT, ENV_VAR, add_robot_arg, check_robot, clips, motion_dir, select


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_arg(p)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--motion", default=None, help="clip name without .csv; omit to run every clip of the robot once")
    p.add_argument("--motion_dir", default=None, help="reference CSVs (default: data/lafan1_<robot>)")
    p.add_argument("--num_envs", type=int, default=None, help="defaults to 1 with --motion, otherwise one env per clip; the selected clip is repeated across envs")
    p.add_argument("--headless", action="store_true", help="no viewer, just evaluate")  # fmt: skip
    return p


if __name__ == "__main__":
    # The robot must be selected before supermimic.active_robot is imported below.
    ARGS = build_parser().parse_args()
    ROBOT = select(ARGS.robot)
    ARGS.motion_dir = ARGS.motion_dir or motion_dir(ROBOT)
    csvs = os.listdir(ARGS.motion_dir) if os.path.isdir(ARGS.motion_dir) else []
    available = sorted(os.path.splitext(f)[0] for f in csvs if f.endswith(".csv")) or clips(ROBOT)
    if ARGS.motion is not None and ARGS.motion not in available:
        raise SystemExit(f"No clip '{ARGS.motion}' in {ARGS.motion_dir}. Available: {', '.join(available)}")
    if ARGS.num_envs is None:
        ARGS.num_envs = 1 if ARGS.motion is not None else len(available)
    if ARGS.num_envs < 1:
        raise SystemExit("--num_envs must be at least 1")
else:  # imported (deploy/export.py): the caller has already chosen the robot through the environment
    ARGS, ROBOT = None, os.environ.get(ENV_VAR, DEFAULT)

import torch
import warp as wp

import newton
import newton.viewer
import supermimic.networks as networks
from supermimic.active_robot import (JOINT_NAMES, MJCF_PATH, MOTION_DIR, NUM_J, action_scale,
                                     default_joint_pos_list, motor_params)
from supermimic.kinematics import RobotKinematics
from supermimic.mdp import MAX_STEP_REWARD, MDP, OBS_DIM, XI_DIM
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT, MotionLib
from supermimic.networks import Policy
from supermimic.rotations import mat_to_quat, quat_to_mat

wp.config.log_level = wp.LOG_WARNING

SUBSTEPS = 4  # 4 x 5 ms per 50 Hz control step, as in training
FRICTION = 1.0
CONTACT_KE, CONTACT_KD = 2.0e3, 1.0e2  # robot and ground shapes
NJ = NUM_J


class Simulator:
    def __init__(self, ckpt: str, num_envs: int, viewer, motion: str | None = None, motion_dir: str | None = None):
        newton.use_coord_layout_targets = True  # joint_target_q uses the joint_q layout (7 base slots + NJ joints)
        self.dev, self.N, self.viewer = "cuda:0", num_envs, viewer

        # reference motion and analytic MDP (torch)
        self.kin = RobotKinematics(self.dev)
        self.motion = MotionLib.from_dir(motion_dir or MOTION_DIR, self.kin, self.dev)
        self.mdp = MDP(self.kin, self.motion, torch.tensor(default_joint_pos_list(), device=self.dev))
        if motion is None:
            self.clip = torch.arange(num_envs, device=self.dev) % len(self.motion.names)
        else:
            self.clip = torch.full((num_envs,), self.motion.names.index(motion), dtype=torch.long, device=self.dev)
        self.clip_end = self.motion.clip_end[self.clip]

        # one robot per world, the profile's PD actuators (BeyondMimic gains on G1, PartyMimic on RP1)
        rb = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(rb)
        rb.default_shape_cfg.mu, rb.default_shape_cfg.ke, rb.default_shape_cfg.kd = FRICTION, CONTACT_KE, CONTACT_KD
        rb.add_mjcf(MJCF_PATH, enable_self_collisions=False)  # training: self-collisions disabled
        rb.approximate_meshes("convex_hull")
        joint = {label.split("/")[-1]: j for j, label in enumerate(rb.joint_label)}
        missing = [n for n in JOINT_NAMES if n not in joint]
        if missing:
            raise SystemExit(f"{MJCF_PATH} has no joint(s) {missing} of the '{ROBOT}' profile.")
        for name in JOINT_NAMES:
            d = rb.joint_qd_start[joint[name]]
            kp, kd, effort, arm = motor_params(name)
            rb.joint_target_ke[d], rb.joint_target_kd[d] = kp, kd
            rb.joint_armature[d], rb.joint_effort_limit[d] = arm, effort
            rb.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
        self.order = torch.tensor([rb.joint_q_start[joint[n]] - 7 for n in JOINT_NAMES], device=self.dev)
        self.inv_order = torch.argsort(self.order)  # policy joint order <-> Newton's joint_q[7:] order
        self.nb = rb.body_count
        self.com = torch.tensor(list(rb.body_com[0]), device=self.dev)  # root COM in the root link frame

        builder = newton.ModelBuilder()
        builder.replicate(rb, num_envs)
        builder.default_shape_cfg.mu, builder.default_shape_cfg.ke, builder.default_shape_cfg.kd = FRICTION, CONTACT_KE, CONTACT_KD
        builder.add_ground_plane()
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverMuJoCo(self.model, solver="newton", integrator="implicitfast", cone="pyramidal",
                                                  njmax=500, nconmax=128, use_mujoco_contacts=False)  # fmt: skip
        self.state_0, self.state_1, self.control = self.model.state(), self.model.state(), self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase="explicit")
        self.contacts = self.pipeline.contacts()
        self.target = wp.to_torch(self.control.joint_target_q).view(num_envs, -1)
        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((2.0, 2.0, 0.0))

        # policy
        ck = torch.load(ckpt, map_location=self.dev)
        check_robot(ck.get("args"), ROBOT, f"Checkpoint {ckpt}")
        if "goal_frames" in ck["args"]:
            raise SystemExit(f"{ckpt}: pre-strided-goal checkpoint (args still carry goal_frames); this branch needs runs\n"
                             "started with the current train.py (acceleration-only world model, goal = ACTOR_GOAL_DIM).")
        self.H = ck["args"]["hist"]
        networks.AMP_DTYPE = torch.bfloat16 if ck["args"].get("amp", "none") == "bf16" else None
        self.policy = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=self.H).to(self.dev).eval()
        self.policy.load_state_dict(ck["pi"])
        self.default_q = torch.tensor(default_joint_pos_list(), device=self.dev)
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=self.dev)
        self.xi = torch.zeros(num_envs, XI_DIM, device=self.dev)
        self.xi[:, 0] = FRICTION

        self.reset()
        with wp.ScopedCapture() as cap:  # even SUBSTEPS: the ping-pong states end where they started
            self.simulate()
        self.graph = cap.graph

    def reset(self):
        """Every env starts at the first frame of its clip, in the reference state."""
        self.f = self.motion.clip_start[self.clip].clone()
        p, R, v, w, q, qd = self.motion.ref_state(self.f)
        quat = mat_to_quat(R)  # wxyz
        for state in (self.state_0, self.state_1):
            jq = wp.to_torch(state.joint_q).view(self.N, -1)
            jqd = wp.to_torch(state.joint_qd).view(self.N, -1)
            jq[:, 0:3], jq[:, 3:7], jq[:, 7:] = p, torch.cat((quat[:, 1:4], quat[:, :1]), -1), q[:, self.inv_order]
            # free-joint qd: COM linear velocity and angular velocity, both in world
            jqd[:, 0:3] = v + torch.cross(w, (R @ self.com.unsqueeze(-1)).squeeze(-1), dim=-1)
            jqd[:, 3:6], jqd[:, 6:] = w, qd[:, self.inv_order]
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        self.target[:, 7:] = q[:, self.inv_order]
        self.a_prev = torch.zeros(self.N, NJ, device=self.dev)
        self.hist = None
        self.ret = torch.zeros(self.N, device=self.dev)
        self.done = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.failed = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.sim_time = 0.0

    def state(self):
        """(p, R, v, w, q, qd): pelvis link frame (origin, world) and joints in policy order."""
        bq = wp.to_torch(self.state_0.body_q).view(self.N, self.nb, 7)[:, 0]
        bqd = wp.to_torch(self.state_0.body_qd).view(self.N, self.nb, 6)[:, 0]
        R = quat_to_mat(torch.cat((bq[:, 6:7], bq[:, 3:6]), -1))  # Newton quaternions are xyzw
        w = bqd[:, 3:6].clone()
        v = bqd[:, 0:3] - torch.cross(w, (R @ self.com.unsqueeze(-1)).squeeze(-1), dim=-1)  # COM -> link origin
        q = wp.to_torch(self.state_0.joint_q).view(self.N, -1)[:, 7:][:, self.order]
        qd = wp.to_torch(self.state_0.joint_qd).view(self.N, -1)[:, 6:][:, self.order]
        return bq[:, :3].clone(), R, v, w, q.clone(), qd.clone()

    def simulate(self):
        self.pipeline.collide(self.state_0, self.contacts)
        for _ in range(SUBSTEPS):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, CONTROL_DT / SUBSTEPS)
            self.state_0, self.state_1 = self.state_1, self.state_0

    @torch.no_grad()
    def step(self):
        """One 50 Hz control step: policy -> joint targets -> physics -> reward / termination."""
        S_now = self.state()
        o = self.mdp.obs(S_now, self.a_prev, self.xi)
        self.hist = o.unsqueeze(1).repeat(1, self.H, 1) if self.hist is None else torch.cat((self.hist[:, 1:], o.unsqueeze(1)), 1)
        a = self.policy(self.hist, self.motion.goal(self.f, S_now[0], S_now[1])[0])
        self.target[:, 7:] = (self.default_q + self.alpha * a)[:, self.inv_order]
        wp.capture_launch(self.graph)
        self.sim_time += CONTROL_DT
        S, f1, alive = self.state(), self.f + 1, ~self.done
        term = self.mdp.termination(S, f1)
        self.ret += torch.where(alive, self.mdp.reward(S, f1, a, self.a_prev), 0.0)
        self.failed |= term & alive
        self.done |= term | (f1 >= self.clip_end)
        self.a_prev, self.f = a, torch.minimum(f1, self.clip_end - 1)  # finished envs keep stepping in range

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def results(self) -> dict:
        norm = self.ret / ((self.motion.clip_len[self.clip] - 1).float() * MAX_STEP_REWARD)
        names = [self.motion.names[c] for c in self.clip.tolist()]
        return {
            "robot": ROBOT,
            "norm_return": norm.mean().item(),
            "n_failed": int(self.failed.sum().item()),
            "n_clips": len(names),
            "failed": [names[i] for i in self.failed.nonzero().flatten().tolist()],
            "per_env": {f"{i}:{names[i]}": round(norm[i].item(), 4) for i in range(self.N)},
        }


def main(args):
    viewer = newton.viewer.ViewerNull(num_frames=10**9) if args.headless else newton.viewer.ViewerGL()
    sim = Simulator(args.ckpt, args.num_envs, viewer, motion=args.motion, motion_dir=getattr(args, "motion_dir", None))
    while viewer.is_running() and not bool(sim.done.all()):
        sim.step()
        sim.render()
    res = sim.results()
    print(json.dumps({k: v for k, v in res.items() if k != "per_env"}, indent=1))
    viewer.close()


if __name__ == "__main__":
    main(ARGS)
