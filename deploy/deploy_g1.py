"""Run a SuperMimic tracking policy on the real Unitree G1 (29 DoF) through unitree_sdk2py.

Needs only numpy, onnxruntime and unitree_sdk2py (Python >= 3.8). Procedure and checks: deploy/README.md.

    python deploy_g1.py --net enp3s0 --policy policy.onnx --motion dance1_subject1.npz

zero torque -> [start] -> move to the clip's first pose and hold -> [A] -> track -> [select] -> damping.
[B] (emergency stop) in any phase, no LowState for 0.1 s, tilting over, or Ctrl-C -> damping.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


def ensure_deploy_environment():
    """Use the sibling sim2real conda env when the current Python lacks dependencies."""
    required = ("numpy", "onnxruntime", "unitree_sdk2py")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if not missing:
        return
    # Support both a named conda environment and base, without machine-specific paths.
    prefix = Path(sys.prefix)
    envs = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
    python = envs / "sim2real" / "bin" / "python"
    if python.is_file() and python.resolve() != Path(sys.executable).resolve():
        check = subprocess.run(
            [str(python), "-c", "import numpy, onnxruntime; from unitree_sdk2py.core.channel import ChannelFactoryInitialize"],
            capture_output=True, text=True,
        )
        if check.returncode == 0:
            print(f"Missing {', '.join(missing)} in {sys.executable}; switching to {python}", file=sys.stderr, flush=True)
            os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(
        f"Deployment dependencies missing in {sys.executable}: {', '.join(missing)}.\n"
        "Activate the deployment environment with `conda activate sim2real`, then rerun this command.\n"
        "That environment must provide numpy, onnxruntime and unitree_sdk2py."
    )


if __name__ == "__main__":
    ensure_deploy_environment()

import numpy as np
import onnxruntime as ort
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTOR = 29  # SDK motor order is the policy's joint order (supermimic/robot.py G1_JOINT_NAMES)
START, SELECT, A, B = 2, 3, 8, 9  # wireless_remote button bits; B is the emergency stop
HOLD_KP_SCALE = 3.0  # stiffer PD while moving to and holding the start pose
DAMPING_KD = 8.0
MAX_TILT = 0.8  # training termination: |R_ref[2,2] - R[2,2]|
STATE_TIMEOUT = 0.1  # s without LowState (published at 500 Hz) before stopping


class Stop(Exception):
    """Ends the run in damping."""


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def yaw_mat(R: np.ndarray) -> np.ndarray:
    c, s = R[0, 0], R[1, 0]
    n = np.sqrt(c * c + s * s + 1e-9)
    return np.array([[c / n, -s / n, 0.0], [s / n, c / n, 0.0], [0.0, 0.0, 1.0]])


class Controller:
    def __init__(self, policy: str, motion: str):
        m = np.load(motion)
        # goal_static: (T, 10, 67) reference-only goal parts; goal_window_R: (T, 10, 3, 3) reference rotations of
        # the strided window. The full actor goal is rebuilt per step from the IMU rotation (see goal_at).
        self.goal_static, self.win_R = m["goal_static"].astype(np.float32), m["goal_window_R"]
        self.ref_R, self.ref_q = m["root_R"], m["q"]
        self.kp, self.kd = m["kp"].astype(np.float32), m["kd"].astype(np.float32)
        self.default_q, self.scale = m["default_q"].astype(np.float32), m["action_scale"].astype(np.float32)
        self.H, self.dt = int(m["hist"]), float(m["control_dt"])
        self.policy = ort.InferenceSession(policy, providers=["CPUExecutionProvider"])

        self.low_state, self.buttons, self.estop, self.crc = None, 0, False, CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self.on_state, 10)
        while self.low_state is None:
            time.sleep(self.dt)
        print("Connected to the robot.")

    def on_state(self, msg: LowState_):
        self.low_state, self.t_state = msg, time.monotonic()
        self.buttons = struct.unpack("H", bytes(msg.wireless_remote[2:4]))[0]
        self.estop |= self.pressed(B)  # latched here, at the state rate, so a short press is never missed

    def pressed(self, button: int) -> bool:
        return bool((self.buttons >> button) & 1)

    def motor_q(self) -> np.ndarray:
        return np.array([self.low_state.motor_state[i].q for i in range(NUM_MOTOR)], dtype=np.float32)

    def send(self, q, kp, kd):
        """Write a LowCmd, unless the emergency stop was pressed or the robot stopped reporting its state."""
        if self.estop:
            raise Stop("emergency stop (B)")
        if time.monotonic() - self.t_state > STATE_TIMEOUT:
            raise Stop(f"no LowState for {STATE_TIMEOUT} s")
        self.write(q, kp, kd)

    def write(self, q, kp, kd):
        self.cmd.mode_pr, self.cmd.mode_machine = 0, self.low_state.mode_machine  # PR: ankles in pitch/roll
        for i in range(NUM_MOTOR):
            c = self.cmd.motor_cmd[i]
            c.mode, c.q, c.dq, c.kp, c.kd, c.tau = 1, float(q[i]), 0.0, float(kp[i]), float(kd[i]), 0.0
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def wait(self, button: int, q, kp, kd):
        """Send a fixed command until the button is pressed."""
        while not self.pressed(button):
            self.send(q, kp, kd)
            time.sleep(self.dt)

    def move_to_start(self, seconds: float = 2.0):
        q0, n = self.motor_q(), int(seconds / self.dt)
        for i in range(1, n + 1):
            self.send(q0 + (self.ref_q[0] - q0) * i / n, HOLD_KP_SCALE * self.kp, self.kd)
            time.sleep(self.dt)

    def reset(self):
        """Start tracking from the clip's first frame, turned to the robot's current heading."""
        R = quat_to_mat(np.array(self.low_state.imu_state.quaternion))
        self.align = yaw_mat(R) @ yaw_mat(self.ref_R[0]).T
        self.f, self.hist, self.a_prev = 0, None, np.zeros(NUM_MOTOR, dtype=np.float32)

    def step(self):
        """One control step from the latest LowState: observation -> policy -> PD targets."""
        s = self.low_state
        q = self.motor_q()
        dq = np.array([s.motor_state[i].dq for i in range(NUM_MOTOR)], dtype=np.float32)
        R = quat_to_mat(np.array(s.imu_state.quaternion))  # pelvis IMU, wxyz
        ref_R = self.align @ self.ref_R[self.f]
        if abs(ref_R[2, 2] - R[2, 2]) > MAX_TILT:
            raise Stop("tilted past the training termination")
        gyro = np.array(s.imu_state.gyroscope, dtype=np.float32)  # pelvis frame
        o = np.concatenate((q - self.default_q, dq, gyro, -R[2], self.a_prev))
        o = o.astype(np.float32)[None]
        self.hist = np.repeat(o, self.H, 0) if self.hist is None else np.concatenate((self.hist[1:], o))
        a = self.policy.run(None, {"obs_hist": self.hist[None], "goal": self.goal_at(self.f, R)[None]})[0][0]
        self.send(self.default_q + self.scale * a, self.kp, self.kd)
        self.a_prev, self.f = a, min(self.f + 1, len(self.goal_static) - 1)

    def goal_at(self, f: int, R: np.ndarray) -> np.ndarray:
        """Strided actor goal for frame f under the live pelvis rotation R (mat_to_6d: first two columns)."""
        st = self.goal_static[f]  # (10, 67)
        win = self.align @ self.win_R[f]  # window rotations mapped into the robot's heading frame
        rel = np.einsum("ij,tjk->tik", R.T, win)[:, :, :2].reshape(st.shape[0], 6).astype(np.float32)
        return np.concatenate((st, rel), -1).reshape(-1)

    def run(self):
        self.reset()
        t = time.perf_counter()
        while not self.pressed(SELECT):
            self.step()
            t += self.dt
            time.sleep(max(0.0, t - time.perf_counter()))

    def damp(self, seconds: float = 1.0):
        zero = np.zeros(NUM_MOTOR)
        for _ in range(int(seconds / self.dt)):
            self.write(zero, zero, np.full(NUM_MOTOR, DAMPING_KD))
            time.sleep(self.dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=str, required=True, help="network interface connected to the robot")
    parser.add_argument("--policy", type=str, required=True)
    parser.add_argument("--motion", type=str, required=True)
    args = parser.parse_args()

    ChannelFactoryInitialize(0, args.net)
    ctrl = Controller(args.policy, args.motion)
    zero = np.zeros(NUM_MOTOR)
    try:
        print("Zero torque. Press start to move to the start pose (B: emergency stop, any time).")
        ctrl.wait(START, zero, zero, zero)
        ctrl.move_to_start()
        print("Holding the start pose. Press A to track.")
        ctrl.wait(A, ctrl.ref_q[0], HOLD_KP_SCALE * ctrl.kp, ctrl.kd)
        print("Tracking. Press select to stop.")
        ctrl.run()
    except Stop as e:
        print(f"Stop: {e}.")
    finally:
        print("Damping.")
        ctrl.damp()


if __name__ == "__main__":
    main()
