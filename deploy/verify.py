"""Check deploy_g1.py against the sim2sim rollout without a robot (run in the robot's Python env).

Replays <clip>_trace.npz (recorded by export.py in standalone Newton) as LowState messages over DDS on the loopback
interface, steps the deploy Controller on each one, and compares the LowCmd it publishes with the sim2sim policy.
The IMU heading is turned by --yaw, since the robot never starts facing the clip's heading.

    python deploy/verify.py --policy deploy/assets/policy.onnx --motion deploy/assets/dance1_subject1.npz \
        --trace deploy/assets/dance1_subject1_trace.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deploy_g1 import NUM_MOTOR, Controller


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=str, required=True)
    parser.add_argument("--motion", type=str, required=True)
    parser.add_argument("--trace", type=str, required=True)
    parser.add_argument("--yaw", type=float, default=1.0, help="IMU heading offset (rad)")
    args = parser.parse_args()

    tr = np.load(args.trace)
    c, s = np.cos(args.yaw / 2), np.sin(args.yaw / 2)
    w, x, y, z = tr["quat"].T
    quat = np.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), -1)  # q_yaw * q (wxyz)

    def state(k: int) -> LowState_:
        msg = unitree_hg_msg_dds__LowState_()
        msg.tick, msg.mode_machine = k + 1, 5
        msg.imu_state.quaternion, msg.imu_state.gyroscope = quat[k].tolist(), tr["gyro"][k].tolist()
        for i in range(NUM_MOTOR):
            msg.motor_state[i].q, msg.motor_state[i].dq = float(tr["q"][k, i]), float(tr["dq"][k, i])
        return msg

    def wait(cond):
        t = time.time()
        while not cond():
            assert time.time() - t < 2.0, "DDS timeout"
            time.sleep(1e-4)

    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowstate", LowState_)
    pub.Init()
    cmds = []
    ChannelSubscriber("rt/lowcmd", LowCmd_).Init(cmds.append, 10)

    connected = threading.Event()

    def publish_first_state():  # until the Controller has connected
        while not connected.is_set():
            pub.Write(state(0))
            time.sleep(0.01)

    threading.Thread(target=publish_first_state, daemon=True).start()
    ctrl = Controller(args.policy, args.motion)
    connected.set()
    time.sleep(0.05)

    actions, sent, step_ms = [], [], []
    for k in range(len(tr["q"])):
        msg = state(k)
        pub.Write(msg)
        wait(lambda: ctrl.low_state.tick == msg.tick)
        if k == 0:
            ctrl.reset()
            cmds.clear()
        t = time.perf_counter()
        ctrl.step()
        step_ms.append(1e3 * (time.perf_counter() - t))
        wait(lambda: len(cmds) == k + 1)
        actions.append(ctrl.a_prev)
        ctrl.a_prev = tr["action"][k]  # feed back the action sim2sim applied, so both policies see the same inputs
        sent.append([[m.q, m.kp, m.kd] for m in cmds[k].motor_cmd[:NUM_MOTOR]])

    actions, sent = np.array(actions), np.array(sent)
    err = {
        "action vs sim2sim fp32 policy": actions - tr["action_fp32"],
        "action vs sim2sim bf16 policy": actions - tr["action"],
        "LowCmd q vs sim2sim target (rad)": sent[..., 0] - (ctrl.default_q + ctrl.scale * tr["action"]),
        "LowCmd kp vs training": sent[..., 1] - ctrl.kp,
        "LowCmd kd vs training": sent[..., 2] - ctrl.kd,
    }
    print(f"{len(actions)} steps (sim2sim: norm return {float(tr['norm_return']):.4f}, failed {bool(tr['failed'])})")
    for name, e in err.items():
        print(f"  {name:34s} max {np.abs(e).max():.2e}  mean {np.abs(e).mean():.2e}")
    print(f"  LowCmd crc valid                   {all(CRC().Crc(m) == m.crc for m in cmds)}")
    print(f"  Controller.step                    {np.median(step_ms):.1f} ms median, {np.percentile(step_ms, 99):.1f} ms p99"
          f" (budget {1e3 * ctrl.dt:.0f} ms)")  # fmt: skip


if __name__ == "__main__":
    main()
