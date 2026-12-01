# Deploying on the real Unitree G1

Runs a SuperMimic tracking policy on a Unitree G1 (29 DoF) through the Unitree SDK (`unitree_sdk2py`), and checks the
deploy code against the Newton sim-to-sim rollout before it touches the robot.

| File | Runs in | Does |
|---|---|---|
| `export.py` | `supermimic` env (GPU, torch, Newton) | checkpoint -> `policy.onnx`, `<clip>.npz` (motion), `<clip>_trace.npz` (sim2sim rollout) |
| `verify.py` | robot env | replays the trace through the deploy controller over loopback DDS and compares its commands with sim2sim |
| `deploy_g1.py` | robot env | the controller for the real robot |

The robot env needs only Python >= 3.8, `numpy`, `onnxruntime` and [`unitree_sdk2py`](https://github.com/unitreerobotics/unitree_sdk2_python) (with `cyclonedds==0.10.2`); no torch and no `supermimic` package. On this machine the `sim2real` conda env has all of them.

When launched directly, `deploy_g1.py` checks its dependencies before loading the controller. If they are
missing, it checks the `sim2real` environment in the same Conda installation and restarts with that Python,
preserving all arguments. It prints the selected interpreter. If no usable environment is found, it exits with
an activation hint before initializing DDS. This does not change the active environment of your shell;
`export.py` still needs `supermimic`, and `verify.py` needs `sim2real`.

## 1. Export

```bash
conda activate supermimic
python deploy/export.py --robot g1 --ckpt logs/lafan1_main/ckpt_014000.pt --clip dance1_subject1
```

Writes to `deploy/assets/` (git-ignored; the motion files derive from LAFAN1, CC BY-NC-ND). The shapes
below are G1's; `--robot rp1` exports the RP1 profile instead (obs 90, goal 710, 28 actions), which the
controller here cannot run — it needs a RoboParty low-level SDK:

- `policy.onnx`: fp32 policy, inputs `obs_hist` (1, 10, 93) and `goal` (1, 730), output `action` (1, 29).
- `dance1_subject1.npz`: the reference-only strided goal parts per frame (`goal_static`, 10 window frames x 67) and
  their reference rotations (`goal_window_R`), plus the clip's first pose, PD gains, default joint positions and
  action scale, all as in training (`supermimic/robot.py`). The actor goal itself is rebuilt per step from the IMU.
- `dance1_subject1_trace.npz`: the clip rolled out once in standalone Newton by `tools/sim2sim_newton.py`, logged as the
  robot would report it (motor q/dq, pelvis IMU quaternion and gyroscope) together with the policy's actions.
  The rollout's normalized return is printed (~0.84 for this clip).

`--clip` is any of the 40 clip names in `data/lafan1_g1`. Every clip starts from a standing pose.

### Select another LAFAN1 motion

For example, export `dance1_subject2` into its own directory so the policy, motion and trace stay together:

```bash
conda activate supermimic
CLIP=dance1_subject2
python deploy/export.py --ckpt logs/lafan1_main/ckpt_014000.pt --clip "$CLIP" --out "deploy/assets/$CLIP"

conda activate sim2real
python deploy/verify.py --policy "deploy/assets/$CLIP/policy.onnx" \
    --motion "deploy/assets/$CLIP/$CLIP.npz" --trace "deploy/assets/$CLIP/${CLIP}_trace.npz"
```

After the robot setup and checks below, launch with the actual robot-facing network interface:

```bash
python deploy/deploy_g1.py --net enp3s0 --policy "deploy/assets/$CLIP/policy.onnx" \
    --motion "deploy/assets/$CLIP/$CLIP.npz"
```

Replace `CLIP` with a CSV basename from `data/lafan1_g1` (without `.csv`). The exporter uses `--clip`
with a motion name; the deploy controller uses `--motion` with the exported `.npz` path. Tracking reaches
the last reference frame and continues running the policy on that frame until stopped; it does not loop or exit
automatically. Export and replay validation do not establish hardware stability for a new motion.

## 2. Verify without a robot

```bash
conda activate sim2real
python deploy/verify.py --policy deploy/assets/policy.onnx --motion deploy/assets/dance1_subject1.npz \
    --trace deploy/assets/dance1_subject1_trace.npz
```

Each logged step is published as an `rt/lowstate` message on `lo`, the deploy `Controller` computes its action from
it, and the published `rt/lowcmd` is checked. The IMU heading is turned by `--yaw` (1 rad) to test the heading
alignment. To compare like with like, the previous action in the observation is the one sim2sim applied. Expected
output (6573 steps, about 3.5 min):

```
  action vs sim2sim fp32 policy      max ~1e-05   <- same network, same inputs
  action vs sim2sim bf16 policy      max ~5e-02   mean ~3e-03   <- sim2sim runs the MLPs in bf16, the robot in fp32
  LowCmd q vs sim2sim target (rad)   max ~1e-02   mean ~1e-03
  LowCmd kp / kd vs training         0
  LowCmd crc valid                   True
  Controller.step                    ~2 ms median (budget 20 ms)
```

The fp32 policy closes the loop as well as bf16 in Newton (all 40 clips: normalized return 0.834, 1 failure,
the marginal `fallAndGetUp2_subject2`). Check the `Controller.step` time on the robot's own computer.

## 3. Run on the robot

### Setup (once)

- **Computer.** Either the G1's onboard computer or a laptop on the robot's Ethernet. A laptop needs a static address
  on the robot's subnet (Unitree's convention: `192.168.123.222`, netmask `255.255.255.0`); check with
  `ping 192.168.123.161`. Find the interface name with `ip a` (e.g. `enp3s0`; on the onboard computer usually `eth0`).
- **Python env.** Python >= 3.8 with `numpy`, `onnxruntime` and `unitree_sdk2py` (install it from source as in its
  README; it pins `cyclonedds==0.10.2`). Run `verify.py` (section 2) in this same env, ideally on this same computer:
  it also reports the control step time, which must stay well under 20 ms.
- **Files.** Copy `deploy_g1.py`, `policy.onnx` and `<clip>.npz` to that computer.

### Before every run

- `verify.py` passed for this checkpoint and clip.
- Robot hanging on a gantry, area clear, battery charged, the remote in hand, and a second person ready to use
  Unitree's own emergency stop (see your G1 manual; it works without this script).
- Start with a calm clip such as `walk1_subject1`. Some clips are hard (the `fallAndGetUp*` clips lie down on
  purpose). Every clip starts standing, and the robot turns into the clip relative to the heading it has when you
  press A.

### Starting

1. Power on the robot and wait for it to boot, hanging on the gantry. Put it in **debug mode**: in zero-torque mode,
   press **L2 + R2** (as in Unitree's `unitree_rl_gym` deploy guide). Debug mode stops Unitree's own controller so the
   robot accepts low-level commands.
2. Run
   ```bash
   python deploy_g1.py --net enp3s0 --policy policy.onnx --motion dance1_subject1.npz
   ```
   and wait for `Connected to the robot.` If it never appears, the interface or network is wrong.
3. Use the remote as below.

### Remote buttons

| Button | When | Effect |
|---|---|---|
| **start** | zero torque (after launch) | move the joints to the clip's first pose over 2 s, then hold it |
| **A** | holding the start pose | start tracking the clip (lower the robot onto its feet first) |
| **select** | tracking | normal stop: damping |
| **B** | any time | **emergency stop**: damping at once |

Press each button deliberately (start, A and select are read every 20 ms). B is latched at the 500 Hz state rate, so
even a very short press counts.

| Phase | What the robot does | Command (per joint) |
|---|---|---|
| zero torque | limp | kp = kd = 0 |
| move to start (2 s), hold | stands stiffly in the clip's first pose | training kp x 3, training kd |
| tracking (50 Hz) | follows the clip, then keeps holding its last frame until select | policy target, training kp/kd |
| damping (1 s, then the script exits) | sags slowly, joints resist motion | kp = 0, kd = 8 |

### Stops

Every stop ends in 1 s of damping, after which the script exits.

| Trigger | Phase | Message |
|---|---|---|
| **B** on the remote | any | `Stop: emergency stop (B).` |
| no LowState from the robot for 0.1 s (cable, network, robot fault) | any | `Stop: no LowState for 0.1 s.` |
| pelvis tilt off the clip's by more than the training termination (\|R_ref[2,2] - R[2,2]\| > 0.8) | tracking | `Stop: tilted past the training termination.` |
| Ctrl-C in the terminal | any | |

All of these run inside `deploy_g1.py`. If that process or its computer hangs, or the command link drops, they cannot
act, which is why Unitree's emergency stop has to be within reach. The script does not control what the motors do
after it exits; keep the robot on the gantry (or let it sit down in damping) before the 1 s runs out.

Untested on hardware: the hold stiffness (x3) and the damping gain (8).

The stops were checked on a fake robot over loopback DDS. Each of these ended in damping within one control step:
B in every phase, the link dropping during tracking, and a 90° tilt.

## How the controller matches training

- Joint order: the SDK motor order (0-28: left leg, right leg, waist, left arm, right arm) is the training joint order.
- Observation (93): `q - q_default`, `dq`, pelvis gyroscope, gravity in the pelvis frame, previous action; 10 steps of
  history, oldest first. The reference-relative orientation lives in the goal now: per step the controller takes
  `goal_static[f]` and appends the first two columns of `R^T (align * R_window[f])` for each of the 10 window frames.
- Action: PD target `q_default + 0.25 * effort_limit / kp * a`, sent with the training kp/kd (BeyondMimic gains, 10 Hz
  natural frequency on the motor armature) in `mode_pr = PR`.
- Heading: at the A press, the clip is rotated about z so its first frame faces the way the pelvis faces.
