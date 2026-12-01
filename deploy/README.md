# Deploying a SuperMimic policy (RP1)

Export tooling and the on-robot protocol for the RoboParty RP1 (28 DoF). The live controller loop is
always per-hardware: this checkout ships the exporter and the contract a controller must implement.
The bring-up toolchain written for the first reproduction robot (29 DoF, SDK-based) was removed with
its profile — it stays in the git history and is the reference for the phase machine below.

| File | Runs in | Does |
|---|---|---|
| `export.py` | `supermimic` env (GPU, torch, Newton) | checkpoint -> `policy.onnx`, `<clip>.npz` (motion), `<clip>_trace.npz` (sim2sim rollout) |
| `assets/` | — | export output (git-ignored; the motion files derive from LAFAN1, CC BY-NC-ND) |

## 1. Export

```bash
conda activate supermimic
python deploy/export.py --robot rp1 --ckpt logs/rp1_lafan1_v2/ckpt_XXXXXX.pt --clip walk1_subject1 --out deploy/assets/rp1_walk1
```

Shapes follow the profile (RP1: 28 actions, obs 90, actor goal 710, `hist=10` at 50 Hz). `--clip` is
any CSV stem in `data/lafan1_rp1` (77 clips); every clip starts from the profile's standing pose.
The ONNX policy is fp32 — training and sim2sim run the MLPs under bf16 autocast, so a controller
comparing its actions with the recorded trace should expect ~1e-5 against the fp32 policy and ~5e-2
worst case against the bf16 rollout.

## 2. What the files contain

`policy.onnx`: `(obs_hist (1, 10, 90), goal (1, 710)) -> action (1, 28)`; joint target =
`default_q + action_scale * action`, per joint, at 50 Hz control with training `kp`/`kd`.

`<clip>.npz` — the reference, index 0 = first frame of the clip:

| Key | Shape | Meaning |
|---|---|---|
| `goal_static` | (T, 10, 67) | per window frame: reference q, 0.1·q̇, root displacement and twist in the clip's yaw frame (velocities zeroed where the clip records none) |
| `goal_window_R` | (T, 10, 3, 3) | reference root rotation of the 10 strided window frames (5 steps apart, ~0.9 s lookahead) |
| `root_R`, `q` | (T, 3, 3), (T, 28) | full-clip reference pose, for analysis |
| `robot`, `joint_names`, `default_q`, `action_scale`, `kp`, `kd`, `hist`, `control_dt` | — | the profile values the policy was trained with, in CSV column order (RP1: MJCF tree order) |

The actor goal is **not** a static array: since the strided-goal rebase each window frame carries the
reference root orientation *relative to the robot root* (6D = first two columns). The controller
rebuilds it every step from the live IMU rotation R:

```python
def goal_at(f, R):                       # f = current reference frame, R = current base rotation
    st = npz["goal_static"][f]           # (10, 67)
    win = align @ npz["goal_window_R"][f]  # align: start-heading map fixed at engage time
    rel = np.einsum("ij,tjk->tik", R.T, win)[:, :, :2].reshape(10, 6)
    return np.concatenate((st, rel), -1).reshape(-1)                      # (710,)
```

`align` rotates the whole clip about z so its first frame faces the direction the robot faces when
tracking is engaged.

## 3. The trace

`<clip>_trace.npz` is the same clip rolled out by `tools/sim2sim_newton.py` (standalone Newton):
per step the motor `q`/`dq`, the base IMU quaternion and gyroscope, and the policy actions the
rollout applied, plus `failed` and `norm_return`. A controller port validates itself by replaying
this stream through its own observation/goal assembly and comparing its commands with the recorded
actions **before** touching hardware; disagreement means the port diverges from `supermimic/mdp.py`,
not the network.

## 4. Controller checklist (RP1 port)

1. Read the RoboParty low-state at >= 50 Hz: joint positions/velocities, base quaternion, base gyro.
2. Build the observation exactly as `supermimic/mdp.py` (the only truth): `q − q_default`, `q̇`,
   gyro ω, projected gravity, previous action; 10-frame history, oldest first; no noise at deploy.
3. `goal = goal_at(f, R)`; advance `f` by one 50 Hz frame per control step; after the last frame,
   keep holding it (tracking never loops or auto-exits).
4. `action = policy(obs_hist, goal)` -> PD target as above, clipped to effort limits.
5. Phase machine as in the reference bring-up: zero torque -> 2 s move to the clip's first pose
   (training kp×3, kd) -> hold -> tracking -> damping exit (kp = 0, kd = 8 after 1 s). Every stop —
   emergency button, normal stop, lost state stream (> 0.1 s), tilt past the training termination
   (|R_ref[2,2] − R[2,2]| > 0.8) or Ctrl-C — raises the same stop path and ends in damping.
6. Run the control loop on the robot's own computer and check its step time stays well under the
   20 ms budget.

Safety: hang the robot for the first sweeps, keep the vendor emergency stop within reach, start with
a `walk*` clip (the library's mildest tier; `fallAndGetUp*` clips lie down on purpose), and remember
that a dropped controller process leaves the motors to whatever the SDK does — damping is not
guaranteed after exit.
