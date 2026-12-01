# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Unofficial reproduction of SuperMimic (differentiable world model for humanoid motion tracking) on Isaac Lab 3 kit-less with Newton/MuJoCo-Warp physics. Target: one G1 29-DoF tracker for 40 LAFAN1 clips. No linting, no unit-test suite, no build step; `README.md` has the full setup, hyperparameters and deviations, and `MILESTONES.md` the run history.

## Environment

Everything runs **inside the long-lived `supermimic` Docker container** (repo mounted at `/workspace/supermimic`, or `$SUPERMIMIC_WORKSPACE` — `run_container.sh`, `run_train.sh` and `tools/download_data.sh` all read that variable), not on the host. Isaac Lab (`IsaacLab/`), `data/`, `logs/` and `.cache/` are untracked and generated; each robot's *model description* is vendored into the tracked `assets/<robot>/` (URDF, MJCF, calibration, license; its `meshes` entry is a symlink into the ignored `data/`, because the STLs are tens of MB). No script hardcodes a home directory: GMR's checkout comes from `$GMR_DIR` (`tools/retarget_rp1.py`), every data/log path is derived from the repository location by `supermimic/robot_registry.py`.

```bash
tools/setup.sh                     # clone IsaacLab @ 46d6cc3, build kit-less image + supermimic:latest
docker/run_container.sh 0 128g     # start container (GPU index, memory cap)
tools/download_data.sh             # LAFAN1 CSVs + G1 URDF, converts to MJCF and USD
tools/sync_robot_assets.py --robot <robot> [--check]   # data/<robot>_description -> assets/<robot>
```

## Commands

Every entry point takes `--robot` (`g1`, `rp1`; `supermimic/robot_registry.py` lists them) and each robot
has its own checkpoints, clips (`data/lafan1_<robot>/`: 40 for G1, 77 for RP1) and assets.

```bash
docker exec supermimic python tools/test_env.py --robot <robot>            # sanity check: torch FK vs simulator (~1e-6)
docker exec supermimic python tools/bench.py --robot <robot>               # offline world-model/policy update benchmark
CPUS=0-23 ./run_train.sh <run> --robot <robot>                            # train in tmux session <run>; extra args go to train.py
docker exec -it supermimic tmux attach -t <run>
docker exec supermimic python supermimic/evaluate.py --robot <robot> --run_dir logs/<run> --watch   # score each new checkpoint
docker exec supermimic python supermimic/evaluate.py --robot <robot> --run_dir logs/<run> --ckpt <ckpt.pt> --record traj.npz
python supermimic/evaluate.py --robot <robot> --ckpt <ckpt.pt> --motion <clip> --visualizer newton_gl   # watch one clip live in the Newton viewer (--visualizer comes from add_launcher_args)
docker exec supermimic python tools/render.py traj.npz out.mp4 --clips <clip> --seconds 10   # robot from the npz, or --robot
docker exec supermimic python tools/plot.py logs/<run> --out results/success_curve.png       # robot/clip count from logs/<run>/args.json
```

Sim-to-sim in standalone Newton (no Isaac Lab; runs in the host `supermimic` conda env, same metrics as `evaluate.py`):
`python tools/sim2sim_newton.py --robot <robot> --ckpt logs/<run>/ckpt_XXXXXX.pt [--motion <clip>] [--motion_dir DIR] [--num_envs N] [--headless]` (defaults to one env per clip of the robot, or 1 env with `--motion`; explicit multiple envs repeat the selected motion; without `--headless` it opens Newton's GL viewer; results print to stdout). GPU contact ordering makes runs nondeterministic: the marginal clip `fallAndGetUp2_subject2` can flip between pass and fail.

Real G1 deployment (`deploy/`, Unitree SDK; the host `sim2real` conda env has unitree_sdk2py + onnxruntime on Python 3.8):
```bash
python deploy/export.py --robot g1 --ckpt logs/<run>/ckpt_014000.pt --clip dance1_subject1   # supermimic env: policy.onnx, <clip>.npz, <clip>_trace.npz in deploy/assets
<sim2real python> deploy/verify.py --policy deploy/assets/policy.onnx --motion deploy/assets/<clip>.npz --trace deploy/assets/<clip>_trace.npz
<sim2real python> deploy/deploy_g1.py --net <iface> --policy deploy/assets/policy.onnx --motion deploy/assets/<clip>.npz   # on the robot
```
See `deploy/README.md` for the robot procedure, remote buttons (B = emergency stop in every phase; all stops raise `Stop` and end in `damp()`) and the expected `verify.py` output (deploy vs fp32 policy ~1e-5; sim2sim itself runs bf16). `export.py --robot rp1` writes RP1 artifacts (obs 90, goal 710, 28 actions), but `deploy_g1.py`/`verify.py` are Unitree-specific: RP1 hardware needs its own controller.

There is no pytest suite: `tools/test_env.py` and `deploy/verify.py` are the checks, run directly. All `train.py` hyperparameters are argparse flags at the top of `supermimic/train.py`.

## Architecture

Training loop (`supermimic/train.py`, Algorithm A.1) per iteration: collect sim steps with noisy actions into a replay buffer -> fit the world model on k=8-step autoregressive windows -> BPTT the policy through H=32 imagined world-model steps from buffer states, plus critic update on GAE targets.

- `robot_registry.py`: `--robot` -> profile module (`g1`, `rp1`), plus the import-light path helpers (`motion_dir`, `mjcf_path`, `urdf_path`, `usd_dir`, `assets_dir`, `clips`), `check_robot` (a checkpoint from another robot exits with advice) and the profile contract. `mjcf_path`/`urdf_path` prefer the tracked `assets/<robot>/` and fall back to the downloaded `data/<robot>_description/`. A new robot is one module exporting `NAME`, `ROBOT_CFG`, `MJCF_PATH`, `USD_PATH`, `MOTION_DIR`, `JOINT_NAMES`, `TRACKED_BODIES`, `COM_BODY`, `motor_params`, `action_scale`, `default_joint_pos_list`, plus one `PROFILES` entry.
- `active_robot.py`: resolves the profile once from `SUPERMIMIC_ROBOT` and re-exports it with `NUM_J` / `GOAL_FRAME_DIM`; everything else (kinematics, mdp, env, networks, buffer) is robot-agnostic through it. Scripts must call `robot_registry.select()` *before* importing any module that reaches `active_robot`.
- `robot.py`: G1 asset/actuator config (BeyondMimic actuators); spawns the pre-converted USD with the `mujoco` physics variant. `rp1.py`: RoboParty RP1 (28 DoF, PartyMimic gains, root body `base_link`, COM body `waist_yaw_link`).
- `env.py`: `TrackingSim` / `make_sim` wrap Isaac Lab (Newton + MJWarp, 50 Hz, 4 substeps); return-based reset-state sampling over motion bins.
- `motion.py`: loads CSVs, resamples 30->50 Hz, computes velocities and body poses via `kinematics.py` (differentiable torch FK); `goal(f, p, R)` returns the strided (actor, wm) goal — actor 730/710 dims, critic gets the extra rel_pos; `rotations.py` is quaternion/6D helpers.
- `mdp.py`: observations (no reference-relative orientation since the strided-goal rebase), tracking reward, termination, sim context xi; `dimensions.py` derives STATE_DIM/XI_DIM from the profile, `reset_sampling.py` the bin-return update. The reward/obs/termination are **analytic** and shared between the simulator and the world model's imagined rollouts, so keep them differentiable and torch-only.
- `networks.py`: `WorldModel` (predicts frame-local increments on heading-invariant features), `Policy` (motion encoder -> latent z + shared decoder), `Critic`.
- `buffer.py`: replay buffer of sim states. `evaluate.py`: each clip once from frame 0, no DR/noise, deterministic; failure = training termination; `--record` writes the robot name into the npz.

## Gotchas

- Do not use `ulimit -v`: Isaac Lab/Warp reserve ~430 GB of virtual address space; cap memory with the container cgroup instead. Rootless docker ignores `--cpuset-cpus`; use `CPUS=` (taskset) in `run_train.sh`.
- Kit-less URDF/MJCF importers fail inside a running Isaac Lab process, so the USD is converted offline (`tools/mjcf_to_usd.py --robot <robot>`); don't import assets at runtime.
- The profile loads `assets/<robot>/` when it exists, while `tools/urdf_to_mjcf.py` and the download scripts write `data/<robot>_description/`. After regenerating a model run `tools/sync_robot_assets.py --robot <robot>`, otherwise training silently keeps using the vendored copy (`--check` reports the drift; `rp1.py` exits if MJCF and URDF come from different directories).
- The robot is process-wide and read once: a module that imports `supermimic.active_robot` before `--robot` is applied silently gets G1. In every script, `select(args.robot)` precedes those imports (see `tools/sim2sim_newton.py`, which also stays importable from `deploy/export.py`).
- First training iterations are slow while `torch.compile` builds kernels (cached in `.cache/`). MLP matmuls use bf16 autocast; state integration, FK and rewards stay fp32.
- Self-collisions are disabled by design. LAFAN1 data is CC BY-NC-ND and must not be committed.
- This branch follows the acceleration-only world model + strided goal (upstream `2a26b2f`, rebased in): obs lost the 6 reference-orientation channels (G1 93 / RP1 90) and checkpoints carry no `goal_frames`; pre-rebase checkpoints are rejected with an explicit error, not silently mis-shaped (the `legacy/pre-rebase-main` tag still loads them for old runs). The deploy goal is rebuilt per step from the IMU rotation (`deploy_g1.py goal_at`), so exported npz files store `goal_static`/`goal_window_R`, not a static goal array.
