# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Unofficial reproduction of SuperMimic (differentiable world model for humanoid motion tracking) on Isaac Lab 3 kit-less with Newton/MuJoCo-Warp physics. Target: one RoboParty RP1 28-DoF tracker for 77 LAFAN1 clips (the older 29-DoF profile was removed from this branch; see git history). No linting, no unit-test suite, no build step; `README.md` has the full setup, hyperparameters and deviations, and `MILESTONES.md` the run history.

## Environment

Everything runs **inside the long-lived `supermimic` Docker container** (repo mounted at `/workspace/supermimic`, or `$SUPERMIMIC_WORKSPACE` — `run_container.sh` and `run_train.sh` read that variable), not on the host. Isaac Lab (`IsaacLab/`), `data/`, `logs/` and `.cache/` are untracked and generated; `assets/<robot>/` is the single home for model files: the tracked URDF, MJCF, calibration, constants and license, plus the git-ignored STL meshes under `assets/<robot>/meshes/` (fetched by `tools/download_rp1.sh`; `data/` holds no robot model files). No script hardcodes a home directory: GMR's checkout comes from `$GMR_DIR` (`tools/retarget_rp1.py`), every data/log path is derived from the repository location by `supermimic/robot_registry.py`.

```bash
tools/setup.sh                     # clone IsaacLab @ 46d6cc3, build kit-less image + supermimic:latest
docker/run_container.sh 0 128g     # start container (GPU index, memory cap)
tools/download_rp1.sh              # RP1 model files straight into assets/rp1/ (meshes included)
```

## Commands

Every entry point takes `--robot` (`rp1` is the only profile on this branch; `supermimic/robot_registry.py` lists them) and each robot
has its own checkpoints, clips (`data/lafan1_<robot>/`: 77 for RP1) and assets.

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

Deployment (`deploy/`, export side only): `python deploy/export.py --robot rp1 --ckpt logs/<run>/ckpt_XXXXXX.pt --clip walk1_subject1 --out deploy/assets/rp1_walk1` (supermimic env) writes `policy.onnx` (fp32) + motion/trace npz. `deploy/README.md` documents the artifact protocol (obs 90, goal 710, 28 actions; `goal_static`/`goal_window_R`, the goal rebuilt per step from the IMU) and the controller checklist — the RP1 hardware loop (RoboParty low-level SDK) is still to be ported; the SDK controller and trace-replay verifier for the first reproduction robot were removed with its profile and live in git history.

There is no pytest suite: `tools/test_env.py` and the `tools/test_*.py` units are the checks, run directly. All `train.py` hyperparameters are argparse flags at the top of `supermimic/train.py`.

## Architecture

Training loop (`supermimic/train.py`, Algorithm A.1) per iteration: collect sim steps with noisy actions into a replay buffer -> fit the world model on k=8-step autoregressive windows -> BPTT the policy through H=32 imagined world-model steps from buffer states, plus critic update on GAE targets.

- `robot_registry.py`: `--robot` -> profile module (currently only `rp1`), plus the import-light path helpers (`motion_dir`, `mjcf_path`, `urdf_path`, `usd_dir`, `assets_dir`, `clips`), `check_robot` (a checkpoint from another robot exits with advice) and the profile contract. `mjcf_path`/`urdf_path` read `assets/<robot>/` — the single home for model files (`data/` holds none). A new robot is one module exporting `NAME`, `ROBOT_CFG`, `MJCF_PATH`, `USD_PATH`, `MOTION_DIR`, `JOINT_NAMES`, `TRACKED_BODIES`, `COM_BODY`, `motor_params`, `action_scale`, `default_joint_pos_list`, plus one `PROFILES` entry.
- `active_robot.py`: resolves the profile once from `SUPERMIMIC_ROBOT` and re-exports it with `NUM_J` / `GOAL_FRAME_DIM`; everything else (kinematics, mdp, env, networks, buffer) is robot-agnostic through it. Scripts must call `robot_registry.select()` *before* importing any module that reaches `active_robot`.
- `rp1.py`: RoboParty RP1 (28 DoF, PartyMimic gains, root body `base_link`, COM body `waist_yaw_link`); builds the `ArticulationCfg` that spawns the pre-converted USD with the `mujoco` physics variant.
- `env.py`: `TrackingSim` / `make_sim` wrap Isaac Lab (Newton + MJWarp, 50 Hz, 4 substeps); return-based reset-state sampling over motion bins.
- `motion.py`: loads CSVs, resamples 30->50 Hz, computes velocities and body poses via `kinematics.py` (differentiable torch FK); `goal(f, p, R)` returns the strided (actor, wm) goal — actor 710 dims on RP1, critic gets the extra rel_pos; `rotations.py` is quaternion/6D helpers.
- `mdp.py`: observations (no reference-relative orientation since the strided-goal rebase), tracking reward, termination, sim context xi; `dimensions.py` derives STATE_DIM/XI_DIM from the profile, `reset_sampling.py` the bin-return update. The reward/obs/termination are **analytic** and shared between the simulator and the world model's imagined rollouts, so keep them differentiable and torch-only.
- `networks.py`: `WorldModel` (predicts frame-local increments on heading-invariant features), `Policy` (motion encoder -> latent z + shared decoder), `Critic`.
- `buffer.py`: replay buffer of sim states. `evaluate.py`: each clip once from frame 0, no DR/noise, deterministic; failure = training termination; `--record` writes the robot name into the npz.

## Gotchas

- Do not use `ulimit -v`: Isaac Lab/Warp reserve ~430 GB of virtual address space; cap memory with the container cgroup instead. Rootless docker ignores `--cpuset-cpus`; use `CPUS=` (taskset) in `run_train.sh`.
- Kit-less URDF/MJCF importers fail inside a running Isaac Lab process, so the USD is converted offline (`tools/mjcf_to_usd.py --robot <robot>`); don't import assets at runtime.
- Model files live only in `assets/<robot>/` — `tools/download_rp1.sh` and `tools/urdf_to_mjcf.py` write there directly (the MJCF references `meshes/` relatively, so the directory must stay self-contained). The old `data/<robot>_description/` download location and the `tools/sync_robot_assets.py` vendoring step are gone; meshes are git-ignored, so a fresh checkout runs `download_rp1.sh` once.
- The robot is process-wide and read once: a module that imports `supermimic.active_robot` before `--robot` is applied silently gets the default (`rp1`). In every script, `select(args.robot)` precedes those imports (see `tools/sim2sim_newton.py`, which also stays importable from `deploy/export.py`).
- First training iterations are slow while `torch.compile` builds kernels (cached in `.cache/`). MLP matmuls use bf16 autocast; state integration, FK and rewards stay fp32.
- Self-collisions are disabled by design. LAFAN1 data is CC BY-NC-ND and must not be committed.
- This branch follows the acceleration-only world model + strided goal (upstream `2a26b2f`, rebased in): obs lost the 6 reference-orientation channels (RP1: 90) and checkpoints carry no `goal_frames`; pre-rebase checkpoints are rejected with an explicit error, not silently mis-shaped (the `legacy/pre-rebase-main` tag still loads them for old runs). The deploy goal is rebuilt per step from the IMU rotation (contract in `deploy/README.md`), so exported npz files store `goal_static`/`goal_window_R`, not a static goal array.
